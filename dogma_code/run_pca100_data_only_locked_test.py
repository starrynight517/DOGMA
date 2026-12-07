#!/usr/bin/env python3
"""Evaluate validation-locked PCA100+GO200 DOGMA-only task heads on test."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
import scipy.sparse as sparse
import torch
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from dogma.data.schema import SplitDefinition
from dogma.downstream.evaluation import (
    METADATA_TASKS,
    _feature_matrix,
    _fit_supervised,
    _graph_inputs,
)
from dogma.freeze.artifact import FrozenTransportGraph
from run_consensus_topology_search import relation_pair_table
from run_data_only_cell_graphmix_optuna import scaled_union
from run_data_only_topology_search import (
    combine_relations as combine_array_relations,
    global_knn_edges,
    ontology_features,
    within_domain_knn_edges,
)
from run_data_only_zero_shot_search import row_normalize, weighted_views
from run_deterministic_zero_shot_screen import class_scores, dogma_adjacencies, metrics
from run_multiview_architecture_screen import build_graph, fit_standardized_views
from graph_topology_utils import graph_inputs, neighbor_frame, topology_features
from run_supervised_multiview_topology_screen import combine_relations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--supervised-summary", type=Path, required=True)
    parser.add_argument("--zero-summary", type=Path, required=True)
    parser.add_argument("--topology-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 52)))
    parser.add_argument("--epochs", type=int, default=80)
    return parser.parse_args()


def fixed_split(nodes: pd.DataFrame, seed: int) -> SplitDefinition:
    values = nodes["paper_split"].astype(str).to_numpy()
    return SplitDefinition(
        seed=int(seed),
        train_indices=np.flatnonzero(values == "train").astype(np.int64),
        validation_indices=np.flatnonzero(values == "validation").astype(np.int64),
        test_indices=np.flatnonzero(values == "test").astype(np.int64),
        protocol="paper_stratified_50_20_30_validation_locked_test",
    )


def mean_ci(values: list[float] | np.ndarray | pd.Series) -> dict[str, float | int]:
    array = np.asarray(values, dtype=float)
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return {
        "mean": float(array.mean()),
        "std": std,
        "ci95": float(1.96 * std / math.sqrt(len(array))),
        "n": int(len(array)),
    }


def data_only_features(
    artifact: FrozenTransportGraph, paper_train: np.ndarray
) -> tuple[
    dict[str, np.ndarray],
    dict[str, tuple[int, ...]],
    dict[str, np.ndarray],
]:
    nodes = artifact.nodes
    domains = nodes["domain"].astype(str).to_numpy()
    values = np.stack(nodes["latent_mean"].map(np.asarray)).astype(np.float32)
    slices = artifact.manifest["node_features"]["feature_slices"]
    pca_start, pca_stop = map(int, slices["pca"])
    go_start, go_stop = map(int, slices["go"])
    raw = {
        "pca": values[:, pca_start:pca_stop],
        "go": values[:, go_start:go_stop],
        "pca_go": values,
    }
    standardized = fit_standardized_views(raw, paper_train)

    def standardize_by_domain(view: np.ndarray) -> np.ndarray:
        transformed = np.empty_like(view, dtype=np.float32)
        train_mask = np.zeros(len(view), dtype=bool)
        train_mask[paper_train] = True
        for domain in sorted(np.unique(domains).tolist()):
            indices = np.flatnonzero(domains == domain)
            reference = indices[train_mask[indices]]
            transformed[indices] = StandardScaler().fit(view[reference]).transform(
                view[indices]
            )
        return transformed

    def domain_block(view: np.ndarray) -> np.ndarray:
        domain_names = sorted(np.unique(domains).tolist())
        output = np.zeros(
            (len(view), view.shape[1] * len(domain_names)), dtype=np.float32
        )
        for domain_index, domain in enumerate(domain_names):
            indices = np.flatnonzero(domains == domain)
            start = domain_index * view.shape[1]
            output[indices, start : start + view.shape[1]] = view[indices]
        return output

    domain_pca = domain_block(standardize_by_domain(raw["pca"]))
    domain_go = domain_block(standardize_by_domain(raw["go"]))
    domain_both = np.concatenate((domain_pca, domain_go), axis=1)
    arrays = {
        "pca": standardized["pca"],
        "pca_l2": topology_features(artifact),
        "pca_raw": raw["pca"],
        "pca_go": standardized["pca_go"],
        "pca_go_global": _feature_matrix(artifact.nodes),
        "pca_go_raw": raw["pca_go"],
        "pca_go_dual": np.concatenate(
            (standardized["pca"], standardized["go"]), axis=1
        ),
        "pca_domain_block": domain_pca,
        "pca_go_domain_block": domain_both,
        "pca_go_domain_dual": domain_both,
    }
    dims = {
        "pca": (standardized["pca"].shape[1],),
        "pca_l2": (raw["pca"].shape[1],),
        "pca_raw": (raw["pca"].shape[1],),
        "pca_go": (standardized["pca_go"].shape[1],),
        "pca_go_global": (standardized["pca_go"].shape[1],),
        "pca_go_raw": (raw["pca_go"].shape[1],),
        "pca_go_dual": (
            standardized["pca"].shape[1],
            standardized["go"].shape[1],
        ),
        "pca_domain_block": (domain_pca.shape[1],),
        "pca_go_domain_block": (domain_both.shape[1],),
        "pca_go_domain_dual": (domain_pca.shape[1], domain_go.shape[1]),
    }
    return arrays, dims, standardized


def relation_graph(
    artifact: FrozenTransportGraph,
    standardized: dict[str, np.ndarray],
    params: dict[str, Any],
    device: torch.device,
):
    k = int(params["local_k"])
    local_type = str(params["local_type"])
    dogma = build_graph(
        artifact,
        standardized,
        device,
        add_foundation_relations=False,
        foundation_k=k,
        foundation_temperature=0.1,
        bridge_scale=float(params["bridge_scale"]),
    )
    frame = neighbor_frame(
        artifact, topology_features(artifact), local_type, k
    )
    local = graph_inputs(
        frame, len(artifact.nodes), device, f"{local_type}_k{k}"
    )
    return combine_relations(dogma, local, f"dogma_{local_type}_k{k}")


def evaluate_supervised(
    artifact: FrozenTransportGraph,
    params: dict[str, Any],
    arrays: dict[str, np.ndarray],
    dims: dict[str, tuple[int, ...]],
    standardized: dict[str, np.ndarray],
    device: torch.device,
    seeds: list[int],
    epochs: int,
) -> pd.DataFrame:
    graph = relation_graph(artifact, standardized, params, device)
    feature_name = str(params["features"])
    features = torch.as_tensor(arrays[feature_name], dtype=torch.float32, device=device)
    strengths = [
        float(params["local_strength"])
        if name.startswith(("knn_", "mnn_"))
        else float(params["bridge_strength"])
        if name == "dogma_bridge"
        else float(params["core_strength"])
        for name in graph.relation_names
    ]
    options = {
        "view_dims": dims[feature_name],
        "hidden_dim": int(params["hidden_dim"]),
        "dropout": float(params["dropout"]),
        "view_dropout": float(params["view_dropout"]),
        "gate_mode": str(params["gate_mode"]),
        "initial_relation_strength": strengths,
    }
    labels = artifact.nodes["cell_type"].astype(str).to_numpy()
    rows = []
    for seed in seeds:
        result = _fit_supervised(
            features,
            graph,
            labels,
            fixed_split(artifact.nodes, seed),
            int(seed),
            int(epochs),
            model_type="multiview_relation",
            loss_name=str(params["loss_name"]),
            selection_metric="accuracy",
            learning_rate=float(params["learning_rate"]),
            model_options=options,
        )
        rows.append({"seed": seed, "task": "cell_type", **result})
        print(f"cell_type seed={seed}: {result['accuracy']:.4f}", flush=True)
    return pd.DataFrame(rows)


def evaluate_cell_graphmix(
    artifact: FrozenTransportGraph,
    params: dict[str, Any],
    arrays: dict[str, np.ndarray],
    device: torch.device,
    seeds: list[int],
    epochs: int,
) -> pd.DataFrame:
    local_type = str(params["local_type"])
    k = int(params["local_k"])
    frame = neighbor_frame(
        artifact, topology_features(artifact), local_type, k
    )
    local = graph_inputs(
        frame, len(artifact.nodes), device, f"{local_type}_k{k}"
    )
    dogma = _graph_inputs(
        artifact,
        "dogma",
        device,
        edge_mode="symmetric",
        bridge_relation_scale=float(params["bridge_scale"]),
    )
    graph = scaled_union(
        local,
        dogma,
        float(params["local_scale"]),
        float(params["dogma_scale"]),
        f"{local_type}_k{k}_dogma",
    )
    features = torch.as_tensor(
        arrays[str(params["features"])], dtype=torch.float32, device=device
    )
    labels = artifact.nodes["cell_type"].astype(str).to_numpy()
    rows = []
    for seed in seeds:
        result = _fit_supervised(
            features,
            graph,
            labels,
            fixed_split(artifact.nodes, seed),
            int(seed),
            int(epochs),
            model_type=str(params["model_type"]),
            loss_name=str(params["loss_name"]),
            selection_metric="accuracy",
            learning_rate=float(params["learning_rate"]),
        )
        rows.append({"seed": seed, "task": "cell_type", **result})
        print(f"cell_type seed={seed}: {result['accuracy']:.4f}", flush=True)
    return pd.DataFrame(rows)


def evaluate_metadata(
    artifact: FrozenTransportGraph,
    standardized: dict[str, np.ndarray],
    device: torch.device,
    seeds: list[int],
) -> pd.DataFrame:
    benchmark = str(artifact.manifest["benchmark"])
    graph = build_graph(
        artifact,
        standardized,
        device,
        add_foundation_relations=False,
        foundation_k=15,
        foundation_temperature=0.1,
        bridge_scale=0.03,
    )
    features = torch.as_tensor(
        standardized["pca_go"], dtype=torch.float32, device=device
    )
    bridge_strength = 0.15 if benchmark == "graph3" else 0.05
    options = {
        "view_dims": (features.shape[1],),
        "hidden_dim": 128,
        "dropout": 0.2,
        "view_dropout": 0.0 if benchmark == "graph2" else 0.1,
        "gate_mode": "legacy",
        "initial_relation_strength": [
            bridge_strength if name == "dogma_bridge" else 0.15
            for name in graph.relation_names
        ],
    }
    loss = "cross_entropy" if benchmark == "graph2" else "balanced_cross_entropy"
    selection = "accuracy" if benchmark == "graph2" else "macro_f1"
    epochs = 80 if benchmark == "graph2" else 60
    rows = []
    for seed in seeds:
        split = fixed_split(artifact.nodes, seed)
        for task in sorted(METADATA_TASKS):
            labels = artifact.nodes[task].astype(str).to_numpy()
            result = _fit_supervised(
                features,
                graph,
                labels,
                split,
                int(seed),
                epochs,
                model_type="multiview_relation",
                loss_name=loss,
                selection_metric=selection,
                learning_rate=0.005,
                model_options=options,
            )
            rows.append({"seed": seed, "task": task, **result})
            print(f"{task} seed={seed}: {result['accuracy']:.4f}", flush=True)
    return pd.DataFrame(rows)


def domain_reference_neighbors(
    values: np.ndarray,
    domains: np.ndarray,
    reference: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    resolved_k = min(
        int(k),
        min(int(np.sum(domains[reference] == domain)) for domain in np.unique(domains)),
    )
    neighbors = np.empty((len(values), resolved_k), dtype=np.int64)
    similarities = np.empty((len(values), resolved_k), dtype=np.float32)
    for domain in sorted(np.unique(domains).tolist()):
        query = np.flatnonzero(domains == domain)
        reference_positions = np.flatnonzero(domains[reference] == domain)
        distances, local_neighbors = NearestNeighbors(
            n_neighbors=resolved_k,
            metric="cosine",
            algorithm="brute",
            n_jobs=-1,
        ).fit(values[reference[reference_positions]]).kneighbors(values[query])
        neighbors[query] = reference_positions[local_neighbors]
        similarities[query] = np.clip(1.0 - distances, -1.0, 1.0)
    return neighbors, similarities


def local_adjacency(
    values: np.ndarray,
    domains: np.ndarray,
    k: int,
    temperature: float,
    symmetric: bool,
) -> sparse.csr_matrix:
    local_indices: list[np.ndarray] = []
    local_similarities: list[np.ndarray] = []
    for domain in sorted(np.unique(domains).tolist()):
        indices = np.flatnonzero(domains == domain)
        resolved_k = min(int(k), len(indices) - 1)
        distances, neighbors = NearestNeighbors(
            n_neighbors=resolved_k + 1,
            metric="cosine",
            algorithm="brute",
            n_jobs=-1,
        ).fit(values[indices]).kneighbors(values[indices])
        local_indices.append(
            np.stack(
                (
                    np.repeat(indices, resolved_k),
                    indices[neighbors[:, 1:].reshape(-1)],
                )
            )
        )
        local_similarities.append(
            np.clip(1.0 - distances[:, 1:], -1.0, 1.0).reshape(-1)
        )
    edge_index = np.concatenate(local_indices, axis=1)
    similarities = np.concatenate(local_similarities)
    source = edge_index[0]
    row_max = np.full(len(values), -np.inf, dtype=np.float64)
    np.maximum.at(row_max, source, similarities / float(temperature))
    weights = np.exp(similarities / float(temperature) - row_max[source])
    matrix = sparse.csr_matrix(
        (weights, (source, edge_index[1])), shape=(len(values), len(values))
    )
    if symmetric:
        matrix = matrix.maximum(matrix.T)
    return row_normalize(matrix)


def evaluate_zero(
    artifact: FrozenTransportGraph, params: dict[str, Any]
) -> pd.DataFrame:
    nodes = artifact.nodes
    labels = nodes["cell_type"].astype(str).to_numpy()
    domains = nodes["domain"].astype(str).to_numpy()
    split_values = nodes["paper_split"].astype(str).to_numpy()
    paper_train = np.flatnonzero(split_values == "train").astype(np.int64)
    paper_test = np.flatnonzero(split_values == "test").astype(np.int64)
    seen_classes = tuple(artifact.manifest["seen_classes"])
    unseen_classes = tuple(artifact.manifest["unseen_classes"])
    seen = np.intersect1d(
        np.flatnonzero(np.isin(labels, seen_classes)), paper_train, assume_unique=True
    )
    class_lookup = {label: index for index, label in enumerate(seen_classes)}
    seen_class_ids = np.asarray([class_lookup[labels[index]] for index in seen])
    values = np.stack(nodes["latent_mean"].map(np.asarray)).astype(np.float32)
    slices = artifact.manifest["node_features"]["feature_slices"]
    pca_start, pca_stop = map(int, slices["pca"])
    go_start, go_stop = map(int, slices["go"])
    views = weighted_views(
        values[:, pca_start:pca_stop],
        values[:, go_start:go_stop],
        domains,
        seen,
    )
    neighbors, similarities = domain_reference_neighbors(
        views[str(params["base_view"])], domains, seen, int(params["base_k"])
    )
    initial = class_scores(
        neighbors,
        similarities,
        seen_class_ids,
        len(seen_classes),
        float(params["score_temperature"]),
    )
    adjacency = dogma_adjacencies(
        artifact, float(params["bridge_scale"])
    )[str(params["dogma_mode"])]
    local_mix = float(params["local_mix"])
    if local_mix > 0.0:
        local = local_adjacency(
            views[str(params["local_view"])],
            domains,
            int(params["local_k"]),
            float(params["local_temperature"]),
            bool(params["local_symmetric"]),
        )
        adjacency = (1.0 - local_mix) * adjacency + local_mix * local
    clamped = np.zeros((len(seen), len(seen_classes)), dtype=np.float32)
    clamped[np.arange(len(seen)), seen_class_ids] = 1.0
    scores = initial.copy()
    for _ in range(int(params["steps"])):
        scores = (1.0 - float(params["alpha"])) * initial + float(
            params["alpha"]
        ) * (adjacency @ scores)
        if bool(params["clamp_seen"]):
            scores[seen] = clamped
    unseen_all = np.flatnonzero(np.isin(labels, unseen_classes)).astype(np.int64)
    unseen_test = np.intersect1d(unseen_all, paper_test, assume_unique=True)
    rows = []
    for scope, indices in (("test", unseen_test), ("all", unseen_all)):
        result = metrics(labels[indices], scores[indices])
        rows.append({"scope": scope, "seed": "deterministic", **result})
    return pd.DataFrame(rows)


def evaluate_cellprop(
    artifact: FrozenTransportGraph, params: dict[str, Any]
) -> pd.DataFrame:
    nodes = artifact.nodes
    labels = nodes["cell_type"].astype(str).to_numpy()
    domains = nodes["domain"].astype(str).to_numpy()
    split_values = nodes["paper_split"].astype(str).to_numpy()
    reference = np.flatnonzero(split_values == "train").astype(np.int64)
    test = np.flatnonzero(split_values == "test").astype(np.int64)
    target_classes = tuple(sorted(np.unique(labels[reference]).tolist()))
    class_lookup = {label: index for index, label in enumerate(target_classes)}
    reference_class_ids = np.asarray(
        [class_lookup[labels[index]] for index in reference]
    )
    values = np.stack(nodes["latent_mean"].map(np.asarray)).astype(np.float32)
    slices = artifact.manifest["node_features"]["feature_slices"]
    pca_start, pca_stop = map(int, slices["pca"])
    go_start, go_stop = map(int, slices["go"])
    views = weighted_views(
        values[:, pca_start:pca_stop],
        values[:, go_start:go_stop],
        domains,
        reference,
    )
    neighbors, similarities = domain_reference_neighbors(
        views[str(params["base_view"])],
        domains,
        reference,
        int(params["base_k"]),
    )
    initial = class_scores(
        neighbors,
        similarities,
        reference_class_ids,
        len(target_classes),
        float(params["score_temperature"]),
    )
    adjacency = dogma_adjacencies(
        artifact, float(params["bridge_scale"])
    )[str(params["dogma_mode"])]
    local_mix = float(params["local_mix"])
    if local_mix > 0.0:
        local = local_adjacency(
            views[str(params["local_view"])],
            domains,
            int(params["local_k"]),
            float(params["local_temperature"]),
            bool(params["local_symmetric"]),
        )
        adjacency = (1.0 - local_mix) * adjacency + local_mix * local
    clamped = np.zeros((len(reference), len(target_classes)), dtype=np.float32)
    clamped[np.arange(len(reference)), reference_class_ids] = 1.0
    scores = initial.copy()
    for _ in range(int(params["steps"])):
        scores = (1.0 - float(params["alpha"])) * initial + float(
            params["alpha"]
        ) * (adjacency @ scores)
        if bool(params["clamp_seen"]):
            scores[reference] = clamped
    truth = np.asarray([class_lookup[label] for label in labels[test]])
    prediction = scores[test].argmax(axis=1)
    return pd.DataFrame(
        [
            {
                "seed": "deterministic",
                "task": "cell_type",
                "accuracy": float(np.mean(prediction == truth)),
                "test_cells": int(len(test)),
            }
        ]
    )


def evaluate_clustering(
    artifact: FrozenTransportGraph,
    params: dict[str, Any],
    seeds: list[int],
) -> pd.DataFrame:
    nodes = artifact.nodes
    labels = nodes["cell_type"].astype(str).to_numpy()
    domains = nodes["domain"].astype(str).to_numpy()
    split_values = nodes["paper_split"].astype(str).to_numpy()
    paper_train = np.flatnonzero(split_values == "train").astype(np.int64)
    paper_test = np.flatnonzero(split_values == "test").astype(np.int64)
    values = np.stack(nodes["latent_mean"].map(np.asarray)).astype(np.float32)
    slices = artifact.manifest["node_features"]["feature_slices"]
    pca_start, pca_stop = map(int, slices["pca"])
    go_start, go_stop = map(int, slices["go"])
    raw_views = {
        "pca": values[:, pca_start:pca_stop],
        "go": values[:, go_start:go_stop],
        "pca_go": values,
    }
    train_mask = np.zeros(len(nodes), dtype=bool)
    train_mask[paper_train] = True
    views: dict[str, np.ndarray] = {}
    for name, view in raw_views.items():
        transformed = np.empty_like(view, dtype=np.float32)
        for domain in sorted(np.unique(domains).tolist()):
            indices = np.flatnonzero(domains == domain)
            reference = indices[train_mask[indices]]
            transformed[indices] = StandardScaler().fit(view[reference]).transform(
                view[indices]
            )
        views[name] = transformed
    ontology, ontology_confidence = ontology_features(nodes)
    if ontology.shape[1] > 0:
        views["ontology"] = ontology
        views["ontology_within"] = ontology
    dogma = build_graph(
        artifact,
        views,
        torch.device("cpu"),
        add_foundation_relations=False,
        foundation_k=int(params["local_k"]),
        foundation_temperature=0.1,
        bridge_scale=1.0,
    )
    local_view = str(params["local_view"])
    if local_view == "ontology":
        edge_index, edge_weight = global_knn_edges(
            views[local_view],
            int(params["local_k"]),
            float(params["local_temperature"]),
            ontology_confidence,
        )
    else:
        edge_index, edge_weight = within_domain_knn_edges(
            views[local_view],
            domains,
            int(params["local_k"]),
            float(params["local_temperature"]),
        )
    graph = combine_array_relations(
        dogma, edge_index, edge_weight, f"{local_view}_knn"
    )
    network, relation_weights, relation_names = relation_pair_table(
        graph, len(nodes)
    )
    scales = {
        name: (
            float(params["local_scale"])
            if name.endswith("_knn")
            else float(params["dogma_bridge_scale"])
            if name == "dogma_bridge"
            else 1.0
        )
        for name in relation_names
    }
    coefficients = np.asarray([scales[name] for name in relation_names])
    weights = relation_weights @ coefficients
    keep = weights > 1e-12
    if not bool(keep.all()):
        network = network.subgraph_edges(np.flatnonzero(keep), delete_vertices=False)
        weights = weights[keep]
    rows = []
    all_indices = np.arange(len(nodes), dtype=np.int64)
    for seed in seeds:
        partition = leidenalg.find_partition(
            network,
            leidenalg.RBConfigurationVertexPartition,
            weights=weights.tolist(),
            resolution_parameter=float(params["resolution"]),
            seed=int(seed),
        )
        membership = np.asarray(partition.membership, dtype=np.int64)
        for scope, indices in (("test", paper_test), ("all", all_indices)):
            rows.append(
                {
                    "scope": scope,
                    "seed": seed,
                    "ari": float(adjusted_rand_score(labels[indices], membership[indices])),
                    "ami": float(
                        adjusted_mutual_info_score(labels[indices], membership[indices])
                    ),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    feature_space = str(artifact.manifest["node_features"]["feature_space"])
    if feature_space != "pca100_go200":
        raise ValueError(f"Expected pca100_go200, got {feature_space}")
    split = fixed_split(artifact.nodes, args.seeds[0])
    arrays, dims, standardized = data_only_features(artifact, split.train_indices)
    supervised_selection = json.loads(args.supervised_summary.read_text())
    zero_selection = json.loads(args.zero_summary.read_text())
    topology_selection = json.loads(args.topology_summary.read_text())

    supervised_params = supervised_selection["best_params"]
    if supervised_selection.get("task") == "cell_type":
        supervised = evaluate_cellprop(artifact, supervised_params)
    elif "dogma_scale" in supervised_params:
        supervised = evaluate_cell_graphmix(
            artifact,
            supervised_params,
            arrays,
            device,
            args.seeds,
            args.epochs,
        )
    else:
        supervised = evaluate_supervised(
            artifact,
            supervised_params,
            arrays,
            dims,
            standardized,
            device,
            args.seeds,
            args.epochs,
        )
    metadata = evaluate_metadata(artifact, standardized, device, args.seeds)
    supervised = pd.concat((supervised, metadata), ignore_index=True)
    supervised["seed"] = supervised["seed"].astype(str)
    zero = evaluate_zero(artifact, zero_selection["best_params"])
    clustering = evaluate_clustering(
        artifact, topology_selection["best_params"], args.seeds
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    supervised.to_csv(args.output_dir / "supervised_test.csv", index=False)
    zero.to_csv(args.output_dir / "zero_shot_test.csv", index=False)
    clustering.to_csv(args.output_dir / "clustering_test.csv", index=False)

    pivot = supervised.pivot(index="seed", columns="task", values="accuracy")
    results: dict[str, Any] = {
        "cell_type_accuracy": mean_ci(pivot["cell_type"].dropna()),
        "metadata_average_3_tasks": mean_ci(
            pivot[sorted(METADATA_TASKS)].mean(axis=1).dropna()
        ),
        "zero_shot_test_ari": mean_ci(
            zero.loc[zero["scope"] == "test", "ari"]
        ),
        "zero_shot_all_ari": mean_ci(zero.loc[zero["scope"] == "all", "ari"]),
        "clustering_test_ari": mean_ci(
            clustering.loc[clustering["scope"] == "test", "ari"]
        ),
        "clustering_all_ari": mean_ci(
            clustering.loc[clustering["scope"] == "all", "ari"]
        ),
    }
    for task in sorted(METADATA_TASKS):
        results[f"{task}_accuracy"] = mean_ci(pivot[task].dropna())
    summary = {
        "benchmark": artifact.manifest["benchmark"],
        "artifact": str(args.artifact.resolve()),
        "artifact_hash": artifact.manifest["artifact_hash"],
        "node_feature_space": feature_space,
        "foundation_embeddings_loaded": False,
        "selection_split": "validation",
        "evaluation_split": "test",
        "test_labels_used_for_selection": False,
        "post_hoc_exploratory": True,
        "seeds": args.seeds,
        "selection_files": {
            "supervised": str(args.supervised_summary.resolve()),
            "zero_shot": str(args.zero_summary.resolve()),
            "clustering": str(args.topology_summary.resolve()),
        },
        "results": results,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
