#!/usr/bin/env python3
"""Validation-only Optuna search over DOGMA and same-data local relations."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import igraph as ig
import leidenalg
import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import normalize

from dogma.downstream.evaluation import GraphInputs
from dogma.freeze.artifact import FrozenTransportGraph
from run_consensus_topology_search import relation_pair_table
from run_multiview_architecture_screen import build_graph
from sklearn.neighbors import NearestNeighbors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-trials", type=int, default=250)
    parser.add_argument("--k-values", nargs="+", type=int, default=[5, 10, 15, 20, 30, 50])
    parser.add_argument(
        "--temperatures", nargs="+", type=float, default=[0.03, 0.05, 0.1, 0.2, 0.5]
    )
    parser.add_argument(
        "--local-views",
        nargs="+",
        choices=("pca", "go", "pca_go", "ontology", "ontology_within"),
        default=["pca", "go", "pca_go", "ontology", "ontology_within"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--search-resolution", action="store_true")
    return parser.parse_args()


def combine_relations(
    dogma: GraphInputs,
    local_edge_index: np.ndarray,
    local_edge_weight: np.ndarray,
    local_name: str,
) -> GraphInputs:
    device = dogma.edge_index.device
    local_index = torch.as_tensor(local_edge_index, dtype=torch.long, device=device)
    local_weight = torch.as_tensor(local_edge_weight, dtype=torch.float32, device=device)
    local_type = torch.full(
        (local_index.shape[1],), dogma.num_relations, dtype=torch.long, device=device
    )
    return GraphInputs(
        name=f"{dogma.name}_{local_name}",
        edge_index=torch.cat((dogma.edge_index, local_index), dim=1),
        edge_weight=torch.cat((dogma.edge_weight, local_weight)),
        edge_type=torch.cat((dogma.edge_type, local_type)),
        num_relations=dogma.num_relations + 1,
        relation_names=(*dogma.relation_names, local_name),
    )


def within_domain_knn_edges(
    features: np.ndarray,
    domains: np.ndarray,
    k: int,
    temperature: float,
) -> tuple[np.ndarray, np.ndarray]:
    edge_indices: list[np.ndarray] = []
    edge_weights: list[np.ndarray] = []
    for domain in sorted(np.unique(domains).tolist()):
        indices = np.flatnonzero(domains == domain)
        resolved_k = min(int(k), len(indices) - 1)
        distances, neighbors = NearestNeighbors(
            n_neighbors=resolved_k + 1,
            metric="cosine",
            algorithm="brute",
            n_jobs=-1,
        ).fit(features[indices]).kneighbors(features[indices])
        neighbors = neighbors[:, 1:]
        similarities = np.clip(1.0 - distances[:, 1:], -1.0, 1.0)
        logits = similarities / float(temperature)
        logits -= logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
        weights /= weights.sum(axis=1, keepdims=True)
        source = np.repeat(indices.astype(np.int64), resolved_k)
        target = indices[neighbors.reshape(-1)].astype(np.int64)
        edge_indices.append(np.stack((source, target)))
        edge_weights.append(weights.reshape(-1).astype(np.float32))
    return np.concatenate(edge_indices, axis=1), np.concatenate(edge_weights)


def global_knn_edges(
    features: np.ndarray,
    k: int,
    temperature: float,
    confidence: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    resolved_k = min(int(k), len(features) - 1)
    distances, neighbors = NearestNeighbors(
        n_neighbors=resolved_k + 1,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    ).fit(features).kneighbors(features)
    neighbors = neighbors[:, 1:]
    similarities = np.clip(1.0 - distances[:, 1:], -1.0, 1.0)
    logits = similarities / float(temperature)
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    weights *= np.sqrt(
        np.clip(confidence[:, None], 0.0, 1.0)
        * np.clip(confidence[neighbors], 0.0, 1.0)
    )
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    source = np.repeat(np.arange(len(features), dtype=np.int64), resolved_k)
    target = neighbors.reshape(-1).astype(np.int64)
    return np.stack((source, target)), weights.reshape(-1).astype(np.float32)


def ontology_features(nodes: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    parsed = [json.loads(value) for value in nodes["ontology_posterior"].astype(str)]
    terms = sorted(
        {
            str(term)
            for posterior in parsed
            for term in posterior
            if str(term) != "unknown"
        }
    )
    if not terms:
        return np.zeros((len(nodes), 0), dtype=np.float32), np.zeros(len(nodes))
    lookup = {term: index for index, term in enumerate(terms)}
    values = np.zeros((len(nodes), len(terms)), dtype=np.float32)
    for row, posterior in enumerate(parsed):
        for term, probability in posterior.items():
            if term in lookup:
                values[row, lookup[term]] = float(probability)
    values = normalize(values).astype(np.float32)
    if "soft_ontology_confidence" in nodes:
        confidence = nodes["soft_ontology_confidence"].to_numpy(dtype=np.float32)
    else:
        confidence = np.asarray(
            [0.0 if "unknown" in posterior else 1.0 for posterior in parsed],
            dtype=np.float32,
        )
    return values, confidence


def evaluate(
    network: ig.Graph,
    relation_weights: np.ndarray,
    relation_names: tuple[str, ...],
    scales: dict[str, float],
    resolution: float,
    labels: np.ndarray,
    validation_indices: np.ndarray,
    seeds: list[int],
) -> list[float]:
    coefficients = np.asarray([scales[name] for name in relation_names], dtype=float)
    weights = relation_weights @ coefficients
    keep = weights > 1e-12
    graph = (
        network.subgraph_edges(np.flatnonzero(keep), delete_vertices=False)
        if not bool(keep.all())
        else network
    )
    weights = weights[keep]
    scores: list[float] = []
    for seed in seeds:
        partition = leidenalg.find_partition(
            graph,
            leidenalg.RBConfigurationVertexPartition,
            weights=weights.tolist(),
            resolution_parameter=float(resolution),
            seed=int(seed),
        )
        membership = np.asarray(partition.membership, dtype=np.int64)
        scores.append(
            float(
                adjusted_rand_score(
                    labels[validation_indices], membership[validation_indices]
                )
            )
        )
    return scores


def main() -> None:
    args = parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    benchmark = str(artifact.manifest["benchmark"])
    split = artifact.nodes["paper_split"].astype(str).to_numpy()
    paper_train = np.flatnonzero(split == "train").astype(np.int64)
    validation = np.flatnonzero(split == "validation").astype(np.int64)
    labels = artifact.nodes["cell_type"].astype(str).to_numpy()
    domains = artifact.nodes["domain"].astype(str).to_numpy()

    pca_go = np.stack(artifact.nodes["latent_mean"].map(np.asarray)).astype(np.float32)
    feature_slices = artifact.manifest["node_features"]["feature_slices"]
    pca_start, pca_stop = map(int, feature_slices["pca"])
    go_start, go_stop = map(int, feature_slices["go"])
    raw_views = {
        "pca": pca_go[:, pca_start:pca_stop],
        "go": pca_go[:, go_start:go_stop],
        "pca_go": pca_go,
    }
    ontology, ontology_confidence = ontology_features(artifact.nodes)
    train_mask = np.zeros(len(domains), dtype=bool)
    train_mask[paper_train] = True
    views: dict[str, np.ndarray] = {}
    for view_name, values in raw_views.items():
        transformed = np.empty_like(values, dtype=np.float32)
        for domain in sorted(np.unique(domains).tolist()):
            indices = np.flatnonzero(domains == domain)
            reference = indices[train_mask[indices]]
            if len(reference) < 2:
                raise ValueError(f"Domain {domain!r} has fewer than two train cells")
            transformed[indices] = StandardScaler().fit(values[reference]).transform(
                values[indices]
            )
        views[view_name] = transformed
    if ontology.shape[1] > 0:
        views["ontology"] = ontology
        views["ontology_within"] = ontology
    available_local_views = [name for name in args.local_views if name in views]
    if not available_local_views:
        raise ValueError("No requested local view is available")
    dogma = build_graph(
        artifact,
        views,
        torch.device("cpu"),
        add_foundation_relations=False,
        foundation_k=15,
        foundation_temperature=0.1,
        bridge_scale=1.0,
    )
    cache: dict[
        tuple[str, int, float], tuple[ig.Graph, np.ndarray, tuple[str, ...]]
    ] = {}

    def topology(
        view_name: str, k: int, temperature: float
    ) -> tuple[ig.Graph, np.ndarray, tuple[str, ...]]:
        key = (view_name, int(k), float(temperature))
        if key not in cache:
            if view_name == "ontology":
                edge_index, edge_weight = global_knn_edges(
                    views[view_name],
                    int(k),
                    float(temperature),
                    ontology_confidence,
                )
            else:
                edge_index, edge_weight = within_domain_knn_edges(
                    views[view_name], domains, int(k), float(temperature)
                )
            graph = combine_relations(
                dogma, edge_index, edge_weight, f"{view_name}_knn"
            )
            cache[key] = relation_pair_table(graph, len(artifact.nodes))
        return cache[key]

    storage = f"sqlite:///{(args.output_dir / 'optuna_study.db').resolve()}"
    study = optuna.create_study(
        direction="maximize",
        study_name=f"{benchmark}_data_only_topology",
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
    )

    def objective(trial: optuna.Trial) -> float:
        view_name = trial.suggest_categorical("local_view", available_local_views)
        k = trial.suggest_categorical("local_k", sorted(set(args.k_values)))
        temperature = trial.suggest_categorical(
            "local_temperature", sorted(set(args.temperatures))
        )
        bridge_scale = trial.suggest_float("dogma_bridge_scale", 1e-4, 1.0, log=True)
        local_scale = trial.suggest_float("local_scale", 1e-2, 5.0, log=True)
        resolution = (
            trial.suggest_float("resolution", 0.25, 2.5, log=True)
            if args.search_resolution
            else 1.0
        )
        network, weights, names = topology(view_name, int(k), float(temperature))
        scales = {
            name: (
                float(local_scale)
                if name.endswith("_knn")
                else float(bridge_scale)
                if name == "dogma_bridge"
                else 1.0
            )
            for name in names
        }
        scores = evaluate(
            network,
            weights,
            names,
            scales,
            resolution,
            labels,
            validation,
            args.seeds,
        )
        mean = float(np.mean(scores))
        std = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
        trial.set_user_attr("seed_scores", scores)
        trial.set_user_attr("mean_ari", mean)
        trial.set_user_attr("std_ari", std)
        return mean - 0.5 * std

    remaining = max(0, args.n_trials - len(study.trials))
    if remaining:
        study.optimize(objective, n_trials=remaining, gc_after_trial=True)

    best = study.best_trial
    view_name = str(best.params["local_view"])
    k = int(best.params["local_k"])
    temperature = float(best.params["local_temperature"])
    resolution = float(best.params.get("resolution", 1.0))
    network, weights, names = topology(view_name, k, temperature)
    scales = {
        name: (
            float(best.params["local_scale"])
            if name.endswith("_knn")
            else float(best.params["dogma_bridge_scale"])
            if name == "dogma_bridge"
            else 1.0
        )
        for name in names
    }
    scores = evaluate(
        network,
        weights,
        names,
        scales,
        resolution,
        labels,
        validation,
        args.seeds,
    )
    std = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
    summary: dict[str, Any] = {
        "benchmark": benchmark,
        "node_feature_space": artifact.manifest["node_features"]["feature_space"],
        "selection_split": "validation",
        "test_labels_used": False,
        "foundation_embeddings_loaded": False,
        "completed_trials": len(study.trials),
        "best_objective": float(best.value),
        "best_params": best.params,
        "relation_scales": scales,
        "validation_ari": {
            "seed_scores": scores,
            "mean": float(np.mean(scores)),
            "std": std,
            "ci95": float(1.96 * std / math.sqrt(len(scores))),
        },
    }
    study.trials_dataframe().to_csv(args.output_dir / "trials.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
