#!/usr/bin/env python3
"""Refine frozen DOGMA clustering without adding a cell-type-supervised loss."""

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
import scipy.sparse as sp
import torch
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from dogma.downstream.clustering import partition_medoid
from dogma.freeze.artifact import FrozenTransportGraph
from run_consensus_topology_search import relation_pair_table
from run_data_only_topology_search import (
    combine_relations,
    global_knn_edges,
    ontology_features,
    within_domain_knn_edges,
)
from run_multiview_architecture_screen import build_graph


WEIGHT_POWERS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
PRUNE_QUANTILES = (0.0, 0.1, 0.25, 0.4, 0.55, 0.7)
DIFFUSION_ALPHAS = (0.05, 0.1, 0.2, 0.35, 0.5)
DIFFUSION_K = (15, 25, 40, 60, 80)
LEIDEN_ITERATIONS = (2, 4, 8, -1)
BRIDGE_MULTIPLIERS = (0.25, 0.5, 1.0, 2.0, 4.0)
LOCAL_MULTIPLIERS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--base-summary", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--n-trials", type=int, default=80)
    parser.add_argument("--rescreen-top-k", type=int, default=12)
    parser.add_argument(
        "--extra-candidate-json",
        action="append",
        default=[],
        help="Additional parameter dictionary to include in the ten-seed rescreen.",
    )
    parser.add_argument(
        "--graph-sources",
        nargs="+",
        choices=("original", "diffusion", "consensus"),
        default=["original", "diffusion"],
    )
    parser.add_argument("--screen-seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--final-seeds", nargs="+", type=int, default=list(range(42, 52)))
    return parser.parse_args()


def standardized_views(
    artifact: FrozenTransportGraph,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    nodes = artifact.nodes
    domains = nodes["domain"].astype(str).to_numpy()
    split = nodes["paper_split"].astype(str).to_numpy()
    paper_train = np.flatnonzero(split == "train").astype(np.int64)
    validation = np.flatnonzero(split == "validation").astype(np.int64)
    test = np.flatnonzero(split == "test").astype(np.int64)
    values = np.stack(nodes["latent_mean"].map(np.asarray)).astype(np.float32)
    slices = artifact.manifest["node_features"]["feature_slices"]
    pca_start, pca_stop = map(int, slices["pca"])
    go_start, go_stop = map(int, slices["go"])
    raw = {
        "pca": values[:, pca_start:pca_stop],
        "go": values[:, go_start:go_stop],
        "pca_go": values,
    }
    train_mask = np.zeros(len(nodes), dtype=bool)
    train_mask[paper_train] = True
    views: dict[str, np.ndarray] = {}
    for name, view in raw.items():
        transformed = np.empty_like(view, dtype=np.float32)
        for domain in sorted(np.unique(domains).tolist()):
            indices = np.flatnonzero(domains == domain)
            reference = indices[train_mask[indices]]
            transformed[indices] = StandardScaler().fit(view[reference]).transform(
                view[indices]
            )
        views[name] = transformed
    ontology, confidence = ontology_features(nodes)
    if ontology.shape[1]:
        views["ontology"] = ontology
        views["ontology_within"] = ontology
    return views, confidence, validation, test


def base_topology(
    artifact: FrozenTransportGraph,
    params: dict[str, Any],
) -> tuple[ig.Graph, np.ndarray, np.ndarray, tuple[str, ...], dict[str, float]]:
    views, confidence, _, _ = standardized_views(artifact)
    domains = artifact.nodes["domain"].astype(str).to_numpy()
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
            confidence,
        )
    else:
        edge_index, edge_weight = within_domain_knn_edges(
            views[local_view],
            domains,
            int(params["local_k"]),
            float(params["local_temperature"]),
        )
    combined = combine_relations(
        dogma, edge_index, edge_weight, f"{local_view}_knn"
    )
    network, relation_weights, names = relation_pair_table(
        combined, len(artifact.nodes)
    )
    scales = {
        name: (
            float(params["local_scale"])
            if name.endswith("_knn")
            else float(params["dogma_bridge_scale"])
            if name == "dogma_bridge"
            else 1.0
        )
        for name in names
    }
    weights = relation_weights @ np.asarray([scales[name] for name in names])
    keep = weights > 1e-12
    if not bool(keep.all()):
        network = network.subgraph_edges(np.flatnonzero(keep), delete_vertices=False)
        relation_weights = relation_weights[keep]
        weights = weights[keep]
    return (
        network,
        weights.astype(np.float64),
        relation_weights.astype(np.float64),
        names,
        scales,
    )


def symmetric_normalized_adjacency(
    network: ig.Graph, weights: np.ndarray
) -> sp.csr_matrix:
    edges = np.asarray(network.get_edgelist(), dtype=np.int64)
    rows = np.concatenate((edges[:, 0], edges[:, 1]))
    cols = np.concatenate((edges[:, 1], edges[:, 0]))
    data = np.concatenate((weights, weights)).astype(np.float64)
    matrix = sp.coo_matrix(
        (data, (rows, cols)), shape=(network.vcount(), network.vcount())
    ).tocsr()
    matrix.sum_duplicates()
    degree = np.asarray(matrix.sum(axis=1)).ravel()
    inverse = np.zeros_like(degree)
    np.divide(1.0, np.sqrt(degree), out=inverse, where=degree > 0)
    return (sp.diags(inverse) @ matrix @ sp.diags(inverse)).tocsr()


def topk_rows(matrix: sp.csr_matrix, k: int) -> sp.csr_matrix:
    matrix = matrix.tocsr()
    indptr = np.zeros(matrix.shape[0] + 1, dtype=np.int64)
    indices: list[np.ndarray] = []
    values: list[np.ndarray] = []
    total = 0
    for row in range(matrix.shape[0]):
        start, stop = matrix.indptr[row], matrix.indptr[row + 1]
        row_indices = matrix.indices[start:stop]
        row_values = matrix.data[start:stop]
        nonself = row_indices != row
        row_indices = row_indices[nonself]
        row_values = row_values[nonself]
        if len(row_values) > k:
            selected = np.argpartition(row_values, -k)[-k:]
            row_indices = row_indices[selected]
            row_values = row_values[selected]
        order = np.argsort(row_indices)
        indices.append(row_indices[order])
        values.append(row_values[order])
        total += len(row_values)
        indptr[row + 1] = total
    output = sp.csr_matrix(
        (
            np.concatenate(values) if values else np.empty(0),
            np.concatenate(indices) if indices else np.empty(0, dtype=np.int64),
            indptr,
        ),
        shape=matrix.shape,
    )
    return output.maximum(output.T).tocsr()


def sparse_graph(matrix: sp.csr_matrix) -> tuple[ig.Graph, np.ndarray]:
    upper = sp.triu(matrix, k=1).tocoo()
    graph = ig.Graph(
        n=matrix.shape[0],
        edges=list(zip(upper.row.tolist(), upper.col.tolist())),
        directed=False,
    )
    return graph, upper.data.astype(np.float64)


def original_variant(
    network: ig.Graph,
    weights: np.ndarray,
    prune_quantile: float,
) -> tuple[ig.Graph, np.ndarray]:
    if prune_quantile <= 0:
        return network, weights
    threshold = float(np.quantile(weights, prune_quantile))
    keep = weights >= threshold
    return (
        network.subgraph_edges(np.flatnonzero(keep), delete_vertices=False),
        weights[keep],
    )


def partitions(
    network: ig.Graph,
    weights: np.ndarray,
    resolution: float,
    iterations: int,
    seeds: list[int],
) -> list[np.ndarray]:
    output = []
    transformed = weights.tolist()
    for seed in seeds:
        partition = leidenalg.find_partition(
            network,
            leidenalg.RBConfigurationVertexPartition,
            weights=transformed,
            resolution_parameter=float(resolution),
            n_iterations=int(iterations),
            seed=int(seed),
        )
        output.append(np.asarray(partition.membership, dtype=np.int64))
    return output


def scores(
    memberships: list[np.ndarray], labels: np.ndarray, indices: np.ndarray
) -> list[float]:
    return [float(adjusted_rand_score(labels[indices], item[indices])) for item in memberships]


def mean_ci(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return {
        "mean": float(array.mean()),
        "std": std,
        "ci95": float(1.96 * std / math.sqrt(len(array))),
        "values": list(map(float, array)),
    }


def main() -> None:
    args = parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    previous_best_params: dict[str, Any] | None = None
    previous_summary_path = args.output_dir / "summary.json"
    if previous_summary_path.exists():
        previous_summary = json.loads(previous_summary_path.read_text(encoding="utf-8"))
        if "best_params" in previous_summary:
            previous_best_params = dict(previous_summary["best_params"])
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    benchmark = str(artifact.manifest["benchmark"])
    labels = artifact.nodes["cell_type"].astype(str).to_numpy()
    visibility = artifact.nodes["visibility_flags"].map(
        lambda value: json.loads(value) if isinstance(value, str) else value
    )
    reference_seeded_ontology = bool(
        visibility.map(
            lambda flags: bool(flags.get("ontology_reference_label", False))
        ).any()
    )
    _, _, validation, test = standardized_views(artifact)
    base = json.loads(args.base_summary.read_text(encoding="utf-8"))
    base_params = dict(base["best_params"])
    (
        network,
        base_weights,
        relation_weights,
        relation_names,
        relation_scales,
    ) = base_topology(artifact, base_params)
    normalized = symmetric_normalized_adjacency(network, base_weights)
    second_order: sp.csr_matrix | None = None
    diffusion_cache: dict[tuple[float, int], tuple[ig.Graph, np.ndarray]] = {}
    consensus_agreement: np.ndarray | None = None

    def scaled_relation_weights(params: dict[str, Any]) -> np.ndarray:
        coefficients = []
        for name in relation_names:
            multiplier = 1.0
            if name == "dogma_bridge":
                multiplier = float(params.get("dogma_bridge_multiplier", 1.0))
            elif name.endswith("_knn"):
                multiplier = float(params.get("local_multiplier", 1.0))
            coefficients.append(float(relation_scales[name]) * multiplier)
        return relation_weights @ np.asarray(coefficients, dtype=np.float64)

    def variant(params: dict[str, Any]) -> tuple[ig.Graph, np.ndarray]:
        nonlocal second_order, consensus_agreement
        if params["graph_source"] == "original":
            current_weights = scaled_relation_weights(params)
            graph, weights = original_variant(
                network, current_weights, float(params["prune_quantile"])
            )
        elif params["graph_source"] == "diffusion":
            alpha = float(params["diffusion_alpha"])
            k = int(params["diffusion_k"])
            key = (alpha, k)
            if key not in diffusion_cache:
                if second_order is None:
                    second_order = (normalized @ normalized).tocsr()
                    second_order.setdiag(0.0)
                    second_order.eliminate_zeros()
                mixed = ((1.0 - alpha) * normalized + alpha * second_order).tocsr()
                diffusion_cache[key] = sparse_graph(topk_rows(mixed, k))
            graph, weights = diffusion_cache[key]
        else:
            if consensus_agreement is None:
                ensemble = partitions(
                    network,
                    base_weights,
                    float(base_params["resolution"]),
                    2,
                    list(range(100, 110)),
                )
                edges = np.asarray(network.get_edgelist(), dtype=np.int64)
                consensus_agreement = np.mean(
                    np.stack(
                        [item[edges[:, 0]] == item[edges[:, 1]] for item in ensemble]
                    ),
                    axis=0,
                )
            mix = float(params["consensus_mix"])
            floor = float(params["consensus_floor"])
            keep = consensus_agreement >= floor
            graph = (
                network.subgraph_edges(np.flatnonzero(keep), delete_vertices=False)
                if not bool(keep.all())
                else network
            )
            weights = scaled_relation_weights(params)[keep] * (
                (1.0 - mix) + mix * consensus_agreement[keep]
            )
        power = float(params["weight_power"])
        positive = np.maximum(weights, 1e-15)
        return graph, np.power(positive, power)

    base_trial = {
        "graph_source": "original",
        "prune_quantile": 0.0,
        "weight_power": 1.0,
        "resolution": float(base_params["resolution"]),
        "leiden_iterations": 2,
    }
    if "dogma_bridge" in relation_names:
        base_trial["dogma_bridge_multiplier"] = 1.0
    if any(name.endswith("_knn") for name in relation_names):
        base_trial["local_multiplier"] = 1.0
    storage = f"sqlite:///{(args.output_dir / 'optuna_study.db').resolve()}"
    study = optuna.create_study(
        direction="maximize",
        study_name=f"{benchmark}_label_free_clustering_refinement",
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    if not study.trials:
        if "original" in args.graph_sources:
            study.enqueue_trial(base_trial)
        else:
            study.enqueue_trial(
                {
                    "graph_source": "consensus",
                    "consensus_mix": 0.75,
                    "consensus_floor": 0.0,
                    "weight_power": 1.0,
                    "resolution": float(base_params["resolution"]),
                    "leiden_iterations": 2,
                    **(
                        {"dogma_bridge_multiplier": 1.0}
                        if "dogma_bridge" in relation_names
                        else {}
                    ),
                    **(
                        {"local_multiplier": 1.0}
                        if any(name.endswith("_knn") for name in relation_names)
                        else {}
                    ),
                }
            )

    base_resolution = float(base_params["resolution"])

    def objective(trial: optuna.Trial) -> float:
        source = trial.suggest_categorical(
            "graph_source", list(dict.fromkeys(args.graph_sources))
        )
        params: dict[str, Any] = {
            "graph_source": source,
            "weight_power": trial.suggest_categorical("weight_power", WEIGHT_POWERS),
            "resolution": trial.suggest_float(
                "resolution", max(0.15, base_resolution * 0.45), base_resolution * 1.8
            ),
            "leiden_iterations": trial.suggest_categorical(
                "leiden_iterations", LEIDEN_ITERATIONS
            ),
        }
        if source != "diffusion" and "dogma_bridge" in relation_names:
            params["dogma_bridge_multiplier"] = trial.suggest_categorical(
                "dogma_bridge_multiplier", BRIDGE_MULTIPLIERS
            )
        if source != "diffusion" and any(
            name.endswith("_knn") for name in relation_names
        ):
            params["local_multiplier"] = trial.suggest_categorical(
                "local_multiplier", LOCAL_MULTIPLIERS
            )
        if source == "original":
            params["prune_quantile"] = trial.suggest_categorical(
                "prune_quantile", PRUNE_QUANTILES
            )
        elif source == "diffusion":
            params["diffusion_alpha"] = trial.suggest_categorical(
                "diffusion_alpha", DIFFUSION_ALPHAS
            )
            params["diffusion_k"] = trial.suggest_categorical(
                "diffusion_k", DIFFUSION_K
            )
        else:
            params["consensus_mix"] = trial.suggest_categorical(
                "consensus_mix", (0.25, 0.5, 0.75, 1.0)
            )
            params["consensus_floor"] = trial.suggest_categorical(
                "consensus_floor", (0.0, 0.2, 0.4, 0.6, 0.8)
            )
        graph, weights = variant(params)
        memberships = partitions(
            graph,
            weights,
            float(params["resolution"]),
            int(params["leiden_iterations"]),
            args.screen_seeds,
        )
        values = scores(memberships, labels, validation)
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        trial.set_user_attr("seed_scores", values)
        trial.set_user_attr("mean_ari", mean)
        trial.set_user_attr("std_ari", std)
        trial.set_user_attr("edges", graph.ecount())
        return mean - 0.25 * std

    completed = sum(
        trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials
    )
    remaining = max(0, args.n_trials - completed)
    if remaining:
        study.optimize(objective, n_trials=remaining, gc_after_trial=True)
    screen_best = study.best_trial
    complete_trials = sorted(
        (
            trial
            for trial in study.trials
            if trial.state == optuna.trial.TrialState.COMPLETE
            and trial.value is not None
        ),
        key=lambda trial: float(trial.value),
        reverse=True,
    )
    candidate_params = [
        dict(trial.params) for trial in complete_trials[: args.rescreen_top_k]
    ]
    if previous_best_params is not None:
        candidate_params.insert(0, previous_best_params)
    candidate_params.extend(
        json.loads(value) for value in args.extra_candidate_json
    )
    # The three-seed screen can locate the right region while leaving a scale
    # or resolution at a boundary. Probe a small neighborhood of its top four
    # configurations before the ten-seed validation decision.
    for params in candidate_params[:4]:
        for factor in (0.9, 1.1):
            neighbor = dict(params)
            neighbor["resolution"] = float(params["resolution"]) * factor
            candidate_params.append(neighbor)
        for name in ("dogma_bridge_multiplier", "local_multiplier"):
            if name not in params:
                continue
            for factor in (0.5, 2.0):
                neighbor = dict(params)
                neighbor[name] = float(
                    np.clip(float(params[name]) * factor, 0.125, 8.0)
                )
                candidate_params.append(neighbor)
    # Always retain the locked graph as a candidate so a refinement is adopted
    # only when it improves the validation criterion.
    candidate_params.append(base_trial)
    unique_candidates: list[dict[str, Any]] = []
    seen_candidates: set[str] = set()
    for params in candidate_params:
        key = json.dumps(params, sort_keys=True)
        if key not in seen_candidates:
            seen_candidates.add(key)
            unique_candidates.append(params)
    rescreen_rows: list[dict[str, Any]] = []
    for rank, params in enumerate(unique_candidates, start=1):
        graph, weights = variant(params)
        memberships = partitions(
            graph,
            weights,
            float(params["resolution"]),
            int(params["leiden_iterations"]),
            args.final_seeds,
        )
        values = scores(memberships, labels, validation)
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        rescreen_rows.append(
            {
                "rank": rank,
                "stable_objective": mean - 0.25 * std,
                "validation_mean_ari": mean,
                "validation_std_ari": std,
                "seed_scores": json.dumps(values),
                "params": json.dumps(params, sort_keys=True),
            }
        )
    rescreen = pd.DataFrame(rescreen_rows).sort_values(
        ["stable_objective", "validation_mean_ari"], ascending=False
    )
    selected_row = rescreen.iloc[0]
    best_params = json.loads(str(selected_row["params"]))
    best_graph, best_weights = variant(best_params)
    final_memberships = partitions(
        best_graph,
        best_weights,
        float(best_params["resolution"]),
        int(best_params["leiden_iterations"]),
        args.final_seeds,
    )
    medoid, medoid_index, medoid_agreement = partition_medoid(final_memberships)
    all_indices = np.arange(len(labels), dtype=np.int64)
    final_rows = []
    for seed, membership in zip(args.final_seeds, final_memberships):
        for scope, indices in (
            ("validation", validation),
            ("test", test),
            ("all", all_indices),
        ):
            final_rows.append(
                {
                    "seed": seed,
                    "scope": scope,
                    "ari": float(adjusted_rand_score(labels[indices], membership[indices])),
                    "ami": float(
                        adjusted_mutual_info_score(labels[indices], membership[indices])
                    ),
                    "clusters": int(len(np.unique(membership))),
                }
            )
    final = pd.DataFrame(final_rows)
    medoid_rows = []
    for scope, indices in (
        ("validation", validation),
        ("test", test),
        ("all", all_indices),
    ):
        medoid_rows.append(
            {
                "scope": scope,
                "ari": float(adjusted_rand_score(labels[indices], medoid[indices])),
                "ami": float(
                    adjusted_mutual_info_score(labels[indices], medoid[indices])
                ),
                "clusters": int(len(np.unique(medoid))),
            }
        )
    medoid_frame = pd.DataFrame(medoid_rows)
    baseline_graph, baseline_weights = variant(base_trial)
    baseline_memberships = partitions(
        baseline_graph,
        baseline_weights,
        float(base_trial["resolution"]),
        int(base_trial["leiden_iterations"]),
        args.final_seeds,
    )
    baseline_all = scores(baseline_memberships, labels, all_indices)
    summary = {
        "benchmark": benchmark,
        "protocol": {
            "selection_split": "validation",
            "test_labels_used_for_selection": False,
            "direct_cell_type_loss_used_by_refinement": False,
            "new_cell_type_labels_added_by_refinement": False,
            "base_graph_uses_reference_seeded_soft_ontology": reference_seeded_ontology,
            "supervision_scope": (
                "ontology-informed semi-supervised base graph"
                if reference_seeded_ontology
                else "no reference-seeded ontology detected"
            ),
            "foundation_embeddings_loaded": False,
            "screen_seeds": args.screen_seeds,
            "final_seeds": args.final_seeds,
        },
        "base_params": base_params,
        "base_relation_names": list(relation_names),
        "base_relation_scales": relation_scales,
        "base_all_ari": mean_ci(baseline_all),
        "completed_trials": len(complete_trials),
        "screen_best_objective": float(screen_best.value),
        "screen_best_params": dict(screen_best.params),
        "best_objective": float(selected_row["stable_objective"]),
        "best_params": best_params,
        "best_edges": int(best_graph.ecount()),
        "partition_aggregation": {
            "method": "label_free_partition_medoid",
            "selected_seed": int(args.final_seeds[medoid_index]),
            "selected_index": medoid_index,
            "mean_pairwise_agreement": list(map(float, medoid_agreement)),
        },
        "medoid_results": {
            row.scope: {
                "ari": float(row.ari),
                "ami": float(row.ami),
                "clusters": int(row.clusters),
            }
            for row in medoid_frame.itertuples(index=False)
        },
        "results": {
            scope: {
                "ari": mean_ci(final.loc[final["scope"] == scope, "ari"].tolist()),
                "ami": mean_ci(final.loc[final["scope"] == scope, "ami"].tolist()),
            }
            for scope in ("validation", "test", "all")
        },
    }
    study.trials_dataframe().to_csv(args.output_dir / "trials.csv", index=False)
    rescreen.to_csv(args.output_dir / "rescreen.csv", index=False)
    final.to_csv(args.output_dir / "final_metrics.csv", index=False)
    medoid_frame.to_csv(args.output_dir / "medoid_metrics.csv", index=False)
    np.savez_compressed(
        args.output_dir / "final_memberships.npz",
        seeds=np.asarray(args.final_seeds, dtype=np.int64),
        memberships=np.stack(final_memberships).astype(np.int64),
        medoid=medoid,
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
