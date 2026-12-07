#!/usr/bin/env python3
"""Validation-only Leiden screen on a frozen DOGMA spectral embedding."""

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
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

from dogma.freeze.artifact import FrozenTransportGraph
from run_clustering_spectral_screen import spectral_view
from run_data_only_topology_search import ontology_features
from run_label_free_clustering_refinement import mean_ci


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--basis-path", required=True, type=Path)
    parser.add_argument("--spectral-summary", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--n-trials", type=int, default=100)
    parser.add_argument("--rescreen-top-k", type=int, default=12)
    parser.add_argument("--k-values", nargs="+", type=int, default=[5, 10, 15, 20, 30, 40, 50])
    parser.add_argument(
        "--temperatures", nargs="+", type=float, default=[0.03, 0.05, 0.1, 0.2, 0.5]
    )
    parser.add_argument(
        "--sym-modes", nargs="+", choices=("max", "mean", "mutual", "sum"), default=["max", "mean", "mutual", "sum"]
    )
    parser.add_argument(
        "--weight-powers", nargs="+", type=float, default=[0.5, 0.75, 1.0, 1.25, 1.5]
    )
    parser.add_argument(
        "--edge-kernels",
        nargs="+",
        choices=("softmax", "self_tuning", "snn"),
        default=["softmax"],
    )
    parser.add_argument("--resolution-min", type=float, default=0.1)
    parser.add_argument("--resolution-max", type=float, default=4.0)
    parser.add_argument(
        "--iteration-values", nargs="+", type=int, default=[2, 4, 8, -1]
    )
    parser.add_argument("--screen-seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--final-seeds", nargs="+", type=int, default=list(range(42, 52)))
    return parser.parse_args()


def knn_graph(
    neighbors: np.ndarray,
    similarities: np.ndarray,
    k: int,
    temperature: float,
    sym_mode: str,
    edge_kernel: str = "softmax",
) -> tuple[ig.Graph, np.ndarray]:
    selected_neighbors = neighbors[:, : int(k)]
    selected_similarity = similarities[:, : int(k)]
    if edge_kernel == "softmax":
        logits = selected_similarity / float(temperature)
        logits -= logits.max(axis=1, keepdims=True)
        directed_weights = np.exp(logits)
    elif edge_kernel == "self_tuning":
        distance = np.maximum(1.0 - selected_similarity, 1e-8)
        local_scale = np.maximum(1.0 - similarities[:, int(k) - 1], 1e-6)
        target_scale = local_scale[selected_neighbors]
        denominator = (
            float(temperature)
            * local_scale[:, None]
            * target_scale
        )
        directed_weights = np.exp(-np.square(distance) / np.maximum(denominator, 1e-12))
    elif edge_kernel == "snn":
        neighbor_sets = [set(map(int, row)) for row in selected_neighbors]
        shared = np.empty_like(selected_similarity, dtype=np.float64)
        for source, row in enumerate(selected_neighbors):
            source_neighbors = neighbor_sets[source]
            shared[source] = [
                len(source_neighbors.intersection(neighbor_sets[int(target)]))
                for target in row
            ]
        union = np.maximum(2 * int(k) - shared, 1.0)
        jaccard = shared / union
        directed_weights = np.power(
            np.maximum(jaccard, 1e-8), 1.0 / float(temperature)
        )
    else:
        raise ValueError(edge_kernel)
    directed_weights /= np.maximum(directed_weights.sum(axis=1, keepdims=True), 1e-12)
    source = np.repeat(np.arange(len(neighbors), dtype=np.int64), int(k))
    target = selected_neighbors.reshape(-1).astype(np.int64)
    frame = pd.DataFrame(
        {
            "left": np.minimum(source, target),
            "right": np.maximum(source, target),
            "weight": directed_weights.reshape(-1),
        }
    )
    frame = frame.loc[frame["left"] != frame["right"]]
    grouped = frame.groupby(["left", "right"], observed=True)["weight"]
    if sym_mode == "max":
        combined = grouped.max()
    elif sym_mode == "sum":
        combined = grouped.sum()
    elif sym_mode == "mean":
        combined = grouped.mean()
    elif sym_mode == "mutual":
        counts = grouped.size()
        combined = grouped.mean().loc[counts >= 2]
    else:
        raise ValueError(sym_mode)
    combined = combined.loc[combined > 1e-12]
    graph = ig.Graph(
        n=len(neighbors),
        edges=[tuple(map(int, pair)) for pair in combined.index.to_list()],
        directed=False,
    )
    return graph, combined.to_numpy(dtype=np.float64)


def memberships(
    graph: ig.Graph,
    weights: np.ndarray,
    params: dict[str, Any],
    seeds: list[int],
) -> list[np.ndarray]:
    transformed = np.power(weights, float(params["weight_power"])).tolist()
    output = []
    for seed in seeds:
        partition = leidenalg.find_partition(
            graph,
            leidenalg.RBConfigurationVertexPartition,
            weights=transformed,
            resolution_parameter=float(params["resolution"]),
            n_iterations=int(params["leiden_iterations"]),
            seed=int(seed),
        )
        output.append(np.asarray(partition.membership, dtype=np.int64))
    return output


def ari_scores(
    values: list[np.ndarray], labels: np.ndarray, indices: np.ndarray
) -> list[float]:
    return [
        float(adjusted_rand_score(labels[indices], membership[indices]))
        for membership in values
    ]


def main() -> None:
    args = parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    benchmark = str(artifact.manifest["benchmark"])
    labels = artifact.nodes["cell_type"].astype(str).to_numpy()
    split = artifact.nodes["paper_split"].astype(str).to_numpy()
    validation = np.flatnonzero(split == "validation").astype(np.int64)
    test = np.flatnonzero(split == "test").astype(np.int64)
    basis = np.load(args.basis_path)
    spectral_summary = json.loads(args.spectral_summary.read_text(encoding="utf-8"))
    spectral_params = dict(spectral_summary["best_params"])
    ontology, _ = ontology_features(artifact.nodes)
    embedding = spectral_view(
        basis["eigenvalues"], basis["eigenvectors"], ontology, spectral_params
    )
    max_k = min(max(args.k_values), len(embedding) - 1)
    distances, neighbor_indices = NearestNeighbors(
        n_neighbors=max_k + 1,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    ).fit(embedding).kneighbors(embedding)
    neighbor_indices = neighbor_indices[:, 1:]
    similarities = np.clip(1.0 - distances[:, 1:], -1.0, 1.0)
    cache: dict[tuple[int, float, str, str], tuple[ig.Graph, np.ndarray]] = {}

    def topology(params: dict[str, Any]) -> tuple[ig.Graph, np.ndarray]:
        key = (
            int(params["k"]),
            float(params["temperature"]),
            str(params["sym_mode"]),
            str(params.get("edge_kernel", "softmax")),
        )
        if key not in cache:
            cache[key] = knn_graph(
                neighbor_indices,
                similarities,
                key[0],
                key[1],
                key[2],
                key[3],
            )
        return cache[key]

    storage = f"sqlite:///{(args.output_dir / 'optuna_study.db').resolve()}"
    study = optuna.create_study(
        direction="maximize",
        study_name=f"{benchmark}_spectral_leiden_screen",
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
    )

    def objective(trial: optuna.Trial) -> float:
        params = {
            "k": trial.suggest_categorical("k", sorted(set(args.k_values))),
            "temperature": trial.suggest_categorical(
                "temperature", sorted(set(args.temperatures))
            ),
            "sym_mode": trial.suggest_categorical(
                "sym_mode", list(dict.fromkeys(args.sym_modes))
            ),
            "edge_kernel": trial.suggest_categorical(
                "edge_kernel", list(dict.fromkeys(args.edge_kernels))
            ),
            "weight_power": trial.suggest_categorical(
                "weight_power", sorted(set(args.weight_powers))
            ),
            "resolution": trial.suggest_float(
                "resolution", args.resolution_min, args.resolution_max, log=True
            ),
            "leiden_iterations": trial.suggest_categorical(
                "leiden_iterations", list(dict.fromkeys(args.iteration_values))
            ),
        }
        graph, weights = topology(params)
        assignments = memberships(graph, weights, params, args.screen_seeds)
        values = ari_scores(assignments, labels, validation)
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        trial.set_user_attr("validation_scores", values)
        trial.set_user_attr("mean_ari", mean)
        trial.set_user_attr("std_ari", std)
        trial.set_user_attr("edges", int(graph.ecount()))
        trial.set_user_attr(
            "clusters", [int(len(np.unique(item))) for item in assignments]
        )
        return mean - 0.25 * std

    complete = sum(
        trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials
    )
    if complete < args.n_trials:
        study.optimize(objective, n_trials=args.n_trials - complete, gc_after_trial=True)
    trials = sorted(
        (
            trial
            for trial in study.trials
            if trial.state == optuna.trial.TrialState.COMPLETE
            and trial.value is not None
        ),
        key=lambda trial: float(trial.value),
        reverse=True,
    )
    candidates = [dict(trial.params) for trial in trials[: args.rescreen_top_k]]
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for params in candidates:
        key = json.dumps(params, sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique.append(params)
    rescreen_rows = []
    for rank, params in enumerate(unique, start=1):
        graph, weights = topology(params)
        assignments = memberships(graph, weights, params, args.final_seeds)
        values = ari_scores(assignments, labels, validation)
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        rescreen_rows.append(
            {
                "rank": rank,
                "stable_objective": mean - 0.25 * std,
                "validation_mean_ari": mean,
                "validation_std_ari": std,
                "clusters": json.dumps(
                    [int(len(np.unique(item))) for item in assignments]
                ),
                "params": json.dumps(params, sort_keys=True),
            }
        )
    rescreen = pd.DataFrame(rescreen_rows).sort_values(
        ["stable_objective", "validation_mean_ari"], ascending=False
    )
    best_params = json.loads(str(rescreen.iloc[0]["params"]))
    best_graph, best_weights = topology(best_params)
    assignments = memberships(
        best_graph, best_weights, best_params, args.final_seeds
    )
    all_indices = np.arange(len(labels), dtype=np.int64)
    rows = []
    for seed, membership in zip(args.final_seeds, assignments):
        for scope, indices in (
            ("validation", validation),
            ("test", test),
            ("all", all_indices),
        ):
            rows.append(
                {
                    "seed": seed,
                    "scope": scope,
                    "ari": float(
                        adjusted_rand_score(labels[indices], membership[indices])
                    ),
                    "ami": float(
                        adjusted_mutual_info_score(
                            labels[indices], membership[indices]
                        )
                    ),
                    "clusters": int(len(np.unique(membership))),
                }
            )
    final = pd.DataFrame(rows)
    summary = {
        "benchmark": benchmark,
        "protocol": {
            "selection_split": "validation",
            "test_labels_used_for_selection": False,
            "direct_cell_type_loss_used": False,
            "foundation_embeddings_loaded": False,
            "screen_seeds": args.screen_seeds,
            "final_seeds": args.final_seeds,
        },
        "spectral_params": spectral_params,
        "completed_trials": len(trials),
        "best_params": best_params,
        "best_edges": int(best_graph.ecount()),
        "results": {
            scope: {
                metric: mean_ci(
                    final.loc[final["scope"] == scope, metric].tolist()
                )
                for metric in ("ari", "ami")
            }
            for scope in ("validation", "test", "all")
        },
    }
    study.trials_dataframe().to_csv(args.output_dir / "trials.csv", index=False)
    rescreen.to_csv(args.output_dir / "rescreen.csv", index=False)
    final.to_csv(args.output_dir / "final_metrics.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
