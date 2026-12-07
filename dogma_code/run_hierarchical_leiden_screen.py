#!/usr/bin/env python3
"""Validation-only hierarchical Leiden refinement of frozen DOGMA communities."""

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

from dogma.freeze.artifact import FrozenTransportGraph
from run_clustering_partition_screen import consensus_graph
from run_label_free_clustering_refinement import mean_ci


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--base-summary", required=True, type=Path)
    parser.add_argument("--consensus-summary", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--n-trials", type=int, default=100)
    parser.add_argument("--rescreen-top-k", type=int, default=12)
    parser.add_argument("--screen-seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--final-seeds", nargs="+", type=int, default=list(range(42, 52)))
    return parser.parse_args()


def coarse_partition(
    graph: ig.Graph,
    weights: np.ndarray,
    selected: dict[str, Any],
    seed: int,
) -> np.ndarray:
    partition = leidenalg.find_partition(
        graph,
        leidenalg.RBConfigurationVertexPartition,
        weights=np.power(weights, float(selected["weight_power"])).tolist(),
        resolution_parameter=float(selected["resolution"]),
        n_iterations=int(selected["leiden_iterations"]),
        seed=int(seed),
    )
    return np.asarray(partition.membership, dtype=np.int64)


def merge_small_children(
    subgraph: ig.Graph,
    membership: np.ndarray,
    weights: np.ndarray,
    minimum_size: int,
) -> np.ndarray:
    if minimum_size <= 1:
        return membership
    result = membership.copy()
    sizes = np.bincount(result)
    small = np.flatnonzero(sizes < int(minimum_size))
    if not len(small):
        return result
    edges = np.asarray(subgraph.get_edgelist(), dtype=np.int64)
    for child in small[np.argsort(sizes[small])]:
        nodes = np.flatnonzero(result == child)
        if not len(nodes):
            continue
        node_mask = np.zeros(len(result), dtype=bool)
        node_mask[nodes] = True
        incident = node_mask[edges[:, 0]] ^ node_mask[edges[:, 1]]
        if not bool(incident.any()):
            continue
        outside = np.where(
            node_mask[edges[incident, 0]],
            edges[incident, 1],
            edges[incident, 0],
        )
        target_labels = result[outside]
        valid = target_labels != child
        if not bool(valid.any()):
            continue
        totals: dict[int, float] = {}
        for target, weight in zip(target_labels[valid], weights[incident][valid]):
            totals[int(target)] = totals.get(int(target), 0.0) + float(weight)
        target = max(totals, key=totals.get)
        result[nodes] = target
    _, compact = np.unique(result, return_inverse=True)
    return compact.astype(np.int64)


def hierarchical_partition(
    graph: ig.Graph,
    raw_weights: np.ndarray,
    coarse: np.ndarray,
    params: dict[str, Any],
    seed: int,
) -> np.ndarray:
    parent_minimum = int(params["parent_minimum"])
    child_minimum = int(params["child_minimum"])
    power = float(params["sub_weight_power"])
    resolution = float(params["sub_resolution"])
    output = np.empty(len(coarse), dtype=np.int64)
    next_label = 0
    for parent in sorted(np.unique(coarse).tolist()):
        nodes = np.flatnonzero(coarse == parent)
        if len(nodes) < parent_minimum:
            output[nodes] = next_label
            next_label += 1
            continue
        subgraph = graph.induced_subgraph(nodes.tolist())
        subweights = np.power(
            np.asarray(subgraph.es["raw_weight"], dtype=np.float64), power
        )
        if subgraph.ecount() == 0:
            output[nodes] = next_label
            next_label += 1
            continue
        partition = leidenalg.find_partition(
            subgraph,
            leidenalg.RBConfigurationVertexPartition,
            weights=subweights.tolist(),
            resolution_parameter=resolution,
            n_iterations=int(params["sub_iterations"]),
            seed=int(seed + 1009 * (int(parent) + 1)),
        )
        membership = np.asarray(partition.membership, dtype=np.int64)
        membership = merge_small_children(
            subgraph, membership, subweights, child_minimum
        )
        output[nodes] = membership + next_label
        next_label += int(membership.max()) + 1
    return output


def scores(
    memberships: list[np.ndarray], labels: np.ndarray, indices: np.ndarray
) -> list[float]:
    return [
        float(adjusted_rand_score(labels[indices], membership[indices]))
        for membership in memberships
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
    base_params = json.loads(args.base_summary.read_text(encoding="utf-8"))[
        "best_params"
    ]
    consensus = json.loads(args.consensus_summary.read_text(encoding="utf-8"))
    selected = dict(consensus["best_params"])
    graph, raw_weights = consensus_graph(artifact, base_params, selected)
    graph.es["raw_weight"] = raw_weights.tolist()
    all_seeds = sorted(set(args.screen_seeds) | set(args.final_seeds))
    coarse = {
        seed: coarse_partition(graph, raw_weights, selected, seed)
        for seed in all_seeds
    }
    baseline_params = {
        "parent_minimum": len(labels) + 1,
        "child_minimum": 1,
        "sub_resolution": 1.0,
        "sub_weight_power": float(selected["weight_power"]),
        "sub_iterations": 2,
    }
    storage = f"sqlite:///{(args.output_dir / 'optuna_study.db').resolve()}"
    study = optuna.create_study(
        direction="maximize",
        study_name=f"{benchmark}_hierarchical_leiden_screen",
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    if not study.trials:
        study.enqueue_trial(baseline_params)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "parent_minimum": trial.suggest_categorical(
                "parent_minimum", (50, 100, 150, 200, 300, 500, len(labels) + 1)
            ),
            "child_minimum": trial.suggest_categorical(
                "child_minimum", (1, 5, 10, 20, 30, 50)
            ),
            "sub_resolution": trial.suggest_float(
                "sub_resolution", 0.1, 8.0, log=True
            ),
            "sub_weight_power": trial.suggest_categorical(
                "sub_weight_power", (0.5, 0.75, 1.0, 1.25, 1.5)
            ),
            "sub_iterations": trial.suggest_categorical(
                "sub_iterations", (2, 4, 8, -1)
            ),
        }
        memberships = [
            hierarchical_partition(graph, raw_weights, coarse[seed], params, seed)
            for seed in args.screen_seeds
        ]
        values = scores(memberships, labels, validation)
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        trial.set_user_attr("validation_scores", values)
        trial.set_user_attr("mean_ari", mean)
        trial.set_user_attr("std_ari", std)
        trial.set_user_attr(
            "clusters", [int(len(np.unique(item))) for item in memberships]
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
    candidates.append(baseline_params)
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for params in candidates:
        key = json.dumps(params, sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique.append(params)
    rescreen_rows = []
    for rank, params in enumerate(unique, start=1):
        memberships = [
            hierarchical_partition(graph, raw_weights, coarse[seed], params, seed)
            for seed in args.final_seeds
        ]
        values = scores(memberships, labels, validation)
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        rescreen_rows.append(
            {
                "rank": rank,
                "stable_objective": mean - 0.25 * std,
                "validation_mean_ari": mean,
                "validation_std_ari": std,
                "clusters": json.dumps(
                    [int(len(np.unique(item))) for item in memberships]
                ),
                "params": json.dumps(params, sort_keys=True),
            }
        )
    rescreen = pd.DataFrame(rescreen_rows).sort_values(
        ["stable_objective", "validation_mean_ari"], ascending=False
    )
    best_params = json.loads(str(rescreen.iloc[0]["params"]))
    memberships = [
        hierarchical_partition(graph, raw_weights, coarse[seed], best_params, seed)
        for seed in args.final_seeds
    ]
    all_indices = np.arange(len(labels), dtype=np.int64)
    rows = []
    for seed, membership in zip(args.final_seeds, memberships):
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
        "graph_edges": int(graph.ecount()),
        "completed_trials": len(trials),
        "best_params": best_params,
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
