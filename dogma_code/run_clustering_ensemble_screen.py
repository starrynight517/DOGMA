#!/usr/bin/env python3
"""Combine frozen DOGMA Leiden and spectral partitions without a supervised loss."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from dogma.downstream.clustering import partition_medoid
from dogma.freeze.artifact import FrozenTransportGraph
from run_clustering_partition_screen import consensus_graph
from run_clustering_spectral_screen import spectral_view
from run_data_only_topology_search import ontology_features
from run_hierarchical_leiden_screen import coarse_partition
from run_label_free_clustering_refinement import mean_ci


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--base-summary", required=True, type=Path)
    parser.add_argument("--consensus-summary", required=True, type=Path)
    parser.add_argument("--basis-path", required=True, type=Path)
    parser.add_argument("--spectral-summary", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--n-trials", type=int, default=150)
    parser.add_argument("--rescreen-top-k", type=int, default=16)
    parser.add_argument("--n-init", type=int, default=100)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("spectral", "leiden", "intersection", "spectral_primary", "leiden_primary"),
        default=["spectral", "leiden", "intersection", "spectral_primary", "leiden_primary"],
    )
    parser.add_argument(
        "--minimum-sizes", nargs="+", type=int, default=[5, 10, 20, 30, 50, 75, 100, 150, 200]
    )
    parser.add_argument(
        "--minimum-fractions", nargs="+", type=float, default=[0.0, 0.02, 0.05, 0.1, 0.2, 0.3]
    )
    parser.add_argument(
        "--cluster-values", nargs="+", type=int, default=[28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38]
    )
    parser.add_argument("--screen-seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--final-seeds", nargs="+", type=int, default=list(range(42, 52)))
    return parser.parse_args()


def refined_intersection(
    primary: np.ndarray,
    secondary: np.ndarray,
    minimum_size: int,
    minimum_fraction: float,
) -> np.ndarray:
    output = np.empty(len(primary), dtype=np.int64)
    next_label = 0
    for parent in sorted(np.unique(primary).tolist()):
        indices = np.flatnonzero(primary == parent)
        child_values, child_counts = np.unique(
            secondary[indices], return_counts=True
        )
        anchor = int(child_values[int(np.argmax(child_counts))])
        assigned: dict[int, int] = {anchor: next_label}
        next_label += 1
        parent_size = max(len(indices), 1)
        for child, count in zip(child_values, child_counts):
            child = int(child)
            if child == anchor:
                continue
            if int(count) >= int(minimum_size) and (
                float(count) / parent_size >= float(minimum_fraction)
            ):
                assigned[child] = next_label
                next_label += 1
            else:
                assigned[child] = assigned[anchor]
        output[indices] = np.asarray(
            [assigned[int(value)] for value in secondary[indices]], dtype=np.int64
        )
    return output


def combine(
    spectral: np.ndarray,
    leiden: np.ndarray,
    params: dict[str, Any],
) -> np.ndarray:
    mode = str(params["mode"])
    if mode == "spectral":
        return spectral
    if mode == "leiden":
        return leiden
    if mode == "intersection":
        pairs = np.stack((spectral, leiden), axis=1)
        return np.unique(pairs, axis=0, return_inverse=True)[1].astype(np.int64)
    if mode == "spectral_primary":
        return refined_intersection(
            spectral,
            leiden,
            int(params["minimum_size"]),
            float(params["minimum_fraction"]),
        )
    if mode == "leiden_primary":
        return refined_intersection(
            leiden,
            spectral,
            int(params["minimum_size"]),
            float(params["minimum_fraction"]),
        )
    raise ValueError(mode)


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
    consensus_params = dict(consensus["best_params"])
    graph, raw_weights = consensus_graph(artifact, base_params, consensus_params)
    spectral_summary = json.loads(args.spectral_summary.read_text(encoding="utf-8"))
    spectral_params = dict(spectral_summary["best_params"])
    basis = np.load(args.basis_path)
    ontology, _ = ontology_features(artifact.nodes)
    embedding = spectral_view(
        basis["eigenvalues"], basis["eigenvectors"], ontology, spectral_params
    )
    all_seeds = sorted(set(args.screen_seeds) | set(args.final_seeds))
    leiden = {
        seed: coarse_partition(graph, raw_weights, consensus_params, seed)
        for seed in all_seeds
    }
    spectral_cache: dict[tuple[int, int], np.ndarray] = {}

    def spectral_membership(n_clusters: int, seed: int) -> np.ndarray:
        key = (int(n_clusters), int(seed))
        if key not in spectral_cache:
            spectral_cache[key] = KMeans(
                n_clusters=key[0],
                n_init=int(args.n_init),
                max_iter=500,
                random_state=key[1],
            ).fit_predict(embedding).astype(np.int64)
        return spectral_cache[key]

    storage = f"sqlite:///{(args.output_dir / 'optuna_study.db').resolve()}"
    study = optuna.create_study(
        direction="maximize",
        study_name=f"{benchmark}_clustering_ensemble_screen",
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
    )

    def objective(trial: optuna.Trial) -> float:
        mode = trial.suggest_categorical(
            "mode", list(dict.fromkeys(args.modes))
        )
        params: dict[str, Any] = {
            "mode": mode,
            "n_clusters": trial.suggest_categorical(
                "n_clusters", sorted(set(args.cluster_values))
            ),
        }
        if mode in {"spectral_primary", "leiden_primary"}:
            params["minimum_size"] = trial.suggest_categorical(
                "minimum_size", sorted(set(args.minimum_sizes))
            )
            params["minimum_fraction"] = trial.suggest_categorical(
                "minimum_fraction", sorted(set(args.minimum_fractions))
            )
        assignments = [
            combine(
                spectral_membership(int(params["n_clusters"]), seed),
                leiden[seed],
                params,
            )
            for seed in args.screen_seeds
        ]
        values = [
            float(adjusted_rand_score(labels[validation], item[validation]))
            for item in assignments
        ]
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        trial.set_user_attr("validation_scores", values)
        trial.set_user_attr("mean_ari", mean)
        trial.set_user_attr("std_ari", std)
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
        assignments = [
            combine(
                spectral_membership(int(params["n_clusters"]), seed),
                leiden[seed],
                params,
            )
            for seed in args.final_seeds
        ]
        values = [
            float(adjusted_rand_score(labels[validation], item[validation]))
            for item in assignments
        ]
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
    assignments = [
        combine(
            spectral_membership(int(best_params["n_clusters"]), seed),
            leiden[seed],
            best_params,
        )
        for seed in args.final_seeds
    ]
    medoid, medoid_index, medoid_agreement = partition_medoid(assignments)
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
        "consensus_params": consensus_params,
        "spectral_params": spectral_params,
        "kmeans_n_init": int(args.n_init),
        "completed_trials": len(trials),
        "best_params": best_params,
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
    medoid_frame.to_csv(args.output_dir / "medoid_metrics.csv", index=False)
    np.savez_compressed(
        args.output_dir / "final_memberships.npz",
        seeds=np.asarray(args.final_seeds, dtype=np.int64),
        memberships=np.stack(assignments).astype(np.int64),
        medoid=medoid,
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
