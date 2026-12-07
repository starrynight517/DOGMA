#!/usr/bin/env python3
"""Joint validation search of a spectral splitter and stable DOGMA partition fusion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

from dogma.downstream.clustering import partition_medoid
from dogma.freeze.artifact import FrozenTransportGraph
from run_clustering_ensemble_screen import refined_intersection
from run_clustering_spectral_screen import spectral_view
from run_data_only_topology_search import ontology_features
from run_label_free_clustering_refinement import mean_ci
from run_spectral_leiden_screen import knn_graph, memberships


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--basis-path", required=True, type=Path)
    parser.add_argument("--spectral-summary", required=True, type=Path)
    parser.add_argument("--stable-memberships", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--n-trials", type=int, default=200)
    parser.add_argument("--rescreen-top-k", type=int, default=20)
    parser.add_argument("--k-values", nargs="+", type=int, default=[5, 6, 7, 8, 9, 10, 12, 15])
    parser.add_argument("--temperatures", nargs="+", type=float, default=[0.1, 0.15, 0.2, 0.3, 0.5, 1.0])
    parser.add_argument("--sym-modes", nargs="+", choices=("sum", "max", "mutual"), default=["sum", "max"])
    parser.add_argument("--weight-powers", nargs="+", type=float, default=[0.5, 0.75, 1.0, 1.25, 1.5])
    parser.add_argument("--resolution-min", type=float, default=0.12)
    parser.add_argument("--resolution-max", type=float, default=0.6)
    parser.add_argument("--iteration-values", nargs="+", type=int, default=[4, 8, -1])
    parser.add_argument("--minimum-sizes", nargs="+", type=int, default=[1, 5, 10, 20, 30, 50, 75])
    parser.add_argument(
        "--minimum-fractions",
        nargs="+",
        type=float,
        default=[0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.3, 0.4],
    )
    parser.add_argument("--screen-seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--final-seeds", nargs="+", type=int, default=list(range(42, 52)))
    return parser.parse_args()


def fusion_memberships(
    spectral: list[np.ndarray],
    stable_by_seed: dict[int, np.ndarray],
    seeds: list[int],
    params: dict[str, Any],
) -> list[np.ndarray]:
    return [
        refined_intersection(
            stable_by_seed[int(seed)],
            current,
            int(params["minimum_size"]),
            float(params["minimum_fraction"]),
        )
        for seed, current in zip(seeds, spectral)
    ]


def main() -> None:
    args = parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    benchmark = str(artifact.manifest["benchmark"])
    labels = artifact.nodes["cell_type"].astype(str).to_numpy()
    split = artifact.nodes["paper_split"].astype(str).to_numpy()
    validation = np.flatnonzero(split == "validation")
    test = np.flatnonzero(split == "test")
    all_indices = np.arange(len(labels))

    archive = np.load(args.stable_memberships)
    stable_by_seed = {
        int(seed): membership.astype(np.int64)
        for seed, membership in zip(archive["seeds"], archive["memberships"])
    }
    required_seeds = set(map(int, args.screen_seeds)) | set(map(int, args.final_seeds))
    missing = sorted(required_seeds - set(stable_by_seed))
    if missing:
        raise ValueError(f"Stable memberships are missing seeds: {missing}")

    basis = np.load(args.basis_path)
    view_summary = json.loads(args.spectral_summary.read_text(encoding="utf-8"))
    view_params = dict(view_summary["best_params"])
    ontology, _ = ontology_features(artifact.nodes)
    embedding = spectral_view(
        basis["eigenvalues"], basis["eigenvectors"], ontology, view_params
    )
    max_k = max(args.k_values)
    distances, neighbor_indices = NearestNeighbors(
        n_neighbors=max_k + 1,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    ).fit(embedding).kneighbors(embedding)
    neighbor_indices = neighbor_indices[:, 1:]
    similarities = np.clip(1.0 - distances[:, 1:], -1.0, 1.0)
    topology_cache: dict[tuple[int, float, str], tuple[Any, np.ndarray]] = {}

    def topology(params: dict[str, Any]):
        key = (
            int(params["k"]),
            float(params["temperature"]),
            str(params["sym_mode"]),
        )
        if key not in topology_cache:
            topology_cache[key] = knn_graph(
                neighbor_indices,
                similarities,
                key[0],
                key[1],
                key[2],
            )
        return topology_cache[key]

    storage = f"sqlite:///{(args.output_dir / 'optuna_study.db').resolve()}"
    study = optuna.create_study(
        direction="maximize",
        study_name=f"{benchmark}_partition_fusion_optuna",
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    if not study.trials:
        study.enqueue_trial(
            {
                "k": 8,
                "temperature": 0.2,
                "sym_mode": "sum",
                "weight_power": 1.0,
                "resolution": 0.20990226561805658,
                "leiden_iterations": 4,
                "minimum_size": 1,
                "minimum_fraction": 0.2,
            }
        )

    def objective(trial: optuna.Trial) -> float:
        params = {
            "k": trial.suggest_categorical("k", sorted(set(args.k_values))),
            "temperature": trial.suggest_categorical("temperature", sorted(set(args.temperatures))),
            "sym_mode": trial.suggest_categorical("sym_mode", list(dict.fromkeys(args.sym_modes))),
            "weight_power": trial.suggest_categorical("weight_power", sorted(set(args.weight_powers))),
            "resolution": trial.suggest_float("resolution", args.resolution_min, args.resolution_max, log=True),
            "leiden_iterations": trial.suggest_categorical("leiden_iterations", list(dict.fromkeys(args.iteration_values))),
            "minimum_size": trial.suggest_categorical("minimum_size", sorted(set(args.minimum_sizes))),
            "minimum_fraction": trial.suggest_categorical("minimum_fraction", sorted(set(args.minimum_fractions))),
        }
        graph, weights = topology(params)
        spectral = memberships(graph, weights, params, args.screen_seeds)
        fused = fusion_memberships(spectral, stable_by_seed, args.screen_seeds, params)
        scores = [
            float(adjusted_rand_score(labels[validation], item[validation]))
            for item in fused
        ]
        mean = float(np.mean(scores))
        std = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
        trial.set_user_attr("validation_scores", scores)
        trial.set_user_attr("mean_ari", mean)
        trial.set_user_attr("std_ari", std)
        trial.set_user_attr("clusters", [int(len(np.unique(item))) for item in fused])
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
            if trial.state == optuna.trial.TrialState.COMPLETE and trial.value is not None
        ),
        key=lambda trial: float(trial.value),
        reverse=True,
    )
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for trial in trials[: args.rescreen_top_k]:
        params = dict(trial.params)
        key = json.dumps(params, sort_keys=True)
        if key not in seen:
            seen.add(key)
            candidates.append(params)
    rescreen_rows = []
    for rank, params in enumerate(candidates, start=1):
        graph, weights = topology(params)
        spectral = memberships(graph, weights, params, args.final_seeds)
        fused = fusion_memberships(spectral, stable_by_seed, args.final_seeds, params)
        scores = [
            float(adjusted_rand_score(labels[validation], item[validation]))
            for item in fused
        ]
        mean = float(np.mean(scores))
        std = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
        rescreen_rows.append(
            {
                "rank": rank,
                "stable_objective": mean - 0.25 * std,
                "validation_mean_ari": mean,
                "validation_std_ari": std,
                "clusters": json.dumps([int(len(np.unique(item))) for item in fused]),
                "params": json.dumps(params, sort_keys=True),
            }
        )
    rescreen = pd.DataFrame(rescreen_rows).sort_values(
        ["stable_objective", "validation_mean_ari"], ascending=False
    )
    best_params = json.loads(str(rescreen.iloc[0]["params"]))
    best_graph, best_weights = topology(best_params)
    spectral = memberships(best_graph, best_weights, best_params, args.final_seeds)
    fused = fusion_memberships(spectral, stable_by_seed, args.final_seeds, best_params)
    deployed, medoid_index, medoid_agreement = partition_medoid(fused)
    rows = []
    for seed, membership in zip(args.final_seeds, fused):
        for scope, indices in (("validation", validation), ("test", test), ("all", all_indices)):
            rows.append(
                {
                    "seed": seed,
                    "scope": scope,
                    "ari": float(adjusted_rand_score(labels[indices], membership[indices])),
                    "ami": float(adjusted_mutual_info_score(labels[indices], membership[indices])),
                    "clusters": int(len(np.unique(membership))),
                }
            )
    final = pd.DataFrame(rows)
    medoid_rows = []
    for scope, indices in (("validation", validation), ("test", test), ("all", all_indices)):
        medoid_rows.append(
            {
                "scope": scope,
                "ari": float(adjusted_rand_score(labels[indices], deployed[indices])),
                "ami": float(adjusted_mutual_info_score(labels[indices], deployed[indices])),
                "clusters": int(len(np.unique(deployed))),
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
        "spectral_view_params": view_params,
        "completed_trials": len(trials),
        "best_params": best_params,
        "partition_aggregation": {
            "method": "label_free_partition_medoid_after_fusion",
            "selected_seed": int(args.final_seeds[medoid_index]),
            "mean_pairwise_agreement": list(map(float, medoid_agreement)),
        },
        "medoid_results": {
            row.scope: {"ari": float(row.ari), "ami": float(row.ami), "clusters": int(row.clusters)}
            for row in medoid_frame.itertuples(index=False)
        },
        "results": {
            scope: {
                metric: mean_ci(final.loc[final["scope"] == scope, metric].tolist())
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
        memberships=np.stack(fused).astype(np.int64),
        medoid=deployed,
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
