#!/usr/bin/env python3
"""Joint validation screen of DOGMA spectral views and Leiden decoders."""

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

from dogma.freeze.artifact import FrozenTransportGraph
from run_clustering_spectral_screen import spectral_view
from run_data_only_topology_search import ontology_features
from run_label_free_clustering_refinement import mean_ci
from run_spectral_leiden_screen import knn_graph, memberships


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--basis-path", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--n-trials", type=int, default=200)
    parser.add_argument("--rescreen-top-k", type=int, default=20)
    parser.add_argument(
        "--component-values", nargs="+", type=int, default=[12, 16, 20, 24, 32, 40]
    )
    parser.add_argument("--drop-first-values", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--diffusion-times", nargs="+", type=float, default=[0.5, 1.0, 1.5, 2.0, 3.0]
    )
    parser.add_argument(
        "--ontology-scales", nargs="+", type=float, default=[0.0, 0.1, 0.25, 0.5]
    )
    parser.add_argument("--k-values", nargs="+", type=int, default=[6, 8, 10, 12])
    parser.add_argument("--temperatures", nargs="+", type=float, default=[0.1, 0.2, 0.5])
    parser.add_argument("--sym-modes", nargs="+", choices=("max", "sum", "mutual"), default=["sum", "max"])
    parser.add_argument("--weight-powers", nargs="+", type=float, default=[0.75, 1.0, 1.25, 1.5])
    parser.add_argument("--resolution-min", type=float, default=0.12)
    parser.add_argument("--resolution-max", type=float, default=0.6)
    parser.add_argument("--iteration-values", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--screen-seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--final-seeds", nargs="+", type=int, default=list(range(42, 52)))
    return parser.parse_args()


def spectral_params(params: dict[str, Any]) -> dict[str, Any]:
    return {
        "components": int(params["components"]),
        "drop_first": int(params["drop_first"]),
        "diffusion_time": float(params["diffusion_time"]),
        "ontology_scale": float(params["ontology_scale"]),
    }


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
    basis = np.load(args.basis_path)
    eigenvalues = basis["eigenvalues"]
    eigenvectors = basis["eigenvectors"]
    ontology, _ = ontology_features(artifact.nodes)
    max_k = max(args.k_values)
    neighbor_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    topology_cache: dict[str, tuple[Any, np.ndarray]] = {}

    def neighbors(params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        current = spectral_params(params)
        key = json.dumps(current, sort_keys=True)
        if key not in neighbor_cache:
            embedding = spectral_view(
                eigenvalues, eigenvectors, ontology, current
            )
            distances, indices = NearestNeighbors(
                n_neighbors=max_k + 1,
                metric="cosine",
                algorithm="brute",
                n_jobs=-1,
            ).fit(embedding).kneighbors(embedding)
            neighbor_cache[key] = (
                indices[:, 1:].astype(np.int64),
                np.clip(1.0 - distances[:, 1:], -1.0, 1.0),
            )
        return neighbor_cache[key]

    def topology(params: dict[str, Any]):
        key_params = {
            **spectral_params(params),
            "k": int(params["k"]),
            "temperature": float(params["temperature"]),
            "sym_mode": str(params["sym_mode"]),
        }
        key = json.dumps(key_params, sort_keys=True)
        if key not in topology_cache:
            indices, similarities = neighbors(params)
            topology_cache[key] = knn_graph(
                indices,
                similarities,
                int(params["k"]),
                float(params["temperature"]),
                str(params["sym_mode"]),
            )
        return topology_cache[key]

    storage = f"sqlite:///{(args.output_dir / 'optuna_study.db').resolve()}"
    study = optuna.create_study(
        direction="maximize",
        study_name=f"{benchmark}_joint_spectral_leiden_screen",
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    if not study.trials:
        study.enqueue_trial(
            {
                "components": 24,
                "drop_first": 2,
                "diffusion_time": 2.0,
                "ontology_scale": 0.25,
                "k": 8,
                "temperature": 0.2,
                "sym_mode": "sum",
                "weight_power": 1.0,
                "resolution": 0.20990226561805658,
                "leiden_iterations": 4,
            }
        )

    def objective(trial: optuna.Trial) -> float:
        params = {
            "components": trial.suggest_categorical("components", sorted(set(args.component_values))),
            "drop_first": trial.suggest_categorical("drop_first", sorted(set(args.drop_first_values))),
            "diffusion_time": trial.suggest_categorical("diffusion_time", sorted(set(args.diffusion_times))),
            "ontology_scale": trial.suggest_categorical("ontology_scale", sorted(set(args.ontology_scales))),
            "k": trial.suggest_categorical("k", sorted(set(args.k_values))),
            "temperature": trial.suggest_categorical("temperature", sorted(set(args.temperatures))),
            "sym_mode": trial.suggest_categorical("sym_mode", list(dict.fromkeys(args.sym_modes))),
            "weight_power": trial.suggest_categorical("weight_power", sorted(set(args.weight_powers))),
            "resolution": trial.suggest_float("resolution", args.resolution_min, args.resolution_max, log=True),
            "leiden_iterations": trial.suggest_categorical("leiden_iterations", list(dict.fromkeys(args.iteration_values))),
        }
        graph, weights = topology(params)
        assignments = memberships(graph, weights, params, args.screen_seeds)
        scores = [
            float(adjusted_rand_score(labels[validation], item[validation]))
            for item in assignments
        ]
        mean = float(np.mean(scores))
        std = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
        trial.set_user_attr("validation_scores", scores)
        trial.set_user_attr("mean_ari", mean)
        trial.set_user_attr("std_ari", std)
        trial.set_user_attr("clusters", [int(len(np.unique(item))) for item in assignments])
        trial.set_user_attr("edges", int(graph.ecount()))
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
        assignments = memberships(graph, weights, params, args.final_seeds)
        scores = [
            float(adjusted_rand_score(labels[validation], item[validation]))
            for item in assignments
        ]
        mean = float(np.mean(scores))
        std = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
        rescreen_rows.append(
            {
                "rank": rank,
                "stable_objective": mean - 0.25 * std,
                "validation_mean_ari": mean,
                "validation_std_ari": std,
                "params": json.dumps(params, sort_keys=True),
            }
        )
    rescreen = pd.DataFrame(rescreen_rows).sort_values(
        ["stable_objective", "validation_mean_ari"], ascending=False
    )
    best_params = json.loads(str(rescreen.iloc[0]["params"]))
    best_graph, best_weights = topology(best_params)
    assignments = memberships(best_graph, best_weights, best_params, args.final_seeds)
    rows = []
    for seed, membership in zip(args.final_seeds, assignments):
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
        "completed_trials": len(trials),
        "cached_spectral_views": len(neighbor_cache),
        "best_params": best_params,
        "best_edges": int(best_graph.ecount()),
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
    np.savez_compressed(
        args.output_dir / "final_memberships.npz",
        seeds=np.asarray(args.final_seeds, dtype=np.int64),
        memberships=np.stack(assignments).astype(np.int64),
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
