#!/usr/bin/env python3
"""Validation-only spectral clustering screen on a frozen DOGMA consensus graph."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.preprocessing import normalize

from dogma.downstream.clustering import partition_medoid
from dogma.freeze.artifact import FrozenTransportGraph
from run_clustering_partition_screen import consensus_graph
from run_data_only_topology_search import ontology_features
from run_label_free_clustering_refinement import mean_ci, symmetric_normalized_adjacency


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--base-summary", required=True, type=Path)
    parser.add_argument("--consensus-summary", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--n-trials", type=int, default=120)
    parser.add_argument("--rescreen-top-k", type=int, default=12)
    parser.add_argument("--max-components", type=int, default=96)
    parser.add_argument("--basis-path", type=Path)
    parser.add_argument(
        "--component-values",
        nargs="+",
        type=int,
        default=[8, 12, 16, 24, 32, 48, 64, 80, 96],
    )
    parser.add_argument(
        "--drop-first-values", nargs="+", type=int, default=[0, 1, 2, 3]
    )
    parser.add_argument(
        "--diffusion-times", nargs="+", type=float, default=[0.0, 0.5, 1.0, 2.0, 4.0]
    )
    parser.add_argument(
        "--ontology-scales", nargs="+", type=float, default=[0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
    )
    parser.add_argument("--n-init-values", nargs="+", type=int, default=[10])
    parser.add_argument(
        "--cluster-values",
        nargs="+",
        type=int,
        default=[12, 15, 18, 20, 24, 28, 32, 36, 40, 45, 50, 60, 70],
    )
    parser.add_argument("--screen-seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--final-seeds", nargs="+", type=int, default=list(range(42, 52)))
    return parser.parse_args()


def spectral_view(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    ontology: np.ndarray,
    params: dict[str, Any],
) -> np.ndarray:
    start = int(params["drop_first"])
    stop = start + int(params["components"])
    values = np.clip(eigenvalues[start:stop], 0.0, None)
    time = float(params["diffusion_time"])
    scale = np.ones_like(values) if time == 0.0 else np.power(values, time)
    embedding = eigenvectors[:, start:stop] * scale[None, :]
    embedding = normalize(embedding).astype(np.float32)
    ontology_scale = float(params["ontology_scale"])
    if ontology_scale > 0.0 and ontology.shape[1]:
        embedding = np.concatenate(
            (embedding, ontology.astype(np.float32) * ontology_scale), axis=1
        )
        embedding = normalize(embedding).astype(np.float32)
    return np.ascontiguousarray(embedding)


def cluster_scores(
    embedding: np.ndarray,
    n_clusters: int,
    n_init: int,
    seeds: list[int],
    labels: np.ndarray,
    indices: np.ndarray,
) -> tuple[list[float], list[np.ndarray]]:
    values = []
    memberships = []
    for seed in seeds:
        membership = KMeans(
            n_clusters=int(n_clusters),
            n_init=int(n_init),
            max_iter=300,
            random_state=int(seed),
        ).fit_predict(embedding)
        memberships.append(membership.astype(np.int64))
        values.append(
            float(adjusted_rand_score(labels[indices], membership[indices]))
        )
    return values, memberships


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
    if args.basis_path is not None:
        basis = np.load(args.basis_path)
        eigenvalues = basis["eigenvalues"].astype(np.float64)
        eigenvectors = basis["eigenvectors"].astype(np.float32)
        graph_edges = int(consensus["best_edges"])
    else:
        graph, raw_weights = consensus_graph(artifact, base_params, selected)
        weights = np.power(raw_weights, float(selected["weight_power"]))
        normalized = symmetric_normalized_adjacency(graph, weights)
        requested = min(int(args.max_components) + 4, graph.vcount() - 2)
        eigenvalues, eigenvectors = eigsh(
            normalized,
            k=requested,
            which="LA",
            tol=1e-4,
            maxiter=10000,
            v0=np.random.default_rng(42).normal(size=graph.vcount()),
        )
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order].astype(np.float64)
        eigenvectors = eigenvectors[:, order].astype(np.float32)
        graph_edges = int(graph.ecount())
    ontology, _ = ontology_features(artifact.nodes)
    max_usable = min(int(args.max_components), eigenvectors.shape[1] - 3)
    component_choices = [
        value for value in sorted(set(args.component_values)) if value <= max_usable
    ]
    if not component_choices:
        raise ValueError("No usable spectral component count")
    cache: dict[str, np.ndarray] = {}

    def embedding(params: dict[str, Any]) -> np.ndarray:
        key = json.dumps(
            {
                name: params[name]
                for name in (
                    "components",
                    "drop_first",
                    "diffusion_time",
                    "ontology_scale",
                )
            },
            sort_keys=True,
        )
        if key not in cache:
            cache[key] = spectral_view(
                eigenvalues, eigenvectors, ontology, params
            )
        return cache[key]

    storage = f"sqlite:///{(args.output_dir / 'optuna_study.db').resolve()}"
    study = optuna.create_study(
        direction="maximize",
        study_name=f"{benchmark}_spectral_clustering_screen",
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
    )

    def objective(trial: optuna.Trial) -> float:
        params = {
            "components": trial.suggest_categorical(
                "components", component_choices
            ),
            "drop_first": trial.suggest_categorical(
                "drop_first", sorted(set(args.drop_first_values))
            ),
            "diffusion_time": trial.suggest_categorical(
                "diffusion_time", sorted(set(args.diffusion_times))
            ),
            "ontology_scale": trial.suggest_categorical(
                "ontology_scale", sorted(set(args.ontology_scales))
            ),
            "n_clusters": trial.suggest_categorical(
                "n_clusters", sorted(set(args.cluster_values))
            ),
            "n_init": trial.suggest_categorical(
                "n_init", sorted(set(args.n_init_values))
            ),
        }
        values, _ = cluster_scores(
            embedding(params),
            int(params["n_clusters"]),
            int(params["n_init"]),
            args.screen_seeds,
            labels,
            validation,
        )
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        trial.set_user_attr("validation_scores", values)
        trial.set_user_attr("mean_ari", mean)
        trial.set_user_attr("std_ari", std)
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
    # Studies created before n_init became searchable used sklearn's explicit
    # ten-restart setting. Preserve those completed studies on resume.
    for params in candidates:
        params.setdefault("n_init", int(args.n_init_values[0]))
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for params in candidates:
        key = json.dumps(params, sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique.append(params)
    rescreen_rows = []
    for rank, params in enumerate(unique, start=1):
        values, memberships = cluster_scores(
            embedding(params),
            int(params["n_clusters"]),
            int(params["n_init"]),
            args.final_seeds,
            labels,
            validation,
        )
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
    _, memberships = cluster_scores(
        embedding(best_params),
        int(best_params["n_clusters"]),
        int(best_params["n_init"]),
        args.final_seeds,
        labels,
        validation,
    )
    medoid, medoid_index, medoid_agreement = partition_medoid(memberships)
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
        "graph_edges": graph_edges,
        "eigenvalue_range": [float(eigenvalues[-1]), float(eigenvalues[0])],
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
        memberships=np.stack(memberships).astype(np.int64),
        medoid=medoid,
    )
    np.savez_compressed(
        args.output_dir / "spectral_basis.npz",
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
