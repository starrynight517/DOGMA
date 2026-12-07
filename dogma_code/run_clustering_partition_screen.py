#!/usr/bin/env python3
"""Screen Leiden objectives on a frozen DOGMA consensus graph."""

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
from run_label_free_clustering_refinement import base_topology, mean_ci, partitions


PARTITION_TYPES = {
    "rb": leidenalg.RBConfigurationVertexPartition,
    "rber": leidenalg.RBERVertexPartition,
    "cpm": leidenalg.CPMVertexPartition,
    "surprise": leidenalg.SurpriseVertexPartition,
}
WEIGHT_POWERS = (0.5, 0.75, 1.0, 1.25, 1.5)
LEIDEN_ITERATIONS = (2, 4, 8, -1)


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


def consensus_graph(
    artifact: FrozenTransportGraph,
    base_params: dict[str, Any],
    selected: dict[str, Any],
) -> tuple[ig.Graph, np.ndarray]:
    network, base_weights, relation_weights, names, scales = base_topology(
        artifact, base_params
    )
    ensemble = partitions(
        network,
        base_weights,
        float(base_params["resolution"]),
        2,
        list(range(100, 110)),
    )
    edges = np.asarray(network.get_edgelist(), dtype=np.int64)
    agreement = np.mean(
        np.stack([item[edges[:, 0]] == item[edges[:, 1]] for item in ensemble]),
        axis=0,
    )
    coefficients = []
    for name in names:
        multiplier = 1.0
        if name == "dogma_bridge":
            multiplier = float(selected.get("dogma_bridge_multiplier", 1.0))
        elif name.endswith("_knn"):
            multiplier = float(selected.get("local_multiplier", 1.0))
        coefficients.append(float(scales[name]) * multiplier)
    weights = relation_weights @ np.asarray(coefficients, dtype=np.float64)
    keep = agreement >= float(selected["consensus_floor"])
    graph = network.subgraph_edges(np.flatnonzero(keep), delete_vertices=False)
    mix = float(selected["consensus_mix"])
    weights = weights[keep] * ((1.0 - mix) + mix * agreement[keep])
    return graph, np.maximum(weights, 1e-15)


def partition_memberships(
    graph: ig.Graph,
    weights: np.ndarray,
    params: dict[str, Any],
    seeds: list[int],
) -> list[np.ndarray]:
    partition_name = str(params["partition"])
    kwargs: dict[str, Any] = {}
    if partition_name in {"rb", "rber", "cpm"}:
        kwargs["resolution_parameter"] = float(params["resolution"])
    output = []
    transformed = np.power(weights, float(params["weight_power"])).tolist()
    for seed in seeds:
        partition = leidenalg.find_partition(
            graph,
            PARTITION_TYPES[partition_name],
            weights=transformed,
            n_iterations=int(params["leiden_iterations"]),
            seed=int(seed),
            **kwargs,
        )
        output.append(np.asarray(partition.membership, dtype=np.int64))
    return output


def ari_scores(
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
    possible_pairs = max(graph.vcount() * (graph.vcount() - 1) / 2.0, 1.0)

    baseline = {
        "partition": "rb",
        "weight_power": float(selected["weight_power"]),
        "resolution": float(selected["resolution"]),
        "leiden_iterations": int(selected["leiden_iterations"]),
    }
    storage = f"sqlite:///{(args.output_dir / 'optuna_study.db').resolve()}"
    study = optuna.create_study(
        direction="maximize",
        study_name=f"{benchmark}_partition_objective_screen",
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    if not study.trials:
        study.enqueue_trial(
            {
                "partition": "rb",
                "weight_power": baseline["weight_power"],
                "rb_resolution": baseline["resolution"],
                "leiden_iterations": baseline["leiden_iterations"],
            }
        )

    def objective(trial: optuna.Trial) -> float:
        partition_name = trial.suggest_categorical(
            "partition", list(PARTITION_TYPES)
        )
        power = trial.suggest_categorical("weight_power", WEIGHT_POWERS)
        powered = np.power(raw_weights, float(power))
        params: dict[str, Any] = {
            "partition": partition_name,
            "weight_power": power,
            "leiden_iterations": trial.suggest_categorical(
                "leiden_iterations", LEIDEN_ITERATIONS
            ),
        }
        if partition_name == "rb":
            params["resolution"] = trial.suggest_float("rb_resolution", 0.1, 3.0)
        elif partition_name == "rber":
            params["resolution"] = trial.suggest_float(
                "rber_resolution", 0.05, 8.0, log=True
            )
        elif partition_name == "cpm":
            density = max(float(powered.sum()) / possible_pairs, 1e-15)
            multiplier = trial.suggest_float(
                "cpm_density_multiplier", 0.01, 10000.0, log=True
            )
            params["resolution"] = density * multiplier
        memberships = partition_memberships(
            graph, raw_weights, params, args.screen_seeds
        )
        values = ari_scores(memberships, labels, validation)
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        trial.set_user_attr("resolved_params", params)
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
    candidates = [dict(trial.user_attrs["resolved_params"]) for trial in trials[: args.rescreen_top_k]]
    candidates.append(baseline)
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for params in candidates:
        key = json.dumps(params, sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique.append(params)
    rescreen_rows = []
    for rank, params in enumerate(unique, start=1):
        memberships = partition_memberships(graph, raw_weights, params, args.final_seeds)
        values = ari_scores(memberships, labels, validation)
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
    memberships = partition_memberships(
        graph, raw_weights, best_params, args.final_seeds
    )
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
        "consensus_params": selected,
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
