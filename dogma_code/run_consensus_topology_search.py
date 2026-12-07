#!/usr/bin/env python3
"""Validation-only Optuna search over DOGMA/scGPT/scCello consensus topology."""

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

from dogma.freeze.artifact import FrozenTransportGraph
from run_foundation_fixed_protocol import aligned_embedding
from run_multiview_architecture_screen import build_graph, fit_standardized_views


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-trials", type=int, default=120)
    parser.add_argument("--k-values", nargs="+", type=int, default=[5, 10, 15, 20, 30, 50])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--temperature", type=float, default=0.1)
    return parser.parse_args()


def relation_pair_table(
    graph, n_nodes: int
) -> tuple[ig.Graph, np.ndarray, tuple[str, ...]]:
    edge_index = graph.edge_index.detach().cpu().numpy()
    edge_weight = graph.edge_weight.detach().cpu().numpy()
    edge_type = graph.edge_type.detach().cpu().numpy()
    source = edge_index[0]
    target = edge_index[1]
    frame = pd.DataFrame(
        {
            "left": np.minimum(source, target),
            "right": np.maximum(source, target),
            "relation": edge_type,
            "weight": edge_weight,
        }
    )
    frame = frame.loc[frame["left"] != frame["right"]]
    grouped = (
        frame.groupby(["left", "right", "relation"], observed=True)["weight"]
        .sum()
        .unstack(fill_value=0.0)
    )
    for relation in range(graph.num_relations):
        if relation not in grouped:
            grouped[relation] = 0.0
    grouped = grouped[range(graph.num_relations)]
    pairs = [tuple(map(int, pair)) for pair in grouped.index.to_list()]
    network = ig.Graph(n=n_nodes, edges=pairs, directed=False)
    return network, grouped.to_numpy(dtype=np.float32), graph.relation_names


def evaluate(
    network: ig.Graph,
    relation_weights: np.ndarray,
    relation_names: tuple[str, ...],
    scales: dict[str, float],
    labels: np.ndarray,
    validation_indices: np.ndarray,
    seeds: list[int],
) -> list[float]:
    coefficients = np.asarray([scales[name] for name in relation_names], dtype=float)
    weights = relation_weights @ coefficients
    keep = weights > 1e-12
    if not bool(keep.all()):
        filtered = network.subgraph_edges(np.flatnonzero(keep), delete_vertices=False)
        weights = weights[keep]
    else:
        filtered = network
    scores = []
    for seed in seeds:
        partition = leidenalg.find_partition(
            filtered,
            leidenalg.RBConfigurationVertexPartition,
            weights=weights.tolist(),
            resolution_parameter=1.0,
            seed=seed,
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
    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    benchmark = str(artifact.manifest["benchmark"])
    split = artifact.nodes["paper_split"].astype(str).to_numpy()
    paper_train = np.flatnonzero(split == "train").astype(np.int64)
    validation = np.flatnonzero(split == "validation").astype(np.int64)
    labels = artifact.nodes["cell_type"].astype(str).to_numpy()
    raw_views = {
        "pca_go": np.stack(artifact.nodes["latent_mean"].map(np.asarray)).astype(np.float32),
        "scgpt": aligned_embedding(artifact, args.baseline_root, "scgpt", benchmark),
        "sccello": aligned_embedding(artifact, args.baseline_root, "sccello", benchmark),
    }
    views = fit_standardized_views(raw_views, paper_train)
    cache: dict[int, tuple[ig.Graph, np.ndarray, tuple[str, ...]]] = {}

    def topology(k: int) -> tuple[ig.Graph, np.ndarray, tuple[str, ...]]:
        if k not in cache:
            graph = build_graph(
                artifact,
                views,
                torch.device("cpu"),
                add_foundation_relations=True,
                foundation_k=k,
                foundation_temperature=args.temperature,
                bridge_scale=1.0,
            )
            cache[k] = relation_pair_table(graph, len(artifact.nodes))
        return cache[k]

    storage = f"sqlite:///{(args.output_dir / 'optuna_study.db').resolve()}"
    study = optuna.create_study(
        direction="maximize",
        study_name=f"{benchmark}_consensus_topology",
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
    )

    def objective(trial: optuna.Trial) -> float:
        k = trial.suggest_categorical("foundation_k", sorted(set(args.k_values)))
        scales = {
            "dogma_core": 1.0,
            "dogma_bridge": trial.suggest_float("dogma_bridge_scale", 0.0, 1.0),
            "scgpt_knn": trial.suggest_float("scgpt_scale", 0.0, 2.0),
            "sccello_knn": trial.suggest_float("sccello_scale", 0.0, 2.0),
        }
        network, weights, names = topology(int(k))
        resolved_scales = {name: scales.get(name, 1.0) for name in names}
        scores = evaluate(
            network,
            weights,
            names,
            resolved_scales,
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
    best_k = int(best.params["foundation_k"])
    network, weights, names = topology(best_k)
    best_scales = {
        "dogma_core": 1.0,
        "dogma_bridge": float(best.params["dogma_bridge_scale"]),
        "scgpt_knn": float(best.params["scgpt_scale"]),
        "sccello_knn": float(best.params["sccello_scale"]),
    }
    scores = evaluate(
        network,
        weights,
        names,
        {name: best_scales.get(name, 1.0) for name in names},
        labels,
        validation,
        args.seeds,
    )
    std = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
    summary: dict[str, Any] = {
        "benchmark": benchmark,
        "selection_split": "validation",
        "test_labels_used": False,
        "completed_trials": len(study.trials),
        "best_objective": float(best.value),
        "best_params": best.params,
        "validation_ari": {
            "seed_scores": scores,
            "mean": float(np.mean(scores)),
            "std": std,
            "ci95": float(1.96 * std / math.sqrt(len(scores))),
        },
    }
    trials = study.trials_dataframe()
    trials.to_csv(args.output_dir / "trials.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
