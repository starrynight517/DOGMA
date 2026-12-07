#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from dogma.data.schema import SplitDefinition
from dogma.downstream.evaluation import (
    METADATA_LOSSES,
    MODEL_TYPES,
    METADATA_TASKS,
    PAPER_TASKS,
    _feature_matrix,
    _fit_supervised,
    _fit_zero_shot,
    _graph_inputs,
    _method_edges,
)
from dogma.freeze.artifact import FrozenTransportGraph


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validation-only screen for frozen transport graph variants"
    )
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model-type", choices=MODEL_TYPES, default="gcn"
    )
    parser.add_argument(
        "--edge-mode",
        choices=(
            "symmetric",
            "directed_scalar",
            "directed_relation",
            "directed_uncertainty",
        ),
        default="symmetric",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--cross-relation-scale", type=float, default=1.0)
    parser.add_argument("--bridge-relation-scale", type=float, default=1.0)
    parser.add_argument(
        "--metadata-loss",
        choices=METADATA_LOSSES,
        default="balanced_cross_entropy",
    )
    return parser.parse_args()


def inner_split(labels: np.ndarray, paper_train: np.ndarray, seed: int) -> SplitDefinition:
    rng = np.random.default_rng(seed)
    inner_train: list[np.ndarray] = []
    inner_validation: list[np.ndarray] = []
    for label in sorted(np.unique(labels[paper_train]).tolist()):
        indices = paper_train[labels[paper_train] == label]
        indices = indices[rng.permutation(len(indices))]
        if len(indices) == 1:
            inner_train.append(indices)
            continue
        n_validation = max(1, int(round(0.20 * len(indices))))
        n_validation = min(n_validation, len(indices) - 1)
        inner_validation.append(indices[:n_validation])
        inner_train.append(indices[n_validation:])
    return SplitDefinition(
        seed=seed,
        train_indices=np.concatenate(inner_train),
        validation_indices=np.concatenate(inner_validation),
        test_indices=np.empty(0, dtype=np.int64),
        protocol="inner_train_for_outer_validation_screen",
    )


def clustering_validation(
    artifact: FrozenTransportGraph,
    validation_indices: np.ndarray,
    seed: int,
    bridge_relation_scale: float = 1.0,
) -> dict[str, float | int]:
    frame = _method_edges(artifact, "dogma")
    if bridge_relation_scale != 1.0 and "relation_type" in frame:
        bridge = frame["relation_type"].astype(str).str.endswith("_bridge")
        frame.loc[bridge, "transition_prob_mean"] *= bridge_relation_scale
    pairs: dict[tuple[int, int], float] = {}
    for src, dst, weight in frame[
        ["src", "dst", "transition_prob_mean"]
    ].itertuples(index=False):
        if int(src) == int(dst):
            continue
        key = tuple(sorted((int(src), int(dst))))
        pairs[key] = max(pairs.get(key, 0.0), float(weight))
    graph = ig.Graph(n=len(artifact.nodes), edges=list(pairs), directed=False)
    partition = leidenalg.find_partition(
        graph,
        leidenalg.RBConfigurationVertexPartition,
        weights=list(pairs.values()),
        resolution_parameter=1.0,
        seed=seed,
    )
    membership = np.asarray(partition.membership, dtype=np.int64)[validation_indices]
    truth = artifact.nodes["cell_type"].astype(str).to_numpy()[validation_indices]
    return {
        "clustering_ari": float(adjusted_rand_score(truth, membership)),
        "clustering_ami": float(adjusted_mutual_info_score(truth, membership)),
        "clusters": int(len(partition)),
    }


def topology_metrics(artifact: FrozenTransportGraph) -> dict[str, float | int]:
    edges = _method_edges(artifact, "dogma")
    nodes = artifact.nodes
    non_test = nodes["paper_split"].astype(str).ne("test").to_numpy()
    src = edges["src"].to_numpy(dtype=int)
    dst = edges["dst"].to_numpy(dtype=int)
    weights = edges["transition_prob_mean"].to_numpy(dtype=float)
    allowed = non_test[src] & non_test[dst]
    domains = nodes["domain"].astype(str).to_numpy()
    labels = nodes["cell_type"].astype(str).to_numpy()
    cross = domains[src] != domains[dst]
    same = labels[src] == labels[dst]

    entropy_values: list[float] = []
    degree_values: list[int] = []
    for _, frame in edges.groupby("src", sort=False):
        probability = frame["transition_prob_mean"].to_numpy(dtype=float)
        probability /= max(probability.sum(), 1e-12)
        entropy_values.append(float(np.exp(-(probability * np.log(probability + 1e-12)).sum())))
        degree_values.append(len(frame))
    allowed_weight = weights[allowed]
    allowed_cross = allowed & cross
    return {
        "directed_edges": int(len(edges)),
        "mean_degree": float(np.mean(degree_values)),
        "mean_effective_neighbors": float(np.mean(entropy_values)),
        "perplexity_degree_ratio": float(
            np.mean(np.asarray(entropy_values) / np.asarray(degree_values))
        ),
        "validation_visible_cross_mass": float(
            weights[allowed_cross].sum() / max(allowed_weight.sum(), 1e-12)
        ),
        "validation_visible_homophily": float(
            weights[allowed & same].sum() / max(allowed_weight.sum(), 1e-12)
        ),
        "validation_visible_cross_agreement": float(
            weights[allowed_cross & same].sum()
            / max(weights[allowed_cross].sum(), 1e-12)
        ),
        "mean_existence_probability": float(edges["existence_prob"].mean()),
        "mean_source_no_edge_probability": float(
            edges["source_no_edge_prob"].mean()
            if "source_no_edge_prob" in edges
            else 0.0
        ),
    }


def mean_ci(values: pd.Series) -> dict[str, float]:
    array = values.to_numpy(dtype=float)
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return {
        "mean": float(array.mean()),
        "ci95": float(1.96 * std / np.sqrt(len(array))),
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    split_values = artifact.nodes["paper_split"].astype(str).to_numpy()
    paper_train = np.flatnonzero(split_values == "train")
    outer_validation = np.flatnonzero(split_values == "validation")
    features = torch.as_tensor(
        _feature_matrix(artifact.nodes), dtype=torch.float32, device=device
    )
    graph = _graph_inputs(
        artifact,
        "dogma",
        device,
        edge_mode=args.edge_mode,
        cross_relation_scale=args.cross_relation_scale,
        bridge_relation_scale=args.bridge_relation_scale,
    )
    rows: list[dict[str, object]] = []
    labels_by_task = {
        task: artifact.nodes[task].astype(str).to_numpy() for task in PAPER_TASKS
    }
    for seed in args.seeds:
        for task, labels in labels_by_task.items():
            split = inner_split(labels, paper_train, seed)
            split = SplitDefinition(
                seed=seed,
                train_indices=split.train_indices,
                validation_indices=split.validation_indices,
                test_indices=outer_validation,
                protocol=split.protocol,
            )
            is_metadata = task in METADATA_TASKS
            metrics = _fit_supervised(
                features,
                graph,
                labels,
                split,
                seed,
                args.epochs,
                model_type=args.model_type,
                loss_name=args.metadata_loss if is_metadata else "cross_entropy",
                selection_metric="macro_f1" if is_metadata else "accuracy",
                learning_rate=args.learning_rate,
            )
            rows.append({"seed": seed, "task": task, **metrics})
            print(
                f"seed={seed} task={task} outer_validation_accuracy={metrics['accuracy']:.4f}",
                flush=True,
            )
        zero = _fit_zero_shot(
            features,
            graph,
            labels_by_task["cell_type"],
            tuple(artifact.manifest["seen_classes"]),
            tuple(artifact.manifest["unseen_classes"]),
            seed,
            args.epochs,
            model_type=args.model_type,
            learning_rate=args.learning_rate,
            evaluation_indices=outer_validation,
            training_indices=paper_train,
        )
        cluster = clustering_validation(
            artifact,
            outer_validation,
            seed,
            bridge_relation_scale=args.bridge_relation_scale,
        )
        rows.append({"seed": seed, "task": "zero_shot", **zero})
        rows.append({"seed": seed, "task": "clustering", **cluster})
        print(
            f"seed={seed} zero_shot_ari={zero['ari']:.4f} "
            f"clustering_ari={cluster['clustering_ari']:.4f}",
            flush=True,
        )

    frame = pd.DataFrame(rows)
    supervised = frame.loc[frame["task"].isin(PAPER_TASKS)].copy()
    per_seed_accuracy = supervised.pivot(index="seed", columns="task", values="accuracy")
    per_seed_accuracy["metadata_average"] = per_seed_accuracy[
        sorted(METADATA_TASKS)
    ].mean(axis=1)
    summary: dict[str, object] = {
        "benchmark": artifact.manifest["benchmark"],
        "artifact": str(args.artifact.resolve()),
        "artifact_hash": artifact.manifest["artifact_hash"],
        "model_type": args.model_type,
        "edge_mode": args.edge_mode,
        "cross_relation_scale": args.cross_relation_scale,
        "bridge_relation_scale": args.bridge_relation_scale,
        "metadata_loss": args.metadata_loss,
        "selection_split": "validation",
        "test_labels_used": False,
        "seeds": args.seeds,
        "topology": topology_metrics(artifact),
        "cell_type_accuracy": mean_ci(per_seed_accuracy["cell_type"]),
        "metadata_average_accuracy": mean_ci(per_seed_accuracy["metadata_average"]),
        "zero_shot_ari": mean_ci(frame.loc[frame["task"] == "zero_shot", "ari"]),
        "clustering_ari": mean_ci(
            frame.loc[frame["task"] == "clustering", "clustering_ari"]
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "validation_seed_metrics.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
