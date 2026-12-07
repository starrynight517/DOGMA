#!/usr/bin/env python3
"""Validation-only screen for residual multi-view, multi-relation DOGMA models."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

from dogma.data.schema import SplitDefinition
from dogma.downstream.evaluation import (
    GraphInputs,
    METADATA_TASKS,
    PAPER_TASKS,
    _fit_supervised,
    _fit_zero_shot,
    _method_edges,
)
from dogma.freeze.artifact import FrozenTransportGraph
from run_foundation_fixed_protocol import aligned_embedding


CANDIDATES = (
    "pca_go_dogma",
    "scgpt_dogma",
    "sccello_dogma",
    "foundation_dogma",
    "all_dogma",
    "all_multirelation",
)


@dataclass(frozen=True)
class Candidate:
    name: str
    views: tuple[str, ...]
    add_foundation_relations: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidates", nargs="+", choices=CANDIDATES, default=list(CANDIDATES))
    parser.add_argument("--tasks", nargs="+", choices=(*PAPER_TASKS, "zero_shot", "clustering"), default=[*PAPER_TASKS, "zero_shot", "clustering"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--metadata-loss", default="balanced_cross_entropy")
    parser.add_argument(
        "--metadata-selection-metric",
        choices=("accuracy", "macro_f1"),
        default="macro_f1",
    )
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--view-dropout", type=float, default=0.1)
    parser.add_argument("--initial-view-weights", nargs="+", type=float, default=None)
    parser.add_argument("--gate-delta-scale", type=float, default=1.0)
    parser.add_argument("--freeze-view-prior", action="store_true")
    parser.add_argument("--initial-relation-strength", type=float, default=0.15)
    parser.add_argument("--bridge-initial-relation-strength", type=float, default=0.05)
    parser.add_argument("--foundation-initial-relation-strength", type=float, default=0.03)
    parser.add_argument("--foundation-k", type=int, default=15)
    parser.add_argument("--foundation-temperature", type=float, default=0.1)
    parser.add_argument("--bridge-scale", type=float, default=0.03)
    parser.add_argument("--foundation-relation-scale", type=float, default=0.25)
    parser.add_argument(
        "--zero-shot-training-scope",
        choices=("all_seen", "paper_train"),
        default="all_seen",
    )
    return parser.parse_args()


def candidate_spec(name: str) -> Candidate:
    if name == "pca_go_dogma":
        return Candidate(name, ("pca_go",), False)
    if name == "scgpt_dogma":
        return Candidate(name, ("scgpt",), False)
    if name == "sccello_dogma":
        return Candidate(name, ("sccello",), False)
    if name == "foundation_dogma":
        return Candidate(name, ("scgpt", "sccello"), False)
    if name == "all_dogma":
        return Candidate(name, ("pca_go", "scgpt", "sccello"), False)
    if name == "all_multirelation":
        return Candidate(name, ("pca_go", "scgpt", "sccello"), True)
    raise ValueError(name)


def fit_standardized_views(
    raw_views: dict[str, np.ndarray], reference_indices: np.ndarray
) -> dict[str, np.ndarray]:
    output: dict[str, np.ndarray] = {}
    for name, values in raw_views.items():
        mean = values[reference_indices].mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = values[reference_indices].std(axis=0, dtype=np.float64).astype(np.float32)
        scale[scale < 1e-6] = 1.0
        standardized = (values.astype(np.float32) - mean) / scale
        if not np.isfinite(standardized).all():
            raise ValueError(f"Non-finite standardized values in {name}")
        output[name] = np.ascontiguousarray(standardized, dtype=np.float32)
    return output


def foundation_knn_edges(
    features: np.ndarray,
    k: int,
    temperature: float,
) -> tuple[np.ndarray, np.ndarray]:
    if k <= 0 or temperature <= 0.0:
        raise ValueError("foundation-k and foundation-temperature must be positive")
    resolved_k = min(int(k), len(features) - 1)
    model = NearestNeighbors(
        n_neighbors=resolved_k + 1,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    )
    distances, neighbors = model.fit(features).kneighbors(features)
    distances = distances[:, 1:]
    neighbors = neighbors[:, 1:]
    similarity = np.clip(1.0 - distances, -1.0, 1.0)
    logits = similarity / temperature
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    source = np.repeat(np.arange(len(features), dtype=np.int64), resolved_k)
    target = neighbors.reshape(-1).astype(np.int64)
    return np.stack((source, target)), weights.reshape(-1).astype(np.float32)


def build_graph(
    artifact: FrozenTransportGraph,
    raw_views: dict[str, np.ndarray],
    device: torch.device,
    add_foundation_relations: bool,
    foundation_k: int,
    foundation_temperature: float,
    bridge_scale: float,
) -> GraphInputs:
    frame = _method_edges(artifact, "dogma")
    if "relation_type" in frame:
        is_bridge = frame["relation_type"].astype(str).str.endswith("_bridge").to_numpy()
    else:
        is_bridge = np.zeros(len(frame), dtype=bool)
    relation_chunks: list[tuple[str, np.ndarray, np.ndarray]] = []
    for name, mask, scale in (
        ("dogma_core", ~is_bridge, 1.0),
        ("dogma_bridge", is_bridge, bridge_scale),
    ):
        if not bool(mask.any()) or scale <= 0.0:
            continue
        edge_index = frame.loc[mask, ["src", "dst"]].to_numpy(dtype=np.int64).T
        edge_weight = (
            frame.loc[mask, "transition_prob_mean"].to_numpy(dtype=np.float32) * scale
        )
        relation_chunks.append((name, edge_index, edge_weight))
    if add_foundation_relations:
        for name in ("scgpt", "sccello"):
            edge_index, edge_weight = foundation_knn_edges(
                raw_views[name], foundation_k, foundation_temperature
            )
            relation_chunks.append((f"{name}_knn", edge_index, edge_weight))
    if not relation_chunks:
        raise ValueError("Composite graph has no edges")
    edge_indices = []
    edge_weights = []
    edge_types = []
    relation_names = []
    for relation, (name, edge_index, edge_weight) in enumerate(relation_chunks):
        relation_names.append(name)
        edge_indices.append(edge_index)
        edge_weights.append(edge_weight)
        edge_types.append(np.full(edge_index.shape[1], relation, dtype=np.int64))
    return GraphInputs(
        name="multiview_" + "_".join(relation_names),
        edge_index=torch.as_tensor(
            np.concatenate(edge_indices, axis=1), dtype=torch.long, device=device
        ),
        edge_weight=torch.as_tensor(
            np.concatenate(edge_weights), dtype=torch.float32, device=device
        ),
        edge_type=torch.as_tensor(
            np.concatenate(edge_types), dtype=torch.long, device=device
        ),
        num_relations=len(relation_names),
        relation_names=tuple(relation_names),
    )


def inner_split(labels: np.ndarray, paper_train: np.ndarray, seed: int) -> SplitDefinition:
    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    validation_parts: list[np.ndarray] = []
    for label in sorted(np.unique(labels[paper_train]).tolist()):
        indices = paper_train[labels[paper_train] == label]
        indices = indices[rng.permutation(len(indices))]
        if len(indices) == 1:
            train_parts.append(indices)
            continue
        n_validation = min(max(1, int(round(0.20 * len(indices)))), len(indices) - 1)
        validation_parts.append(indices[:n_validation])
        train_parts.append(indices[n_validation:])
    return SplitDefinition(
        seed=seed,
        train_indices=np.concatenate(train_parts),
        validation_indices=np.concatenate(validation_parts),
        test_indices=np.empty(0, dtype=np.int64),
        protocol="inner_train_for_outer_validation_screen",
    )


def cluster_graph(
    graph: GraphInputs,
    labels: np.ndarray,
    validation_indices: np.ndarray,
    seed: int,
    foundation_relation_scale: float,
) -> dict[str, float | int]:
    edge_index = graph.edge_index.detach().cpu().numpy()
    edge_weight = graph.edge_weight.detach().cpu().numpy()
    edge_type = graph.edge_type.detach().cpu().numpy()
    pairs: dict[tuple[int, int], float] = {}
    for relation, name in enumerate(graph.relation_names):
        relation_scale = foundation_relation_scale if name.endswith("_knn") else 1.0
        mask = edge_type == relation
        for src, dst, weight in zip(
            edge_index[0, mask], edge_index[1, mask], edge_weight[mask]
        ):
            if int(src) == int(dst):
                continue
            key = tuple(sorted((int(src), int(dst))))
            pairs[key] = pairs.get(key, 0.0) + relation_scale * float(weight)
    network = ig.Graph(n=len(labels), edges=list(pairs), directed=False)
    partition = leidenalg.find_partition(
        network,
        leidenalg.RBConfigurationVertexPartition,
        weights=list(pairs.values()),
        resolution_parameter=1.0,
        seed=seed,
    )
    membership = np.asarray(partition.membership, dtype=np.int64)
    return {
        "ari": float(adjusted_rand_score(labels[validation_indices], membership[validation_indices])),
        "ami": float(adjusted_mutual_info_score(labels[validation_indices], membership[validation_indices])),
        "clusters": int(len(partition)),
    }


def mean_ci(values: pd.Series) -> dict[str, float]:
    array = values.to_numpy(dtype=float)
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return {
        "mean": float(array.mean()),
        "std": std,
        "ci95": float(1.96 * std / math.sqrt(len(array))),
    }


def summarize(frame: pd.DataFrame, candidates: list[str]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for candidate in candidates:
        rows = frame.loc[frame["candidate"] == candidate]
        item: dict[str, Any] = {}
        supervised = rows.loc[rows["task"].isin(PAPER_TASKS)]
        if not supervised.empty:
            pivot = supervised.pivot(index="seed", columns="task", values="accuracy")
            if "cell_type" in pivot:
                item["cell_type_accuracy"] = mean_ci(pivot["cell_type"])
            metadata = [task for task in sorted(METADATA_TASKS) if task in pivot]
            if metadata:
                item["metadata_average_accuracy"] = mean_ci(pivot[metadata].mean(axis=1))
        if "ari" in rows:
            zero = rows.loc[rows["task"] == "zero_shot", "ari"].dropna()
            if not zero.empty:
                item["zero_shot_ari"] = mean_ci(zero)
            cluster = rows.loc[rows["task"] == "clustering", "ari"].dropna()
            if not cluster.empty:
                item["clustering_ari"] = mean_ci(cluster)
        output[candidate] = item
    return output


def main() -> None:
    args = parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    benchmark = str(artifact.manifest["benchmark"])
    split_values = artifact.nodes["paper_split"].astype(str).to_numpy()
    paper_train = np.flatnonzero(split_values == "train").astype(np.int64)
    outer_validation = np.flatnonzero(split_values == "validation").astype(np.int64)
    raw_views = {
        "pca_go": np.stack(artifact.nodes["latent_mean"].map(np.asarray)).astype(np.float32),
        "scgpt": aligned_embedding(artifact, args.baseline_root, "scgpt", benchmark),
        "sccello": aligned_embedding(artifact, args.baseline_root, "sccello", benchmark),
    }
    standardized_views = fit_standardized_views(raw_views, paper_train)
    labels_by_task = {
        task: artifact.nodes[task].astype(str).to_numpy() for task in PAPER_TASKS
    }
    rows: list[dict[str, Any]] = []
    graph_cache: dict[bool, GraphInputs] = {}
    for candidate_name in args.candidates:
        candidate = candidate_spec(candidate_name)
        graph = graph_cache.get(candidate.add_foundation_relations)
        if graph is None:
            graph = build_graph(
                artifact,
                standardized_views,
                device,
                candidate.add_foundation_relations,
                args.foundation_k,
                args.foundation_temperature,
                args.bridge_scale,
            )
            graph_cache[candidate.add_foundation_relations] = graph
        feature_array = np.concatenate(
            [standardized_views[name] for name in candidate.views], axis=1
        )
        features = torch.as_tensor(feature_array, dtype=torch.float32, device=device)
        view_dims = tuple(standardized_views[name].shape[1] for name in candidate.views)
        model_options = {
            "view_dims": view_dims,
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "view_dropout": args.view_dropout,
            "initial_view_weights": args.initial_view_weights,
            "gate_delta_scale": args.gate_delta_scale,
            "trainable_view_prior": not args.freeze_view_prior,
            "initial_relation_strength": [
                (
                    args.foundation_initial_relation_strength
                    if name.endswith("_knn")
                    else args.bridge_initial_relation_strength
                    if name == "dogma_bridge"
                    else args.initial_relation_strength
                )
                for name in graph.relation_names
            ],
        }
        for seed in args.seeds:
            for task in PAPER_TASKS:
                if task not in args.tasks:
                    continue
                labels = labels_by_task[task]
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
                    model_type="multiview_relation",
                    loss_name=args.metadata_loss if is_metadata else "cross_entropy",
                    selection_metric=(
                        args.metadata_selection_metric if is_metadata else "accuracy"
                    ),
                    learning_rate=args.learning_rate,
                    model_options=model_options,
                )
                rows.append({"candidate": candidate_name, "seed": seed, "task": task, **metrics})
                print(
                    f"[{benchmark}] {candidate_name} seed={seed} {task}: "
                    f"validation_accuracy={metrics['accuracy']:.4f}",
                    flush=True,
                )
            if "zero_shot" in args.tasks:
                metrics = _fit_zero_shot(
                    features,
                    graph,
                    labels_by_task["cell_type"],
                    tuple(artifact.manifest["seen_classes"]),
                    tuple(artifact.manifest["unseen_classes"]),
                    seed,
                    args.epochs,
                    model_type="multiview_relation",
                    learning_rate=args.learning_rate,
                    evaluation_indices=outer_validation,
                    training_indices=(
                        paper_train
                        if args.zero_shot_training_scope == "paper_train"
                        else None
                    ),
                    model_options=model_options,
                )
                rows.append(
                    {"candidate": candidate_name, "seed": seed, "task": "zero_shot", **metrics}
                )
                print(
                    f"[{benchmark}] {candidate_name} seed={seed} zero_shot: "
                    f"validation_ari={metrics['ari']:.4f}",
                    flush=True,
                )
            if "clustering" in args.tasks:
                metrics = cluster_graph(
                    graph,
                    labels_by_task["cell_type"],
                    outer_validation,
                    seed,
                    args.foundation_relation_scale,
                )
                rows.append(
                    {"candidate": candidate_name, "seed": seed, "task": "clustering", **metrics}
                )
                print(
                    f"[{benchmark}] {candidate_name} seed={seed} clustering: "
                    f"validation_ari={metrics['ari']:.4f}",
                    flush=True,
                )
    frame = pd.DataFrame(rows)
    summary = {
        "benchmark": benchmark,
        "artifact": str(args.artifact.resolve()),
        "selection_split": "validation",
        "test_labels_used": False,
        "seeds": args.seeds,
        "tasks": args.tasks,
        "zero_shot_training_scope": args.zero_shot_training_scope,
        "architecture": {
            "node_views": {name: int(values.shape[1]) for name, values in raw_views.items()},
            "view_fusion": "per-cell learned gates with whole-view dropout",
            "graph_fusion": "directed residual relation propagation with identity path",
            "foundation_k": args.foundation_k,
            "bridge_scale": args.bridge_scale,
        },
        "results": summarize(frame, args.candidates),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "validation_seed_metrics.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
