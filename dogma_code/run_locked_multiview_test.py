#!/usr/bin/env python3
"""One-shot test evaluation for validation-locked DOGMA task heads.

Each benchmark is evaluated independently so workers can run concurrently.  The
``--aggregate-only`` mode combines completed benchmark directories and compares
them with the existing fixed-protocol KNN/MNN/scGPT/scCello results.
"""

from __future__ import annotations

import argparse
import json
import math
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
    _graph_inputs,
)
from dogma.freeze.artifact import FrozenTransportGraph
from run_consensus_topology_search import relation_pair_table
from run_deterministic_zero_shot_screen import (
    class_scores,
    dogma_adjacencies,
    metrics as zero_shot_metrics,
    standardize_view,
)
from run_foundation_fixed_protocol import aligned_embedding
from run_multiview_architecture_screen import build_graph, fit_standardized_views
from graph_topology_utils import (
    graph_inputs,
    neighbor_frame,
    topology_features,
)


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = {
    "graph1": ROOT
    / "runs/leakage_safe_pca50_go200_hcao_seed42/graph1/frozen_transport_graph",
    "graph2": ROOT
    / "runs/m2m4_graph2_screen/artifacts/annotate_k8_legacy_soft025/frozen_transport_graph",
    "graph3": ROOT
    / "runs/m2m4_crossgraph/artifacts/graph3_annotate_k8_legacy_soft025_uniform/frozen_transport_graph",
}
DEFAULT_BASELINE_ROOT = Path(
    "./data/datasets_sampled_leiden/baseline_reproduction"
)
DEFAULT_BASELINE_SUMMARY = ROOT / "runs/baseline_comparison_20260725/summary.json"
DEFAULT_SATURN_SUMMARY = ROOT / "runs/saturn_pretrain_locked_scope_10seed/summary.json"
LOCAL_BASELINES = ("knn", "mnn", "scgpt", "sccello")
HEADLINE_METRICS = (
    "cell_type_accuracy",
    "metadata_average_3_tasks",
    "zero_shot_test_ari",
    "clustering_all_ari",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=tuple(ARTIFACTS))
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--baseline-root", type=Path, default=DEFAULT_BASELINE_ROOT)
    parser.add_argument("--baseline-summary", type=Path, default=DEFAULT_BASELINE_SUMMARY)
    parser.add_argument("--saturn-summary", type=Path, default=DEFAULT_SATURN_SUMMARY)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 52)))
    parser.add_argument(
        "--variant",
        choices=("multiplex", "dogma_only", "dogma_only_tuned"),
        default="multiplex",
        help=(
            "multiplex evaluates the validation-locked performance model; dogma_only "
            "removes scGPT/scCello while retaining the locked DOGMA-side settings; "
            "dogma_only_tuned uses only validation-selected DOGMA-only decoders"
        ),
    )
    parser.add_argument("--aggregate-only", action="store_true")
    return parser.parse_args()


def mean_ci(values: pd.Series | list[float] | np.ndarray) -> dict[str, float | int]:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        raise ValueError("Cannot summarize an empty metric")
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return {
        "mean": float(array.mean()),
        "std": std,
        "ci95": float(1.96 * std / math.sqrt(len(array))),
        "n": int(len(array)),
    }


def fixed_split(nodes: pd.DataFrame, seed: int) -> SplitDefinition:
    values = nodes["paper_split"].astype(str).to_numpy()
    return SplitDefinition(
        seed=seed,
        train_indices=np.flatnonzero(values == "train").astype(np.int64),
        validation_indices=np.flatnonzero(values == "validation").astype(np.int64),
        test_indices=np.flatnonzero(values == "test").astype(np.int64),
        protocol="paper_stratified_50_20_30_locked_test",
    )


def relation_strengths(
    graph: GraphInputs,
    *,
    core: float = 0.15,
    bridge: float = 0.05,
    foundation: float = 0.03,
) -> list[float]:
    return [
        foundation
        if name.endswith("_knn")
        else bridge
        if name == "dogma_bridge"
        else core
        for name in graph.relation_names
    ]


def multiview_options(
    views: dict[str, np.ndarray],
    names: tuple[str, ...],
    graph: GraphInputs,
    *,
    gate_mode: str,
    view_dropout: float = 0.1,
    bridge_strength: float = 0.05,
) -> dict[str, Any]:
    return {
        "view_dims": tuple(int(views[name].shape[1]) for name in names),
        "hidden_dim": 128,
        "dropout": 0.2,
        "view_dropout": view_dropout,
        "gate_mode": gate_mode,
        "initial_relation_strength": relation_strengths(
            graph, bridge=bridge_strength
        ),
    }


def joined_features(
    views: dict[str, np.ndarray], names: tuple[str, ...], device: torch.device
) -> torch.Tensor:
    values = np.concatenate([views[name] for name in names], axis=1)
    return torch.as_tensor(values, dtype=torch.float32, device=device)


def cluster_membership(
    topology: tuple[ig.Graph, np.ndarray, tuple[str, ...]],
    scales: dict[str, float],
    seed: int,
) -> np.ndarray:
    network, relation_weights, relation_names = topology
    coefficients = np.asarray([scales.get(name, 1.0) for name in relation_names])
    weights = relation_weights @ coefficients
    keep = weights > 1e-12
    if not bool(keep.all()):
        network = network.subgraph_edges(np.flatnonzero(keep), delete_vertices=False)
        weights = weights[keep]
    partition = leidenalg.find_partition(
        network,
        leidenalg.RBConfigurationVertexPartition,
        weights=weights.tolist(),
        resolution_parameter=1.0,
        seed=seed,
    )
    return np.asarray(partition.membership, dtype=np.int64)


def cluster_result(
    labels: np.ndarray, membership: np.ndarray, indices: np.ndarray
) -> dict[str, float | int]:
    return {
        "ari": float(adjusted_rand_score(labels[indices], membership[indices])),
        "ami": float(adjusted_mutual_info_score(labels[indices], membership[indices])),
        "cells": int(len(indices)),
        "clusters": int(len(np.unique(membership))),
    }


def deterministic_zero_shot(
    artifact: FrozenTransportGraph,
    raw_features: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    view_name: str,
    *,
    k: int = 50,
    temperature: float = 0.5,
    graph_mode: str = "symmetric",
    diffusion_alpha: float = 0.75,
    diffusion_steps: int = 8,
) -> list[dict[str, Any]]:
    labels = artifact.nodes["cell_type"].astype(str).to_numpy()
    seen_classes = tuple(artifact.manifest["seen_classes"])
    unseen_classes = tuple(artifact.manifest["unseen_classes"])
    seen = np.intersect1d(
        np.flatnonzero(np.isin(labels, seen_classes)), train_indices, assume_unique=True
    )
    class_lookup = {label: index for index, label in enumerate(seen_classes)}
    seen_class_ids = np.asarray([class_lookup[labels[index]] for index in seen])
    features = standardize_view(raw_features, seen)
    distances, neighbor_rows = NearestNeighbors(
        n_neighbors=min(int(k), len(seen)),
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    ).fit(features[seen]).kneighbors(features)
    similarities = np.clip(1.0 - distances, -1.0, 1.0)
    initial = class_scores(
        neighbor_rows,
        similarities,
        seen_class_ids,
        len(seen_classes),
        temperature=float(temperature),
    )
    adjacency = dogma_adjacencies(artifact, bridge_scale=0.03)[graph_mode]
    clamped = np.zeros((len(seen), len(seen_classes)), dtype=np.float32)
    clamped[np.arange(len(seen)), seen_class_ids] = 1.0
    scores = initial.copy()
    for _ in range(int(diffusion_steps)):
        scores = (1.0 - diffusion_alpha) * initial + diffusion_alpha * (
            adjacency @ scores
        )
        scores[seen] = clamped
    unseen_all = np.flatnonzero(np.isin(labels, unseen_classes)).astype(np.int64)
    unseen_test = np.intersect1d(unseen_all, test_indices, assume_unique=True)
    rows = []
    for scope, indices in (("test", unseen_test), ("all", unseen_all)):
        result = zero_shot_metrics(labels[indices], scores[indices])
        rows.append(
            {
                "benchmark": str(artifact.manifest["benchmark"]),
                "decoder": (
                    f"{view_name}_soft_knn{k}_t{temperature}_{graph_mode}_"
                    f"dogma_diffusion_a{diffusion_alpha}_s{diffusion_steps}"
                ),
                "scope": scope,
                "seed": "deterministic",
                "cells": int(len(indices)),
                **result,
            }
        )
    return rows


def summarize_benchmark(
    benchmark: str,
    supervised: pd.DataFrame,
    zero_shot: pd.DataFrame,
    clustering: pd.DataFrame,
    configuration: dict[str, Any],
) -> dict[str, Any]:
    pivot = supervised.pivot(index="seed", columns="task", values="accuracy")
    result: dict[str, Any] = {
        "cell_type_accuracy": mean_ci(pivot["cell_type"]),
        "metadata_average_3_tasks": mean_ci(
            pivot[sorted(METADATA_TASKS)].mean(axis=1)
        ),
    }
    for task in PAPER_TASKS:
        result[f"{task}_accuracy"] = mean_ci(pivot[task])
    for scope in ("test", "all"):
        zero_rows = zero_shot.loc[zero_shot["scope"] == scope]
        if not zero_rows.empty:
            result[f"zero_shot_{scope}_ari"] = mean_ci(zero_rows["ari"])
            result[f"zero_shot_{scope}_ami"] = mean_ci(zero_rows["ami"])
        cluster_rows = clustering.loc[clustering["scope"] == scope]
        result[f"clustering_{scope}_ari"] = mean_ci(cluster_rows["ari"])
        result[f"clustering_{scope}_ami"] = mean_ci(cluster_rows["ami"])
    return {
        "benchmark": benchmark,
        "selection_split": "validation",
        "evaluation_split": "test",
        "test_labels_used_for_selection": False,
        "configuration": configuration,
        "results": result,
    }


def evaluate_benchmark(args: argparse.Namespace) -> None:
    if args.benchmark is None:
        raise ValueError("--benchmark is required unless --aggregate-only is used")
    torch.set_num_threads(4)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    artifact_path = args.artifact or ARTIFACTS[args.benchmark]
    artifact = FrozenTransportGraph.load(artifact_path, verify_hashes=False)
    benchmark = str(artifact.manifest["benchmark"])
    if benchmark != args.benchmark:
        raise ValueError(f"Artifact is {benchmark}, requested {args.benchmark}")
    split = fixed_split(artifact.nodes, args.seeds[0])
    labels_by_task = {
        task: artifact.nodes[task].astype(str).to_numpy() for task in PAPER_TASKS
    }
    raw_views = {
        "pca_go": np.stack(artifact.nodes["latent_mean"].map(np.asarray)).astype(
            np.float32
        ),
    }
    if args.variant == "multiplex":
        raw_views.update(
            {
                "scgpt": aligned_embedding(
                    artifact, args.baseline_root, "scgpt", benchmark
                ),
                "sccello": aligned_embedding(
                    artifact, args.baseline_root, "sccello", benchmark
                ),
            }
        )
    views = fit_standardized_views(raw_views, split.train_indices)
    dogma_graph = build_graph(
        artifact,
        views,
        device,
        add_foundation_relations=False,
        foundation_k=15,
        foundation_temperature=0.1,
        bridge_scale=0.03,
    )
    multi_k15: GraphInputs | None = None
    if args.variant == "multiplex":
        multi_k15 = build_graph(
            artifact,
            views,
            device,
            add_foundation_relations=True,
            foundation_k=15,
            foundation_temperature=0.1,
            bridge_scale=0.03,
        )

    if args.variant != "multiplex":
        cell_names = ("pca_go",)
        metadata_names = ("pca_go",)
        cell_graph = dogma_graph
        metadata_graph = dogma_graph
        cell_model = "multiview_relation"
        cell_options = multiview_options(
            views, cell_names, cell_graph, gate_mode="legacy"
        )
        metadata_options = multiview_options(
            views,
            metadata_names,
            metadata_graph,
            gate_mode="legacy",
            view_dropout=0.0 if benchmark == "graph2" else 0.1,
            bridge_strength=0.15 if benchmark == "graph3" else 0.05,
        )
        metadata_loss = (
            "cross_entropy" if benchmark == "graph2" else "balanced_cross_entropy"
        )
        metadata_selection = "accuracy" if benchmark == "graph2" else "macro_f1"
        metadata_epochs = 80 if benchmark == "graph2" else 60
        zero_names = ("pca_go",)
        if benchmark == "graph3":
            knn_frame = neighbor_frame(
                artifact, topology_features(artifact), "knn", 15
            )
            cell_graph = graph_inputs(
                knn_frame, len(artifact.nodes), device, "pca_knn_k15"
            )
            cell_model = "gcn"
            cell_options = None
        if args.variant == "dogma_only_tuned" and benchmark == "graph2":
            cell_graph = _graph_inputs(
                artifact,
                "dogma",
                device,
                edge_mode="symmetric",
                bridge_relation_scale=0.03,
            )
            cell_model = "gcn"
            cell_options = None
        elif args.variant == "dogma_only_tuned" and benchmark == "graph3":
            knn_frame = neighbor_frame(
                artifact, topology_features(artifact), "knn", 10
            )
            cell_graph = graph_inputs(
                knn_frame, len(artifact.nodes), device, "pca_knn_k10"
            )
    elif benchmark == "graph1":
        cell_names = ("scgpt", "sccello")
        cell_graph = dogma_graph
        cell_model = "multiview_relation"
        cell_options = multiview_options(
            views, cell_names, cell_graph, gate_mode="legacy"
        )
        metadata_names = ("pca_go", "scgpt", "sccello")
        metadata_graph = multi_k15
        metadata_options = multiview_options(
            views, metadata_names, metadata_graph, gate_mode="legacy"
        )
        metadata_loss = "balanced_cross_entropy"
        metadata_selection = "macro_f1"
        metadata_epochs = 60
        zero_names = None
    elif benchmark == "graph2":
        cell_names = ("pca_go", "scgpt", "sccello")
        cell_graph = multi_k15
        cell_model = "multiview_relation"
        cell_options = multiview_options(
            views, cell_names, cell_graph, gate_mode="legacy"
        )
        metadata_names = ("scgpt", "sccello")
        metadata_graph = dogma_graph
        metadata_options = multiview_options(
            views,
            metadata_names,
            metadata_graph,
            gate_mode="legacy",
            view_dropout=0.0,
        )
        metadata_loss = "cross_entropy"
        metadata_selection = "accuracy"
        metadata_epochs = 80
        zero_names = ("pca_go", "scgpt", "sccello")
    else:
        cell_names = ("pca_go", "scgpt", "sccello")
        knn_frame = neighbor_frame(
            artifact, topology_features(artifact), "knn", 15
        )
        cell_graph = graph_inputs(
            knn_frame, len(artifact.nodes), device, "pca_knn_k15"
        )
        cell_model = "gcn"
        cell_options = None
        metadata_names = ("pca_go", "scgpt", "sccello")
        metadata_graph = dogma_graph
        metadata_options = multiview_options(
            views,
            metadata_names,
            metadata_graph,
            gate_mode="legacy",
            bridge_strength=0.15,
        )
        metadata_loss = "balanced_cross_entropy"
        metadata_selection = "macro_f1"
        metadata_epochs = 60
        zero_names = ("pca_go", "scgpt", "sccello")

    if metadata_graph is None or (
        args.variant == "multiplex" and multi_k15 is None
    ):
        raise RuntimeError("Expected locked graph was not built")
    cell_features = (
        torch.as_tensor(raw_views["pca_go"], dtype=torch.float32, device=device)
        if args.variant == "dogma_only_tuned" and benchmark == "graph2"
        else joined_features(views, cell_names, device)
    )
    metadata_features = joined_features(views, metadata_names, device)
    supervised_rows: list[dict[str, Any]] = []
    for seed in args.seeds:
        run_split = fixed_split(artifact.nodes, seed)
        cell = _fit_supervised(
            cell_features,
            cell_graph,
            labels_by_task["cell_type"],
            run_split,
            seed,
            60,
            model_type=cell_model,
            loss_name="cross_entropy",
            selection_metric="accuracy",
            learning_rate=0.005,
            model_options=cell_options,
        )
        supervised_rows.append(
            {"benchmark": benchmark, "seed": seed, "task": "cell_type", **cell}
        )
        print(
            f"[{benchmark}] seed={seed} cell_type test={cell['accuracy']:.4f}",
            flush=True,
        )
        for task in sorted(METADATA_TASKS):
            result = _fit_supervised(
                metadata_features,
                metadata_graph,
                labels_by_task[task],
                run_split,
                seed,
                metadata_epochs,
                model_type="multiview_relation",
                loss_name=metadata_loss,
                selection_metric=metadata_selection,
                learning_rate=0.005,
                model_options=metadata_options,
            )
            supervised_rows.append(
                {"benchmark": benchmark, "seed": seed, "task": task, **result}
            )
            print(
                f"[{benchmark}] seed={seed} {task} test={result['accuracy']:.4f}",
                flush=True,
            )
    supervised = pd.DataFrame(supervised_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    supervised.to_csv(args.output_dir / "supervised_test.csv", index=False)

    if benchmark == "graph1" or args.variant == "dogma_only_tuned":
        tuned_zero = args.variant == "dogma_only_tuned"
        tuned_parameters = {
            "graph1": {
                "k": 5,
                "temperature": 0.02,
                "graph_mode": "directed",
                "diffusion_alpha": 0.9,
                "diffusion_steps": 2,
            },
            "graph2": {
                "k": 1,
                "temperature": 0.5,
                "graph_mode": "directed",
                "diffusion_alpha": 0.9,
                "diffusion_steps": 1,
            },
            "graph3": {
                "k": 10,
                "temperature": 0.02,
                "graph_mode": "symmetric",
                "diffusion_alpha": 0.9,
                "diffusion_steps": 12,
            },
        }
        zero_parameters = tuned_parameters[benchmark] if tuned_zero else {}
        zero_rows = deterministic_zero_shot(
            artifact,
            raw_views["sccello" if args.variant == "multiplex" else "pca_go"],
            (
                np.arange(len(artifact.nodes), dtype=np.int64)
                if tuned_zero and benchmark == "graph2"
                else split.train_indices
            ),
            split.test_indices,
            "sccello" if args.variant == "multiplex" else "pca_go",
            **zero_parameters,
        )
    else:
        tuned_zero = args.variant == "dogma_only_tuned"
        zero_graph = (
            _graph_inputs(
                artifact,
                "dogma",
                device,
                edge_mode="symmetric",
                bridge_relation_scale=1.0,
            )
            if tuned_zero
            else dogma_graph
        )
        zero_features = (
            torch.as_tensor(raw_views["pca_go"], dtype=torch.float32, device=device)
            if tuned_zero
            else joined_features(views, zero_names, device)
        )
        zero_options = (
            None
            if tuned_zero
            else multiview_options(
                views,
                zero_names,
                dogma_graph,
                gate_mode="bounded" if benchmark == "graph2" else "legacy",
            )
        )
        zero_rows = []
        for seed in args.seeds:
            result = _fit_zero_shot(
                zero_features,
                zero_graph,
                labels_by_task["cell_type"],
                tuple(artifact.manifest["seen_classes"]),
                tuple(artifact.manifest["unseen_classes"]),
                seed,
                60,
                model_type="gatv2" if tuned_zero else "multiview_relation",
                learning_rate=(
                    0.003
                    if tuned_zero and benchmark == "graph2"
                    else 0.005
                ),
                evaluation_indices=split.test_indices,
                training_indices=None if benchmark == "graph2" else split.train_indices,
                model_options=zero_options,
            )
            zero_rows.append(
                {
                    "benchmark": benchmark,
                    "seed": seed,
                    "scope": "test",
                    **result,
                }
            )
            print(
                f"[{benchmark}] seed={seed} zero_shot test={result['ari']:.4f}",
                flush=True,
            )
    zero_shot = pd.DataFrame(zero_rows)
    zero_shot.to_csv(args.output_dir / "zero_shot_test.csv", index=False)

    labels = labels_by_task["cell_type"]
    all_indices = np.arange(len(labels), dtype=np.int64)
    if args.variant == "dogma_only" and benchmark == "graph2":
        cluster_graph = build_graph(
            artifact,
            views,
            device,
            add_foundation_relations=False,
            foundation_k=5,
            foundation_temperature=0.1,
            bridge_scale=1.0,
        )
        cluster_scales = {
            "dogma_core": 1.0,
            "dogma_bridge": 0.0059971829558171375,
        }
    elif args.variant == "dogma_only":
        cluster_graph = dogma_graph
        cluster_scales = {
            "dogma_core": 1.0,
            "dogma_bridge": 1.0,
        }
    elif args.variant == "dogma_only_tuned":
        cluster_graph = dogma_graph
        cluster_scales = {
            "dogma_core": 1.0,
            "dogma_bridge": 1.0,
        }
    elif benchmark == "graph2":
        cluster_graph = build_graph(
            artifact,
            views,
            device,
            add_foundation_relations=True,
            foundation_k=5,
            foundation_temperature=0.1,
            bridge_scale=1.0,
        )
        cluster_scales = {
            "dogma_core": 1.0,
            "dogma_bridge": 0.0059971829558171375,
            "scgpt_knn": 1.1513468700176457,
            "sccello_knn": 1.1773837435511194,
        }
    else:
        cluster_graph = multi_k15
        cluster_scales = {
            "dogma_core": 1.0,
            "dogma_bridge": 1.0,
            "scgpt_knn": 0.25,
            "sccello_knn": 0.25,
        }
    cluster_rows: list[dict[str, Any]] = []
    cluster_topology = relation_pair_table(cluster_graph, len(labels))
    for seed in args.seeds:
        membership = cluster_membership(cluster_topology, cluster_scales, seed)
        for scope, indices in (("test", split.test_indices), ("all", all_indices)):
            cluster_rows.append(
                {
                    "benchmark": benchmark,
                    "seed": seed,
                    "scope": scope,
                    **cluster_result(labels, membership, indices),
                }
            )
        print(
            f"[{benchmark}] seed={seed} clustering all="
            f"{cluster_rows[-1]['ari']:.4f}",
            flush=True,
        )
    clustering = pd.DataFrame(cluster_rows)
    clustering.to_csv(args.output_dir / "clustering_test.csv", index=False)

    configuration = {
        "artifact": str(artifact_path.resolve()),
        "seeds": args.seeds,
        "variant": args.variant,
        "foundation_embeddings_loaded": args.variant == "multiplex",
        "cell_type": {
            "views": list(cell_names),
            "graph": cell_graph.name,
            "model": cell_model,
            "gate_mode": None if cell_options is None else cell_options["gate_mode"],
        },
        "metadata": {
            "views": list(metadata_names),
            "graph": metadata_graph.name,
            "model": "multiview_relation",
            "loss": metadata_loss,
            "selection_metric": metadata_selection,
            "gate_mode": metadata_options["gate_mode"],
        },
        "zero_shot": (
            {
                "decoder": str(zero_shot.iloc[0]["decoder"]),
                "training_scope": (
                    "all_seen"
                    if args.variant == "dogma_only_tuned" and benchmark == "graph2"
                    else "paper_train_seen"
                ),
            }
            if benchmark == "graph1" or args.variant == "dogma_only_tuned"
            else {
                "views": list(zero_names),
                "graph": zero_graph.name,
                "model": "gatv2"
                if args.variant == "dogma_only_tuned"
                else "multiview_relation",
                "training_scope": "all_seen"
                if benchmark == "graph2"
                else "paper_train_seen",
                "gate_mode": None
                if zero_options is None
                else zero_options["gate_mode"],
            }
        ),
        "clustering": {
            "graph": cluster_graph.name,
            "relation_scales": cluster_scales,
            "resolution": 1.0,
        },
    }
    summary = summarize_benchmark(
        benchmark, supervised, zero_shot, clustering, configuration
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def fmt(metric: dict[str, Any]) -> str:
    return f"{metric['mean']:.4f} +/- {metric['ci95']:.4f}"


def candidate_seed_metric(
    output_dir: Path, benchmark: str, metric: str
) -> pd.Series:
    benchmark_dir = output_dir / benchmark
    if metric in {"cell_type_accuracy", "metadata_average_3_tasks"}:
        frame = pd.read_csv(benchmark_dir / "supervised_test.csv")
        if metric == "cell_type_accuracy":
            return frame.loc[frame["task"] == "cell_type"].set_index("seed")[
                "accuracy"
            ]
        return (
            frame.loc[frame["task"].isin(METADATA_TASKS)]
            .pivot(index="seed", columns="task", values="accuracy")[
                sorted(METADATA_TASKS)
            ]
            .mean(axis=1)
        )
    if metric == "zero_shot_test_ari":
        frame = pd.read_csv(benchmark_dir / "zero_shot_test.csv")
        return frame.loc[frame["scope"] == "test"].set_index("seed")["ari"]
    frame = pd.read_csv(benchmark_dir / "clustering_test.csv")
    return frame.loc[frame["scope"] == "all"].set_index("seed")["ari"]


def baseline_seed_metric(
    args: argparse.Namespace, benchmark: str, method: str, metric: str
) -> pd.Series:
    run_root = args.baseline_summary.parent
    statistical = method in {"knn", "mnn"}
    saturn = method == "saturn_pretrain"
    if metric in {"cell_type_accuracy", "metadata_average_3_tasks"}:
        path = (
            run_root / f"statistical_{benchmark}/supervised_test.csv"
            if statistical
            else args.saturn_summary.parent / "supervised_test.csv"
            if saturn
            else run_root / "foundation_fixed/supervised_test.csv"
        )
        frame = pd.read_csv(path)
        mask = frame["method"].eq(method)
        if "benchmark" in frame:
            mask &= frame["benchmark"].eq(benchmark)
        frame = frame.loc[mask]
        if metric == "cell_type_accuracy":
            return frame.loc[frame["task"] == "cell_type"].set_index("seed")[
                "accuracy"
            ]
        return (
            frame.loc[frame["task"].isin(METADATA_TASKS)]
            .pivot(index="seed", columns="task", values="accuracy")[
                sorted(METADATA_TASKS)
            ]
            .mean(axis=1)
        )
    if metric == "zero_shot_test_ari":
        path = (
            run_root / f"statistical_{benchmark}/zero_shot.csv"
            if statistical
            else args.saturn_summary.parent / "zero_shot.csv"
            if saturn
            else run_root / "foundation_fixed/zero_shot.csv"
        )
        frame = pd.read_csv(path)
        mask = frame["method"].eq(method) & frame["scope"].eq("test")
        if "benchmark" in frame:
            mask &= frame["benchmark"].eq(benchmark)
        return frame.loc[mask].set_index("seed")["ari"]
    if statistical:
        frame = pd.read_csv(
            run_root / f"statistical_{benchmark}/clustering.csv"
        )
        mask = frame["method"].eq(method) & frame["scope"].eq("all")
        return frame.loc[mask].set_index("seed")["ari"]
    if saturn:
        frame = pd.read_csv(args.saturn_summary.parent / "clustering.csv")
        mask = (
            frame["benchmark"].eq(benchmark)
            & frame["method"].eq(method)
            & frame["scope"].eq("all")
        )
        return frame.loc[mask].set_index("seed")["ari"]
    frame = pd.read_csv(args.baseline_root / "evaluation/clustering_runs.csv")
    mask = frame["graph"].eq(benchmark) & frame["method"].eq(method)
    return frame.loc[mask].set_index("seed")["ari"]


def paired_difference(candidate: pd.Series, baseline: pd.Series) -> dict[str, Any]:
    shared = sorted(set(candidate.index) & set(baseline.index))
    if not shared:
        raise ValueError("Candidate and baseline have no shared seeds")
    difference = (
        candidate.loc[shared].to_numpy(dtype=float)
        - baseline.loc[shared].to_numpy(dtype=float)
    )
    summary = mean_ci(difference)
    summary.update(
        {
            "wins": int((difference > 0.0).sum()),
            "ties": int((difference == 0.0).sum()),
            "losses": int((difference < 0.0).sum()),
            "minimum": float(difference.min()),
        }
    )
    return summary


def aggregate(args: argparse.Namespace) -> None:
    summaries = {
        benchmark: json.loads(
            (args.output_dir / benchmark / "summary.json").read_text(encoding="utf-8")
        )
        for benchmark in ARTIFACTS
    }
    baseline_payload = json.loads(args.baseline_summary.read_text(encoding="utf-8"))
    baseline = baseline_payload["local"]
    baseline_methods = list(LOCAL_BASELINES)
    if args.saturn_summary.is_file():
        saturn = json.loads(args.saturn_summary.read_text(encoding="utf-8"))
        for benchmark in ARTIFACTS:
            baseline[benchmark]["saturn_pretrain"] = saturn["results"][
                f"{benchmark}/saturn_pretrain"
            ]
        baseline_methods.append("saturn_pretrain")
    comparisons: dict[str, Any] = {}
    candidate_label = (
        "DOGMA multiplex"
        if args.variant == "multiplex"
        else "DOGMA-only tuned (PCA50+GO200)"
        if args.variant == "dogma_only_tuned"
        else "DOGMA-only strict removal (PCA50+GO200)"
    )
    lines = [
        f"# Validation-locked {candidate_label} test evaluation",
        "",
        "All architecture and decoder choices were frozen on validation before this",
        "single test pass. Values are mean +/- 95% CI half-width over seeds 42--51;",
        "Deterministic zero-shot configurations are reported with n=1. Clustering",
        "headline values use all cells, matching the existing local baseline report.",
        "",
        "| Graph | Method | Cell type | Metadata-3 | Zero-shot test ARI | Clustering all ARI |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for benchmark in ARTIFACTS:
        current = summaries[benchmark]["results"]
        lines.append(
            f"| {benchmark} | {candidate_label} | {fmt(current['cell_type_accuracy'])} | "
            f"{fmt(current['metadata_average_3_tasks'])} | "
            f"{fmt(current['zero_shot_test_ari'])} | "
            f"{fmt(current['clustering_all_ari'])} |"
        )
        for method in baseline_methods:
            source = baseline[benchmark][method]
            lines.append(
                f"| {benchmark} | {method} | {fmt(source['cell_type_accuracy'])} | "
                f"{fmt(source['metadata_average_3_tasks'])} | "
                f"{fmt(source['zero_shot_test_ari'])} | "
                f"{fmt(source['clustering_all_ari'])} |"
            )
        benchmark_comparison: dict[str, Any] = {}
        for metric in HEADLINE_METRICS:
            candidate = float(current[metric]["mean"])
            means = {
                method: float(baseline[benchmark][method][metric]["mean"])
                for method in baseline_methods
            }
            best_method = max(means, key=means.get)
            benchmark_comparison[metric] = {
                "candidate": candidate,
                "best_baseline_method": best_method,
                "best_baseline": means[best_method],
                "delta": candidate - means[best_method],
                "candidate_mean_leads": bool(candidate > means[best_method]),
            }
            if not (
                metric == "zero_shot_test_ari"
                and (benchmark == "graph1" or args.variant == "dogma_only_tuned")
            ):
                benchmark_comparison[metric]["paired_seed_difference"] = (
                    paired_difference(
                        candidate_seed_metric(args.output_dir, benchmark, metric),
                        baseline_seed_metric(args, benchmark, best_method, metric),
                    )
                )
            else:
                benchmark_comparison[metric]["paired_seed_difference"] = None
        comparisons[benchmark] = benchmark_comparison
    lines.extend(
        [
            "",
            "## Mean comparison against strongest local baseline",
            "",
            f"| Graph | Metric | {candidate_label} | Best baseline | Delta | Mean lead |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    labels = {
        "cell_type_accuracy": "Cell type",
        "metadata_average_3_tasks": "Metadata-3",
        "zero_shot_test_ari": "Zero-shot test ARI",
        "clustering_all_ari": "Clustering all ARI",
    }
    for benchmark, values in comparisons.items():
        for metric in HEADLINE_METRICS:
            item = values[metric]
            lines.append(
                f"| {benchmark} | {labels[metric]} | {item['candidate']:.4f} | "
                f"{item['best_baseline_method']} {item['best_baseline']:.4f} | "
                f"{item['delta']:+.4f} | {'yes' if item['candidate_mean_leads'] else 'no'} |"
            )
    lines.extend(
        [
            "",
            "## Paired-seed stability against the strongest baseline",
            "",
            "| Graph | Metric | Paired delta | Wins/ties/losses | Minimum seed delta |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for benchmark, values in comparisons.items():
        for metric in HEADLINE_METRICS:
            paired = values[metric]["paired_seed_difference"]
            if paired is None:
                lines.append(
                    f"| {benchmark} | {labels[metric]} | unpaired deterministic | n/a | n/a |"
                )
                continue
            lines.append(
                f"| {benchmark} | {labels[metric]} | "
                f"{paired['mean']:+.4f} +/- {paired['ci95']:.4f} | "
                f"{paired['wins']}/{paired['ties']}/{paired['losses']} | "
                f"{paired['minimum']:+.4f} |"
            )
    lines.extend(
        [
            "",
            "SATURN-pretrain is the label-free embedding saved before native SATURN metric",
            "learning. Its zero-shot training-cell scope matches each locked DOGMA head; the",
            "label-informed final SATURN embedding is excluded. DOGMA",
            "2,500-trial x 3-seed studies are not yet included. scMoGNN and scPriorGraph",
            "remain published-only references because no exact-sample runnable local result",
            "is available.",
            "",
        ]
    )
    output = {
        "protocol": {
            "variant": args.variant,
            "selection_split": "validation",
            "evaluation_split": "test",
            "test_labels_used_for_selection": False,
            "seeds": args.seeds,
        },
        "benchmarks": summaries,
        "comparison_to_local_baselines": comparisons,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(comparisons, indent=2, sort_keys=True), flush=True)


def main() -> None:
    args = parse_args()
    if args.aggregate_only:
        aggregate(args)
    else:
        evaluate_benchmark(args)


if __name__ == "__main__":
    main()
