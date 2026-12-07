#!/usr/bin/env python3
"""Validation-only screen crossing node views with DOGMA and KNN topologies."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from dogma.data.schema import SplitDefinition
from dogma.downstream.evaluation import (
    GraphInputs,
    _fit_supervised,
    _graph_inputs,
)
from dogma.freeze.artifact import FrozenTransportGraph
from run_foundation_fixed_protocol import aligned_embedding
from run_multiview_architecture_screen import (
    build_graph,
    fit_standardized_views,
    inner_split,
)
from graph_topology_utils import (
    graph_inputs,
    neighbor_frame,
    topology_features,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--knn-k", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument(
        "--features",
        nargs="+",
        choices=(
            "pca",
            "pca_raw",
            "go",
            "pca_go",
            "pca_go_raw",
            "pca_go_dual",
            "foundation_concat",
            "all_concat",
        ),
        default=["pca", "pca_go", "pca_go_dual"],
    )
    parser.add_argument(
        "--graphs",
        nargs="+",
        choices=("dogma", "dogma_symmetric", "knn", "mnn", "dogma_knn", "dogma_mnn"),
        default=["dogma", "knn", "mnn", "dogma_knn", "dogma_mnn"],
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("gcn", "multiview_relation"),
        default=["gcn", "multiview_relation"],
    )
    parser.add_argument("--bridge-scale", type=float, default=0.03)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--view-dropout", type=float, default=0.1)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--core-initial-strength", type=float, default=0.15)
    parser.add_argument("--bridge-initial-strength", type=float, default=0.05)
    parser.add_argument("--local-initial-strength", type=float, default=0.15)
    return parser.parse_args()


def mean_ci(values: pd.Series) -> dict[str, float]:
    array = values.to_numpy(dtype=float)
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return {
        "mean": float(array.mean()),
        "std": std,
        "ci95": float(1.96 * std / math.sqrt(len(array))),
    }


def combine_relations(dogma: GraphInputs, local: GraphInputs, name: str) -> GraphInputs:
    local_type = torch.full(
        (local.edge_index.shape[1],),
        dogma.num_relations,
        dtype=torch.long,
        device=local.edge_index.device,
    )
    return GraphInputs(
        name=name,
        edge_index=torch.cat((dogma.edge_index, local.edge_index), dim=1),
        edge_weight=torch.cat((dogma.edge_weight, local.edge_weight)),
        edge_type=torch.cat((dogma.edge_type, local_type)),
        num_relations=dogma.num_relations + 1,
        relation_names=(*dogma.relation_names, local.name),
    )


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    benchmark = str(artifact.manifest["benchmark"])
    split_values = artifact.nodes["paper_split"].astype(str).to_numpy()
    paper_train = np.flatnonzero(split_values == "train").astype(np.int64)
    outer_validation = np.flatnonzero(split_values == "validation").astype(np.int64)
    labels = artifact.nodes["cell_type"].astype(str).to_numpy()
    pca_go = np.stack(artifact.nodes["latent_mean"].map(np.asarray)).astype(
        np.float32
    )
    slices = artifact.manifest["node_features"]["feature_slices"]
    pca_start, pca_stop = map(int, slices["pca"])
    go_start, go_stop = map(int, slices["go"])
    raw = {
        "pca": pca_go[:, pca_start:pca_stop],
        "go": pca_go[:, go_start:go_stop],
        "pca_go": pca_go,
    }
    needs_foundation = any(
        name in {"foundation_concat", "all_concat"} for name in args.features
    )
    if needs_foundation:
        if args.baseline_root is None:
            raise ValueError("--baseline-root is required for foundation features")
        raw.update(
            {
                "scgpt": aligned_embedding(
                    artifact, args.baseline_root, "scgpt", benchmark
                ),
                "sccello": aligned_embedding(
                    artifact, args.baseline_root, "sccello", benchmark
                ),
            }
        )
    views = fit_standardized_views(raw, paper_train)
    views["pca_raw"] = np.ascontiguousarray(raw["pca"], dtype=np.float32)
    views["pca_go_raw"] = np.ascontiguousarray(raw["pca_go"], dtype=np.float32)
    feature_specs = {
        "pca": ("pca",),
        "pca_raw": ("pca_raw",),
        "go": ("go",),
        "pca_go": ("pca_go",),
        "pca_go_raw": ("pca_go_raw",),
        "pca_go_dual": ("pca", "go"),
        "foundation_concat": ("scgpt", "sccello"),
        "all_concat": ("pca_go", "scgpt", "sccello"),
    }
    dogma_symmetric = _graph_inputs(
        artifact,
        "dogma",
        device,
        edge_mode="symmetric",
        bridge_relation_scale=args.bridge_scale,
    )
    dogma = build_graph(
        artifact,
        views,
        device,
        add_foundation_relations=False,
        foundation_k=args.knn_k,
        foundation_temperature=0.1,
        bridge_scale=args.bridge_scale,
    )
    knn_frame = neighbor_frame(
        artifact, topology_features(artifact), "knn", args.knn_k
    )
    knn = graph_inputs(knn_frame, len(artifact.nodes), device, f"knn_k{args.knn_k}")
    mnn_frame = neighbor_frame(
        artifact, topology_features(artifact), "mnn", args.knn_k
    )
    mnn = graph_inputs(mnn_frame, len(artifact.nodes), device, f"mnn_k{args.knn_k}")
    available_graphs = {
        "dogma": dogma,
        "dogma_symmetric": dogma_symmetric,
        "knn": knn,
        "mnn": mnn,
        "dogma_knn": combine_relations(dogma, knn, f"dogma_knn_k{args.knn_k}"),
        "dogma_mnn": combine_relations(dogma, mnn, f"dogma_mnn_k{args.knn_k}"),
    }
    graphs = {name: available_graphs[name] for name in args.graphs}
    rows: list[dict[str, Any]] = []
    for feature_name, view_names in feature_specs.items():
        if feature_name not in args.features:
            continue
        feature_array = np.concatenate([views[name] for name in view_names], axis=1)
        features = torch.as_tensor(feature_array, dtype=torch.float32, device=device)
        view_dims = tuple(views[name].shape[1] for name in view_names)
        for graph_name, graph in graphs.items():
            for model_type in args.models:
                model_options = (
                    {
                        "view_dims": view_dims,
                        "hidden_dim": args.hidden_dim,
                        "dropout": args.dropout,
                        "view_dropout": args.view_dropout,
                        "initial_relation_strength": [
                            args.local_initial_strength
                            if name.startswith(("knn_", "mnn_"))
                            else args.bridge_initial_strength
                            if name == "dogma_bridge"
                            else args.core_initial_strength
                            for name in graph.relation_names
                        ],
                    }
                    if model_type == "multiview_relation"
                    else None
                )
                for seed in args.seeds:
                    split = inner_split(labels, paper_train, seed)
                    split = SplitDefinition(
                        seed=seed,
                        train_indices=split.train_indices,
                        validation_indices=split.validation_indices,
                        test_indices=outer_validation,
                        protocol=split.protocol,
                    )
                    result = _fit_supervised(
                        features,
                        graph,
                        labels,
                        split,
                        seed,
                        args.epochs,
                        model_type=model_type,
                        loss_name="cross_entropy",
                        selection_metric="accuracy",
                        learning_rate=args.learning_rate,
                        model_options=model_options,
                    )
                    rows.append(
                        {
                            "features": feature_name,
                            "graph": graph_name,
                            "model": model_type,
                            "seed": seed,
                            **result,
                        }
                    )
                    print(
                        f"[{benchmark}] {feature_name}/{graph_name}/{model_type} "
                        f"seed={seed} validation_accuracy={result['accuracy']:.4f}",
                        flush=True,
                    )
    frame = pd.DataFrame(rows)
    summary = {}
    for keys, group in frame.groupby(["features", "graph", "model"], sort=True):
        summary["/".join(keys)] = mean_ci(group["accuracy"])
    output = {
        "benchmark": benchmark,
        "selection_split": "validation",
        "test_labels_used": False,
        "foundation_embeddings_loaded": needs_foundation,
        "configuration": {
            "knn_k": args.knn_k,
            "bridge_scale": args.bridge_scale,
            "learning_rate": args.learning_rate,
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "view_dropout": args.view_dropout,
        },
        "results": summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "validation_seed_metrics.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
