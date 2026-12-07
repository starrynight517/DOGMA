#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler


SCRIPT_PATH = Path(__file__).resolve()
DOGMA_CODE_DIR = SCRIPT_PATH.parent
if str(DOGMA_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(DOGMA_CODE_DIR))

from dogma.data.schema import SplitDefinition  # noqa: E402
from dogma.downstream.evaluation import (  # noqa: E402
    GraphInputs,
    METADATA_LOSSES,
    METADATA_TASKS,
    PAPER_TASKS,
    _feature_matrix,
    _fit_supervised,
    _fixed_split,
    _graph_inputs,
)
from dogma.freeze.artifact import FrozenTransportGraph  # noqa: E402
from classification_ontology_edges import (  # noqa: E402
    build_split_safe_ontology_edge_index,
    load_ontology_graph_for_graph,
)
from fixed_optuna_protocol import load_fixed_optuna_protocol  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Common supervised evaluator for MNN, DOGMA, and selected derived graphs"
    )
    parser.add_argument("--artifacts", nargs="+", type=Path, required=True)
    parser.add_argument("--dogma-graph-pts", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=["mnn", "dogma", "dogma"], default=["mnn", "dogma", "dogma"])
    parser.add_argument("--model-type", choices=["gcn", "gatv2"], default="gcn")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 52)))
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


def benchmark_from_graph(graph: Any, path: Path) -> str:
    name = str(getattr(graph, "graph_name", ""))
    if name in {"graph1", "graph2", "graph3"}:
        return name
    for parent in path.parents:
        if parent.name in {"graph1", "graph2", "graph3"}:
            return parent.name
    raise ValueError(f"Cannot infer benchmark for {path}")


def protocol_split(protocol: Any) -> SplitDefinition:
    return SplitDefinition(
        seed=42,
        train_indices=protocol.train_indices,
        validation_indices=protocol.validation_indices,
        test_indices=protocol.test_indices,
        protocol="paper_stratified_50_20_30",
    )


def summarize(frame: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for (benchmark, method, task), group in frame.groupby(
        ["benchmark", "method", "task"], sort=True
    ):
        item: dict[str, Any] = {
            "benchmark": benchmark,
            "method": method,
            "task": task,
            "model_type": str(group["model_type"].iloc[0]),
            "n_seeds": int(len(group)),
        }
        for metric in ("accuracy", "macro_f1"):
            values = group[metric].to_numpy(dtype=float)
            std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            item[f"{metric}_mean"] = float(values.mean())
            item[f"{metric}_std"] = std
            item[f"{metric}_ci95"] = float(1.96 * std / np.sqrt(len(values)))
        rows.append(item)
    return rows


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    artifacts: dict[str, tuple[FrozenTransportGraph, Path]] = {}
    for path in args.artifacts:
        artifact = FrozenTransportGraph.load(path, verify_hashes=False)
        artifacts[str(artifact.manifest["benchmark"])] = (artifact, path)

    dogma_graphs: dict[str, tuple[Any, Path]] = {}
    for path in args.dogma_graph_pts:
        graph = torch.load(path, map_location="cpu", weights_only=False)
        dogma_graphs[benchmark_from_graph(graph, path)] = (graph, path)
    if set(artifacts) != set(dogma_graphs):
        raise ValueError("Artifact and DOGMA graph benchmarks do not match")

    rows: list[dict[str, Any]] = []
    for benchmark in sorted(artifacts):
        artifact, artifact_path = artifacts[benchmark]
        dogma_graph, dogma_path = dogma_graphs[benchmark]
        protocol = load_fixed_optuna_protocol(dogma_graph.obs, artifact_path)
        artifact_split = _fixed_split(
            artifact.nodes,
            "paper_split",
            int(artifact.manifest["seed"]),
            str(artifact.manifest["split_protocols"]["paper"]),
        )
        dogma_split = protocol_split(protocol)
        artifact_features = torch.as_tensor(
            _feature_matrix(artifact.nodes), dtype=torch.float32, device=device
        )
        dogma_features = torch.as_tensor(
            StandardScaler().fit_transform(
                dogma_graph.x.detach().cpu().numpy().astype(np.float32)
            ).astype(np.float32),
            dtype=torch.float32,
            device=device,
        )
        dogma_ontology = load_ontology_graph_for_graph(dogma_graph, dogma_path)
        dogma_edge_index_cpu, ontology_guard = build_split_safe_ontology_edge_index(
            dogma_graph,
            protocol.ontology_reference_indices,
            dogma_ontology,
        )
        dogma_edge_index = dogma_edge_index_cpu.to(device)
        print(
            f"[{benchmark}] DOGMA split-safe edges={dogma_edge_index.shape[1]} "
            f"removed_ontology={ontology_guard['removed_directed_edges']} "
            f"rebuilt_ontology={ontology_guard['ontology_directed_edges']}",
            flush=True,
        )
        graph_inputs = {
            "mnn": _graph_inputs(artifact, "mnn", device),
            "dogma": _graph_inputs(
                artifact,
                "dogma",
                device,
                cross_relation_scale=args.cross_relation_scale,
                bridge_relation_scale=args.bridge_relation_scale,
            ),
            "dogma": GraphInputs(
                name="dogma",
                edge_index=dogma_edge_index,
                edge_weight=torch.ones(dogma_edge_index.shape[1], dtype=torch.float32, device=device),
            ),
        }
        features = {"mnn": artifact_features, "dogma": artifact_features, "dogma": dogma_features}
        metadata = {"mnn": artifact.nodes, "dogma": artifact.nodes, "dogma": dogma_graph.obs}
        splits = {"mnn": artifact_split, "dogma": artifact_split, "dogma": dogma_split}

        for method in args.methods:
            for seed in args.seeds:
                for task in PAPER_TASKS:
                    is_metadata = task in METADATA_TASKS
                    metrics = _fit_supervised(
                        features[method],
                        graph_inputs[method],
                        metadata[method][task].astype(str).to_numpy(),
                        splits[method],
                        seed,
                        args.epochs,
                        model_type=args.model_type,
                        loss_name=args.metadata_loss if is_metadata else "cross_entropy",
                        selection_metric="macro_f1" if is_metadata else "accuracy",
                        learning_rate=args.learning_rate,
                    )
                    rows.append(
                        {
                            "benchmark": benchmark,
                            "method": method,
                            "task": task,
                            "seed": seed,
                            "dogma_graph_pt": str(dogma_path.resolve()),
                            **metrics,
                        }
                    )
                    print(
                        f"[{benchmark}] {method}/{args.model_type} seed={seed} {task} "
                        f"accuracy={float(metrics['accuracy']):.4f}",
                        flush=True,
                    )

        del artifact_features, dogma_features, graph_inputs
        if device.type == "cuda":
            torch.cuda.empty_cache()

    frame = pd.DataFrame(rows)
    summary = summarize(frame)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "per_seed_metrics.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
