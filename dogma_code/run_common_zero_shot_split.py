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

from dogma.downstream.evaluation import (  # noqa: E402
    GraphInputs,
    _feature_matrix,
    _fit_zero_shot,
    _graph_inputs,
)
from dogma.freeze.artifact import FrozenTransportGraph  # noqa: E402
from fixed_optuna_protocol import load_fixed_optuna_protocol  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Common GCN/GATv2 zero-shot evaluator for MNN, DOGMA, and selected derived graphs"
    )
    parser.add_argument("--artifacts", nargs="+", type=Path, required=True)
    parser.add_argument("--dogma-graph-pts", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--evaluation-split", choices=["validation", "test", "all"], default="test")
    parser.add_argument(
        "--methods", nargs="+", choices=["mnn", "dogma", "dogma"], default=["mnn", "dogma", "dogma"]
    )
    parser.add_argument("--model-types", nargs="+", choices=["gcn", "gatv2"], default=["gcn", "gatv2"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 52)))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--cross-relation-scale", type=float, default=1.0)
    parser.add_argument("--bridge-relation-scale", type=float, default=1.0)
    return parser.parse_args()


def benchmark_from_graph(graph: Any, path: Path) -> str:
    name = str(getattr(graph, "graph_name", ""))
    if name in {"graph1", "graph2", "graph3"}:
        return name
    for parent in path.parents:
        if parent.name in {"graph1", "graph2", "graph3"}:
            return parent.name
    raise ValueError(f"Cannot infer benchmark for {path}")


def summarize(frame: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for (benchmark, method, model_type), group in frame.groupby(
        ["benchmark", "method", "model_type"], sort=True
    ):
        item: dict[str, Any] = {
            "benchmark": benchmark,
            "method": method,
            "model_type": model_type,
            "n_seeds": int(len(group)),
        }
        for metric in ("ari", "ami"):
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
    artifacts: dict[str, FrozenTransportGraph] = {}
    artifact_paths: dict[str, Path] = {}
    for path in args.artifacts:
        artifact = FrozenTransportGraph.load(path, verify_hashes=False)
        benchmark = str(artifact.manifest["benchmark"])
        artifacts[benchmark] = artifact
        artifact_paths[benchmark] = path

    dogma_graphs: dict[str, tuple[Any, Path]] = {}
    for path in args.dogma_graph_pts:
        graph = torch.load(path, map_location="cpu", weights_only=False)
        dogma_graphs[benchmark_from_graph(graph, path)] = (graph, path)
    if set(artifacts) != set(dogma_graphs):
        raise ValueError(
            f"Artifact/DOGMA benchmark mismatch: artifacts={sorted(artifacts)}, "
            f"dogma={sorted(dogma_graphs)}"
        )

    rows: list[dict[str, Any]] = []
    for benchmark in sorted(artifacts):
        artifact = artifacts[benchmark]
        dogma_graph, dogma_path = dogma_graphs[benchmark]
        protocol = load_fixed_optuna_protocol(dogma_graph.obs, artifact_paths[benchmark])
        artifact_eval = (
            np.arange(len(artifact.nodes), dtype=np.int64)
            if args.evaluation_split == "all"
            else np.flatnonzero(
                artifact.nodes["paper_split"].astype(str).to_numpy() == args.evaluation_split
            )
        )
        dogma_eval = protocol.indices_for_split(args.evaluation_split)

        artifact_features = torch.as_tensor(
            _feature_matrix(artifact.nodes), dtype=torch.float32, device=device
        )
        dogma_features_np = StandardScaler().fit_transform(
            dogma_graph.x.detach().cpu().numpy().astype(np.float32)
        ).astype(np.float32)
        dogma_features = torch.as_tensor(dogma_features_np, dtype=torch.float32, device=device)
        dogma_edge_index = dogma_graph.edge_index.detach().cpu().long()
        dogma_inputs = GraphInputs(
            name="dogma",
            edge_index=dogma_edge_index.to(device),
            edge_weight=torch.ones(dogma_edge_index.shape[1], dtype=torch.float32, device=device),
        )
        artifact_inputs = {
            "mnn": _graph_inputs(artifact, "mnn", device),
            "dogma": _graph_inputs(
                artifact,
                "dogma",
                device,
                cross_relation_scale=args.cross_relation_scale,
                bridge_relation_scale=args.bridge_relation_scale,
            ),
        }
        labels_by_method = {
            "mnn": artifact.nodes["cell_type"].astype(str).to_numpy(),
            "dogma": artifact.nodes["cell_type"].astype(str).to_numpy(),
            "dogma": dogma_graph.obs["cell_type"].astype(str).to_numpy(),
        }
        features_by_method = {
            "mnn": artifact_features,
            "dogma": artifact_features,
            "dogma": dogma_features,
        }
        inputs_by_method = {**artifact_inputs, "dogma": dogma_inputs}
        eval_by_method = {"mnn": artifact_eval, "dogma": artifact_eval, "dogma": dogma_eval}

        for method in args.methods:
            for model_type in args.model_types:
                for seed in args.seeds:
                    metrics = _fit_zero_shot(
                        features_by_method[method],
                        inputs_by_method[method],
                        labels_by_method[method],
                        tuple(artifact.manifest["seen_classes"]),
                        tuple(artifact.manifest["unseen_classes"]),
                        seed,
                        args.epochs,
                        model_type=model_type,
                        learning_rate=args.learning_rate,
                        evaluation_indices=eval_by_method[method],
                    )
                    rows.append(
                        {
                            "benchmark": benchmark,
                            "method": method,
                            "model_type": model_type,
                            "seed": seed,
                            "evaluation_split": args.evaluation_split,
                            "dogma_graph_pt": str(dogma_path.resolve()),
                            **metrics,
                        }
                    )
                    print(
                        f"[{benchmark}] {method}/{model_type} seed={seed} "
                        f"ARI={float(metrics['ari']):.4f}",
                        flush=True,
                    )

        del artifact_features, dogma_features, artifact_inputs, dogma_inputs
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
