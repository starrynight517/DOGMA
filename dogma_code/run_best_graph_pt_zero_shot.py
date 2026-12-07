#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


SCRIPT_PATH = Path(__file__).resolve()
DOGMA_CODE_DIR = SCRIPT_PATH.parent
GRAPH2_CODE_DIR = DOGMA_CODE_DIR / "graph2"
for path in (DOGMA_CODE_DIR, GRAPH2_CODE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from classification_ontology_edges import (  # noqa: E402
    build_split_safe_ontology_edge_index,
    load_ontology_graph_for_graph,
)
from fixed_optuna_protocol import load_fixed_optuna_protocol  # noqa: E402
from zero_shot_cell_prediction import TrueZeroShotPredictor  # noqa: E402


FIXED_RANDOM_SEED = 42


class FixedMetadataZeroShotPredictor(TrueZeroShotPredictor):
    def __init__(self, metadata: dict[str, list[Any]]):
        self._fixed_metadata = metadata
        super().__init__(data_dir=str(DOGMA_CODE_DIR.parent))

    def load_metadata(self):
        self.cell_metadata = self._fixed_metadata
        self.analyze_labels()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ten-seed strict zero-shot evaluation for selected DOGMA graphs"
    )
    parser.add_argument("--graph-pts", nargs="+", type=Path, required=True)
    parser.add_argument("--fixed-artifacts", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-types", nargs="+", choices=["GCN", "GAT"], default=["GCN", "GAT"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--num-seeds", type=int, default=10)
    parser.add_argument(
        "--evaluation-split",
        choices=["validation", "test", "all"],
        default="test",
        help="Subset of zero-shot unseen cells used for the final report.",
    )
    return parser.parse_args()


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def artifact_map(paths: list[Path]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in paths:
        with (path / "manifest.json").open("r", encoding="utf-8") as handle:
            benchmark = str(json.load(handle)["benchmark"])
        if benchmark in result:
            raise ValueError(f"Duplicate fixed artifact for {benchmark}")
        result[benchmark] = path
    return result


def graph_name(graph, graph_pt: Path) -> str:
    name = str(getattr(graph, "graph_name", ""))
    if name in {"graph1", "graph2", "graph3"}:
        return name
    for parent in graph_pt.parents:
        if parent.name in {"graph1", "graph2", "graph3"}:
            return parent.name
    raise ValueError(f"Cannot infer benchmark for {graph_pt}")


def summarize(rows: pd.DataFrame) -> list[dict[str, Any]]:
    result = []
    for (benchmark, model_type), frame in rows.groupby(["benchmark", "model_type"], sort=True):
        item: dict[str, Any] = {
            "benchmark": benchmark,
            "model_type": model_type,
            "n_seeds": int(len(frame)),
        }
        for metric in ("ari", "ami", "nmi"):
            values = frame[metric].to_numpy(dtype=float)
            std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            item[f"{metric}_mean"] = float(values.mean())
            item[f"{metric}_std"] = std
            item[f"{metric}_ci95"] = float(1.96 * std / np.sqrt(len(values))) if len(values) else 0.0
        result.append(item)
    return result


def main() -> None:
    args = parse_args()
    artifacts = artifact_map(args.fixed_artifacts)
    seeds = [FIXED_RANDOM_SEED + offset for offset in range(args.num_seeds)]
    rows: list[dict[str, Any]] = []

    for graph_pt in args.graph_pts:
        graph = torch.load(graph_pt, map_location="cpu", weights_only=False)
        benchmark = graph_name(graph, graph_pt)
        if benchmark not in artifacts:
            raise KeyError(f"No fixed artifact supplied for {benchmark}")
        protocol = load_fixed_optuna_protocol(graph.obs, artifacts[benchmark])
        metadata = {column: graph.obs[column].tolist() for column in graph.obs.columns}
        predictor = FixedMetadataZeroShotPredictor(metadata)
        split_info = protocol.make_zero_shot_split(
            graph.obs["cell_type_ontology_term_id"].astype(str).tolist(),
            evaluation_split=args.evaluation_split,
        )
        ontology = load_ontology_graph_for_graph(graph, graph_pt)
        edge_index, guard = build_split_safe_ontology_edge_index(
            graph,
            protocol.ontology_reference_indices,
            ontology,
        )
        graph.edge_index = edge_index
        print(
            f"[{benchmark}] nodes={graph.num_nodes} features={graph.x.shape[1]} "
            f"edges={edge_index.shape[1]} reference_labels={len(protocol.ontology_reference_indices)} "
            f"removed_ontology={guard['removed_directed_edges']} "
            f"evaluation_split={args.evaluation_split} unseen_cells={len(split_info['unseen_indices'])}",
            flush=True,
        )
        for model_type in args.model_types:
            for seed in seeds:
                set_global_seed(seed)
                metrics = predictor.train_and_evaluate_metrics(
                    graph,
                    split_info,
                    model_type,
                    epochs=args.epochs,
                    verbose=False,
                )
                row = {
                    "benchmark": benchmark,
                    "graph_pt": str(graph_pt.resolve()),
                    "artifact": str(artifacts[benchmark].resolve()),
                    "model_type": model_type,
                    "seed": seed,
                    **{key: value for key, value in metrics.items() if isinstance(value, (int, float))},
                }
                rows.append(row)
                print(
                    f"  model={model_type} seed={seed} ARI={float(metrics['ari']):.4f} "
                    f"AMI={float(metrics['ami']):.4f}",
                    flush=True,
                )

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
