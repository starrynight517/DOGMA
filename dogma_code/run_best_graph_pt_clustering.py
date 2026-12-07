#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score


SCRIPT_PATH = Path(__file__).resolve()
DOGMA_CODE_DIR = SCRIPT_PATH.parent
if str(DOGMA_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(DOGMA_CODE_DIR))

from classification_ontology_edges import (  # noqa: E402
    build_split_safe_ontology_edge_index,
    load_ontology_graph_for_graph,
)
from fixed_optuna_protocol import load_fixed_optuna_protocol  # noqa: E402


FIXED_RANDOM_SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Repeated leakage-safe Leiden evaluation for selected DOGMA graphs"
    )
    parser.add_argument("--graph-pts", nargs="+", type=Path, required=True)
    parser.add_argument("--fixed-artifacts", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--evaluation-split", choices=["validation", "test", "all"], default="test")
    parser.add_argument("--resolution", type=float, default=1.0)
    parser.add_argument("--num-seeds", type=int, default=10)
    return parser.parse_args()


def artifact_map(paths: list[Path]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in paths:
        with (path / "manifest.json").open("r", encoding="utf-8") as handle:
            benchmark = str(json.load(handle)["benchmark"])
        if benchmark in result:
            raise ValueError(f"Duplicate fixed artifact for {benchmark}")
        result[benchmark] = path
    return result


def graph_name(graph: Any, graph_pt: Path) -> str:
    name = str(getattr(graph, "graph_name", ""))
    if name in {"graph1", "graph2", "graph3"}:
        return name
    for parent in graph_pt.parents:
        if parent.name in {"graph1", "graph2", "graph3"}:
            return parent.name
    raise ValueError(f"Cannot infer benchmark for {graph_pt}")


def main() -> None:
    args = parse_args()
    artifacts = artifact_map(args.fixed_artifacts)
    rows: list[dict[str, Any]] = []

    for graph_pt in args.graph_pts:
        graph = torch.load(graph_pt, map_location="cpu", weights_only=False)
        benchmark = graph_name(graph, graph_pt)
        protocol = load_fixed_optuna_protocol(graph.obs, artifacts[benchmark])
        evaluation_indices = protocol.indices_for_split(args.evaluation_split)
        ontology = load_ontology_graph_for_graph(graph, graph_pt)
        edge_index, guard = build_split_safe_ontology_edge_index(
            graph,
            protocol.ontology_reference_indices,
            ontology,
        )

        graph_ig = ig.Graph()
        graph_ig.add_vertices(int(graph.num_nodes))
        graph_ig.add_edges([(int(src), int(dst)) for src, dst in edge_index.t().tolist()])
        true_labels = graph.obs["cell_type_ontology_term_id"].astype(str).to_numpy()

        print(
            f"[{benchmark}] edges={edge_index.shape[1]} "
            f"reference_labels={len(protocol.ontology_reference_indices)} "
            f"evaluation_split={args.evaluation_split} evaluation_cells={len(evaluation_indices)} "
            f"removed_ontology={guard['removed_directed_edges']}",
            flush=True,
        )
        for seed in range(FIXED_RANDOM_SEED, FIXED_RANDOM_SEED + args.num_seeds):
            partition = leidenalg.find_partition(
                graph_ig,
                leidenalg.RBConfigurationVertexPartition,
                resolution_parameter=float(args.resolution),
                seed=seed,
            )
            predicted = np.asarray(partition.membership, dtype=np.int64)[evaluation_indices]
            expected = true_labels[evaluation_indices]
            rows.append(
                {
                    "benchmark": benchmark,
                    "graph_pt": str(graph_pt.resolve()),
                    "evaluation_split": args.evaluation_split,
                    "evaluation_cells": int(len(evaluation_indices)),
                    "resolution": float(args.resolution),
                    "seed": seed,
                    "ari": float(adjusted_rand_score(expected, predicted)),
                    "ami": float(adjusted_mutual_info_score(expected, predicted)),
                    "n_clusters_full_graph": int(len(np.unique(partition.membership))),
                }
            )

    frame = pd.DataFrame(rows)
    summaries: list[dict[str, Any]] = []
    for benchmark, group in frame.groupby("benchmark", sort=True):
        item: dict[str, Any] = {"benchmark": benchmark, "n_seeds": int(len(group))}
        for metric in ("ari", "ami"):
            values = group[metric].to_numpy(dtype=float)
            std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            item[f"{metric}_mean"] = float(values.mean())
            item[f"{metric}_std"] = std
            item[f"{metric}_ci95"] = float(1.96 * std / np.sqrt(len(values)))
        summaries.append(item)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "per_seed_metrics.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summaries, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
