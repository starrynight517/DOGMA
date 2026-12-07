#!/usr/bin/env python3
"""Validation-only scGPT/scCello references for architecture selection."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from dogma.downstream.evaluation import METADATA_TASKS, PAPER_TASKS
from dogma.freeze.artifact import FrozenTransportGraph
from run_foundation_fixed_protocol import (
    METHODS,
    aligned_embedding,
    classification_run,
    clustering_run,
    zero_shot_run,
)
from run_multiview_architecture_screen import inner_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", nargs="+", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--adapter-hidden-dim", type=int, default=128)
    parser.add_argument("--adapter-output-dim", type=int, default=64)
    parser.add_argument("--adapter-dropout", type=float, default=0.2)
    parser.add_argument("--neighbors", type=int, default=15)
    return parser.parse_args()


def mean_ci(values: pd.Series) -> dict[str, float]:
    array = values.to_numpy(dtype=float)
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return {
        "mean": float(array.mean()),
        "std": std,
        "ci95": float(1.96 * std / math.sqrt(len(array))),
    }


def summarize(frame: pd.DataFrame) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for (benchmark, method), rows in frame.groupby(["benchmark", "method"], sort=True):
        item: dict[str, Any] = {}
        supervised = rows.loc[rows["task"].isin(PAPER_TASKS)]
        pivot = supervised.pivot(index="seed", columns="task", values="accuracy")
        item["cell_type_accuracy"] = mean_ci(pivot["cell_type"])
        item["metadata_average_accuracy"] = mean_ci(
            pivot[sorted(METADATA_TASKS)].mean(axis=1)
        )
        item["zero_shot_ari"] = mean_ci(
            rows.loc[rows["task"] == "zero_shot", "ari"]
        )
        item["clustering_ari"] = mean_ci(
            rows.loc[rows["task"] == "clustering", "ari"]
        )
        output[f"{benchmark}/{method}"] = item
    return output


def main() -> None:
    args = parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rows: list[dict[str, Any]] = []
    for artifact_path in args.artifacts:
        artifact = FrozenTransportGraph.load(artifact_path, verify_hashes=False)
        benchmark = str(artifact.manifest["benchmark"])
        split_values = artifact.nodes["paper_split"].astype(str).to_numpy()
        paper_train = np.flatnonzero(split_values == "train").astype(np.int64)
        outer_validation = np.flatnonzero(split_values == "validation").astype(np.int64)
        labels = artifact.nodes["cell_type"].astype(str).to_numpy()
        for method in args.methods:
            features = aligned_embedding(artifact, args.baseline_root, method, benchmark)
            for seed in args.seeds:
                for task in PAPER_TASKS:
                    task_labels = artifact.nodes[task].astype(str).to_numpy()
                    split = inner_split(task_labels, paper_train, seed)
                    metrics = classification_run(
                        features,
                        task_labels,
                        split.train_indices,
                        split.validation_indices,
                        outer_validation,
                        seed,
                        device,
                        args,
                    )
                    rows.append(
                        {
                            "benchmark": benchmark,
                            "method": method,
                            "seed": seed,
                            "task": task,
                            **metrics,
                        }
                    )
                zero = zero_shot_run(
                    features,
                    labels,
                    tuple(artifact.manifest["seen_classes"]),
                    tuple(artifact.manifest["unseen_classes"]),
                    outer_validation,
                    seed,
                    device,
                    args,
                )
                validation_zero = next(item for item in zero if item["scope"] == "test")
                rows.append(
                    {
                        "benchmark": benchmark,
                        "method": method,
                        "seed": seed,
                        "task": "zero_shot",
                        **validation_zero,
                    }
                )
                cluster = clustering_run(
                    features,
                    labels,
                    outer_validation,
                    seed,
                    args.neighbors,
                )
                validation_cluster = next(
                    item for item in cluster if item["scope"] == "test"
                )
                rows.append(
                    {
                        "benchmark": benchmark,
                        "method": method,
                        "seed": seed,
                        "task": "clustering",
                        **validation_cluster,
                    }
                )
                print(f"[{benchmark}] {method} validation seed={seed} complete", flush=True)
    frame = pd.DataFrame(rows)
    summary = {
        "selection_split": "validation",
        "test_labels_used": False,
        "seeds": args.seeds,
        "results": summarize(frame),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "validation_seed_metrics.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
