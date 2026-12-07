#!/usr/bin/env python3
"""Report row-level progress for PCA100+GO200 robustness evaluations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from run_dogma_comprehensive_ablation_prior_robustness import (
    DEFAULT_EDGE_MODE,
    experiment_matrix,
)


TRACKS = {"baseline", "evidence_robustness", "prior_robustness"}
DEFAULT_MASKS = (2401, 3401, 4401, 5401, 6401, 7401)
MODEL_SEEDS = tuple(range(42, 52))
SUPERVISED_TASKS = ("cell_type", "development_stage", "sex", "tissue")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--masks", nargs="+", type=int, default=list(DEFAULT_MASKS))
    return parser.parse_args()


def _rows(path: Path) -> int:
    if not path.is_file():
        return 0
    return int(len(pd.read_csv(path)))


def main() -> None:
    args = parse_args()
    selected = [row for row in experiment_matrix() if row["track"] in TRACKS]
    clustering = [
        row
        for row in selected
        if row["affects_graph"]
        and row["feature_view"] == "full"
        and row["edge_mode"] == DEFAULT_EDGE_MODE
    ]
    expected = {
        "clustering": len(clustering) * len(MODEL_SEEDS),
        "zero_shot": len(selected) * len(MODEL_SEEDS),
        "supervised": (
            len(selected) * len(MODEL_SEEDS) * len(SUPERVISED_TASKS)
        ),
    }
    output: dict[str, object] = {"expected_per_mask": expected, "masks": {}}
    totals = {task: 0 for task in expected}
    for mask in args.masks:
        results = args.root / f"mask_{mask}" / "results"
        observed = {
            task: _rows(results / task / "raw_metrics.csv") for task in expected
        }
        for task, count in observed.items():
            totals[task] += count
        output["masks"][str(mask)] = {
            task: {
                "rows": observed[task],
                "expected": expected[task],
                "fraction": observed[task] / expected[task],
            }
            for task in expected
        }
    output["totals"] = {
        task: {
            "rows": totals[task],
            "expected": expected[task] * len(args.masks),
            "fraction": totals[task] / (expected[task] * len(args.masks)),
        }
        for task in expected
    }
    output["complete"] = all(
        totals[task] == expected[task] * len(args.masks) for task in expected
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
