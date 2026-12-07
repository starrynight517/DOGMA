#!/usr/bin/env python3
"""Build a matched all-cell clustering comparison and paired bootstrap audit."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


GRAPHS = ("graph1", "graph2", "graph3")
ELIGIBLE = (
    "knn",
    "mnn",
    "scgpt",
    "sccello",
    "saturn_pretrain",
    "scmognn_200",
    "scpriorgraph",
)
ORACLES = ("scmognn_class_logits_only", "saturn_metric_learning")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--bootstrap-repeats", type=int, default=200_000)
    parser.add_argument(
        "--dogma-graph1",
        type=Path,
        default=Path("runs/label_free_clustering_consensus_20260726/graph1/final_metrics.csv"),
    )
    parser.add_argument(
        "--dogma-graph2",
        type=Path,
        default=Path("runs/partition_fusion_optuna_20260726/graph2/final_metrics.csv"),
    )
    parser.add_argument(
        "--dogma-graph3",
        type=Path,
        default=Path("runs/clustering_spectral_screen_20260726/graph3/final_metrics.csv"),
    )
    return parser.parse_args()


def all_scope(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "scope" in frame.columns:
        frame = frame.loc[frame["scope"] == "all"].copy()
    return frame


def append_rows(
    output: list[pd.DataFrame],
    frame: pd.DataFrame,
    method: str | None = None,
    graph_column: str = "benchmark",
) -> None:
    current = frame.copy()
    current["graph"] = current[graph_column].astype(str)
    if method is not None:
        current["method"] = method
    if "seed" not in current:
        current["seed"] = np.nan
    output.append(current[["graph", "method", "seed", "ari", "ami"]])


def load_measurements(args: argparse.Namespace) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for graph, path in zip(
        GRAPHS, (args.dogma_graph1, args.dogma_graph2, args.dogma_graph3)
    ):
        frame = all_scope(path)
        frame["graph"] = graph
        frame["method"] = "dogma_spectral_stability"
        if "seed" not in frame:
            frame["seed"] = np.nan
        rows.append(frame[["graph", "method", "seed", "ari", "ami"]])

    for graph in GRAPHS:
        frame = all_scope(
            Path(f"runs/pca100_statistical_baselines_20260726/{graph}/clustering.csv")
        )
        append_rows(rows, frame)

    foundation = pd.read_csv(
        "../data/datasets_sampled_leiden/baseline_reproduction/evaluation/clustering_runs.csv"
    )
    foundation = foundation.loc[foundation["method"].isin(["scgpt", "sccello", "saturn"])]
    foundation["method"] = foundation["method"].replace(
        {"saturn": "saturn_metric_learning"}
    )
    append_rows(rows, foundation, graph_column="graph")

    saturn = all_scope(Path("runs/saturn_pretrain_locked_scope_10seed/clustering.csv"))
    append_rows(rows, saturn, method="saturn_pretrain")

    scmognn = pd.concat(
        [
            all_scope(
                Path(
                    "runs/scmognn_scpriorgraph_pca100_go200_20260726/"
                    "scmognn_epoch200_10seed/graph1_graph2/clustering.csv"
                )
            ),
            all_scope(
                Path(
                    "runs/scmognn_scpriorgraph_pca100_go200_20260726/"
                    "scmognn_epoch200_10seed/graph3/clustering.csv"
                )
            ),
        ],
        ignore_index=True,
    )
    append_rows(rows, scmognn, method="scmognn_200")

    for graph in GRAPHS:
        frame = all_scope(
            Path(
                f"runs/scmognn_scpriorgraph_pca100_go200_20260726/formal/{graph}/clustering.csv"
            )
        )
        frame = frame.loc[frame["method"] == "scpriorgraph"]
        append_rows(rows, frame, method="scpriorgraph")

    audit = pd.concat(
        [
            all_scope(
                Path("runs/scmognn_clustering_supervision_audit_20260726/graph1_graph2/metrics.csv")
            ),
            all_scope(
                Path("runs/scmognn_clustering_supervision_audit_20260726/graph3/metrics.csv")
            ),
        ],
        ignore_index=True,
    )
    for representation, method in (
        ("class_logits_only", "scmognn_class_logits_only"),
        ("without_class_logits", "scmognn_without_class_logits"),
    ):
        current = audit.loc[audit["representation"] == representation]
        append_rows(rows, current, method=method)
    return pd.concat(rows, ignore_index=True)


def metric(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=float)
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "std": std,
        "ci95": float(1.96 * std / math.sqrt(len(values))),
    }


def paired_bootstrap(
    dogma: pd.DataFrame,
    baseline: pd.DataFrame,
    repeats: int,
    seed: int,
) -> dict[str, object]:
    baseline = baseline.sort_values("seed")
    if len(dogma) == 1 or dogma["seed"].isna().all():
        left = np.repeat(float(dogma["ari"].mean()), len(baseline))
        right = baseline["ari"].to_numpy(dtype=float)
    else:
        paired = dogma.merge(baseline, on="seed", suffixes=("_dogma", "_baseline"))
        left = paired["ari_dogma"].to_numpy(dtype=float)
        right = paired["ari_baseline"].to_numpy(dtype=float)
    delta = left - right
    rng = np.random.default_rng(seed)
    bootstrap = rng.choice(delta, size=(repeats, len(delta)), replace=True).mean(axis=1)
    return {
        "n_pairs": int(len(delta)),
        "mean_delta": float(delta.mean()),
        "wins": int((delta > 0).sum()),
        "ties": int((delta == 0).sum()),
        "losses": int((delta < 0).sum()),
        "ci95": [
            float(np.quantile(bootstrap, 0.025)),
            float(np.quantile(bootstrap, 0.975)),
        ],
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    measurements = load_measurements(args)
    summary_rows = []
    for (graph, method), frame in measurements.groupby(["graph", "method"]):
        ari = metric(frame["ari"].to_numpy())
        ami = metric(frame["ami"].to_numpy())
        summary_rows.append(
            {
                "graph": graph,
                "method": method,
                "n": ari["n"],
                "ari_mean": ari["mean"],
                "ari_ci95": ari["ci95"],
                "ami_mean": ami["mean"],
                "ami_ci95": ami["ci95"],
                "eligible_official_baseline": method in ELIGIBLE,
                "direct_supervision_oracle": method in ORACLES,
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values(
        ["graph", "ari_mean"], ascending=[True, False]
    )
    paired_rows = []
    conclusions: dict[str, object] = {}
    for graph_index, graph in enumerate(GRAPHS):
        current = measurements.loc[measurements["graph"] == graph]
        dogma = current.loc[current["method"] == "dogma_spectral_stability"]
        eligible_summary = summary.loc[
            (summary["graph"] == graph)
            & summary["method"].isin(ELIGIBLE)
        ]
        strongest = eligible_summary.sort_values("ari_mean", ascending=False).iloc[0]
        for method in (*ELIGIBLE, *ORACLES, "scmognn_without_class_logits"):
            baseline = current.loc[current["method"] == method]
            if baseline.empty:
                continue
            result = paired_bootstrap(
                dogma,
                baseline,
                args.bootstrap_repeats,
                seed=42 + graph_index,
            )
            paired_rows.append({"graph": graph, "baseline": method, **result})
        dogma_mean = float(dogma["ari"].mean())
        conclusions[graph] = {
            "dogma_mean": dogma_mean,
            "strongest_eligible_baseline": str(strongest["method"]),
            "strongest_eligible_mean": float(strongest["ari_mean"]),
            "mean_delta": dogma_mean - float(strongest["ari_mean"]),
            "mean_sota_among_eligible": bool(dogma_mean > float(strongest["ari_mean"])),
        }
    paired = pd.DataFrame(paired_rows)
    payload = {
        "protocol": {
            "scope": "all cells",
            "metric": "ARI",
            "bootstrap_repeats": args.bootstrap_repeats,
            "eligible_methods": list(ELIGIBLE),
            "direct_supervision_oracles_reported_separately": list(ORACLES),
        },
        "conclusions": conclusions,
    }
    measurements.to_csv(args.output_dir / "measurements.csv", index=False)
    summary.to_csv(args.output_dir / "method_summary.csv", index=False)
    paired.to_csv(args.output_dir / "paired_bootstrap.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
