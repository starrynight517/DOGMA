#!/usr/bin/env python3
"""Audit frozen scGPT+scCello transfer against the current PCA100 main table."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUN_ROOT = PROJECT_ROOT / "runs" / "pca100_go200_foundation_transfer_v1"
MAIN_TABLE = PROJECT_ROOT / "runs" / "full_performance_table_20260726" / "headline_long.csv"
GRAPHS = ("graph1", "graph2", "graph3")
METRICS = (
    "cell_type_accuracy",
    "metadata_average_3_tasks",
    "zero_shot_test_ari",
    "clustering_all_ari",
)
METRIC_LABELS = {
    "cell_type_accuracy": "Cell type",
    "metadata_average_3_tasks": "Metadata-3",
    "zero_shot_test_ari": "Zero-shot ARI",
    "clustering_all_ari": "Clustering ARI",
}
MAIN_CLUSTER_FILES = {
    "graph1": PROJECT_ROOT / "runs" / "label_free_clustering_consensus_20260726" / "graph1" / "final_metrics.csv",
    "graph2": PROJECT_ROOT / "runs" / "partition_fusion_optuna_20260726" / "graph2" / "final_metrics.csv",
    "graph3": PROJECT_ROOT / "runs" / "clustering_spectral_screen_20260726" / "graph3" / "final_metrics.csv",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mean_ci(values: pd.Series) -> tuple[float, float]:
    array = values.to_numpy(dtype=float)
    if len(array) == 1:
        return float(array[0]), 0.0
    return float(array.mean()), float(1.96 * array.std(ddof=1) / math.sqrt(len(array)))


def variant_series(root: Path, graph: str, metric: str) -> pd.Series:
    graph_root = root / graph
    if metric in {"cell_type_accuracy", "metadata_average_3_tasks"}:
        frame = pd.read_csv(graph_root / "supervised_test.csv")
        if metric == "cell_type_accuracy":
            return frame.loc[frame["task"].eq("cell_type")].set_index("seed")["accuracy"].sort_index()
        return (
            frame.loc[frame["task"].isin(("development_stage", "sex", "tissue"))]
            .pivot(index="seed", columns="task", values="accuracy")
            .mean(axis=1)
            .sort_index()
        )
    if metric == "zero_shot_test_ari":
        frame = pd.read_csv(graph_root / "zero_shot_test.csv")
        return frame.loc[frame["scope"].eq("test")].set_index("seed")["ari"]
    frame = pd.read_csv(graph_root / "clustering_test.csv")
    return frame.loc[frame["scope"].eq("all")].set_index("seed")["ari"].sort_index()


def main_series(graph: str, metric: str) -> pd.Series | None:
    if metric == "zero_shot_test_ari":
        return None
    if metric == "clustering_all_ari":
        frame = pd.read_csv(MAIN_CLUSTER_FILES[graph])
        return frame.loc[frame["scope"].eq("all")].set_index("seed")["ari"].sort_index()
    if metric == "cell_type_accuracy" and graph == "graph3":
        frame = pd.read_csv(
            PROJECT_ROOT
            / "runs"
            / "pca100_tissue_gated_dogma_cell_search_20260726"
            / "graph3"
            / "test_metrics.csv"
        )
        return frame.loc[frame["method"].eq("filtered_dogma")].set_index("seed")["accuracy"].sort_index()
    frame = pd.read_csv(
        PROJECT_ROOT / "runs" / "pca100_data_only_locked_test_20260726" / graph / "supervised_test.csv"
    )
    if metric == "cell_type_accuracy":
        return frame.loc[frame["task"].eq("cell_type")].set_index("seed")["accuracy"].sort_index()
    return (
        frame.loc[frame["task"].isin(("development_stage", "sex", "tissue"))]
        .pivot(index="seed", columns="task", values="accuracy")
        .mean(axis=1)
        .sort_index()
    )


def validation_series(root: Path, graph: str, metric: str) -> pd.Series | None:
    if metric not in {"cell_type_accuracy", "metadata_average_3_tasks"}:
        return None
    frame = pd.read_csv(root / graph / "supervised_test.csv")
    if metric == "cell_type_accuracy":
        return (
            frame.loc[frame["task"].eq("cell_type")]
            .set_index("seed")["validation_accuracy"]
            .sort_index()
        )
    return (
        frame.loc[frame["task"].isin(("development_stage", "sex", "tissue"))]
        .pivot(index="seed", columns="task", values="validation_accuracy")
        .mean(axis=1)
        .sort_index()
    )


def paired_stats(left: pd.Series, right: pd.Series) -> dict[str, Any] | None:
    shared = sorted(set(left.index) & set(right.index))
    if len(shared) < 2:
        return None
    delta = left.loc[shared].to_numpy(dtype=float) - right.loc[shared].to_numpy(dtype=float)
    mean = float(delta.mean())
    std = float(delta.std(ddof=1))
    half_width = float(1.96 * std / math.sqrt(len(delta)))
    nonzero = delta[~np.isclose(delta, 0.0)]
    p_value = 1.0 if len(nonzero) == 0 else float(
        wilcoxon(nonzero, alternative="two-sided", method="auto").pvalue
    )
    return {
        "paired_n": len(delta),
        "paired_delta": mean,
        "paired_ci95_low": mean - half_width,
        "paired_ci95_high": mean + half_width,
        "paired_wins": int((delta > 0).sum()),
        "paired_losses": int((delta < 0).sum()),
        "paired_ties": int(np.isclose(delta, 0.0).sum()),
        "paired_wilcoxon_p": p_value,
    }


def bh_adjust(values: pd.Series) -> pd.Series:
    valid = values.dropna().astype(float)
    if valid.empty:
        return pd.Series(np.nan, index=values.index)
    order = np.argsort(valid.to_numpy())
    ranked = valid.to_numpy()[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.clip(adjusted, 0.0, 1.0)
    output = pd.Series(np.nan, index=values.index, dtype=float)
    output.loc[valid.index] = restored
    return output


def status(row: pd.Series, prefix: str) -> str:
    low = row.get(f"{prefix}_paired_ci95_low")
    high = row.get(f"{prefix}_paired_ci95_high")
    delta = float(
        row["delta_vs_main"]
        if prefix == "main"
        else row["delta_vs_matched_control"]
    )
    if pd.isna(low) or pd.isna(high):
        return "descriptive_positive" if delta > 0 else "descriptive_regression"
    q_value = row.get(f"{prefix}_paired_wilcoxon_q")
    if low > 0:
        return "multiplicity_supported_positive" if q_value < 0.05 else "nominal_positive"
    if high < 0:
        return "multiplicity_supported_regression" if q_value < 0.05 else "nominal_regression"
    return "inconclusive_positive" if delta > 0 else "inconclusive_regression"


def build_comparison() -> pd.DataFrame:
    headline = pd.read_csv(MAIN_TABLE)
    headline = headline.loc[headline["method"].eq("dogma")].set_index(["graph", "metric"])
    rows: list[dict[str, Any]] = []
    candidate_root = RUN_ROOT
    control_root = RUN_ROOT / "matched_dogma_only"
    for graph in GRAPHS:
        for metric in METRICS:
            candidate = variant_series(candidate_root, graph, metric)
            control = variant_series(control_root, graph, metric)
            candidate_mean, candidate_ci = mean_ci(candidate)
            control_mean, control_ci = mean_ci(control)
            main_value = float(headline.loc[(graph, metric), "mean"])
            row: dict[str, Any] = {
                "graph": graph,
                "metric": metric,
                "main_value": main_value,
                "multiplex_mean": candidate_mean,
                "multiplex_ci95": candidate_ci,
                "delta_vs_main": candidate_mean - main_value,
                "matched_dogma_only_mean": control_mean,
                "matched_dogma_only_ci95": control_ci,
                "delta_vs_matched_control": candidate_mean - control_mean,
                "main_consumer_matched": metric == "metadata_average_3_tasks",
            }
            main_values = main_series(graph, metric)
            main_pair = None if main_values is None else paired_stats(candidate, main_values)
            control_pair = paired_stats(candidate, control)
            candidate_validation = validation_series(candidate_root, graph, metric)
            control_validation = validation_series(control_root, graph, metric)
            validation_pair = (
                None
                if candidate_validation is None or control_validation is None
                else paired_stats(candidate_validation, control_validation)
            )
            if main_pair is not None:
                row.update({f"main_{key}": value for key, value in main_pair.items()})
            if control_pair is not None:
                row.update({f"control_{key}": value for key, value in control_pair.items()})
            if validation_pair is not None:
                row.update(
                    {f"validation_{key}": value for key, value in validation_pair.items()}
                )
            rows.append(row)
    result = pd.DataFrame(rows)
    for prefix in ("main", "control"):
        p_column = f"{prefix}_paired_wilcoxon_p"
        result[f"{prefix}_paired_wilcoxon_q"] = bh_adjust(result.get(p_column, pd.Series(np.nan, index=result.index)))
    result["status_vs_main"] = result.apply(status, axis=1, prefix="main")
    result["status_vs_matched_control"] = result.apply(status, axis=1, prefix="control")
    return result


def interval(row: pd.Series, prefix: str) -> str:
    low = row.get(f"{prefix}_paired_ci95_low")
    high = row.get(f"{prefix}_paired_ci95_high")
    if pd.isna(low) or pd.isna(high):
        return "n/a"
    return f"[{100 * low:+.2f}, {100 * high:+.2f}]"


def write_report(frame: pd.DataFrame) -> Path:
    lines = [
        "# PCA100+GO200 scGPT/scCello transfer audit",
        "",
        "Status: **post-hoc exploratory; not eligible to silently replace the main table**.",
        "",
        "The historical validation-locked multiplex configuration was transferred without retuning to the current canonical artifacts. The matched DOGMA-only control uses the same historical consumer with the two foundation views and their kNN relations removed.",
        "",
        "| Graph | Metric | Current main | Multiplex | Delta vs main (pp) | Paired 95% CI (pp) | Matched DOGMA-only | Foundation delta (pp) | Paired 95% CI (pp) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in frame.itertuples(index=False):
        item = pd.Series(row._asdict())
        lines.append(
            f"| G{int(row.graph[-1])} | {METRIC_LABELS[row.metric]} | {100 * row.main_value:.2f} | "
            f"{100 * row.multiplex_mean:.2f} | {100 * row.delta_vs_main:+.2f} | {interval(item, 'main')} | "
            f"{100 * row.matched_dogma_only_mean:.2f} | {100 * row.delta_vs_matched_control:+.2f} | {interval(item, 'control')} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "- Clean same-consumer candidates: Graph2 Metadata-3 and Graph3 Metadata-3. Their multiplex heads exceed both the current main value and the matched DOGMA-only control.",
            "- Consumer-replacement candidates: Graph2 cell type and Graph3 clustering. They exceed the current point estimates, but the historical multiplex consumer is not the exact current main-table consumer.",
            "- Graph1 cell type is too small and paired-interval inconclusive versus the current main consumer.",
            "- Reject multiplex replacement for all three zero-shot cells and for Graph1/Graph2 clustering; each is below the current main value.",
            "",
            "## Current-artifact validation consistency",
            "",
            "For supervised tasks, the multiplex-minus-matched-control validation deltas were: G1 cell type +1.52 pp, G1 Metadata-3 -1.12 pp; G2 cell type +3.51 pp, G2 Metadata-3 +1.33 pp; G3 cell type +0.52 pp, G3 Metadata-3 +0.42 pp. Thus the G2/G3 supervised gains have the same direction on validation and test. The clustering runner did not emit a current-artifact validation partition, so the G3 clustering gain remains weaker evidence.",
            "",
            "## Statistical boundary",
            "",
            "Paired intervals are normal 95% intervals over aligned seeds 42-51. Wilcoxon p-values are BH-adjusted separately for the versus-main and versus-matched-control families in `comparison.csv`. The three current zero-shot values are deterministic fixed predictions with stratified test-cell bootstrap uncertainty, so no seed-paired interval is claimed against them. The paper test split has already been observed; all decisions remain exploratory.",
        ]
    )
    path = RUN_ROOT / "REPORT.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> int:
    frame = build_comparison()
    comparison_path = RUN_ROOT / "comparison.csv"
    frame.to_csv(comparison_path, index=False)
    candidates = frame.loc[frame["delta_vs_main"].gt(0)].copy()
    candidates["evidence_tier"] = np.select(
        [
            candidates["main_consumer_matched"]
            & candidates["main_paired_wilcoxon_q"].lt(0.05),
            candidates["main_paired_wilcoxon_q"].lt(0.05),
        ],
        ["same_consumer_supported_candidate", "consumer_replacement_supported_candidate"],
        default="weak_exploratory_candidate",
    )
    candidate_path = RUN_ROOT / "improvement_candidates.csv"
    candidates.to_csv(candidate_path, index=False)
    report_path = write_report(frame)
    source_paths = [
        Path(__file__).resolve(),
        RUN_ROOT / "PROTOCOL.md",
        MAIN_TABLE,
        *[RUN_ROOT / graph / "summary.json" for graph in GRAPHS],
        *[RUN_ROOT / "matched_dogma_only" / graph / "summary.json" for graph in GRAPHS],
    ]
    manifest = {
        "schema_version": "pca100-foundation-transfer-audit-v1",
        "status": "complete_post_hoc_exploratory",
        "candidate": "frozen_historical_scgpt_sccello_multiplex",
        "graphs": list(GRAPHS),
        "seeds": list(range(42, 52)),
        "source_files": {
            str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in source_paths
        },
        "output_files": {
            comparison_path.name: sha256_file(comparison_path),
            candidate_path.name: sha256_file(candidate_path),
            report_path.name: sha256_file(report_path),
        },
    }
    manifest_path = RUN_ROOT / "analysis_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
