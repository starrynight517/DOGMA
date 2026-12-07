#!/usr/bin/env python3
"""Aggregate completed PCA100+GO200 robustness masks with hierarchical bootstrap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_ROOT = PROJECT_ROOT / "runs" / "pca100_go200_multimask_robustness_v2"
DEFAULT_MASKS = (2401, 3401, 4401, 5401, 6401, 7401)
MODEL_SEEDS = tuple(range(42, 52))
METADATA_TASKS = ("development_stage", "sex", "tissue")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--masks", nargs="+", type=int, default=list(DEFAULT_MASKS))
    parser.add_argument(
        "--neural-masks",
        nargs="+",
        type=int,
        default=[2401],
        help="Masks included for zero-shot and supervised endpoints.",
    )
    parser.add_argument("--bootstrap-repeats", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=260727)
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _atomic_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _validate_mask(
    mask_root: Path,
    stress_seed: int,
    required_tasks: tuple[str, ...],
) -> dict[str, Any]:
    build = _read_json(mask_root / "build_protocol.json")
    protocol = build["protocol"]
    if int(protocol["stress_seed"]) != int(stress_seed):
        raise ValueError(f"Stress-seed mismatch for {mask_root}")
    if protocol.get("support_source") != "frozen_retained":
        raise ValueError(f"Mask does not use frozen-retained support: {mask_root}")
    task_rows: dict[str, int] = {}
    for task in required_tasks:
        task_summary = _read_json(
            mask_root / "results" / task / "summary.json"
        )
        if not task_summary.get("complete"):
            raise ValueError(f"Incomplete {task} matrix: {mask_root}")
        if task_summary["protocol"]["build_protocol_hash"] != build["protocol_hash"]:
            raise ValueError(f"Protocol mismatch for {mask_root}/{task}")
        task_rows[task] = int(task_summary["completed_rows"])
    return {
        "stress_seed": int(stress_seed),
        "build_protocol_hash": build["protocol_hash"],
        "runner_sha256": protocol["runner"]["sha256"],
        "canonical_root": protocol["canonical_root"],
        "matrix_hash": protocol["matrix_hash"],
        "support_source": protocol["support_source"],
        "included_tasks": list(required_tasks),
        "task_rows": task_rows,
    }


def _pair_to_full(
    frame: pd.DataFrame,
    *,
    endpoint: str,
    value_column: str,
    extra_keys: tuple[str, ...] = (),
) -> pd.DataFrame:
    keys = ["mask_seed", "benchmark", *extra_keys, "seed"]
    base = frame.loc[
        frame["condition_id"].eq("full"), keys + [value_column]
    ].rename(columns={value_column: "baseline_value"})
    if base.duplicated(keys).any():
        raise ValueError(f"Duplicate full baselines for {endpoint}")
    paired = frame.merge(base, on=keys, how="left", validate="many_to_one")
    if paired["baseline_value"].isna().any():
        raise ValueError(f"Missing full baselines for {endpoint}")
    paired["endpoint"] = endpoint
    paired["value"] = paired[value_column].astype(float)
    paired["delta"] = paired["value"] - paired["baseline_value"]
    paired["retention"] = paired["value"] / paired["baseline_value"].clip(lower=1e-12)
    columns = [
        "mask_seed",
        "benchmark",
        "condition_id",
        "track",
        "target",
        "mode",
        "level",
        "endpoint",
        "seed",
        "value",
        "baseline_value",
        "delta",
        "retention",
    ]
    return paired.loc[:, columns]


def _metadata_average(supervised: pd.DataFrame) -> pd.DataFrame:
    metadata = supervised.loc[supervised["task"].isin(METADATA_TASKS)].copy()
    supported_metrics = {"accuracy", "macro_f1"}
    observed_metrics = set(metadata["selection_metric"].astype(str))
    if not observed_metrics <= supported_metrics:
        raise ValueError(
            f"Unsupported metadata selection metrics: {sorted(observed_metrics)}"
        )
    metadata["metadata_component_score"] = np.where(
        metadata["selection_metric"].eq("accuracy"),
        metadata["accuracy"],
        metadata["macro_f1"],
    )
    key_columns = [
        "mask_seed",
        "benchmark",
        "condition_id",
        "track",
        "target",
        "mode",
        "level",
        "seed",
    ]
    counts = metadata.groupby(key_columns)["task"].nunique()
    if not (counts == len(METADATA_TASKS)).all():
        raise ValueError("Metadata average lacks one or more component tasks")
    metric_counts = metadata.groupby(key_columns)["selection_metric"].nunique()
    if not (metric_counts == 1).all():
        raise ValueError("Metadata tasks disagree on their locked selection metric")
    return (
        metadata.groupby(
            key_columns + ["selection_metric"], as_index=False
        )["metadata_component_score"]
        .mean()
        .rename(columns={"metadata_component_score": "metadata_score"})
    )


def load_paired(
    root: Path,
    masks: list[int],
    neural_masks: list[int],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    zero_frames: list[pd.DataFrame] = []
    clustering_frames: list[pd.DataFrame] = []
    supervised_frames: list[pd.DataFrame] = []
    manifests: list[dict[str, Any]] = []
    if not set(neural_masks) <= set(masks):
        raise ValueError("neural-masks must be a subset of masks")
    for mask in masks:
        mask_root = root / f"mask_{mask}"
        required_tasks = (
            ("clustering", "zero_shot", "supervised")
            if mask in neural_masks
            else ("clustering",)
        )
        manifests.append(_validate_mask(mask_root, mask, required_tasks))
        clustering = pd.read_csv(
            mask_root / "results" / "clustering" / "raw_metrics.csv"
        )
        clustering.insert(0, "mask_seed", int(mask))
        clustering_frames.append(clustering)
        if mask in neural_masks:
            zero = pd.read_csv(
                mask_root / "results" / "zero_shot" / "raw_metrics.csv"
            )
            supervised = pd.read_csv(
                mask_root / "results" / "supervised" / "raw_metrics.csv"
            )
            zero.insert(0, "mask_seed", int(mask))
            supervised.insert(0, "mask_seed", int(mask))
            zero_frames.append(zero)
            supervised_frames.append(supervised)

    zero = pd.concat(zero_frames, ignore_index=True)
    clustering = pd.concat(clustering_frames, ignore_index=True)
    supervised = pd.concat(supervised_frames, ignore_index=True)
    cell = supervised.loc[supervised["task"].eq("cell_type")].copy()
    metadata = _metadata_average(supervised)
    metadata_task_rows = supervised.loc[
        supervised["task"].isin(METADATA_TASKS)
    ].copy()
    metadata_task_pairs = [
        _pair_to_full(
            task_frame.copy(),
            endpoint=f"{task}_{metric}",
            value_column=str(metric),
        )
        for (task, metric), task_frame in metadata_task_rows.groupby(
            ["task", "selection_metric"], sort=True
        )
    ]
    metadata_pairs = [
        _pair_to_full(
            metadata.loc[metadata["selection_metric"].eq(metric)].copy(),
            endpoint=f"metadata_average_3_tasks_{metric}",
            value_column="metadata_score",
        )
        for metric in sorted(metadata["selection_metric"].unique())
    ]
    paired = pd.concat(
        [
            _pair_to_full(
                zero,
                endpoint="zero_shot_test_ari",
                value_column="ari",
            ),
            _pair_to_full(
                clustering,
                endpoint="clustering_all_ari",
                value_column="ari",
            ),
            _pair_to_full(
                cell,
                endpoint="cell_type_accuracy",
                value_column="accuracy",
            ),
            *metadata_task_pairs,
            *metadata_pairs,
        ],
        ignore_index=True,
    )
    key_columns = [
        "mask_seed",
        "benchmark",
        "condition_id",
        "endpoint",
        "seed",
    ]
    if paired.duplicated(key_columns).any():
        raise ValueError("Paired multimask table has duplicate keys")
    clustering_masks = set(
        paired.loc[
            paired["endpoint"].eq("clustering_all_ari"), "mask_seed"
        ].astype(int)
    )
    if clustering_masks != set(map(int, masks)):
        raise ValueError("Paired clustering table is missing a requested mask")
    neural_observed = set(
        paired.loc[
            paired["endpoint"].ne("clustering_all_ari"), "mask_seed"
        ].astype(int)
    )
    if neural_observed != set(map(int, neural_masks)):
        raise ValueError("Paired neural table is missing a requested mask")
    if set(paired["seed"].astype(int)) != set(MODEL_SEEDS):
        raise ValueError("Paired table is missing a model seed")
    return paired, manifests


def _hierarchical_bootstrap(
    group: pd.DataFrame,
    *,
    repeats: int,
    seed: int,
) -> dict[str, float]:
    masks = np.asarray(sorted(group["mask_seed"].unique()), dtype=int)
    metric_names = ("value", "delta", "retention")
    values_by_mask: list[np.ndarray] = []
    for mask in masks:
        frame = group.loc[group["mask_seed"].eq(mask)].sort_values("seed")
        observed_seeds = tuple(frame["seed"].astype(int))
        if observed_seeds != MODEL_SEEDS:
            raise ValueError(
                "Unbalanced model seeds in hierarchical bootstrap: "
                f"mask={mask}, seeds={observed_seeds}"
            )
        values_by_mask.append(frame.loc[:, metric_names].to_numpy(dtype=float))
    values = np.stack(values_by_mask, axis=0)
    rng = np.random.default_rng(seed)
    statistics = np.empty((repeats, len(metric_names)), dtype=float)
    n_masks, n_seeds, _ = values.shape
    chunk_size = 2_048
    for start in range(0, repeats, chunk_size):
        stop = min(start + chunk_size, repeats)
        draws = stop - start
        mask_positions = rng.integers(0, n_masks, size=(draws, n_masks))
        seed_positions = rng.integers(
            0, n_seeds, size=(draws, n_masks, n_seeds)
        )
        sampled = values[mask_positions[:, :, None], seed_positions, :]
        statistics[start:stop] = sampled.mean(axis=(1, 2))
    result: dict[str, float] = {}
    for metric_index, metric in enumerate(metric_names):
        draws = statistics[:, metric_index]
        result[f"{metric}_ci95_low"] = float(np.quantile(draws, 0.025))
        result[f"{metric}_ci95_high"] = float(np.quantile(draws, 0.975))
    return result


def _mask_level_tests(per_mask_delta: pd.Series) -> dict[str, float]:
    deltas = per_mask_delta.to_numpy(dtype=float)
    nonzero = deltas[~np.isclose(deltas, 0.0)]
    if nonzero.size == 0:
        return {
            "mask_wilcoxon_statistic": 0.0,
            "mask_wilcoxon_p": 1.0,
            "mask_sign_p": 1.0,
        }
    method = "exact" if nonzero.size == deltas.size else "auto"
    signed_rank = wilcoxon(
        deltas,
        alternative="two-sided",
        zero_method="wilcox",
        method=method,
    )
    wins = int((nonzero > 0).sum())
    sign_p = binomtest(wins, n=int(nonzero.size), p=0.5).pvalue
    return {
        "mask_wilcoxon_statistic": float(signed_rank.statistic),
        "mask_wilcoxon_p": float(signed_rank.pvalue),
        "mask_sign_p": float(sign_p),
    }


def _benjamini_hochberg(p_values: pd.Series) -> np.ndarray:
    values = p_values.to_numpy(dtype=float)
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    output = np.empty_like(adjusted)
    output[order] = np.clip(adjusted, 0.0, 1.0)
    return output


def summarize(
    paired: pd.DataFrame, *, repeats: int, bootstrap_seed: int
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_columns = [
        "benchmark",
        "condition_id",
        "track",
        "target",
        "mode",
        "level",
        "endpoint",
    ]
    for offset, (key, group) in enumerate(
        paired.groupby(group_columns, sort=True, dropna=False)
    ):
        per_mask_delta = group.groupby("mask_seed")["delta"].mean()
        bootstrap = _hierarchical_bootstrap(
            group,
            repeats=repeats,
            seed=int(bootstrap_seed + offset),
        )
        mask_tests = _mask_level_tests(per_mask_delta)
        rows.append(
            {
                **dict(zip(group_columns, key, strict=True)),
                "value_mean": float(group["value"].mean()),
                "baseline_mean": float(group["baseline_value"].mean()),
                "delta_mean": float(group["delta"].mean()),
                "retention_mean": float(group["retention"].mean()),
                **bootstrap,
                **mask_tests,
                "mask_delta_std": float(per_mask_delta.std(ddof=1)),
                "mask_wins": int((per_mask_delta > 0).sum()),
                "mask_losses": int((per_mask_delta < 0).sum()),
                "mask_ties": int((per_mask_delta == 0).sum()),
                "n_masks": int(group["mask_seed"].nunique()),
                "n_model_seeds": int(group["seed"].nunique()),
                "observations": int(len(group)),
            }
        )
    result = pd.DataFrame(rows)
    result["mask_wilcoxon_q_global"] = _benjamini_hochberg(
        result["mask_wilcoxon_p"]
    )
    return result


def _fmt_interval(row: pd.Series, prefix: str, digits: int = 4) -> str:
    return (
        f"{row[f'{prefix}_mean']:.{digits}f} "
        f"[{row[f'{prefix}_ci95_low']:.{digits}f}, "
        f"{row[f'{prefix}_ci95_high']:.{digits}f}]"
    )


def write_report(
    root: Path,
    summary: pd.DataFrame,
    paired: pd.DataFrame,
    manifests: list[dict[str, Any]],
) -> Path:
    output = root / "aggregate"
    full_stress = summary.loc[
        summary["mode"].isin(["missing", "permutation", "reverse"])
        & np.isclose(summary["level"].astype(float), 1.0)
    ].copy()
    _atomic_csv(full_stress, output / "full_stress_headline.csv")
    clustering_masks = sum(
        "clustering" in manifest["included_tasks"] for manifest in manifests
    )
    neural_masks = sum(
        "zero_shot" in manifest["included_tasks"] for manifest in manifests
    )
    lines = [
        "# PCA100+GO200 multimask robustness",
        "",
        f"Clustering masks: {clustering_masks}. Neural endpoint masks: {neural_masks}. Model seeds per included mask: {len(MODEL_SEEDS)}.",
        f"Paired endpoint observations: {len(paired)}.",
        "",
        "Clustering intervals are hierarchical bootstraps that resample perturbation masks and then model seeds within masks. Neural intervals use the retained single perturbation mask and resample model seeds only; they do not estimate perturbation-mask uncertainty. Deltas are paired to the exact canonical full condition within graph, endpoint, mask, and model seed.",
        "Wilcoxon and sign tests use the per-mask mean delta, so perturbation masks rather than model seeds are the independent units. The reported q-value is Benjamini-Hochberg adjusted across the complete summary matrix.",
        "",
        "## Full corruption/removal headline",
        "",
        "| Graph | Endpoint | Prior | Stress | Value [95% CI] | Delta [95% CI] | Mask W-L-T | Wilcoxon p | Global BH q |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in full_stress.sort_values(
        ["benchmark", "endpoint", "target", "mode"]
    ).iterrows():
        lines.append(
            f"| {row['benchmark']} | {row['endpoint']} | {row['target']} | "
            f"{row['mode']} | {_fmt_interval(row, 'value')} | "
            f"{_fmt_interval(row, 'delta')} | "
            f"{int(row['mask_wins'])}-{int(row['mask_losses'])}-{int(row['mask_ties'])} | "
            f"{row['mask_wilcoxon_p']:.4g} | "
            f"{row['mask_wilcoxon_q_global']:.4g} |"
        )
    lines.extend(
        [
            "",
            "## Files",
            "",
            "- paired_multimask_metrics.csv",
            "- hierarchical_summary.csv",
            "- full_stress_headline.csv",
            "- aggregate_manifest.json",
            "",
        ]
    )
    report = output / "REPORT.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    paired, manifests = load_paired(
        root,
        list(args.masks),
        list(args.neural_masks),
    )
    summary = summarize(
        paired,
        repeats=int(args.bootstrap_repeats),
        bootstrap_seed=int(args.bootstrap_seed),
    )
    output = root / "aggregate"
    _atomic_csv(paired, output / "paired_multimask_metrics.csv")
    _atomic_csv(summary, output / "hierarchical_summary.csv")
    report = write_report(root, summary, paired, manifests)
    manifest = {
        "complete": True,
        "masks": list(map(int, args.masks)),
        "clustering_masks": list(map(int, args.masks)),
        "neural_masks": list(map(int, args.neural_masks)),
        "model_seeds": list(MODEL_SEEDS),
        "bootstrap_repeats": int(args.bootstrap_repeats),
        "bootstrap_seed": int(args.bootstrap_seed),
        "paired_rows": int(len(paired)),
        "summary_rows": int(len(summary)),
        "source_manifests": manifests,
        "report": str(report.resolve()),
    }
    _atomic_json(manifest, output / "aggregate_manifest.json")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
