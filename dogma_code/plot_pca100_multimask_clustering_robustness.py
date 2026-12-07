#!/usr/bin/env python3
"""Plot six-mask clustering robustness curves for missing and permuted priors."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AGGREGATE_DIR = (
    PROJECT_ROOT / "runs" / "pca100_go200_multimask_robustness_v2" / "aggregate"
)
EXPECTED_MASKS = (2401, 3401, 4401, 5401, 6401, 7401)
EXPECTED_MODEL_SEEDS = tuple(range(42, 52))
GRAPHS = ("graph1", "graph2", "graph3")
MODES = ("missing", "permutation")
LEVELS = {
    "missing": (0.2, 0.4, 0.6, 0.8, 1.0),
    "permutation": (0.25, 0.5, 0.75, 1.0),
}
ACTIVE_PRIORS = {
    "graph1": ("cross_expression", "evolution", "ontology", "within_expression"),
    "graph2": ("cross_expression", "ontology", "within_expression"),
    "graph3": (
        "cross_expression",
        "evolution",
        "ontology",
        "pseudotime",
        "within_expression",
    ),
}
PRIOR_LABELS = {
    "cross_expression": "Cross-expression",
    "evolution": "Evolution",
    "ontology": "Ontology",
    "pseudotime": "Pseudotime",
    "within_expression": "Within-expression",
}
PRIOR_STYLES = {
    "cross_expression": {"color": "#4E79A7", "marker": "o"},
    "evolution": {"color": "#B07AA1", "marker": "s"},
    "ontology": {"color": "#E15759", "marker": "D"},
    "pseudotime": {"color": "#F28E2B", "marker": "P"},
    "within_expression": {"color": "#59A14F", "marker": "^"},
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate-dir", type=Path, default=DEFAULT_AGGREGATE_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Defaults to --aggregate-dir.",
    )
    parser.add_argument(
        "--noninferiority-delta",
        type=float,
        default=0.03,
        help="Illustrative absolute ARI margin; this is not a preregistered value.",
    )
    parser.add_argument("--dpi", type=int, default=240)
    args = parser.parse_args(argv)
    if args.noninferiority_delta <= 0:
        parser.error("--noninferiority-delta must be positive")
    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_columns(frame: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def load_and_validate(
    aggregate_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    raw_path = aggregate_dir / "paired_multimask_metrics.csv"
    summary_path = aggregate_dir / "hierarchical_summary.csv"
    raw = pd.read_csv(raw_path)
    summary = pd.read_csv(summary_path)
    _require_columns(
        raw,
        {
            "mask_seed",
            "benchmark",
            "condition_id",
            "target",
            "mode",
            "level",
            "endpoint",
            "seed",
            "delta",
        },
        raw_path.name,
    )
    _require_columns(
        summary,
        {
            "benchmark",
            "condition_id",
            "target",
            "mode",
            "level",
            "endpoint",
            "baseline_mean",
            "delta_mean",
            "delta_ci95_low",
            "delta_ci95_high",
            "n_masks",
            "n_model_seeds",
        },
        summary_path.name,
    )

    raw = raw.loc[raw["endpoint"].eq("clustering_all_ari")].copy()
    summary = summary.loc[summary["endpoint"].eq("clustering_all_ari")].copy()
    raw["mask_seed"] = raw["mask_seed"].astype(int)
    raw["seed"] = raw["seed"].astype(int)

    if tuple(sorted(raw["mask_seed"].unique())) != EXPECTED_MASKS:
        raise ValueError("Clustering rows do not contain the expected six masks")
    if tuple(sorted(raw["seed"].unique())) != EXPECTED_MODEL_SEEDS:
        raise ValueError("Clustering rows do not contain the expected ten model seeds")
    duplicate_keys = raw.duplicated(
        ["mask_seed", "benchmark", "condition_id", "seed"], keep=False
    )
    if duplicate_keys.any():
        raise ValueError(f"Raw clustering rows contain {int(duplicate_keys.sum())} duplicate keys")

    expected_pairs = {
        (graph, prior, mode, level)
        for graph in GRAPHS
        for prior in ACTIVE_PRIORS[graph]
        for mode in MODES
        for level in LEVELS[mode]
    }
    observed_pairs = set(
        summary.loc[summary["mode"].isin(MODES), ["benchmark", "target", "mode", "level"]]
        .itertuples(index=False, name=None)
    )
    if observed_pairs != expected_pairs:
        missing = sorted(expected_pairs - observed_pairs)
        extra = sorted(observed_pairs - expected_pairs)
        raise ValueError(f"Unexpected clustering curve matrix; missing={missing}, extra={extra}")

    curve_summary = summary.loc[summary["mode"].isin(MODES)].copy()
    if not curve_summary["n_masks"].eq(len(EXPECTED_MASKS)).all():
        raise ValueError("Not every summary curve point contains six masks")
    if not curve_summary["n_model_seeds"].eq(len(EXPECTED_MODEL_SEEDS)).all():
        raise ValueError("Not every summary curve point contains ten model seeds")

    raw_curve = raw.loc[raw["mode"].isin(MODES)].copy()
    counts = raw_curve.groupby(
        ["mask_seed", "benchmark", "target", "mode", "level"], sort=False
    )["seed"].nunique()
    if not counts.eq(len(EXPECTED_MODEL_SEEDS)).all():
        raise ValueError("At least one mask/curve point lacks ten model seeds")

    raw_means = raw_curve.groupby(
        ["benchmark", "target", "mode", "level"], sort=False
    )["delta"].mean()
    summary_means = curve_summary.set_index(
        ["benchmark", "target", "mode", "level"]
    )["delta_mean"]
    max_error = float((raw_means.sort_index() - summary_means.sort_index()).abs().max())
    if max_error > 1e-12:
        raise ValueError(f"Raw and hierarchical point estimates disagree by {max_error}")

    baselines = (
        summary.loc[summary["condition_id"].eq("full")]
        .set_index("benchmark")["baseline_mean"]
        .astype(float)
        .to_dict()
    )
    if set(baselines) != set(GRAPHS):
        raise ValueError("Missing a full clustering baseline for at least one graph")
    return raw_curve, curve_summary, baselines


def _curve_x(levels: pd.Series) -> list[float]:
    return [0.0, *(100.0 * levels.astype(float)).tolist()]


def plot_curves(
    raw: pd.DataFrame,
    summary: pd.DataFrame,
    baselines: dict[str, float],
    path: Path,
    *,
    delta: float,
    dpi: int,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titleweight": "semibold",
            "axes.labelcolor": "#263238",
            "xtick.color": "#455A64",
            "ytick.color": "#455A64",
        }
    )
    fig, axes = plt.subplots(3, 2, figsize=(13.8, 10.2), sharey=True)
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.105, top=0.825, hspace=0.25, wspace=0.10)
    y_min, y_max = -0.09, 0.02

    for row_index, graph in enumerate(GRAPHS):
        for column_index, mode in enumerate(MODES):
            ax = axes[row_index, column_index]
            ax.axhspan(y_min, -delta, color="#C84C5A", alpha=0.055, zorder=0)
            ax.axhline(0.0, color="#30363D", linewidth=1.15, zorder=1)
            ax.axhline(
                -delta,
                color="#B23A48",
                linewidth=1.2,
                linestyle=(0, (5, 3)),
                zorder=1,
            )

            for prior in ACTIVE_PRIORS[graph]:
                style = PRIOR_STYLES[prior]
                raw_prior = raw.loc[
                    raw["benchmark"].eq(graph)
                    & raw["target"].eq(prior)
                    & raw["mode"].eq(mode)
                ]
                mask_means = (
                    raw_prior.groupby(["mask_seed", "level"], as_index=False)["delta"]
                    .mean()
                    .sort_values(["mask_seed", "level"])
                )
                for _mask, mask_frame in mask_means.groupby("mask_seed", sort=True):
                    ax.plot(
                        _curve_x(mask_frame["level"]),
                        [0.0, *mask_frame["delta"].astype(float).tolist()],
                        color=style["color"],
                        linewidth=0.75,
                        alpha=0.18,
                        zorder=2,
                    )

                aggregate = summary.loc[
                    summary["benchmark"].eq(graph)
                    & summary["target"].eq(prior)
                    & summary["mode"].eq(mode)
                ].sort_values("level")
                x = _curve_x(aggregate["level"])
                mean = [0.0, *aggregate["delta_mean"].astype(float).tolist()]
                low = [0.0, *aggregate["delta_ci95_low"].astype(float).tolist()]
                high = [0.0, *aggregate["delta_ci95_high"].astype(float).tolist()]
                ax.fill_between(x, low, high, color=style["color"], alpha=0.13, linewidth=0, zorder=3)
                ax.plot(
                    x,
                    mean,
                    color=style["color"],
                    marker=style["marker"],
                    markersize=4.8,
                    markeredgecolor="white",
                    markeredgewidth=0.65,
                    linewidth=2.25,
                    zorder=4,
                )

            ticks = [0, 20, 40, 60, 80, 100] if mode == "missing" else [0, 25, 50, 75, 100]
            ax.set_xlim(-2, 102)
            ax.set_ylim(y_min, y_max)
            ax.set_xticks(ticks)
            ax.set_yticks([-0.09, -0.06, -0.03, 0.0, 0.02])
            ax.grid(axis="y", color="#CFD8DC", linestyle=":", linewidth=0.8, zorder=0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#90A4AE")
            ax.spines["bottom"].set_color("#90A4AE")
            ax.tick_params(labelsize=9.4)
            if row_index == 0:
                title = "Prior missingness" if mode == "missing" else "Prior permutation"
                ax.set_title(title, fontsize=13, pad=9)
            if column_index == 0:
                ax.set_ylabel("Paired $\\Delta$ARI", fontsize=10.8, labelpad=10)
                ax.text(
                    0.018,
                    0.925,
                    f"Graph {row_index + 1}  |  baseline ARI {baselines[graph]:.3f}",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=10.1,
                    fontweight="semibold",
                    color="#37474F",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 2.2},
                    zorder=6,
                )
            if row_index == len(GRAPHS) - 1:
                ax.set_xlabel("Corruption severity (%)", fontsize=10.8, labelpad=7)

    prior_order = ("cross_expression", "evolution", "ontology", "pseudotime", "within_expression")
    prior_handles = [
        Line2D(
            [0],
            [0],
            color=PRIOR_STYLES[prior]["color"],
            marker=PRIOR_STYLES[prior]["marker"],
            markeredgecolor="white",
            linewidth=2.25,
            markersize=6,
            label=PRIOR_LABELS[prior],
        )
        for prior in prior_order
    ]
    fig.legend(
        handles=prior_handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.895),
        ncol=5,
        frameon=False,
        fontsize=10.2,
        handlelength=2.2,
        columnspacing=1.45,
    )
    fig.suptitle(
        "Prior-corruption sensitivity of DOGMA clustering",
        fontsize=17,
        fontweight="semibold",
        y=0.977,
    )
    fig.text(
        0.54,
        0.938,
        "Six perturbation masks x ten clustering seeds; thick lines and bands show hierarchical means and 95% CIs",
        ha="center",
        color="#455A64",
        fontsize=10.2,
    )
    fig.text(
        0.105,
        0.035,
        f"Thin lines: per-mask means. Solid reference: no change. Dashed reference: illustrative non-inferiority margin $-\\delta = {-delta:.2f}$ ARI.\n"
        "The margin was not preregistered and is not a confirmatory test. GO is omitted because no clustering GO-stress rows exist.",
        ha="left",
        va="bottom",
        color="#4B5563",
        fontsize=9.0,
    )
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run(args: argparse.Namespace) -> dict[str, Any]:
    aggregate_dir = args.aggregate_dir.resolve()
    output_dir = (args.output_dir or aggregate_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    raw, summary, baselines = load_and_validate(aggregate_dir)

    png_path = output_dir / "clustering_prior_robustness_delta.png"
    pdf_path = output_dir / "clustering_prior_robustness_delta.pdf"
    for path in (png_path, pdf_path):
        plot_curves(
            raw,
            summary,
            baselines,
            path,
            delta=float(args.noninferiority_delta),
            dpi=int(args.dpi),
        )

    source_paths = {
        "paired_multimask_metrics.csv": aggregate_dir / "paired_multimask_metrics.csv",
        "hierarchical_summary.csv": aggregate_dir / "hierarchical_summary.csv",
    }
    manifest = {
        "schema_version": "clustering-prior-robustness-plot-v1",
        "endpoint": "clustering_all_ari",
        "masks": list(EXPECTED_MASKS),
        "model_seeds": list(EXPECTED_MODEL_SEEDS),
        "modes": list(MODES),
        "active_priors": {key: list(value) for key, value in ACTIVE_PRIORS.items()},
        "noninferiority_delta": float(args.noninferiority_delta),
        "noninferiority_margin_status": "illustrative_not_preregistered",
        "source_files": {
            name: {"path": str(path.resolve()), "sha256": sha256_file(path)}
            for name, path in source_paths.items()
        },
        "output_files": {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in (png_path, pdf_path)
        },
    }
    manifest_path = output_dir / "clustering_prior_robustness_plot_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = run(args)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
