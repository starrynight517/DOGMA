from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot GSE271304 external validation results")
    parser.add_argument("--primary-dir", type=Path, required=True)
    parser.add_argument("--sensitivity-dir", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    return parser.parse_args()


def _load(path: Path) -> dict[str, object]:
    return json.loads((path / "summary.json").read_text(encoding="utf-8"))


def _error(record: dict[str, float]) -> tuple[float, float, float]:
    mean = float(record["mean"])
    return mean, mean - float(record["ci95_low"]), float(record["ci95_high"]) - mean


def make_figure(primary: dict[str, object], sensitivity: dict[str, object], output: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
    figure.patch.set_facecolor("white")

    lineage = primary["lineage"]
    lineage_methods = [
        ("Sort mean", "sort_matched_mean", "#9A9A9A"),
        (
            "Cognate state\nclassifier",
            "cognate_state_multinomial_frozen",
            "#D99B3D",
        ),
        ("RNA intensity\nregression", "rna_state_ridge", "#6B8E6B"),
        ("RNA state\nclassifier", "rna_state_multinomial_frozen", "#2C7A78"),
    ]
    means: list[float] = []
    errors: list[list[float]] = [[], []]
    for _label, method, _color in lineage_methods:
        mean, low, high = _error(
            lineage["method_metrics"][method]["state_fraction_mae"]
        )
        means.append(mean)
        errors[0].append(low)
        errors[1].append(high)
    y = np.arange(len(lineage_methods))
    axes[0].barh(
        y,
        means,
        xerr=np.asarray(errors),
        color=[entry[2] for entry in lineage_methods],
        capsize=3,
        height=0.66,
    )
    axes[0].set_yticks(y, [entry[0] for entry in lineage_methods])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("CD4/CD8 state-fraction MAE (lower is better)")
    axes[0].set_title("A  Donor-held-out lineage reconstruction", loc="left", fontsize=11)
    axes[0].text(
        0.04,
        3.0,
        "Frozen classifier passes\n"
        "+10% gate rho = 0.968\n"
        "Intensity ridge = 0.787 (fail)",
        ha="left",
        va="center",
        fontsize=8.0,
        color="#A33D32",
    )

    panel = primary["minimal_panel"]
    panel_methods = [
        ("RNA only", "residual_greedy|rna_only", "#9A9A9A"),
        ("Isotype 7", "isotype_control|rna_plus_panel", "#8A7F8D"),
        ("Random 8", "random|rna_plus_panel", "#6B8E6B"),
        ("State-aware 8", "state_residual_greedy|rna_plus_panel", "#B96A45"),
        ("Canonical 8", "canonical|rna_plus_panel", "#D99B3D"),
        ("Selected 8", "residual_greedy|rna_plus_panel", "#356EA8"),
    ]
    panel_means: list[float] = []
    panel_errors: list[list[float]] = [[], []]
    for _label, method, _color in panel_methods:
        mean, low, high = _error(
            panel["strategy_metrics"][method]["all_protein_macro_spearman"]
        )
        panel_means.append(mean)
        panel_errors[0].append(low)
        panel_errors[1].append(high)
    x = np.arange(len(panel_methods))
    axes[1].bar(
        x,
        panel_means,
        yerr=np.asarray(panel_errors),
        color=[entry[2] for entry in panel_methods],
        capsize=3,
        width=0.68,
    )
    axes[1].set_xticks(x, [entry[0] for entry in panel_methods], rotation=24, ha="right")
    axes[1].set_ylabel("Fixed 139-protein macro-Spearman")
    axes[1].set_ylim(0.27, 0.44)
    axes[1].set_title("B  Minimal antibody panel", loc="left", fontsize=11)

    comparisons = [
        ("Selected 8\nvs RNA", "selected_rna"),
        ("Selected 8\nvs isotype 7", "selected_isotype"),
        ("Selected 8\nvs random 8", "selected_random"),
        ("Shared 4\nvs random 4", "shared_random"),
    ]

    def comparison_records(summary: dict[str, object]) -> dict[str, dict[str, float]]:
        minimal = summary["minimal_panel"]
        transfer = minimal["mouse_exact_shared_four_marker_exploratory"]
        metric = "all_protein_macro_spearman"
        return {
            "selected_rna": minimal["paired_selected_panel_delta_vs_rna_only"][metric],
            "selected_isotype": minimal[
                "paired_selected_panel_delta_vs_isotype7_control"
            ][metric],
            "selected_random": minimal["paired_selected_panel_delta_vs_median_random"][metric],
            "shared_random": transfer["paired_delta_vs_median_random4"][metric],
        }

    for offset, (summary, label, color) in enumerate(
        ((primary, "seed 42", "#356EA8"), (sensitivity, "seed 123", "#2C7A78"))
    ):
        records = comparison_records(summary)
        positions = np.arange(len(comparisons)) + (-0.09 if offset == 0 else 0.09)
        values = []
        low = []
        high = []
        for _display, key in comparisons:
            mean, lower, upper = _error(records[key])
            values.append(mean)
            low.append(lower)
            high.append(upper)
        axes[2].errorbar(
            positions,
            values,
            yerr=np.asarray([low, high]),
            fmt="o",
            markersize=5,
            capsize=3,
            color=color,
            label=label,
        )
    axes[2].axhline(0.0, color="#555555", linewidth=0.8)
    axes[2].set_xticks(
        np.arange(len(comparisons)),
        [entry[0] for entry in comparisons],
        rotation=22,
        ha="right",
    )
    axes[2].set_ylabel("Paired Spearman improvement")
    axes[2].set_title("C  Sampling-seed robustness", loc="left", fontsize=11)
    axes[2].legend(frameon=False, fontsize=8.5)

    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#E4E4E4", linewidth=0.7)
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=8.5)

    figure.suptitle(
        "Independent human thymus CITE-seq validation (GSE271304; 5 donors, 55,000 cells)",
        x=0.03,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.93), w_pad=2.0)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    make_figure(_load(args.primary_dir), _load(args.sensitivity_dir), args.output_prefix)


if __name__ == "__main__":
    main()
