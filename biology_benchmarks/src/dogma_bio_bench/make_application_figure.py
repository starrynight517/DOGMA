from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


GENOTYPE_COLORS = {
    "AND": "#3B82F6",
    "B2M": "#E76F51",
    "F5": "#2A9D8F",
    "MHC2": "#8B5CF6",
    "OT1": "#6B7280",
    "OT2": "#D97706",
}

STATE_COLORS = {
    "double_negative": "#64748B",
    "CD4_single_positive": "#3B82F6",
    "CD8_single_positive": "#E76F51",
    "double_positive": "#2A9D8F",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot the two biological applications")
    parser.add_argument("--lineage-dir", type=Path, required=True)
    parser.add_argument("--panel-dir", type=Path, required=True)
    parser.add_argument("--full-validation-dir", type=Path, required=True)
    parser.add_argument("--alpha1-dir", type=Path, required=True)
    parser.add_argument("--alpha100-dir", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--metrics-json", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lineage_summary = json.loads((args.lineage_dir / "summary.json").read_text())
    panel_summary = json.loads((args.panel_dir / "summary.json").read_text())
    full_validation_summary = json.loads(
        (args.full_validation_dir / "summary.json").read_text()
    )
    alpha1_summary = json.loads((args.alpha1_dir / "summary.json").read_text())
    alpha100_summary = json.loads((args.alpha100_dir / "summary.json").read_text())
    lineage_donors = pd.read_csv(args.lineage_dir / "per_donor_lineage_fates.csv")
    lineage_donors = lineage_donors[
        (lineage_donors.method == "rna_state_ridge")
        & (lineage_donors.threshold_shift_fraction == 0.0)
    ]
    lineage = (
        lineage_donors.groupby("held_out_genotype", as_index=False)
        .mean(numeric_only=True)
        .sort_values("held_out_genotype")
        .reset_index(drop=True)
    )

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)

    ax = axes[0, 0]
    positions = np.arange(len(lineage))
    for index, row in enumerate(lineage.itertuples(index=False)):
        color = GENOTYPE_COLORS[row.held_out_genotype]
        ax.plot(
            [index, index],
            [row.true_restriction_score, row.predicted_restriction_score],
            color="#BCC4CC",
            linewidth=1.5,
            zorder=1,
        )
        ax.scatter(
            index,
            row.true_restriction_score,
            s=56,
            facecolor="white",
            edgecolor=color,
            linewidth=1.8,
            zorder=3,
        )
        ax.scatter(
            index,
            row.predicted_restriction_score,
            s=48,
            color=color,
            linewidth=0,
            zorder=4,
        )
    ax.axhline(0, color="#66717D", linewidth=1)
    ax.set_xticks(positions, lineage.held_out_genotype)
    ax.set_ylabel("CD8 SP fraction - CD4 SP fraction")
    ax.set_title("A  Held-genotype lineage-fate recovery")
    ax.scatter([], [], s=56, facecolor="white", edgecolor="#66717D", label="Raw protein")
    ax.scatter([], [], s=48, color="#66717D", label="RNA predicted")
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    ax = axes[0, 1]
    state_labels = {
        "double_negative": "DN",
        "CD4_single_positive": "CD4 SP",
        "CD8_single_positive": "CD8 SP",
        "double_positive": "DP",
    }
    for state, color in STATE_COLORS.items():
        ax.scatter(
            lineage[f"true_{state}"],
            lineage[f"predicted_{state}"],
            s=55,
            color=color,
            label=state_labels[state],
            alpha=0.9,
            linewidth=0,
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#66717D", linewidth=1)
    ax.set_xlim(-0.03, 1.0)
    ax.set_ylim(-0.03, 1.0)
    ax.set_xlabel("Raw-protein state fraction")
    ax.set_ylabel("RNA-predicted state fraction")
    rho = lineage_summary["method_metrics"]["rna_state_ridge"][
        "state_vector_spearman"
    ]
    ax.set_title(f"B  Four-state composition (rho={rho:.3f})")
    ax.legend(frameon=False, fontsize=9, ncol=2)

    ax = axes[1, 0]
    strategy = full_validation_summary["strategy_metrics"]
    methods = (
        ("RNA only", "residual_greedy|rna_only", "#7A8A99"),
        ("RNA + random 8", "random|rna_plus_panel", "#D97706"),
        ("RNA + selected 8", "residual_greedy|rna_plus_panel", "#2A9D8F"),
    )
    endpoints = (
        ("Unmeasured\nproteins", "protein_macro_spearman"),
        ("Complete\nprofile", "complete_profile_macro_spearman"),
        ("Perturbation\neffects", "matched_b6_effect_spearman"),
    )
    x = np.arange(len(endpoints))
    width = 0.24
    for method_index, (label, key, color) in enumerate(methods):
        values = [strategy[key][metric]["mean"] for _name, metric in endpoints]
        offset = (method_index - 1) * width
        ax.bar(x + offset, values, width, label=label, color=color)
    ax.set_xticks(x, [name for name, _metric in endpoints])
    ax.set_ylim(0, 0.7)
    ax.set_ylabel("Spearman rho")
    ax.set_title("C  Validation in 26,908 unused source cells")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1, 1]
    deployment = [row["protein"] for row in panel_summary["deployment_panel"]]
    frequency = {
        row["protein"]: row["folds_selected"]
        for row in panel_summary["selection_frequency"]
    }
    display_names = {
        "CD134(OX-40)": "CD134 / OX40",
        "CD8b(Ly-3)": "CD8b",
        "CD204(Msr1)": "CD204 / MSR1",
        "integrinb7": "integrin beta7",
    }
    values = [frequency.get(name, 0) for name in deployment]
    y = np.arange(len(deployment))[::-1]
    ax.barh(y, values, color=["#3B82F6", "#E76F51", "#2A9D8F", "#8B5CF6", "#D97706", "#64748B", "#0891B2", "#BE185D"])
    ax.set_yticks(y, [display_names.get(name, name) for name in deployment])
    ax.set_xlim(0, 6.3)
    ax.set_xticks(range(7))
    ax.set_xlabel("Selected in outer folds (of 6)")
    ax.set_title("D  Eight-marker deployment panel")
    ax.text(
        0.99,
        0.02,
        "same deployment panel at alpha = 1, 10, 100",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="#59636E",
    )

    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E7EAED", linewidth=0.7, zorder=0)

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_prefix.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(args.output_prefix.with_suffix(".pdf"), bbox_inches="tight")

    combined = {
        "lineage_fate": lineage_summary,
        "minimal_panel_confirm": panel_summary,
        "minimal_panel_unsampled_cell_validation": full_validation_summary,
        "minimal_panel_sensitivity": {
            "ridge_alpha_1": alpha1_summary,
            "ridge_alpha_10": panel_summary,
            "ridge_alpha_100": alpha100_summary,
        },
    }
    args.metrics_json.write_text(
        json.dumps(combined, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
