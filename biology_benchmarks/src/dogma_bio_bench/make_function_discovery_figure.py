from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


GENOTYPE_COLORS = {
    "AND": "#3B82F6",
    "B2M": "#E76F51",
    "F5": "#2A9D8F",
    "MHC2": "#8B5CF6",
    "OT2": "#D97706",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot the strict protein-function discoveries")
    parser.add_argument("--effect-dir", type=Path, required=True)
    parser.add_argument("--context-dir", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    replicate = pd.read_csv(args.effect_dir / "replicate_reproducibility.csv")
    method_metrics = pd.read_csv(args.effect_dir / "per_genotype_method_metrics.csv")
    rankings = pd.read_csv(args.effect_dir / "all_candidate_rankings.csv")
    sensitivity = pd.read_csv(args.effect_dir / "candidate_sensitivity.csv")
    context = pd.read_csv(args.context_dir / "context_regulation_candidates.csv")

    ridge = method_metrics[method_metrics.method == "pca_ridge"].set_index("genotype")
    replicate = replicate.set_index("genotype")
    genotypes = [value for value in GENOTYPE_COLORS if value in replicate.index]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    ax = axes[0, 0]
    positions = np.arange(len(genotypes))
    width = 0.36
    ax.bar(
        positions - width / 2,
        [replicate.loc[value, "replicate_spearman"] for value in genotypes],
        width,
        color="#7A8A99",
        label="Raw-protein replicate",
    )
    ax.bar(
        positions + width / 2,
        [ridge.loc[value, "effect_spearman"] for value in genotypes],
        width,
        color="#2A9D8F",
        label="Held-genotype RNA prediction",
    )
    ax.set_xticks(positions, genotypes)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("Spearman rho")
    ax.set_title("A  Replicated perturbation effects")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[0, 1]
    finite = context.dropna(subset=["cognate_mrna_spearman", "rna_state_spearman"]).copy()
    robust = (
        (finite.state_minus_cognate > 0.2)
        & (finite.state_better_fraction == 1.0)
        & (finite.rna_state_spearman > 0.3)
    )
    ax.scatter(
        finite.cognate_mrna_spearman,
        finite.rna_state_spearman,
        s=24,
        color="#AAB4BE",
        alpha=0.7,
        linewidth=0,
    )
    ax.scatter(
        finite.loc[robust, "cognate_mrna_spearman"],
        finite.loc[robust, "rna_state_spearman"],
        s=42,
        color="#E76F51",
        alpha=0.9,
        linewidth=0,
    )
    limits = (-0.2, 0.8)
    ax.plot(limits, limits, linestyle="--", linewidth=1, color="#66717D")
    labels = {
        "CD69": ("CD69", (-8, 19)),
        "CD11a": ("CD11a", (4, 31)),
        "CD150(SLAM)": ("CD150", (-54, 16)),
        "CD278(ICOS)": ("ICOS", (18, 17)),
        "CD43": ("CD43", (-55, 1)),
        "CD24": ("CD24", (8, 11)),
        "CD5": ("CD5", (-51, -29)),
        "CD357(GITR)": ("GITR", (15, -23)),
    }
    for row in finite[finite.protein.isin(labels)].itertuples(index=False):
        ax.annotate(
            labels[row.protein][0],
            (row.cognate_mrna_spearman, row.rna_state_spearman),
            xytext=labels[row.protein][1],
            textcoords="offset points",
            fontsize=8,
            arrowprops={"arrowstyle": "-", "color": "#7A858F", "linewidth": 0.5},
        )
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_xlabel("Cognate-mRNA prediction rho")
    ax.set_ylabel("Whole-RNA-state prediction rho")
    ax.set_title("B  Protein abundance needs cellular context")

    ax = axes[1, 0]
    selected_rankings = rankings[
        (rankings.method == "pca_ridge") & rankings.effect_spearman.notna()
    ] if "effect_spearman" in rankings.columns else rankings[rankings.method == "pca_ridge"]
    selected_rankings = selected_rankings[
        selected_rankings.genotype.isin(genotypes)
    ]
    for genotype, frame in selected_rankings.groupby("genotype"):
        ax.scatter(
            frame.true_mean_effect,
            frame.predicted_mean_effect,
            s=12,
            alpha=0.42,
            color=GENOTYPE_COLORS[genotype],
            label=genotype,
            linewidth=0,
        )
    finite_pairs = selected_rankings[["true_mean_effect", "predicted_mean_effect"]].dropna()
    rho = spearmanr(finite_pairs.true_mean_effect, finite_pairs.predicted_mean_effect).statistic
    bound = float(
        np.nanquantile(
            np.abs(finite_pairs[["true_mean_effect", "predicted_mean_effect"]].to_numpy()),
            0.99,
        )
    )
    ax.axhline(0, color="#B4BBC2", linewidth=0.8)
    ax.axvline(0, color="#B4BBC2", linewidth=0.8)
    ax.plot([-bound, bound], [-bound, bound], linestyle="--", color="#66717D", linewidth=1)
    ax.set_xlim(-bound, bound)
    ax.set_ylim(-bound, bound)
    ax.set_xlabel("Replicated raw-protein effect")
    ax.set_ylabel("Held-genotype predicted effect")
    ax.set_title(f"C  RNA predicts unseen functional shifts (pooled rho={rho:.2f})")
    ax.legend(frameon=False, fontsize=8, ncol=3)

    ax = axes[1, 1]
    sensitivity = sensitivity[sensitivity.method == "pca_ridge"]
    summary = (
        sensitivity.groupby(["top_k", "min_abs_effect"], as_index=False)
        .validated_precision.mean()
    )
    for threshold, frame in summary.groupby("min_abs_effect"):
        ax.plot(
            frame.top_k,
            frame.validated_precision,
            marker="o",
            linewidth=2,
            label=f"minimum |effect| {threshold:.2f}",
        )
    ax.set_xticks([10, 20, 30])
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("Predicted candidates per genotype")
    ax.set_ylabel("Two-replicate validation precision")
    ax.set_title("D  Candidate threshold sensitivity")
    ax.legend(frameon=False, fontsize=9)

    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E7EAED", linewidth=0.7, zorder=0)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_prefix.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(args.output_prefix.with_suffix(".pdf"), bbox_inches="tight")


if __name__ == "__main__":
    main()
