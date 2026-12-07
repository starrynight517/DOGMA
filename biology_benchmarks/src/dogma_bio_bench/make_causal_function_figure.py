from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot GSE153056 causal function results")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    return parser.parse_args()


def make_figure(run_dir: Path, output: Path) -> None:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    consensus = pd.read_csv(run_dir / "causal_effects_consensus.csv")
    validated = consensus[consensus.validated_causal_effect].copy()
    gene_order = (
        validated.assign(abs_effect=validated.mean_log1p_count_effect.abs())
        .groupby("gene").abs_effect.max()
        .sort_values(ascending=False)
        .index.tolist()
    )
    protein_order = summary["dataset"]["protein_endpoints"]
    effect_matrix = (
        consensus[consensus.gene.isin(gene_order)]
        .pivot(index="gene", columns="protein", values="mean_log1p_count_effect")
        .reindex(index=gene_order, columns=protein_order)
    )
    validated_pairs = set(
        validated[["gene", "protein"]].itertuples(index=False, name=None)
    )

    figure, axes = plt.subplots(1, 3, figsize=(13.6, 4.8))
    figure.patch.set_facecolor("white")

    limit = float(np.nanmax(np.abs(effect_matrix.to_numpy())))
    image = axes[0].imshow(
        effect_matrix.to_numpy(),
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        aspect="auto",
    )
    axes[0].set_xticks(np.arange(len(protein_order)), protein_order, rotation=30, ha="right")
    axes[0].set_yticks(np.arange(len(gene_order)), gene_order)
    axes[0].set_title("A  Replicated CRISPR effects", loc="left", fontsize=11)
    axes[0].set_xlabel("Surface-protein endpoint")
    for row, gene in enumerate(gene_order):
        for column, protein in enumerate(protein_order):
            if (gene, protein) in validated_pairs:
                axes[0].text(column, row, "*", ha="center", va="center", fontsize=11)
    colorbar = figure.colorbar(image, ax=axes[0], fraction=0.046, pad=0.04)
    colorbar.set_label("Mean log1p-count effect vs NT", fontsize=8.5)

    transfer = summary["rna_to_causal_protein_transfer"]["method_metrics"]
    methods = [
        ("Global mean", "global_mean", "#9A9A9A"),
        ("Cognate RNA", "cognate_rna_ridge", "#D99B3D"),
        ("RNA PCA ridge", "rna_program_ridge", "#6B8E6B"),
        ("RNA direct ridge", "rna_direct_ridge", "#2C7A78"),
        ("RNA PLS", "rna_pls", "#356EA8"),
    ]
    y = np.arange(len(methods))
    consensus_rho = [transfer[key]["consensus_gene_protein_spearman"] for _, key, _ in methods]
    pooled_rho = [transfer[key]["pooled_effect_spearman"] for _, key, _ in methods]
    axes[1].barh(
        y,
        consensus_rho,
        color=[color for _, _, color in methods],
        height=0.66,
    )
    axes[1].scatter(pooled_rho, y, color="#222222", marker="|", s=110)
    axes[1].axvline(0.0, color="#555555", linewidth=0.8)
    axes[1].set_yticks(y, [label for label, _, _ in methods])
    axes[1].invert_yaxis()
    axes[1].set_xlabel(
        "Held-out causal-effect Spearman\n"
        "bars: 3-replicate gene consensus; black ticks: replicate-level"
    )
    axes[1].set_title("B  RNA-to-protein transfer", loc="left", fontsize=11)

    precisions = [transfer[key]["top20_gene_protein_overlap_precision"] for _, key, _ in methods]
    axes[2].bar(
        np.arange(len(methods)),
        precisions,
        color=[color for _, _, color in methods],
        width=0.68,
    )
    random_precision = transfer["rna_program_ridge"]["top20_random_expected_precision"]
    axes[2].axhline(
        random_precision,
        color="#555555",
        linestyle="--",
        linewidth=1.0,
        label=f"random expectation ({random_precision:.3f})",
    )
    axes[2].set_xticks(
        np.arange(len(methods)),
        [label for label, _, _ in methods],
        rotation=26,
        ha="right",
    )
    axes[2].set_ylim(0.0, 0.75)
    axes[2].set_ylabel("Top-20 overlap precision")
    axes[2].set_title("C  Candidate prioritization", loc="left", fontsize=11)
    axes[2].legend(frameon=False, fontsize=8)

    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#E4E4E4", linewidth=0.7)
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=8.5)

    figure.suptitle(
        "Causal protein-function validation (GSE153056; 20,729 cells, 3 replicates)",
        x=0.03,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    figure.text(
        0.03,
        0.01,
        "* passes replicate, guide-direction, and non-targeting-guide null thresholds. "
        "RNA tests hold out both the CRISPR target and the experimental replicate.",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.93), w_pad=2.2)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    make_figure(args.run_dir, args.output_prefix)


if __name__ == "__main__":
    main()
