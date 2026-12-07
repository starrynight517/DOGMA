from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render the three primary DOGMA biological metrics")
    parser.add_argument("--topology-summary", type=Path, required=True)
    parser.add_argument("--semantic-summary", type=Path, required=True)
    parser.add_argument("--edge-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _interval_error(values: list[dict[str, float]]) -> np.ndarray:
    means = np.asarray([value["mean"] for value in values])
    return np.vstack(
        [
            means - np.asarray([value["ci95_low"] for value in values]),
            np.asarray([value["ci95_high"] for value in values]) - means,
        ]
    )


def main() -> None:
    args = parse_args()
    topology = json.loads(args.topology_summary.read_text(encoding="utf-8"))
    semantic = json.loads(args.semantic_summary.read_text(encoding="utf-8"))
    edge = json.loads(args.edge_summary.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6), constrained_layout=True)
    fig.patch.set_facecolor("white")

    topology_keys = [
        "wrong_minus_true_nb_nll|wrong_chimp_mouse",
        "wrong_minus_true_nb_nll|wrong_marmoset_mouse",
        "wrong_minus_true_nb_nll|exhaustive_wrong_mean",
    ]
    topology_labels = ["Wrong: chimp+mouse", "Wrong: marmoset+mouse", "Wrong mean"]
    topology_values = [topology["metrics"][key] for key in topology_keys]
    topology_means = [value["mean"] for value in topology_values]
    axes[0].errorbar(
        topology_means,
        np.arange(3),
        xerr=_interval_error(topology_values),
        fmt="o",
        color="#C54A3D",
        ecolor="#C54A3D",
        capsize=3,
    )
    axes[0].axvline(0, color="#777777", linewidth=1)
    axes[0].set_yticks(np.arange(3), topology_labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Wrong - true NB-NLL")
    axes[0].set_title("A  Evolutionary topology", loc="left", fontweight="bold")

    semantic_methods = ["mnn", "dogma", "shared_gene_knn"]
    semantic_labels = ["MNN only", "DOGMA", "Shared-gene kNN"]
    semantic_values = [semantic["metrics"][method]["macro_f1"] for method in semantic_methods]
    semantic_means = [value["mean"] for value in semantic_values]
    axes[1].barh(
        np.arange(3),
        semantic_means,
        xerr=_interval_error(semantic_values),
        color=["#8A8A8A", "#167D8D", "#E0A125"],
        capsize=3,
    )
    axes[1].set_yticks(np.arange(3), semantic_labels)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel("External macro-F1")
    axes[1].set_title("B  Label-strict semantics", loc="left", fontweight="bold")

    null_low, null_high = edge["permutation_null_ci95"]
    edge_values = [
        {"mean": edge["permutation_null_mean"], "ci95_low": null_low, "ci95_high": null_high},
        {
            "mean": edge["shared_gene_knn_edge_precision"]["k10_matched_endpoint_budget"],
            "ci95_low": edge["shared_gene_knn_edge_precision"]["k10_matched_endpoint_budget"],
            "ci95_high": edge["shared_gene_knn_edge_precision"]["k10_matched_endpoint_budget"],
        },
        {
            "mean": edge["exact_ontology_term_precision"],
            "ci95_low": edge["ci95_low"],
            "ci95_high": edge["ci95_high"],
        },
    ]
    edge_means = [value["mean"] for value in edge_values]
    axes[2].barh(
        np.arange(3),
        edge_means,
        color=["#8A8A8A", "#E0A125", "#167D8D"],
    )
    for index in (0, 2):
        value = edge_values[index]
        axes[2].errorbar(
            value["mean"],
            index,
            xerr=np.asarray(
                [[value["mean"] - value["ci95_low"]], [value["ci95_high"] - value["mean"]]]
            ),
            fmt="none",
            color="#222222",
            capsize=3,
        )
    axes[2].set_yticks(np.arange(3), ["Donor-stratified null", "Shared-gene kNN", "DOGMA edges"])
    axes[2].invert_yaxis()
    axes[2].set_xlim(0, 1)
    axes[2].set_xlabel("Exact ontology-term precision")
    axes[2].set_title("C  Cross-edge fidelity", loc="left", fontweight="bold")

    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="x", color="#DDDDDD", linewidth=0.7, alpha=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=8)
        axis.xaxis.label.set_size(9)
        axis.title.set_size(10)

    for suffix in ("png", "pdf"):
        fig.savefig(args.output_dir / f"paper_metrics.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
