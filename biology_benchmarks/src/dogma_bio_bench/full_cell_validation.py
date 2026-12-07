from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .minimal_panel import (
    CANONICAL_PANEL,
    METRICS,
    _complete_profile_metrics,
    _paired_delta,
    _reconstruction_metrics,
    _strategy_summary,
)
from .protein_transfer import (
    TECHNICAL_PROTEIN_PATTERNS,
    _clr,
    _effect_metrics,
    _protein_name,
    _strata_labels,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate sampled-cell-selected antibody panels on all previously unsampled "
            "cells from the source CITE-seq dataset"
        )
    )
    parser.add_argument("--full-h5ad", type=Path, required=True)
    parser.add_argument("--sampled-h5ad", type=Path, required=True)
    parser.add_argument("--pca-pickle", type=Path, required=True)
    parser.add_argument("--protein-gene-map", type=Path, required=True)
    parser.add_argument("--panel-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--random-panels", type=int, default=10)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--marker-k", type=int, default=10)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _pca_transform(
    raw_counts,
    feature_indices: np.ndarray,
    metadata: dict[str, object],
    offset: np.ndarray,
) -> np.ndarray:
    totals = np.asarray(raw_counts.sum(axis=1)).ravel().astype(np.float64)
    totals[totals <= 0.0] = 1.0
    normalized = raw_counts[:, feature_indices].astype(np.float64).multiply(
        (1e4 / totals)[:, None]
    )
    normalized.data = np.log1p(normalized.data)
    dense = normalized.toarray()
    dense -= np.asarray(metadata["scaled_feature_mean"], dtype=np.float64)
    dense /= np.asarray(metadata["scaled_feature_std"], dtype=np.float64)
    np.minimum(dense, 10.0, out=dense)
    return dense @ np.asarray(metadata["loadings"], dtype=np.float64) + offset


def _load_full_modalities(
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, np.ndarray, dict[str, float]]:
    with args.pca_pickle.open("rb") as handle:
        pca_bundle = pickle.load(handle)
    metadata = pca_bundle["pca_metadata"]
    gene_ids = np.asarray(pca_bundle["gene_ids"], dtype=object)
    gene_lookup = {str(value): index for index, value in enumerate(gene_ids)}
    feature_indices = np.asarray(
        [gene_lookup[str(value)] for value in metadata["feature_gene_ids"]], dtype=int
    )
    sample_base = _pca_transform(
        pca_bundle["X_raw"],
        feature_indices,
        metadata,
        np.zeros(int(metadata["components"]), dtype=float),
    )
    offset = np.asarray(pca_bundle["pca100"], dtype=float) - sample_base
    offset = offset.mean(axis=0)
    reproduction = sample_base + offset
    transform_diagnostics = {
        "sampled_pca_max_abs_error": float(
            np.max(np.abs(reproduction - np.asarray(pca_bundle["pca100"])))
        ),
        "sampled_pca_mean_abs_error": float(
            np.mean(np.abs(reproduction - np.asarray(pca_bundle["pca100"])))
        ),
    }

    adata = ad.read_h5ad(args.full_h5ad, backed="r")
    try:
        obs = adata.obs.reset_index(drop=False).copy()
        full_gene_ids = adata.var.gene_id.astype(str).to_numpy()
        full_lookup = {value: index for index, value in enumerate(full_gene_ids)}
        full_feature_indices = np.asarray(
            [full_lookup[str(value)] for value in metadata["feature_gene_ids"]], dtype=int
        )
        raw_counts = adata.raw.X[:]
        features = _pca_transform(raw_counts, full_feature_indices, metadata, offset)
        raw_proteins = np.asarray(adata.obsm["protein_expression"])
        all_protein_names = np.asarray(
            [_protein_name(value) for value in adata.uns["protein_names"]], dtype=object
        )
        available_genes = set(adata.var.gene_name.astype(str).tolist())
    finally:
        adata.file.close()

    mapping = pd.read_csv(args.protein_gene_map, sep="\t", dtype=str)
    protein_lookup = {str(name): index for index, name in enumerate(all_protein_names)}
    retained = mapping[
        mapping.protein.isin(protein_lookup)
        & mapping.gene.isin(available_genes)
        & ~mapping.protein.map(
            lambda name: any(pattern in str(name) for pattern in TECHNICAL_PROTEIN_PATTERNS)
        )
    ].reset_index(drop=True)
    protein_indices = np.asarray(
        [protein_lookup[name] for name in retained.protein], dtype=int
    )
    proteins = _clr(raw_proteins[:, protein_indices])
    return proteins, features, obs, retained.protein.to_numpy(dtype=object), transform_diagnostics


def evaluate(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    proteins, features, obs, protein_names, transform_diagnostics = _load_full_modalities(args)
    sampled = ad.read_h5ad(args.sampled_h5ad, backed="r")
    try:
        sampled_rows = sampled.obs.dogma_original_row.to_numpy(dtype=int)
    finally:
        sampled.file.close()
    validation = np.ones(len(obs), dtype=bool)
    validation[sampled_rows] = False
    donors = obs.donor_id.astype(str).to_numpy()
    genotypes = obs.genotype.astype(str).to_numpy()
    experiments = obs.Experiment.astype(str).to_numpy()
    validation_clusters = _strata_labels(
        obs.loc[validation].reset_index(drop=True),
        features[validation],
        "rna_kmeans_4",
        seed=args.seed,
    )
    clusters = np.full(len(obs), "excluded", dtype=object)
    clusters[validation] = validation_clusters

    panel_records = pd.read_csv(args.panel_dir / "per_fold_panels.csv")
    panel_records = panel_records[panel_records.strategy_kind == "residual_greedy"]
    lookup = {str(name): index for index, name in enumerate(protein_names)}
    canonical = np.asarray([lookup[name] for name in CANONICAL_PANEL], dtype=int)
    rng = np.random.default_rng(args.seed)
    metric_rows: list[dict[str, object]] = []
    used_panel_rows: list[dict[str, object]] = []

    for held_out in sorted(set(genotypes.tolist()) - {"B6"}):
        query = validation & (genotypes == held_out)
        train = validation & (genotypes != held_out)
        selected_names = (
            panel_records[panel_records.held_out_genotype == held_out]
            .sort_values("rank")
            .protein.tolist()
        )
        selected = np.asarray([lookup[name] for name in selected_names], dtype=int)
        strategies: list[tuple[str, str, np.ndarray]] = [
            ("residual_greedy", "residual_greedy", selected),
            ("canonical", "canonical", canonical),
        ]
        for random_index in range(args.random_panels):
            strategies.append(
                (
                    "random",
                    f"random_{random_index:03d}",
                    np.sort(rng.choice(proteins.shape[1], 8, replace=False)),
                )
            )

        rna_model = Ridge(alpha=args.ridge_alpha).fit(features[train], proteins[train])
        rna_prediction = rna_model.predict(features[query])
        query_donors = donors[query]
        for strategy_kind, panel_id, panel in strategies:
            for rank, protein_index in enumerate(panel, start=1):
                used_panel_rows.append(
                    {
                        "held_out_genotype": held_out,
                        "strategy_kind": strategy_kind,
                        "panel_id": panel_id,
                        "rank": rank,
                        "protein": str(protein_names[protein_index]),
                    }
                )
            combined_model = Ridge(alpha=args.ridge_alpha).fit(
                np.column_stack([features[train], proteins[train][:, panel]]),
                proteins[train],
            )
            combined_prediction = combined_model.predict(
                np.column_stack([features[query], proteins[query][:, panel]])
            )
            predictions = {
                "rna_only": rna_prediction,
                "rna_plus_panel": combined_prediction,
            }
            protein_mask = np.ones(proteins.shape[1], dtype=bool)
            protein_mask[panel] = False
            for held_out_donor in sorted(np.unique(query_donors).tolist()):
                donor_query = query_donors == held_out_donor
                truth = proteins[query][donor_query]
                donor_clusters = clusters[query][donor_query]
                experiment = str(experiments[query][donor_query][0])
                b6 = train & (genotypes == "B6") & (experiments == experiment)
                if not b6.any():
                    b6 = train & (genotypes == "B6")
                for method, fold_prediction in predictions.items():
                    prediction = fold_prediction[donor_query]
                    complete_prediction = prediction.copy()
                    if method == "rna_plus_panel":
                        complete_prediction[:, panel] = truth[:, panel]
                    metrics = _reconstruction_metrics(
                        truth,
                        prediction,
                        proteins[train],
                        donor_clusters,
                        protein_mask,
                    )
                    metrics.update(
                        _complete_profile_metrics(
                            truth, complete_prediction, proteins[train]
                        )
                    )
                    effect_metrics, _records = _effect_metrics(
                        truth,
                        prediction,
                        donor_clusters,
                        proteins[b6],
                        clusters[b6],
                        marker_k=args.marker_k,
                        protein_mask=protein_mask,
                    )
                    metrics.update(effect_metrics)
                    metric_rows.append(
                        {
                            "held_out_genotype": held_out,
                            "held_out_donor": held_out_donor,
                            "genotype": held_out,
                            "experiment": experiment,
                            "strategy_kind": strategy_kind,
                            "panel_id": panel_id,
                            "method": method,
                            "n_query": int(donor_query.sum()),
                            **metrics,
                        }
                    )
        print(
            f"completed full-cell validation genotype={held_out} cells={int(query.sum())}",
            flush=True,
        )

    metrics = pd.DataFrame(metric_rows)
    used_panels = pd.DataFrame(used_panel_rows)
    versus_rna = {
        metric: _paired_delta(
            metrics,
            ("residual_greedy", "rna_plus_panel"),
            ("residual_greedy", "rna_only"),
            metric,
            replicates=args.bootstrap_replicates,
            seed=args.seed,
        )
        for metric in METRICS
    }
    versus_random = {
        metric: _paired_delta(
            metrics,
            ("residual_greedy", "rna_plus_panel"),
            ("random", "rna_plus_panel"),
            metric,
            replicates=args.bootstrap_replicates,
            seed=args.seed,
            right_reducer="median",
        )
        for metric in METRICS
    }
    reconstruction = versus_rna["protein_macro_spearman"]
    effect = versus_rna["matched_b6_effect_spearman"]
    summary: dict[str, object] = {
        "protocol": {
            "validation_cells": "all source-dataset cells excluded from the 2,500-cell development sample",
            "n_validation_cells": int(validation.sum()),
            "n_excluded_development_cells": int((~validation).sum()),
            "outer_split": "leave one complete genotype out",
            "panels": "frozen per-fold panels selected using sampled outer-training cells only",
            "rna_features": "sampled-data RNA-only PCA loadings applied to source raw counts",
            "biological_replication": False,
        },
        "pca_transform_diagnostics": transform_diagnostics,
        "strategy_metrics": _strategy_summary(
            metrics, replicates=args.bootstrap_replicates, seed=args.seed
        ),
        "paired_deltas_selected_panel_vs_rna_only": versus_rna,
        "paired_deltas_selected_panel_vs_random_panel": versus_random,
        "decision": {
            "cell_holdout_validation_passed": bool(
                reconstruction["mean"] >= 0.03
                and reconstruction["ci95_low"] > 0.0
                and effect["mean"] >= 0.05
                and effect["ci95_low"] > 0.0
            )
        },
    }
    return metrics, used_panels, summary


def write_outputs(
    metrics: pd.DataFrame,
    panels: pd.DataFrame,
    summary: dict[str, object],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "per_donor_metrics.csv", index=False)
    panels.to_csv(output_dir / "panels.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    selected = summary["strategy_metrics"]["residual_greedy|rna_plus_panel"]
    baseline = summary["strategy_metrics"]["residual_greedy|rna_only"]
    lines = [
        "# Full-cell holdout validation",
        "",
        f"Unsampled cells: {summary['protocol']['n_validation_cells']}",
        f"Passed: **{summary['decision']['cell_holdout_validation_passed']}**",
        "",
        "| Endpoint | RNA only | RNA + frozen panel |",
        "|---|---:|---:|",
        f"| Unmeasured protein rho | {baseline['protein_macro_spearman']['mean']:.3f} | "
        f"{selected['protein_macro_spearman']['mean']:.3f} |",
        f"| Complete profile rho | {baseline['complete_profile_macro_spearman']['mean']:.3f} | "
        f"{selected['complete_profile_macro_spearman']['mean']:.3f} |",
        f"| Matched-B6 effect rho | {baseline['matched_b6_effect_spearman']['mean']:.3f} | "
        f"{selected['matched_b6_effect_spearman']['mean']:.3f} |",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    outputs = evaluate(args)
    write_outputs(*outputs, args.output_dir)
    print((args.output_dir / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
