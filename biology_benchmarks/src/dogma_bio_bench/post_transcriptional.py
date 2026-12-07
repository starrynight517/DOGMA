from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .graph import load_graph
from .protein_transfer import (
    TECHNICAL_PROTEIN_PATTERNS,
    _clr,
    _effect_metrics,
    _finite_spearman,
    _group_mean_prediction,
    _prediction_metrics,
    _protein_name,
    _strata_labels,
)
from .statistics import bootstrap_mean_ci


METRIC_NAMES = (
    "protein_macro_spearman",
    "mae_over_train_sd",
    "cell_type_marker_spearman",
    "cell_type_top_marker_precision",
    "matched_b6_effect_spearman",
    "matched_b6_top_effect_precision",
    "matched_b6_top_effect_sign",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test whether RNA cell state predicts surface protein beyond its cognate transcript"
    )
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--mouse-h5ad", type=Path, required=True)
    parser.add_argument("--protein-gene-map", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split-unit", choices=("donor", "genotype"), default="genotype")
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--marker-k", type=int, default=10)
    parser.add_argument(
        "--strata-column",
        default="cell_type",
        help="Observation column used only to form marker/effect pseudobulks.",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _cognate_predictions(
    train_transcripts: np.ndarray,
    query_transcripts: np.ndarray,
    train_targets: np.ndarray,
    *,
    alpha: float,
) -> np.ndarray:
    prediction = np.empty((query_transcripts.shape[0], train_targets.shape[1]), dtype=np.float64)
    for index in range(train_targets.shape[1]):
        model = Ridge(alpha=alpha)
        model.fit(train_transcripts[:, [index]], train_targets[:, index])
        prediction[:, index] = model.predict(query_transcripts[:, [index]])
    return prediction


def _state_plus_cognate_predictions(
    train_features: np.ndarray,
    query_features: np.ndarray,
    train_transcripts: np.ndarray,
    query_transcripts: np.ndarray,
    train_targets: np.ndarray,
    *,
    alpha: float,
) -> np.ndarray:
    prediction = np.empty((query_features.shape[0], train_targets.shape[1]), dtype=np.float64)
    for index in range(train_targets.shape[1]):
        model = Ridge(alpha=alpha)
        model.fit(
            np.column_stack([train_features, train_transcripts[:, index]]),
            train_targets[:, index],
        )
        prediction[:, index] = model.predict(
            np.column_stack([query_features, query_transcripts[:, index]])
        )
    return prediction


def _load_modalities(
    graph_path: Path,
    h5ad_path: Path,
    map_path: Path,
    strata_column: str,
    seed: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    pd.DataFrame,
    list[dict[str, str]],
]:
    graph = load_graph(str(graph_path))
    obs = graph.obs.sort_values("graph_index").reset_index(drop=True)
    mouse_nodes = np.flatnonzero(obs.species.astype(str).to_numpy() == "Mus_musculus")
    mouse_obs = obs.iloc[mouse_nodes].reset_index(drop=True)
    sampled_rows = mouse_obs.sampled_h5ad_row.to_numpy(dtype=np.int64)

    mapping = pd.read_csv(map_path, sep="\t", dtype=str)
    if mapping.duplicated("protein").any() or mapping.duplicated("gene").any():
        raise ValueError("Protein-gene map must be one-to-one")

    adata = ad.read_h5ad(h5ad_path, backed="r")
    try:
        protein_names_all = np.asarray(
            [_protein_name(value) for value in adata.uns["protein_names"]], dtype=object
        )
        protein_lookup = {name: index for index, name in enumerate(protein_names_all)}
        gene_lookup = {
            str(name): index for index, name in enumerate(adata.var.gene_name.astype(str).tolist())
        }
        missing: list[dict[str, str]] = []
        retained = []
        for record in mapping.to_dict("records"):
            protein = str(record["protein"])
            gene = str(record["gene"])
            reasons = []
            if protein not in protein_lookup:
                reasons.append("protein_missing")
            if gene not in gene_lookup:
                reasons.append("gene_missing")
            if any(pattern in protein for pattern in TECHNICAL_PROTEIN_PATTERNS):
                reasons.append("technical_protein")
            if reasons:
                missing.append({"protein": protein, "gene": gene, "reason": ";".join(reasons)})
            else:
                retained.append(record)
        retained_map = pd.DataFrame(retained)
        protein_indices = [protein_lookup[name] for name in retained_map.protein]
        gene_indices = [gene_lookup[name] for name in retained_map.gene]
        raw_proteins = np.asarray(adata.obsm["protein_expression"])[sampled_rows][:, protein_indices]
        sampled_expression = adata.X[sampled_rows]
        transcripts = sampled_expression[:, gene_indices]
        if hasattr(transcripts, "toarray"):
            transcripts = transcripts.toarray()
        transcripts = np.asarray(transcripts, dtype=np.float64)
    finally:
        adata.file.close()

    proteins = _clr(raw_proteins)
    features = graph.x[mouse_nodes].detach().cpu().numpy().astype(np.float64)
    strata = _strata_labels(mouse_obs, features, strata_column, seed=seed)
    return (
        proteins,
        transcripts,
        features,
        mouse_obs.donor_id.astype(str).to_numpy(),
        mouse_obs.genotype.astype(str).to_numpy(),
        mouse_obs.Experiment.astype(str).to_numpy(),
        strata,
        retained_map.protein.to_numpy(dtype=object),
        retained_map.reset_index(drop=True),
        missing,
    )


def evaluate(
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    (
        proteins,
        transcripts,
        features,
        donors,
        genotypes,
        experiments,
        cell_types,
        protein_names,
        mapping,
        missing,
    ) = _load_modalities(
        args.graph,
        args.mouse_h5ad,
        args.protein_gene_map,
        args.strata_column,
        args.seed,
    )

    if args.split_unit == "donor":
        folds = [(value, donors == value) for value in sorted(np.unique(donors).tolist())]
    else:
        folds = [
            (value, genotypes == value)
            for value in sorted(set(genotypes.tolist()) - {"B6"})
        ]

    metric_rows: list[dict[str, object]] = []
    protein_rows: list[dict[str, object]] = []
    effect_rows: list[dict[str, object]] = []
    protein_mask = np.ones(proteins.shape[1], dtype=bool)
    for held_out, query in folds:
        train = ~query
        state_model = Ridge(alpha=args.ridge_alpha)
        state_model.fit(features[train], proteins[train])
        predictions = {
            "cognate_mrna": _cognate_predictions(
                transcripts[train], transcripts[query], proteins[train], alpha=args.ridge_alpha
            ),
            "rna_state_ridge": state_model.predict(features[query]),
            "state_plus_cognate": _state_plus_cognate_predictions(
                features[train],
                features[query],
                transcripts[train],
                transcripts[query],
                proteins[train],
                alpha=args.ridge_alpha,
            ),
            (
                "cell_type_mean_oracle"
                if args.strata_column == "cell_type"
                else "rna_cluster_mean_oracle"
            ): _group_mean_prediction(
                proteins[train], cell_types[train], cell_types[query]
            ),
            "global_mean": np.broadcast_to(
                proteins[train].mean(axis=0), (int(query.sum()), proteins.shape[1])
            ).copy(),
        }

        query_donors = donors[query]
        for held_out_donor in sorted(np.unique(query_donors).tolist()):
            donor_query = query_donors == held_out_donor
            truth = proteins[query][donor_query]
            genotype = str(genotypes[query][donor_query][0])
            experiment = str(experiments[query][donor_query][0])
            donor_types = cell_types[query][donor_query]
            b6 = train & (genotypes == "B6") & (experiments == experiment)
            if not b6.any():
                b6 = train & (genotypes == "B6")

            for method, fold_prediction in predictions.items():
                prediction = fold_prediction[donor_query]
                metrics = _prediction_metrics(
                    truth,
                    prediction,
                    proteins[train],
                    donor_types,
                    marker_k=args.marker_k,
                    protein_mask=protein_mask,
                )
                if genotype != "B6" and b6.any():
                    effect_metrics, records = _effect_metrics(
                        truth,
                        prediction,
                        donor_types,
                        proteins[b6],
                        cell_types[b6],
                        marker_k=args.marker_k,
                        protein_mask=protein_mask,
                    )
                    metrics.update(effect_metrics)
                    for label, true_effect, predicted_effect in records:
                        for index, protein in enumerate(protein_names):
                            effect_rows.append(
                                {
                                    "held_out_fold": held_out,
                                    "held_out_donor": held_out_donor,
                                    "genotype": genotype,
                                    "experiment": experiment,
                                    "method": method,
                                    "strata_column": args.strata_column,
                                    "stratum": label,
                                    "cell_type": label,
                                    "protein": protein,
                                    "gene": mapping.iloc[index].gene,
                                    "true_effect": float(true_effect[index]),
                                    "predicted_effect": float(predicted_effect[index]),
                                }
                            )
                metric_rows.append(
                    {
                        "held_out_fold": held_out,
                        "held_out_donor": held_out_donor,
                        "genotype": genotype,
                        "experiment": experiment,
                        "method": method,
                        "strata_column": args.strata_column,
                        "n_query": int(donor_query.sum()),
                        **metrics,
                    }
                )
                scale = np.std(proteins[train], axis=0)
                scale[scale < 1e-6] = 1.0
                for index, protein in enumerate(protein_names):
                    protein_rows.append(
                        {
                            "held_out_fold": held_out,
                            "held_out_donor": held_out_donor,
                            "genotype": genotype,
                            "experiment": experiment,
                            "method": method,
                            "protein": protein,
                            "gene": mapping.iloc[index].gene,
                            "spearman": _finite_spearman(truth[:, index], prediction[:, index]),
                            "mae_over_train_sd": float(
                                np.mean(np.abs(truth[:, index] - prediction[:, index])) / scale[index]
                            ),
                        }
                    )
        print(
            f"completed context fold {args.split_unit}={held_out} cells={int(query.sum())}",
            flush=True,
        )

    metrics = pd.DataFrame(metric_rows)
    per_protein = pd.DataFrame(protein_rows)
    effects = pd.DataFrame(effect_rows)
    inference_column = "held_out_donor" if args.split_unit == "donor" else "genotype"
    summary: dict[str, object] = {
        "protocol": {
            "endpoint": "raw CITE-seq protein_expression",
            "outer_split": f"leave one biological {args.split_unit} out",
            "inference_unit": inference_column,
            "effect_stratification": args.strata_column,
            "mapped_proteins": int(len(mapping)),
            "mapping_entries_excluded": missing,
            "claim_boundary": (
                "RNA context beyond one cognate transcript nominates context-dependent protein "
                "regulation; it does not by itself prove a post-transcriptional mechanism."
            ),
        },
        "metrics": {},
        "paired_deltas_vs_cognate_mrna": {},
    }
    for method, frame in metrics.groupby("method"):
        summary["metrics"][method] = {}
        for metric in METRIC_NAMES:
            values = frame.groupby(inference_column)[metric].mean().dropna().to_numpy(dtype=float)
            if values.size:
                summary["metrics"][method][metric] = bootstrap_mean_ci(
                    values, replicates=args.bootstrap_replicates, seed=args.seed
                )

    baseline = (
        metrics[metrics.method == "cognate_mrna"].groupby(inference_column)[list(METRIC_NAMES)].mean()
    )
    for method in sorted(set(metrics.method) - {"cognate_mrna"}):
        frame = metrics[metrics.method == method].groupby(inference_column)[list(METRIC_NAMES)].mean()
        common = baseline.index.intersection(frame.index)
        for metric in METRIC_NAMES:
            available = common[
                baseline.loc[common, metric].notna() & frame.loc[common, metric].notna()
            ]
            if available.empty:
                continue
            sign = -1.0 if metric == "mae_over_train_sd" else 1.0
            delta = sign * (
                frame.loc[available, metric].to_numpy(dtype=float)
                - baseline.loc[available, metric].to_numpy(dtype=float)
            )
            summary["paired_deltas_vs_cognate_mrna"][f"{method}|{metric}"] = bootstrap_mean_ci(
                delta, replicates=args.bootstrap_replicates, seed=args.seed
            )

    unit_protein = (
        per_protein.groupby([inference_column, "protein", "gene", "method"], as_index=False)
        .agg(spearman=("spearman", "mean"))
    )
    pivot = unit_protein.pivot_table(
        index=[inference_column, "protein", "gene"], columns="method", values="spearman"
    ).reset_index()
    aggregate = (
        pivot.groupby(["protein", "gene"], as_index=False)
        .agg(
            cognate_mrna_spearman=("cognate_mrna", "mean"),
            rna_state_spearman=("rna_state_ridge", "mean"),
            state_plus_cognate_spearman=("state_plus_cognate", "mean"),
        )
    )
    support = pivot.assign(
        state_better=pivot.rna_state_ridge > pivot.cognate_mrna,
        plus_better=pivot.state_plus_cognate > pivot.cognate_mrna,
    ).groupby(["protein", "gene"], as_index=False).agg(
        state_better_fraction=("state_better", "mean"),
        plus_better_fraction=("plus_better", "mean"),
        n_units=(inference_column, "nunique"),
    )
    candidates = aggregate.merge(support, on=["protein", "gene"], how="left")
    candidates["state_minus_cognate"] = (
        candidates.rna_state_spearman - candidates.cognate_mrna_spearman
    )
    candidates["plus_minus_cognate"] = (
        candidates.state_plus_cognate_spearman - candidates.cognate_mrna_spearman
    )
    candidates = candidates.sort_values(
        ["state_minus_cognate", "rna_state_spearman"], ascending=False
    ).reset_index(drop=True)
    return metrics, per_protein, effects, candidates, summary


def write_outputs(
    metrics: pd.DataFrame,
    per_protein: pd.DataFrame,
    effects: pd.DataFrame,
    candidates: pd.DataFrame,
    summary: dict[str, object],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "per_donor_metrics.csv", index=False)
    per_protein.to_csv(output_dir / "per_protein_metrics.csv", index=False)
    effects.to_csv(output_dir / "per_effect.csv", index=False)
    candidates.to_csv(output_dir / "context_regulation_candidates.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# RNA-context protein prediction",
        "",
        "Raw CITE-seq proteins are hidden in each outer fold. The cognate-mRNA baseline uses only",
        "the RNA abundance of the gene encoding the assayed protein.",
        "",
        "| Method | Metric | Mean | 95% outer-unit bootstrap CI | n units |",
        "|---|---|---:|---:|---:|",
    ]
    for method, metric_map in summary["metrics"].items():
        for metric, values in metric_map.items():
            lines.append(
                f"| {method} | {metric} | {values['mean']:.4f} | "
                f"[{values['ci95_low']:.4f}, {values['ci95_high']:.4f}] | {values['n']} |"
            )
    lines.extend(
        [
            "",
            "## Leading context-dependent candidates",
            "",
            "These are candidates, not proof of a post-transcriptional mechanism.",
            "",
            "| Protein | Gene | Cognate RNA rho | RNA-state rho | Delta | Support fraction |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in candidates.head(20).itertuples(index=False):
        lines.append(
            f"| {row.protein} | {row.gene} | {row.cognate_mrna_spearman:.3f} | "
            f"{row.rna_state_spearman:.3f} | {row.state_minus_cognate:.3f} | "
            f"{row.state_better_fraction:.2f} |"
        )
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    outputs = evaluate(args)
    write_outputs(*outputs, args.output_dir)
    print((args.output_dir / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
