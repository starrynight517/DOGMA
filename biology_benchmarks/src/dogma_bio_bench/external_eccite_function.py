from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import hypergeom
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from .protein_transfer import _finite_spearman, _safe_nanmean
from .statistics import bootstrap_mean_ci


PROTEIN_TO_GENE = {
    "CD86": "CD86",
    "PDL1": "CD274",
    "PDL2": "PDCD1LG2",
    "CD366": "HAVCR2",
}


@dataclass
class EcciteData:
    metadata: pd.DataFrame
    adt_counts: np.ndarray
    protein_names: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate causal surface-protein function discovery on GSE153056 "
            "ECCITE-seq with perturbation-and-replicate holdout"
        )
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-variable-genes", type=int, default=2000)
    parser.add_argument("--n-components", type=int, default=15)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--knn-neighbors", type=int, default=5)
    parser.add_argument("--rna-chunk-genes", type=int, default=256)
    parser.add_argument("--min-cells-per-group", type=int, default=30)
    parser.add_argument("--strong-effect-threshold", type=float, default=0.20)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _assert_same_barcodes(
    expected: pd.Index,
    observed: pd.Index,
    *,
    label: str,
) -> None:
    if len(expected) != len(observed) or not np.array_equal(
        expected.astype(str).to_numpy(), observed.astype(str).to_numpy()
    ):
        raise ValueError(f"Cell barcodes do not align between metadata and {label}")


def load_eccite(data_dir: Path) -> EcciteData:
    metadata_path = data_dir / "GSE153056_ECCITE_metadata.tsv.gz"
    adt_path = data_dir / "GSM4633615_ECCITE_ADT_counts.tsv.gz"
    gdo_path = data_dir / "GSM4633618_ECCITE_GDO_counts.tsv.gz"
    for path in (metadata_path, adt_path, gdo_path):
        if not path.exists():
            raise FileNotFoundError(path)

    metadata = pd.read_csv(metadata_path, sep="\t", index_col=0)
    metadata.index = metadata.index.astype(str)
    metadata.index.name = "cell_id"
    required = {"guide_ID", "guide_ID.global", "gene", "crispr", "replicate"}
    if not required.issubset(metadata.columns):
        raise ValueError(
            f"ECCITE metadata is missing columns: {sorted(required - set(metadata.columns))}"
        )
    if metadata.index.duplicated().any():
        raise ValueError("ECCITE metadata contains duplicate cell barcodes")

    adt = pd.read_csv(adt_path, sep="\t", index_col=0)
    _assert_same_barcodes(metadata.index, adt.columns, label="ADT")
    gdo_columns = pd.read_csv(gdo_path, sep="\t", index_col=0, nrows=0).columns
    _assert_same_barcodes(metadata.index, gdo_columns, label="guide counts")
    if set(adt.index.astype(str)) != set(PROTEIN_TO_GENE):
        raise ValueError(f"Unexpected ADT features: {adt.index.astype(str).tolist()}")

    return EcciteData(
        metadata=metadata,
        adt_counts=adt.T.to_numpy(dtype=np.float64),
        protein_names=adt.index.astype(str).to_numpy(),
    )


def _group_design(metadata: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    labels = (
        metadata["replicate"].astype(str) + "\t" + metadata["gene"].astype(str)
    )
    codes, unique_labels = pd.factorize(labels, sort=True)
    records = []
    for index, label in enumerate(unique_labels):
        replicate, gene = str(label).split("\t", maxsplit=1)
        records.append(
            {
                "group_index": index,
                "replicate": replicate,
                "gene": gene,
                "n_cells": int(np.sum(codes == index)),
            }
        )
    return np.asarray(codes, dtype=int), pd.DataFrame(records)


def _protein_effects_from_values(
    values: np.ndarray,
    protein_names: np.ndarray,
    group_codes: np.ndarray,
    groups: pd.DataFrame,
    *,
    effect_column: str,
) -> tuple[pd.DataFrame, np.ndarray]:
    group_means = np.vstack(
        [values[group_codes == index].mean(axis=0) for index in groups.group_index]
    )
    lookup = {
        (str(row.replicate), str(row.gene)): int(row.group_index)
        for row in groups.itertuples(index=False)
    }
    rows: list[dict[str, object]] = []
    effects: list[np.ndarray] = []
    for row in groups.itertuples(index=False):
        if row.gene == "NT":
            continue
        control_index = lookup[(str(row.replicate), "NT")]
        effect = group_means[int(row.group_index)] - group_means[control_index]
        effects.append(effect)
        for protein, value in zip(protein_names, effect, strict=True):
            rows.append(
                {
                    "replicate": str(row.replicate),
                    "gene": str(row.gene),
                    "protein": str(protein),
                    "n_target_cells": int(row.n_cells),
                    "n_control_cells": int(
                        groups.loc[groups.group_index == control_index, "n_cells"].iloc[0]
                    ),
                    effect_column: float(value),
                }
            )
    return pd.DataFrame(rows), np.vstack(effects)


def _protein_effects(
    data: EcciteData,
    group_codes: np.ndarray,
    groups: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray]:
    return _protein_effects_from_values(
        np.log1p(data.adt_counts),
        data.protein_names,
        group_codes,
        groups,
        effect_column="log1p_count_effect",
    )


def _depth_adjusted_protein_effects(
    data: EcciteData,
    group_codes: np.ndarray,
    groups: pd.DataFrame,
) -> pd.DataFrame:
    metadata = data.metadata
    values = np.log1p(data.adt_counts)
    residuals = np.empty_like(values)
    replicates = metadata.replicate.astype(str).to_numpy()
    genes = metadata.gene.astype(str).to_numpy()
    rna_depth = np.log1p(metadata.nCount_RNA.to_numpy(dtype=float))
    for replicate in np.unique(replicates):
        replicate_mask = replicates == replicate
        control = replicate_mask & (genes == "NT")
        for protein in range(values.shape[1]):
            other = np.ones(values.shape[1], dtype=bool)
            other[protein] = False
            other_adt_depth = np.log1p(data.adt_counts[:, other].sum(axis=1))
            nuisance = np.column_stack([rna_depth, other_adt_depth])
            scaler = StandardScaler().fit(nuisance[control])
            design_control = scaler.transform(nuisance[control])
            model = Ridge(alpha=10.0).fit(design_control, values[control, protein])
            residuals[replicate_mask, protein] = values[replicate_mask, protein] - model.predict(
                scaler.transform(nuisance[replicate_mask])
            )
    effects, _ = _protein_effects_from_values(
        residuals,
        data.protein_names,
        group_codes,
        groups,
        effect_column="depth_adjusted_effect",
    )
    return effects


def _guide_effects(data: EcciteData) -> pd.DataFrame:
    metadata = data.metadata
    values = np.log1p(data.adt_counts)
    rows: list[dict[str, object]] = []
    for replicate in sorted(metadata.replicate.astype(str).unique()):
        replicate_mask = metadata.replicate.astype(str).to_numpy() == replicate
        nt_mask = replicate_mask & (metadata.gene.astype(str).to_numpy() == "NT")
        for guide in sorted(metadata.loc[replicate_mask, "guide_ID"].astype(str).unique()):
            guide_mask = replicate_mask & (
                metadata.guide_ID.astype(str).to_numpy() == guide
            )
            if int(guide_mask.sum()) < 10:
                continue
            gene_values = metadata.loc[guide_mask, "gene"].astype(str).unique()
            if len(gene_values) != 1:
                raise ValueError(f"Guide {guide} maps to more than one target gene")
            gene = str(gene_values[0])
            control = nt_mask & ~guide_mask if gene == "NT" else nt_mask
            if int(control.sum()) < 20:
                continue
            effect = values[guide_mask].mean(axis=0) - values[control].mean(axis=0)
            for protein, value in zip(data.protein_names, effect, strict=True):
                rows.append(
                    {
                        "replicate": replicate,
                        "gene": gene,
                        "guide": guide,
                        "protein": str(protein),
                        "n_guide_cells": int(guide_mask.sum()),
                        "n_control_cells": int(control.sum()),
                        "log1p_count_effect": float(value),
                    }
                )
    return pd.DataFrame(rows)


def _causal_consensus(
    effects: pd.DataFrame,
    guide_effects: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    null_thresholds = (
        guide_effects[guide_effects.gene == "NT"]
        .groupby("protein").log1p_count_effect
        .apply(lambda values: float(np.quantile(np.abs(values), 0.95)))
        .to_dict()
    )
    guide_target = guide_effects[guide_effects.gene != "NT"].copy()
    records: list[dict[str, object]] = []
    for (gene, protein), frame in effects.groupby(["gene", "protein"]):
        values = frame.log1p_count_effect.to_numpy(dtype=float)
        mean_effect = float(values.mean())
        matching_guides = guide_target[
            (guide_target.gene == gene) & (guide_target.protein == protein)
        ]
        guide_values = matching_guides.log1p_count_effect.to_numpy(dtype=float)
        guide_direction_fraction = float(
            np.mean(np.sign(guide_values) == np.sign(mean_effect))
        )
        replicate_direction_fraction = float(
            np.mean(np.sign(values) == np.sign(mean_effect))
        )
        threshold = float(null_thresholds[str(protein)])
        records.append(
            {
                "gene": str(gene),
                "protein": str(protein),
                "mean_log1p_count_effect": mean_effect,
                "min_replicate_effect": float(values.min()),
                "max_replicate_effect": float(values.max()),
                "n_replicates": int(len(values)),
                "replicate_direction_fraction": replicate_direction_fraction,
                "guide_direction_fraction": guide_direction_fraction,
                "n_guides_by_replicate": int(
                    matching_guides[["replicate", "guide"]].drop_duplicates().shape[0]
                ),
                "nt_guide_abs_effect_q95": threshold,
                "validated_causal_effect": bool(
                    len(values) == effects.replicate.nunique()
                    and replicate_direction_fraction == 1.0
                    and guide_direction_fraction >= 0.75
                    and abs(mean_effect) >= threshold
                ),
            }
        )
    consensus = pd.DataFrame(records).sort_values(
        "mean_log1p_count_effect", key=lambda values: np.abs(values), ascending=False
    )
    validated = consensus[consensus.validated_causal_effect].copy()

    pairwise: dict[str, float] = {}
    wide = effects.pivot(index=["gene", "protein"], columns="replicate", values="log1p_count_effect")
    replicates = sorted(wide.columns.astype(str).tolist())
    for left_index, left in enumerate(replicates):
        for right in replicates[left_index + 1 :]:
            pairwise[f"{left}|{right}"] = _finite_spearman(
                wide[left].to_numpy(), wide[right].to_numpy()
            )
    causal_summary = {
        "replicate_pair_spearman": pairwise,
        "mean_replicate_pair_spearman": float(np.mean(list(pairwise.values()))),
        "n_tested_gene_protein_effects": int(len(consensus)),
        "n_validated_causal_effects": int(len(validated)),
        "null_definition": (
            "protein-specific 95th percentile absolute effect of each NT guide "
            "versus the other NT guides"
        ),
        "validation_gate": (
            "same direction in all three replicates, at least 75% guide-direction "
            "agreement, and mean absolute effect above the NT-guide null threshold"
        ),
    }
    return consensus, validated, causal_summary


def _rna_pseudobulk_effects(
    path: Path,
    metadata: pd.DataFrame,
    group_codes: np.ndarray,
    groups: pd.DataFrame,
    *,
    chunk_genes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    header = pd.read_csv(path, sep="\t", index_col=0, nrows=0).columns
    _assert_same_barcodes(metadata.index, header, label="RNA")
    n_groups = len(groups)
    indicator = sparse.csr_matrix(
        (
            np.ones(len(group_codes), dtype=np.float32),
            (group_codes, np.arange(len(group_codes))),
        ),
        shape=(n_groups, len(group_codes)),
    )
    names: list[str] = []
    chunks: list[np.ndarray] = []
    reader = pd.read_csv(
        path,
        sep="\t",
        index_col=0,
        chunksize=chunk_genes,
    )
    for chunk_number, chunk in enumerate(reader, start=1):
        names.extend(chunk.index.astype(str).tolist())
        group_sums = indicator @ chunk.to_numpy(dtype=np.float32, copy=False).T
        chunks.append(np.asarray(group_sums, dtype=np.float32))
        if chunk_number % 20 == 0:
            print(
                f"aggregated RNA chunks={chunk_number} genes={len(names)}",
                flush=True,
            )
    counts = np.concatenate(chunks, axis=1)
    gene_names = np.asarray(names, dtype=object)
    if len(np.unique(gene_names)) != len(gene_names):
        raise ValueError("RNA matrix contains duplicate gene names")
    totals = counts.sum(axis=1)
    log_cpm = np.log1p(counts * (1e6 / np.maximum(totals, 1.0))[:, None])
    lookup = {
        (str(row.replicate), str(row.gene)): int(row.group_index)
        for row in groups.itertuples(index=False)
    }
    effects: list[np.ndarray] = []
    records: list[dict[str, object]] = []
    for row in groups.itertuples(index=False):
        if row.gene == "NT":
            continue
        control_index = lookup[(str(row.replicate), "NT")]
        effects.append(log_cpm[int(row.group_index)] - log_cpm[control_index])
        records.append(
            {
                "replicate": str(row.replicate),
                "gene": str(row.gene),
                "n_cells": int(row.n_cells),
            }
        )
    return (
        np.vstack(effects).astype(np.float64),
        gene_names,
        log_cpm.mean(axis=0).astype(np.float64),
        pd.DataFrame(records),
    )


def _eligible_rna_features(
    gene_names: np.ndarray,
    mean_log_cpm: np.ndarray,
    perturbation_genes: set[str],
) -> np.ndarray:
    names = gene_names.astype(str)
    excluded_names = {name.upper() for name in perturbation_genes}
    excluded_names.update(name.upper() for name in PROTEIN_TO_GENE.values())
    excluded = np.asarray([name.upper() in excluded_names for name in names])
    excluded |= np.char.startswith(names, "MT-")
    excluded |= np.char.startswith(names, "RPL")
    excluded |= np.char.startswith(names, "RPS")
    return (~excluded) & np.isfinite(mean_log_cpm) & (mean_log_cpm >= np.log1p(1.0))


def _rna_transfer_predictions(
    features: np.ndarray,
    gene_names: np.ndarray,
    mean_log_cpm: np.ndarray,
    samples: pd.DataFrame,
    protein_effects: np.ndarray,
    protein_names: np.ndarray,
    *,
    n_variable_genes: int,
    n_components: int,
    ridge_alpha: float,
    knn_neighbors: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    perturbation_genes = set(samples.gene.astype(str))
    eligible = _eligible_rna_features(
        gene_names,
        mean_log_cpm,
        perturbation_genes,
    )
    cognate_lookup = {str(name): index for index, name in enumerate(gene_names)}
    cognate = np.asarray(
        [cognate_lookup[PROTEIN_TO_GENE[str(name)]] for name in protein_names],
        dtype=int,
    )
    rows: list[dict[str, object]] = []
    diagnostics: list[dict[str, object]] = []
    sample_genes = samples.gene.astype(str).to_numpy()
    sample_replicates = samples.replicate.astype(str).to_numpy()

    for query_index in range(len(samples)):
        query_gene = sample_genes[query_index]
        query_replicate = sample_replicates[query_index]
        train = (sample_genes != query_gene) & (sample_replicates != query_replicate)
        if int(train.sum()) < 20:
            raise ValueError("Too few groups after perturbation-and-replicate holdout")
        candidate = np.flatnonzero(eligible)
        variance = np.var(features[train][:, candidate], axis=0)
        order = np.argsort(variance, kind="stable")[::-1]
        selected = candidate[order[: min(n_variable_genes, len(candidate))]]
        scaler = StandardScaler().fit(features[train][:, selected])
        train_scaled = scaler.transform(features[train][:, selected])
        query_scaled = scaler.transform(features[[query_index]][:, selected])
        components = min(n_components, int(train.sum()) - 1, len(selected))
        pca = PCA(n_components=components, random_state=seed + query_index).fit(train_scaled)
        train_embedding = pca.transform(train_scaled)
        query_embedding = pca.transform(query_scaled)
        response_scale = np.std(protein_effects[train], axis=0)
        response_scale[response_scale < 1e-8] = 1.0
        standardized_response = (
            protein_effects[train] - protein_effects[train].mean(axis=0)
        ) / response_scale[None, :]
        supervised_scores = np.max(
            np.abs(train_scaled.T @ standardized_response) / max(int(train.sum()), 1),
            axis=1,
        )
        supervised = np.argsort(supervised_scores, kind="stable")[::-1][
            : min(200, train_scaled.shape[1])
        ]
        predictions = {
            "rna_program_ridge": Ridge(alpha=ridge_alpha).fit(
                train_embedding, protein_effects[train]
            ).predict(query_embedding)[0],
            "rna_direct_ridge": Ridge(alpha=ridge_alpha).fit(
                train_scaled, protein_effects[train]
            ).predict(query_scaled)[0],
            "rna_supervised_ridge": Ridge(alpha=ridge_alpha).fit(
                train_scaled[:, supervised], protein_effects[train]
            ).predict(query_scaled[:, supervised])[0],
            "rna_pls": PLSRegression(
                n_components=min(4, int(train.sum()) - 1),
                scale=False,
                max_iter=1000,
            ).fit(train_scaled, protein_effects[train]).predict(query_scaled)[0],
            "rna_program_knn": KNeighborsRegressor(
                n_neighbors=min(knn_neighbors, int(train.sum())),
                weights="distance",
            ).fit(train_embedding, protein_effects[train]).predict(query_embedding)[0],
            "cognate_rna_ridge": Ridge(alpha=ridge_alpha).fit(
                features[train][:, cognate], protein_effects[train]
            ).predict(features[[query_index]][:, cognate])[0],
            "global_mean": protein_effects[train].mean(axis=0),
        }
        diagnostics.append(
            {
                "query_gene": query_gene,
                "query_replicate": query_replicate,
                "n_train_groups": int(train.sum()),
                "n_selected_genes": int(len(selected)),
                "n_components": int(components),
                "pca_explained_variance_ratio_sum": float(
                    pca.explained_variance_ratio_.sum()
                ),
            }
        )
        for method, prediction in predictions.items():
            for protein_index, protein in enumerate(protein_names):
                rows.append(
                    {
                        "query_gene": query_gene,
                        "query_replicate": query_replicate,
                        "protein": str(protein),
                        "method": method,
                        "true_effect": float(protein_effects[query_index, protein_index]),
                        "predicted_effect": float(prediction[protein_index]),
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(diagnostics)


def _transfer_summary(
    predictions: pd.DataFrame,
    *,
    strong_effect_threshold: float,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, object]:
    method_metrics: dict[str, object] = {}
    per_gene_by_method: dict[str, pd.DataFrame] = {}
    consensus_per_gene_by_method: dict[str, pd.Series] = {}
    for method, frame in predictions.groupby("method"):
        per_gene_rows = []
        for gene, gene_frame in frame.groupby("query_gene"):
            truth = gene_frame.true_effect.to_numpy(dtype=float)
            predicted = gene_frame.predicted_effect.to_numpy(dtype=float)
            per_gene_rows.append(
                {
                    "gene": gene,
                    "spearman": _finite_spearman(truth, predicted),
                    "mae": float(np.mean(np.abs(truth - predicted))),
                }
            )
        per_gene = pd.DataFrame(per_gene_rows).set_index("gene")
        per_gene_by_method[method] = per_gene
        protein_correlations = [
            _finite_spearman(
                protein_frame.true_effect.to_numpy(),
                protein_frame.predicted_effect.to_numpy(),
            )
            for _, protein_frame in frame.groupby("protein")
        ]
        strong = np.abs(frame.true_effect.to_numpy()) >= strong_effect_threshold
        aggregate = frame.groupby(["query_gene", "protein"], as_index=False)[
            ["true_effect", "predicted_effect"]
        ].mean()
        consensus_per_gene = aggregate.groupby("query_gene").apply(
            lambda gene_frame: _finite_spearman(
                gene_frame.true_effect.to_numpy(),
                gene_frame.predicted_effect.to_numpy(),
            ),
            include_groups=False,
        )
        consensus_per_gene_by_method[method] = consensus_per_gene
        top_k = min(20, len(aggregate))
        predicted_top = aggregate.iloc[
            np.argsort(np.abs(aggregate.predicted_effect.to_numpy()))[::-1][:top_k]
        ]
        true_top_pairs = set(
            aggregate.iloc[
                np.argsort(np.abs(aggregate.true_effect.to_numpy()))[::-1][:top_k]
            ][["query_gene", "protein"]].itertuples(index=False, name=None)
        )
        predicted_pairs = list(
            predicted_top[["query_gene", "protein"]].itertuples(index=False, name=None)
        )
        n_top_hits = int(sum(pair in true_top_pairs for pair in predicted_pairs))
        top_overlap = float(n_top_hits / top_k)
        method_metrics[method] = {
            "pooled_effect_spearman": _finite_spearman(
                frame.true_effect.to_numpy(), frame.predicted_effect.to_numpy()
            ),
            "protein_macro_spearman": _safe_nanmean(protein_correlations),
            "consensus_gene_protein_spearman": _finite_spearman(
                aggregate.true_effect.to_numpy(),
                aggregate.predicted_effect.to_numpy(),
            ),
            "consensus_gene_macro_spearman": bootstrap_mean_ci(
                consensus_per_gene.to_numpy(),
                replicates=bootstrap_replicates,
                seed=seed,
            ),
            "gene_macro_spearman": bootstrap_mean_ci(
                per_gene.spearman.to_numpy(),
                replicates=bootstrap_replicates,
                seed=seed,
            ),
            "gene_macro_mae": bootstrap_mean_ci(
                per_gene.mae.to_numpy(),
                replicates=bootstrap_replicates,
                seed=seed,
            ),
            "strong_effect_sign_accuracy": float(
                np.mean(
                    np.sign(frame.loc[strong, "true_effect"])
                    == np.sign(frame.loc[strong, "predicted_effect"])
                )
            ),
            "n_strong_effect_observations": int(strong.sum()),
            "top20_gene_protein_overlap_precision": top_overlap,
            "top20_overlap_hits": n_top_hits,
            "top20_random_expected_precision": float(top_k / len(aggregate)),
            "top20_hypergeometric_enrichment_pvalue": float(
                hypergeom.sf(n_top_hits - 1, len(aggregate), top_k, top_k)
            ),
        }

    primary = per_gene_by_method["rna_program_ridge"]
    cognate = per_gene_by_method["cognate_rna_ridge"]
    common = primary.index.intersection(cognate.index)
    paired_rho = bootstrap_mean_ci(
        primary.loc[common, "spearman"].to_numpy()
        - cognate.loc[common, "spearman"].to_numpy(),
        replicates=bootstrap_replicates,
        seed=seed,
    )
    paired_mae = bootstrap_mean_ci(
        cognate.loc[common, "mae"].to_numpy()
        - primary.loc[common, "mae"].to_numpy(),
        replicates=bootstrap_replicates,
        seed=seed,
    )
    direct_consensus = consensus_per_gene_by_method["rna_direct_ridge"]
    cognate_consensus = consensus_per_gene_by_method["cognate_rna_ridge"]
    consensus_common = direct_consensus.index.intersection(cognate_consensus.index)
    paired_consensus = bootstrap_mean_ci(
        direct_consensus.loc[consensus_common].to_numpy()
        - cognate_consensus.loc[consensus_common].to_numpy(),
        replicates=bootstrap_replicates,
        seed=seed,
    )
    primary_metrics = method_metrics["rna_program_ridge"]
    decision = bool(
        primary_metrics["pooled_effect_spearman"] >= 0.40
        and primary_metrics["gene_macro_spearman"]["ci95_low"] > 0.0
        and paired_rho["ci95_low"] > 0.0
        and primary_metrics["top20_gene_protein_overlap_precision"] >= 0.40
    )
    return {
        "protocol": {
            "endpoint": "replicate-matched mean log1p raw ADT count effect versus NT",
            "outer_split": (
                "for every query, exclude its complete CRISPR target and its complete "
                "experimental replicate from model fitting"
            ),
            "rna_feature_exclusions": (
                "all screened target genes, all four protein-cognate genes, mitochondrial, "
                "and ribosomal genes"
            ),
            "success_gate": {
                "pooled_effect_spearman_minimum": 0.40,
                "gene_macro_spearman_ci_above_zero": True,
                "paired_gene_macro_spearman_ci_above_cognate_rna": True,
                "top20_overlap_precision_minimum": 0.40,
            },
        },
        "method_metrics": method_metrics,
        "paired_rna_program_minus_cognate_gene_macro_spearman": paired_rho,
        "paired_rna_program_mae_improvement_over_cognate": paired_mae,
        "exploratory_consensus_ranking": {
            "method": "rna_direct_ridge",
            "method_selected_after_primary_analysis": True,
            "consensus_gene_protein_spearman": method_metrics["rna_direct_ridge"][
                "consensus_gene_protein_spearman"
            ],
            "paired_consensus_gene_macro_spearman_vs_cognate": paired_consensus,
            "top20_gene_protein_overlap_precision": method_metrics[
                "rna_direct_ridge"
            ]["top20_gene_protein_overlap_precision"],
            "formal_pass_fail_assigned": False,
        },
        "decision": {"application_passed": decision},
    }


def evaluate(args: argparse.Namespace) -> tuple[
    EcciteData,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, object],
]:
    data = load_eccite(args.data_dir)
    group_codes, groups = _group_design(data.metadata)
    effects, protein_effect_matrix = _protein_effects(data, group_codes, groups)
    adjusted_effects = _depth_adjusted_protein_effects(data, group_codes, groups)
    guide_effects = _guide_effects(data)
    eligible_target_genes = set(
        groups[groups.gene != "NT"]
        .groupby("gene")
        .filter(lambda frame: int(frame.n_cells.min()) >= args.min_cells_per_group)
        .gene.astype(str)
    )
    effects["analysis_included"] = effects.gene.isin(eligible_target_genes)
    adjusted_effects["analysis_included"] = adjusted_effects.gene.isin(
        eligible_target_genes
    )
    guide_effects["analysis_included"] = guide_effects.gene.eq(
        "NT"
    ) | guide_effects.gene.isin(eligible_target_genes)
    consensus, validated, causal_summary = _causal_consensus(
        effects[effects.analysis_included],
        guide_effects[guide_effects.analysis_included],
    )
    sensitivity = effects[effects.analysis_included].merge(
        adjusted_effects[adjusted_effects.analysis_included],
        on=[
            "replicate",
            "gene",
            "protein",
            "n_target_cells",
            "n_control_cells",
            "analysis_included",
        ],
        validate="one_to_one",
    )
    sensitivity_consensus = sensitivity.groupby(
        ["gene", "protein"], as_index=False
    )[["log1p_count_effect", "depth_adjusted_effect"]].mean()
    validated_pairs = set(
        validated[["gene", "protein"]].itertuples(index=False, name=None)
    )
    validated_sensitivity = sensitivity_consensus[
        [
            (gene, protein) in validated_pairs
            for gene, protein in sensitivity_consensus[["gene", "protein"]].itertuples(
                index=False, name=None
            )
        ]
    ]
    causal_summary["endpoint_sensitivity"] = {
        "adjustment": (
            "within each replicate and protein, regress log1p ADT on RNA depth and "
            "the summed other three ADTs using NT cells only"
        ),
        "replicate_effect_spearman": _finite_spearman(
            sensitivity.log1p_count_effect.to_numpy(),
            sensitivity.depth_adjusted_effect.to_numpy(),
        ),
        "consensus_effect_spearman": _finite_spearman(
            sensitivity_consensus.log1p_count_effect.to_numpy(),
            sensitivity_consensus.depth_adjusted_effect.to_numpy(),
        ),
        "all_consensus_direction_agreement": float(
            np.mean(
                np.sign(sensitivity_consensus.log1p_count_effect)
                == np.sign(sensitivity_consensus.depth_adjusted_effect)
            )
        ),
        "validated_candidate_direction_agreement": float(
            np.mean(
                np.sign(validated_sensitivity.log1p_count_effect)
                == np.sign(validated_sensitivity.depth_adjusted_effect)
            )
        ),
    }
    rna_features, gene_names, mean_log_cpm, samples = _rna_pseudobulk_effects(
        args.data_dir / "GSM4633614_ECCITE_cDNA_counts.tsv.gz",
        data.metadata,
        group_codes,
        groups,
        chunk_genes=args.rna_chunk_genes,
    )
    if not np.array_equal(
        samples[["replicate", "gene"]].to_numpy(),
        effects[["replicate", "gene"]].drop_duplicates().to_numpy(),
    ):
        raise ValueError("RNA and protein pseudobulk group order differs")
    included_groups = samples.gene.isin(eligible_target_genes).to_numpy()
    rna_features = rna_features[included_groups]
    samples = samples.loc[included_groups].reset_index(drop=True)
    protein_effect_matrix = protein_effect_matrix[included_groups]
    predictions, diagnostics = _rna_transfer_predictions(
        rna_features,
        gene_names,
        mean_log_cpm,
        samples,
        protein_effect_matrix,
        data.protein_names,
        n_variable_genes=args.n_variable_genes,
        n_components=args.n_components,
        ridge_alpha=args.ridge_alpha,
        knn_neighbors=args.knn_neighbors,
        seed=args.seed,
    )
    transfer_summary = _transfer_summary(
        predictions,
        strong_effect_threshold=args.strong_effect_threshold,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    summary: dict[str, object] = {
        "dataset": {
            "accession": "GSE153056",
            "species": "Homo sapiens",
            "cell_system": "THP-1",
            "n_cells": int(len(data.metadata)),
            "n_replicates": int(data.metadata.replicate.nunique()),
            "n_raw_target_genes": int(
                data.metadata.loc[data.metadata.gene != "NT", "gene"].nunique()
            ),
            "n_target_genes": int(len(eligible_target_genes)),
            "excluded_low_cell_target_genes": sorted(
                set(data.metadata.loc[data.metadata.gene != "NT", "gene"].astype(str))
                - eligible_target_genes
            ),
            "minimum_cells_per_target_replicate": int(args.min_cells_per_group),
            "n_nt_cells": int((data.metadata.gene == "NT").sum()),
            "n_rna_genes": int(len(gene_names)),
            "protein_endpoints": data.protein_names.tolist(),
            "modalities": ["RNA", "ADT", "CRISPR guide", "sample metadata"],
        },
        "causal_ground_truth": causal_summary,
        "rna_to_causal_protein_transfer": transfer_summary,
        "overall_decision": {
            "causal_effects_detected": bool(len(validated) > 0),
            "rna_function_discovery_passed": transfer_summary["decision"][
                "application_passed"
            ],
        },
    }
    return (
        data,
        effects,
        adjusted_effects,
        guide_effects,
        consensus,
        validated,
        predictions,
        diagnostics,
        summary,
    )


def write_outputs(
    data: EcciteData,
    effects: pd.DataFrame,
    adjusted_effects: pd.DataFrame,
    guide_effects: pd.DataFrame,
    consensus: pd.DataFrame,
    validated: pd.DataFrame,
    predictions: pd.DataFrame,
    diagnostics: pd.DataFrame,
    summary: dict[str, object],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    effects.to_csv(output_dir / "causal_effects_by_replicate.csv", index=False)
    adjusted_effects.to_csv(
        output_dir / "causal_effects_depth_adjusted.csv", index=False
    )
    guide_effects.to_csv(output_dir / "guide_effects.csv", index=False)
    consensus.to_csv(output_dir / "causal_effects_consensus.csv", index=False)
    validated.to_csv(output_dir / "validated_causal_candidates.csv", index=False)
    predictions.to_csv(output_dir / "rna_transfer_predictions.csv", index=False)
    diagnostics.to_csv(output_dir / "rna_transfer_fold_diagnostics.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    transfer = summary["rna_to_causal_protein_transfer"]
    primary = transfer["method_metrics"]["rna_program_ridge"]
    lines = [
        "# GSE153056 perturbation-to-protein function validation",
        "",
        f"Analyzed {summary['dataset']['n_cells']:,} cells, "
        f"{summary['dataset']['n_target_genes']} CRISPR targets, and "
        f"{summary['dataset']['n_replicates']} replicates.",
        "",
        f"Validated causal gene-protein effects: "
        f"**{summary['causal_ground_truth']['n_validated_causal_effects']}**",
        f"RNA function-discovery application passed: "
        f"**{transfer['decision']['application_passed']}**",
        "",
        f"Strict held-out pooled effect Spearman: "
        f"**{primary['pooled_effect_spearman']:.4f}**",
        f"Top-20 gene-protein overlap precision: "
        f"**{primary['top20_gene_protein_overlap_precision']:.3f}**",
        "",
        "The outer test excludes both the query CRISPR target and the query replicate. "
        "See `summary.json` and the CSV files for all estimates.",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    outputs = evaluate(args)
    write_outputs(*outputs, args.output_dir)
    print((args.output_dir / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
