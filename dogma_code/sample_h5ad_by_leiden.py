#!/usr/bin/env python3
"""Create representative, label-free h5ad downsampled datasets for DOGMA.

Clustering is performed independently for each benchmark domain: per species
for graph1/graph3 and per organ for graph2. Original expression, layers, raw
matrices, and metadata are preserved in the sampled outputs.
"""

from __future__ import annotations

import argparse
import gc
import heapq
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


SCRIPT_PATH = Path(__file__).resolve()
WORKSPACE_ROOT = SCRIPT_PATH.parents[2]
DEFAULT_INPUT_ROOT = WORKSPACE_ROOT / "data" / "datasets"
DEFAULT_OUTPUT_ROOT = WORKSPACE_ROOT / "data" / "datasets_sampled_leiden"


@dataclass(frozen=True)
class SourceSpec:
    input_relative: str
    output_relative: str


@dataclass(frozen=True)
class GroupSpec:
    group_id: str
    benchmark: str
    species: str
    display_name: str
    sources: tuple[SourceSpec, ...]


GROUP_SPECS: tuple[GroupSpec, ...] = (
    GroupSpec(
        "graph1_chimpanzee",
        "graph1",
        "Pan_troglodytes",
        "Chimpanzee",
        (SourceSpec("graph1/Chimpanzee.h5ad", "graph1/Chimpanzee.h5ad"),),
    ),
    GroupSpec(
        "graph1_mouse",
        "graph1",
        "Mus_musculus",
        "Mus musculus",
        (SourceSpec("graph1/Mus musculus.h5ad", "graph1/Mus musculus.h5ad"),),
    ),
    GroupSpec(
        "graph1_marmoset",
        "graph1",
        "Callithrix_jacchus",
        "Marmoset",
        (
            SourceSpec(
                "graph1/sources/Marmoset_dlPFC.h5ad",
                "graph1/marmoset.h5ad",
            ),
        ),
    ),
    GroupSpec(
        "graph2_lung",
        "graph2",
        "Homo_sapiens",
        "Homo sapiens lung",
        (
            SourceSpec("graph2/Lung.h5ad", "graph2/Lung.h5ad"),
        ),
    ),
    GroupSpec(
        "graph2_small_intestine",
        "graph2",
        "Homo_sapiens",
        "Homo sapiens small intestine",
        (
            SourceSpec(
                "graph2/Small Intestine.h5ad",
                "graph2/Small Intestine.h5ad",
            ),
        ),
    ),
    GroupSpec(
        "graph2_tongue",
        "graph2",
        "Homo_sapiens",
        "Homo sapiens tongue",
        (
            SourceSpec("graph2/Tongue.h5ad", "graph2/Tongue.h5ad"),
        ),
    ),
    GroupSpec(
        "graph3_human",
        "graph3",
        "Homo_sapiens",
        "Homo sapiens blood",
        (SourceSpec("graph3/Human_blood.h5ad", "graph3/Human_blood.h5ad"),),
    ),
    GroupSpec(
        "graph3_macaque",
        "graph3",
        "Macaca_mulatta",
        "Macaque",
        (SourceSpec("graph3/Macaque.h5ad", "graph3/Macaque.h5ad"),),
    ),
    GroupSpec(
        "graph3_marmoset",
        "graph3",
        "Callithrix_jacchus",
        "Marmoset",
        (SourceSpec("graph3/Marmoset.h5ad", "graph3/Marmoset.h5ad"),),
    ),
    GroupSpec(
        "graph3_mouse",
        "graph3",
        "Mus_musculus",
        "Mus musculus thymus",
        (SourceSpec("graph3/Mouse_thymus.h5ad", "graph3/Mouse_thymus.h5ad"),),
    ),
)


STRATIFICATION_CANDIDATES: tuple[str, ...] = (
    "dogma_source_file",
    "cell_type",
    "donor_id",
    "tissue",
    "tissue_in_publication",
    "sex",
    "development_stage",
    "batch",
    "sample_id",
    "Experiment",
    "genotype",
)

PROTECTED_COVERAGE_COLUMNS: tuple[str, ...] = (
    "dogma_source_file",
    "cell_type",
    "cell_type_ontology_term_id",
    "donor_id",
    "tissue",
    "sex",
    "development_stage",
)

AUDIT_COLUMNS: tuple[str, ...] = (
    "dogma_source_file",
    "cell_type",
    "cell_type_ontology_term_id",
    "donor_id",
    "tissue",
    "sex",
    "development_stage",
    "batch",
    "sample_id",
    "genotype",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Leiden-stratified, metadata-diverse h5ad downsampling for DOGMA"
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--groups",
        nargs="*",
        choices=[spec.group_id for spec in GROUP_SPECS],
        help="Optional subset of benchmark/species groups",
    )
    parser.add_argument("--target-cells", type=int, default=2500)
    parser.add_argument("--min-cells-per-cluster", type=int, default=25)
    parser.add_argument("--cluster-hvg", type=int, default=500)
    parser.add_argument("--pca-components", type=int, default=50)
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--leiden-resolution", type=float, default=1.0)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=16)
    parser.add_argument("--max-strata", type=int, default=500)
    parser.add_argument("--min-cells-per-gene", type=int, default=3)
    parser.add_argument("--max-mito-percent", type=float, default=5.0)
    parser.add_argument("--read-quantile-low", type=float, default=0.05)
    parser.add_argument("--read-quantile-high", type=float, default=0.95)
    parser.add_argument(
        "--skip-qc",
        action="store_true",
        help="Skip mitochondrial and read-depth candidate filtering",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--compression",
        choices=("gzip", "lzf", "none"),
        default="gzip",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.target_cells <= 0:
        raise ValueError("--target-cells must be positive")
    if args.min_cells_per_cluster < 0:
        raise ValueError("--min-cells-per-cluster cannot be negative")
    if not 0 <= args.read_quantile_low < args.read_quantile_high <= 1:
        raise ValueError("Read-depth quantiles must satisfy 0 <= low < high <= 1")
    if args.max_strata <= 0:
        raise ValueError("--max-strata must be positive")


def normalize_category(series: pd.Series) -> pd.Series:
    normalized = series.astype(object).where(series.notna(), "unknown").astype(str)
    return normalized.replace({"": "unknown", "nan": "unknown", "None": "unknown"})


def matrix_from_backed(adata: ad.AnnData) -> tuple[sparse.csr_matrix, pd.DataFrame, str]:
    if adata.raw is not None:
        matrix = adata.raw.X[:]
        var = adata.raw.var.copy()
        source = "raw.X"
    else:
        matrix = adata.X[:]
        var = adata.var.copy()
        source = "X"

    if sparse.issparse(matrix):
        matrix = matrix.tocsr().astype(np.float32, copy=False)
    else:
        matrix = sparse.csr_matrix(np.asarray(matrix, dtype=np.float32))
    return matrix, var, source


def gene_symbols(var: pd.DataFrame) -> pd.Series:
    for column in ("feature_name", "gene_name", "gene_short_name", "gene"):
        if column in var.columns and var[column].notna().any():
            return normalize_category(var[column])
    return pd.Series(var.index.astype(str), index=var.index)


def qc_candidates(
    matrix: sparse.csr_matrix,
    var: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    total_counts = np.asarray(matrix.sum(axis=1)).ravel().astype(np.float64)
    symbols = gene_symbols(var).str.upper()
    mt_mask = symbols.str.startswith("MT-").to_numpy()
    if mt_mask.any():
        mt_counts = np.asarray(matrix[:, mt_mask].sum(axis=1)).ravel()
        mt_percent = np.divide(
            mt_counts * 100.0,
            total_counts,
            out=np.zeros_like(total_counts, dtype=np.float64),
            where=total_counts > 0,
        )
    else:
        mt_percent = np.full(matrix.shape[0], np.nan, dtype=np.float64)

    positive = total_counts[np.isfinite(total_counts) & (total_counts > 0)]
    if positive.size == 0:
        raise ValueError("Expression matrix has no cells with positive total counts")
    read_low, read_high = np.quantile(
        positive, [args.read_quantile_low, args.read_quantile_high]
    )

    if args.skip_qc:
        keep = np.isfinite(total_counts) & (total_counts > 0)
    else:
        keep = (
            np.isfinite(total_counts)
            & (total_counts >= read_low)
            & (total_counts <= read_high)
        )
        if mt_mask.any():
            keep &= mt_percent <= args.max_mito_percent

    stats = {
        "input_cells": int(matrix.shape[0]),
        "retained_cells": int(keep.sum()),
        "read_count_low": float(read_low),
        "read_count_high": float(read_high),
        "mitochondrial_genes_found": int(mt_mask.sum()),
        "max_mito_percent": None if args.skip_qc else float(args.max_mito_percent),
        "qc_skipped": bool(args.skip_qc),
    }
    return np.flatnonzero(keep), total_counts, mt_percent, stats


def ordered_gene_intersection(indices: Sequence[pd.Index]) -> pd.Index:
    if not indices:
        raise ValueError("No gene indices supplied")
    common = indices[0]
    for index in indices[1:]:
        common = common[common.isin(index)]
    if common.empty:
        raise ValueError("Source files have no shared genes")
    return common


def load_group(
    spec: GroupSpec,
    args: argparse.Namespace,
) -> tuple[sparse.csr_matrix, pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    loaded: list[dict[str, Any]] = []
    for source_index, source in enumerate(spec.sources):
        path = args.input_root / source.input_relative
        if not path.exists():
            raise FileNotFoundError(f"Missing input file: {path}")

        print(f"  Loading {path}", flush=True)
        backed = ad.read_h5ad(path, backed="r")
        matrix, var, expression_source = matrix_from_backed(backed)
        obs = backed.obs.copy()
        original_names = obs.index.astype(str).to_numpy()
        backed.file.close()

        retained_rows, total_counts, mt_percent, qc_stats = qc_candidates(
            matrix, var, args
        )
        if retained_rows.size < args.target_cells:
            print(
                f"  Warning: {source.input_relative} has only {retained_rows.size} "
                "post-QC candidates",
                flush=True,
            )

        retained_obs = obs.iloc[retained_rows].copy()
        retained_obs["dogma_source_file"] = source.input_relative
        retained_obs["dogma_source_index"] = source_index
        retained_obs["dogma_source_row"] = retained_rows.astype(np.int64)
        retained_obs["dogma_original_obs_name"] = original_names[retained_rows]
        retained_obs["dogma_qc_total_counts"] = total_counts[retained_rows]
        retained_obs["dogma_qc_pct_mt"] = mt_percent[retained_rows]
        retained_obs["dogma_species"] = spec.species
        retained_obs["dogma_benchmark"] = spec.benchmark
        retained_obs["dogma_sampling_group"] = spec.group_id

        qc_stats.update(
            {
                "source_file": source.input_relative,
                "output_file": source.output_relative,
                "expression_source": expression_source,
                "input_genes": int(matrix.shape[1]),
            }
        )
        loaded.append(
            {
                "source": source,
                "matrix": matrix[retained_rows],
                "var": var,
                "obs": retained_obs,
                "stats": qc_stats,
            }
        )

    common_genes = ordered_gene_intersection(
        [entry["var"].index for entry in loaded]
    )
    matrices: list[sparse.csr_matrix] = []
    observations: list[pd.DataFrame] = []
    for entry in loaded:
        indexer = entry["var"].index.get_indexer(common_genes)
        if np.any(indexer < 0):
            raise RuntimeError("Internal error while aligning shared genes")
        matrices.append(entry["matrix"][:, indexer])
        observations.append(entry["obs"])
        entry["stats"]["shared_genes"] = int(len(common_genes))

    combined = sparse.vstack(matrices, format="csr", dtype=np.float32)
    combined_obs = pd.concat(observations, axis=0, ignore_index=True)
    combined_obs.index = pd.Index(
        [f"{spec.group_id}:{index}" for index in range(len(combined_obs))],
        name="dogma_candidate_id",
    )
    combined_var = loaded[0]["var"].loc[common_genes].copy()
    source_stats = [entry["stats"] for entry in loaded]

    del loaded, matrices, observations
    gc.collect()
    return combined, combined_obs, combined_var, source_stats


def cluster_group(
    matrix: sparse.csr_matrix,
    obs: pd.DataFrame,
    var: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any]]:
    gene_nnz = np.asarray(matrix.getnnz(axis=0)).ravel()
    gene_keep = gene_nnz >= args.min_cells_per_gene
    if not gene_keep.any():
        raise ValueError("No genes pass the minimum-cell expression filter")

    working = ad.AnnData(
        X=matrix[:, gene_keep].copy(),
        obs=obs.copy(),
        var=var.iloc[np.flatnonzero(gene_keep)].copy(),
    )
    working.var_names_make_unique()
    sc.pp.normalize_total(working, target_sum=1e4)
    sc.pp.log1p(working)

    n_hvg = min(args.cluster_hvg, working.n_vars)
    sc.pp.highly_variable_genes(working, n_top_genes=n_hvg, inplace=True)
    hvg_mask = working.var["highly_variable"].to_numpy()
    if not hvg_mask.any():
        raise ValueError("No highly variable genes were selected")
    working = working[:, hvg_mask].copy()
    sc.pp.scale(working, max_value=10)

    n_pcs = min(
        args.pca_components,
        working.n_obs - 1,
        working.n_vars - 1,
    )
    if n_pcs < 2:
        raise ValueError("Not enough cells or genes for PCA and Leiden clustering")
    sc.tl.pca(
        working,
        n_comps=n_pcs,
        svd_solver="arpack",
        random_state=args.random_state,
    )
    sc.pp.neighbors(
        working,
        n_neighbors=min(args.n_neighbors, working.n_obs - 1),
        n_pcs=n_pcs,
        random_state=args.random_state,
    )
    sc.tl.leiden(
        working,
        resolution=args.leiden_resolution,
        key_added="dogma_leiden",
        random_state=args.random_state,
        flavor="igraph",
        n_iterations=2,
        directed=False,
    )

    labels = working.obs["dogma_leiden"].astype(str).to_numpy()
    stats = {
        "post_qc_cells": int(working.n_obs),
        "shared_genes": int(matrix.shape[1]),
        "genes_after_min_cell_filter": int(gene_keep.sum()),
        "hvg_count": int(hvg_mask.sum()),
        "pca_components": int(n_pcs),
        "leiden_clusters": int(pd.Series(labels).nunique()),
    }
    del working
    gc.collect()
    return labels, stats


def weighted_fair_allocation(
    capacities: np.ndarray,
    total: int,
    weights: np.ndarray | None = None,
    min_each: int = 0,
) -> np.ndarray:
    capacities = np.asarray(capacities, dtype=np.int64)
    if capacities.ndim != 1 or np.any(capacities < 0):
        raise ValueError("capacities must be a one-dimensional non-negative array")
    total = min(int(total), int(capacities.sum()))
    if total < 0:
        raise ValueError("total cannot be negative")
    if weights is None:
        weights = np.ones(len(capacities), dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != capacities.shape or np.any(weights <= 0):
        raise ValueError("weights must be positive and match capacities")

    allocation = np.zeros_like(capacities)
    active_count = int((capacities > 0).sum())
    guaranteed = min(int(min_each), total // max(1, active_count))
    if guaranteed:
        allocation = np.minimum(capacities, guaranteed)

    remaining = total - int(allocation.sum())
    heap: list[tuple[float, int]] = []
    for index, capacity in enumerate(capacities):
        if allocation[index] < capacity:
            score = (allocation[index] + 1) / weights[index]
            heapq.heappush(heap, (float(score), index))

    while remaining > 0:
        if not heap:
            raise RuntimeError("Allocation capacity was exhausted unexpectedly")
        _, index = heapq.heappop(heap)
        allocation[index] += 1
        remaining -= 1
        if allocation[index] < capacities[index]:
            score = (allocation[index] + 1) / weights[index]
            heapq.heappush(heap, (float(score), index))
    return allocation


def choose_stratification_columns(obs: pd.DataFrame, max_strata: int) -> list[str]:
    columns: list[str] = []
    current: pd.Series | None = None
    for column in STRATIFICATION_CANDIDATES:
        if column not in obs.columns:
            continue
        values = normalize_category(obs[column])
        unique_count = int(values.nunique())
        if unique_count <= 1 or unique_count >= len(values):
            continue
        candidate = values if current is None else current + "|" + values
        candidate_unique = int(candidate.nunique())
        if candidate_unique <= max_strata:
            columns.append(column)
            current = candidate
    return columns


def build_strata(obs: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    if not columns:
        return np.full(len(obs), "all", dtype=object)
    pieces = [column + "=" + normalize_category(obs[column]) for column in columns]
    combined = pieces[0]
    for piece in pieces[1:]:
        combined = combined + "|" + piece
    return combined.to_numpy(dtype=object)


def ensure_category_coverage(
    obs: pd.DataFrame,
    labels: np.ndarray,
    selected: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Swap within Leiden clusters until every available category is represented."""
    protected_values: dict[str, np.ndarray] = {}
    for column in PROTECTED_COVERAGE_COLUMNS:
        if column not in obs.columns:
            continue
        values = normalize_category(obs[column]).to_numpy(dtype=object)
        if len(np.unique(values)) > 1:
            protected_values[column] = values

    selected_mask = np.zeros(len(obs), dtype=bool)
    selected_mask[selected] = True
    counts = {
        column: pd.Series(values[selected_mask]).value_counts().to_dict()
        for column, values in protected_values.items()
    }
    repairs: list[dict[str, Any]] = []

    for column, values in protected_values.items():
        available = set(values.tolist()) - {"unknown"}
        represented = set(values[selected_mask].tolist())
        for missing_value in sorted(available - represented):
            add_candidates = np.flatnonzero((values == missing_value) & ~selected_mask)
            rng.shuffle(add_candidates)
            repaired = False
            for add_position in add_candidates:
                same_cluster = np.flatnonzero(
                    selected_mask & (labels == labels[add_position])
                )
                rng.shuffle(same_cluster)
                for remove_position in same_cluster:
                    safe = True
                    for protected_column, protected in protected_values.items():
                        removed_value = protected[remove_position]
                        added_value = protected[add_position]
                        remaining_count = counts[protected_column].get(
                            removed_value, 0
                        )
                        if added_value == removed_value:
                            remaining_count += 1
                        remaining_count -= 1
                        if removed_value != "unknown" and remaining_count < 1:
                            safe = False
                            break
                    if not safe:
                        continue

                    selected_mask[add_position] = True
                    selected_mask[remove_position] = False
                    for protected_column, protected in protected_values.items():
                        added_value = protected[add_position]
                        removed_value = protected[remove_position]
                        counts[protected_column][added_value] = (
                            counts[protected_column].get(added_value, 0) + 1
                        )
                        counts[protected_column][removed_value] = (
                            counts[protected_column].get(removed_value, 0) - 1
                        )
                    repairs.append(
                        {
                            "coverage_column": column,
                            "added_category": str(missing_value),
                            "leiden_cluster": str(labels[add_position]),
                            "added_candidate_position": int(add_position),
                            "removed_candidate_position": int(remove_position),
                        }
                    )
                    repaired = True
                    break
                if repaired:
                    break
            if not repaired:
                raise RuntimeError(
                    f"Unable to preserve category {column}={missing_value!r} "
                    "without dropping another protected category"
                )

    repaired_selection = np.flatnonzero(selected_mask)
    if len(repaired_selection) != len(selected):
        raise RuntimeError("Category coverage repair changed the sample size")
    return repaired_selection, repairs


def cluster_sort_key(value: str) -> tuple[int, Any]:
    try:
        return (0, int(value))
    except ValueError:
        return (1, value)


def sample_group(
    obs: pd.DataFrame,
    labels: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, pd.DataFrame, list[str], np.ndarray, list[dict[str, Any]]]:
    target = min(args.target_cells, len(obs))
    cluster_ids = sorted(np.unique(labels).tolist(), key=cluster_sort_key)
    cluster_positions = [np.flatnonzero(labels == cluster) for cluster in cluster_ids]
    capacities = np.asarray([len(indices) for indices in cluster_positions])
    cluster_quota = weighted_fair_allocation(
        capacities,
        target,
        min_each=args.min_cells_per_cluster,
    )

    stratification_columns = choose_stratification_columns(obs, args.max_strata)
    strata = build_strata(obs, stratification_columns)
    rng = np.random.default_rng(args.random_state)
    selected: list[int] = []
    cluster_rows: list[dict[str, Any]] = []

    for cluster, positions, quota in zip(
        cluster_ids, cluster_positions, cluster_quota, strict=True
    ):
        cluster_strata = strata[positions]
        stratum_ids, inverse, stratum_counts = np.unique(
            cluster_strata, return_inverse=True, return_counts=True
        )
        stratum_quota = weighted_fair_allocation(
            stratum_counts,
            int(quota),
            weights=np.sqrt(stratum_counts.astype(np.float64)),
            min_each=1,
        )
        for stratum_index, stratum_sample_size in enumerate(stratum_quota):
            if stratum_sample_size == 0:
                continue
            candidates = positions[np.flatnonzero(inverse == stratum_index)]
            if stratum_sample_size == len(candidates):
                chosen = candidates
            else:
                chosen = rng.choice(
                    candidates,
                    size=int(stratum_sample_size),
                    replace=False,
                )
            selected.extend(np.asarray(chosen, dtype=np.int64).tolist())

        cluster_rows.append(
            {
                "cluster": str(cluster),
                "available_cells": int(len(positions)),
                "sampled_cells": int(quota),
                "sampling_fraction": float(quota / len(positions)),
                "available_strata": int(len(stratum_ids)),
            }
        )

    selected_array = np.asarray(sorted(selected), dtype=np.int64)
    if len(selected_array) != target or len(np.unique(selected_array)) != target:
        raise RuntimeError("Sampling did not produce the requested number of unique cells")
    selected_array, coverage_repairs = ensure_category_coverage(
        obs, labels, selected_array, rng
    )
    return (
        selected_array,
        pd.DataFrame(cluster_rows),
        stratification_columns,
        strata,
        coverage_repairs,
    )


def metadata_coverage(
    obs: pd.DataFrame,
    selected: np.ndarray,
) -> dict[str, dict[str, float | int]]:
    coverage: dict[str, dict[str, float | int]] = {}
    for column in AUDIT_COLUMNS:
        if column not in obs.columns:
            continue
        all_values = set(normalize_category(obs[column]))
        sampled_values = set(normalize_category(obs.iloc[selected][column]))
        coverage[column] = {
            "available_categories": len(all_values),
            "sampled_categories": len(sampled_values),
            "category_coverage": float(len(sampled_values) / max(1, len(all_values))),
        }
    return coverage


def json_ready(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_source_outputs(
    spec: GroupSpec,
    obs: pd.DataFrame,
    labels: np.ndarray,
    selected: np.ndarray,
    cluster_table: pd.DataFrame,
    strata: np.ndarray,
    stratification_columns: Sequence[str],
    group_metadata: dict[str, Any],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    quota_by_cluster = cluster_table.set_index("cluster")["sampled_cells"].to_dict()
    size_by_cluster = cluster_table.set_index("cluster")["available_cells"].to_dict()
    source_rows: list[dict[str, Any]] = []
    selected_obs = obs.iloc[selected]

    for source in spec.sources:
        source_mask = selected_obs["dogma_source_file"].eq(source.input_relative).to_numpy()
        source_selected = selected[source_mask]
        original_rows = obs.iloc[source_selected]["dogma_source_row"].to_numpy(
            dtype=np.int64
        )
        order = np.argsort(original_rows)
        source_selected = source_selected[order]
        original_rows = original_rows[order]

        input_path = args.input_root / source.input_relative
        output_path = args.output_root / source.output_relative
        if output_path.exists() and not args.overwrite:
            raise FileExistsError(
                f"Output already exists: {output_path}. Pass --overwrite to replace it."
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)

        backed = ad.read_h5ad(input_path, backed="r")
        sampled = backed[original_rows, :].to_memory()
        backed.file.close()

        selected_metadata = obs.iloc[source_selected]
        selected_labels = labels[source_selected]
        sampled.obs["dogma_species"] = spec.species
        sampled.obs["dogma_benchmark"] = spec.benchmark
        sampled.obs["dogma_sampling_group"] = spec.group_id
        sampled.obs["dogma_source_file"] = source.input_relative
        sampled.obs["dogma_original_row"] = original_rows
        sampled.obs["dogma_original_obs_name"] = selected_metadata[
            "dogma_original_obs_name"
        ].to_numpy()
        sampled.obs["dogma_leiden"] = pd.Categorical(selected_labels)
        sampled.obs["dogma_sampling_stratum"] = strata[source_selected]
        sampled.obs["dogma_cluster_size_before_sampling"] = [
            size_by_cluster[str(label)] for label in selected_labels
        ]
        sampled.obs["dogma_cluster_quota"] = [
            quota_by_cluster[str(label)] for label in selected_labels
        ]
        sampled.obs["dogma_qc_total_counts"] = selected_metadata[
            "dogma_qc_total_counts"
        ].to_numpy()
        sampled.obs["dogma_qc_pct_mt"] = selected_metadata[
            "dogma_qc_pct_mt"
        ].to_numpy()
        sampled.obs["dogma_sampling_seed"] = args.random_state
        sampled.uns["dogma_sampling_json"] = json.dumps(
            {
                **group_metadata,
                "source_file": source.input_relative,
                "output_file": source.output_relative,
                "source_sampled_cells": int(len(sampled)),
                "stratification_columns": list(stratification_columns),
            },
            sort_keys=True,
            default=json_ready,
        )

        compression = None if args.compression == "none" else args.compression
        temporary = output_path.with_name(output_path.name + ".tmp")
        if temporary.exists():
            temporary.unlink()
        sampled.write_h5ad(temporary, compression=compression)
        os.replace(temporary, output_path)
        output_bytes = output_path.stat().st_size
        print(
            f"  Wrote {output_path}: {sampled.n_obs} cells, {sampled.n_vars} genes, "
            f"{output_bytes / 1024**2:.1f} MiB",
            flush=True,
        )
        source_rows.append(
            {
                "group_id": spec.group_id,
                "benchmark": spec.benchmark,
                "species": spec.species,
                "input_file": source.input_relative,
                "output_file": source.output_relative,
                "sampled_cells": int(sampled.n_obs),
                "genes": int(sampled.n_vars),
                "output_bytes": int(output_bytes),
            }
        )
        del sampled
        gc.collect()
    return source_rows


def selected_cell_records(
    spec: GroupSpec,
    obs: pd.DataFrame,
    labels: np.ndarray,
    selected: np.ndarray,
    strata: np.ndarray,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for position in selected:
        row = obs.iloc[position]
        records.append(
            {
                "group_id": spec.group_id,
                "benchmark": spec.benchmark,
                "species": spec.species,
                "source_file": row["dogma_source_file"],
                "source_row": int(row["dogma_source_row"]),
                "original_obs_name": row["dogma_original_obs_name"],
                "leiden_cluster": str(labels[position]),
                "sampling_stratum": str(strata[position]),
            }
        )
    return records


def process_group(spec: GroupSpec, args: argparse.Namespace) -> dict[str, Any]:
    start = time.time()
    print("\n" + "=" * 88, flush=True)
    print(
        f"Processing {spec.group_id}: {spec.display_name} ({spec.species})",
        flush=True,
    )
    print("=" * 88, flush=True)

    matrix, obs, var, source_stats = load_group(spec, args)
    print(
        f"  Candidate matrix: {matrix.shape[0]} cells x {matrix.shape[1]} shared genes",
        flush=True,
    )
    labels, cluster_stats = cluster_group(matrix, obs, var, args)
    (
        selected,
        cluster_table,
        strata_columns,
        strata,
        coverage_repairs,
    ) = sample_group(obs, labels, args)
    coverage = metadata_coverage(obs, selected)

    group_metadata = {
        "group_id": spec.group_id,
        "benchmark": spec.benchmark,
        "species": spec.species,
        "display_name": spec.display_name,
        "target_cells": int(args.target_cells),
        "sampled_cells": int(len(selected)),
        "random_state": int(args.random_state),
        "cluster_hvg": int(args.cluster_hvg),
        "n_neighbors": int(args.n_neighbors),
        "leiden_resolution": float(args.leiden_resolution),
        "min_cells_per_cluster": int(args.min_cells_per_cluster),
        "stratification_columns": strata_columns,
        "cluster_stats": cluster_stats,
        "metadata_coverage": coverage,
        "category_coverage_repairs": coverage_repairs,
        "source_qc": source_stats,
    }
    source_rows = write_source_outputs(
        spec,
        obs,
        labels,
        selected,
        cluster_table,
        strata,
        strata_columns,
        group_metadata,
        args,
    )

    cluster_table.insert(0, "group_id", spec.group_id)
    cluster_table.insert(1, "benchmark", spec.benchmark)
    cluster_table.insert(2, "species", spec.species)
    elapsed = time.time() - start
    group_metadata["elapsed_seconds"] = float(elapsed)
    group_metadata["source_outputs"] = source_rows
    group_metadata["cluster_rows"] = cluster_table.to_dict(orient="records")
    group_metadata["selected_cell_rows"] = selected_cell_records(
        spec, obs, labels, selected, strata
    )
    print(
        f"  Completed {spec.group_id}: {len(selected)} cells from "
        f"{cluster_stats['leiden_clusters']} clusters in {elapsed / 60:.1f} min",
        flush=True,
    )

    del matrix, obs, var, labels, selected, cluster_table, strata
    gc.collect()
    return group_metadata


def write_manifests(
    results: Sequence[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    args.output_root.mkdir(parents=True, exist_ok=True)
    summary_results: list[dict[str, Any]] = []
    cluster_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    for result in results:
        copied = dict(result)
        cluster_rows.extend(copied.pop("cluster_rows"))
        selected_rows.extend(copied.pop("selected_cell_rows"))
        source_rows.extend(copied["source_outputs"])
        summary_results.append(copied)

    payload = {
        "created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "input_root": str(args.input_root.resolve()),
        "output_root": str(args.output_root.resolve()),
        "parameters": {
            key: json_ready(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "groups": summary_results,
        "excluded_auxiliary_input": (
            "graph1/sources/Marmoset_M1_non_neuron.h5ad is not a canonical DOGMA "
            "benchmark input; download_dogma_assets.sh aliases graph1 Marmoset to "
            "Marmoset_dlPFC.h5ad."
        ),
    }
    (args.output_root / "sampling_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=json_ready) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(cluster_rows).to_csv(
        args.output_root / "sampling_by_cluster.csv", index=False
    )
    pd.DataFrame(source_rows).to_csv(
        args.output_root / "sampling_by_source.csv", index=False
    )
    pd.DataFrame(selected_rows).to_csv(
        args.output_root / "sampled_cells.csv", index=False
    )

    readme_lines = [
        "# Leiden-stratified DOGMA datasets",
        "",
        "Original h5ad files are unchanged. These outputs preserve original X, raw,",
        "layers, obs, var, obsm, and uns content for the selected cells.",
        "",
        f"Target per domain: {args.target_cells} cells (species for graph1/graph3, organ for graph2).",
        f"Random seed: {args.random_state}.",
        "Selection uses Leiden clusters plus source, cell-type, donor, tissue, sex,",
        "and development-stage strata to preserve rare biological populations.",
        "",
        "| Group | Species | Post-QC | Clusters | Sampled |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for result in summary_results:
        stats = result["cluster_stats"]
        readme_lines.append(
            f"| {result['group_id']} | {result['species']} | "
            f"{stats['post_qc_cells']} | {stats['leiden_clusters']} | "
            f"{result['sampled_cells']} |"
        )
    readme_lines.extend(
        [
            "",
            "See sampling_summary.json for parameters and category coverage,",
            "sampling_by_cluster.csv for exact per-cluster quotas, and",
            "sampled_cells.csv for the source-row provenance of every selected cell.",
            "",
            "The auxiliary graph1/sources/Marmoset_M1_non_neuron.h5ad file is not",
            "a canonical benchmark input. The project download script maps graph1",
            "Marmoset to Marmoset_dlPFC.h5ad; the auxiliary original is unchanged.",
            "",
        ]
    )
    (args.output_root / "README.md").write_text(
        "\n".join(readme_lines), encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    validate_args(args)
    sc.settings.n_jobs = args.n_jobs
    selected_groups = set(args.groups or [spec.group_id for spec in GROUP_SPECS])
    specs = [spec for spec in GROUP_SPECS if spec.group_id in selected_groups]
    if not specs:
        raise ValueError("No groups selected")

    print(f"Input root: {args.input_root.resolve()}", flush=True)
    print(f"Output root: {args.output_root.resolve()}", flush=True)
    print(f"Groups: {', '.join(spec.group_id for spec in specs)}", flush=True)
    print(f"Target cells per group: {args.target_cells}", flush=True)
    results = [process_group(spec, args) for spec in specs]
    write_manifests(results, args)
    print(f"\nSampling complete: {args.output_root.resolve()}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
