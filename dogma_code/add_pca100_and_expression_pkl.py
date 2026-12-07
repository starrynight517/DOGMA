#!/usr/bin/env python3
"""Add PCA100 coordinates and compact raw-expression PKLs to sampled DOGMA data."""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import time
from pathlib import Path
from typing import Any, Sequence

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

from sample_h5ad_by_leiden import (
    GROUP_SPECS,
    GroupSpec,
    gene_symbols,
    json_ready,
    ordered_gene_intersection,
)


SCRIPT_PATH = Path(__file__).resolve()
WORKSPACE_ROOT = SCRIPT_PATH.parents[2]
DEFAULT_SAMPLE_ROOT = WORKSPACE_ROOT / "data" / "datasets_sampled_leiden"
PCA_KEY = "X_scRNA_pca100"
PCA_UNS_KEY = "dogma_scRNA_pca100_json"
GRAPH2_COMBINED_RELATIVE = Path("graph2/Homo_sapiens.h5ad")
GRAPH2_COMBINED_SOURCES: tuple[tuple[str, str], ...] = (
    ("lung", "graph2/Lung.h5ad"),
    ("small_intestine", "graph2/Small Intestine.h5ad"),
    ("tongue", "graph2/Tongue.h5ad"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute post-sampling scRNA PCA100 and raw-expression PKLs"
    )
    parser.add_argument("--sample-root", type=Path, default=DEFAULT_SAMPLE_ROOT)
    parser.add_argument(
        "--groups",
        nargs="*",
        choices=[spec.group_id for spec in GROUP_SPECS],
        help="Optional subset of benchmark/species groups",
    )
    parser.add_argument("--pca-components", type=int, default=100)
    parser.add_argument("--hvg", type=int, default=2000)
    parser.add_argument("--min-cells-per-gene", type=int, default=3)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.pca_components <= 0:
        raise ValueError("--pca-components must be positive")
    if args.hvg <= 0:
        raise ValueError("--hvg must be positive")
    if args.min_cells_per_gene <= 0:
        raise ValueError("--min-cells-per-gene must be positive")


def read_sampled_group(
    spec: GroupSpec,
    sample_root: Path,
) -> tuple[sparse.csr_matrix, pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    loaded: list[dict[str, Any]] = []
    for source in spec.sources:
        path = sample_root / source.output_relative
        if not path.exists():
            raise FileNotFoundError(f"Missing sampled h5ad: {path}")
        print(f"  Loading {path}", flush=True)
        backed = ad.read_h5ad(path, backed="r")
        if backed.raw is not None:
            matrix = backed.raw.X[:]
            var = backed.raw.var.copy()
            expression_source = "raw.X"
        else:
            matrix = backed.X[:]
            var = backed.var.copy()
            expression_source = "X"
        if sparse.issparse(matrix):
            matrix = matrix.tocsr().astype(np.float32, copy=False)
        else:
            matrix = sparse.csr_matrix(np.asarray(matrix, dtype=np.float32))

        obs = backed.obs.copy()
        obs["dogma_sampled_output_file"] = source.output_relative
        obs["dogma_sampled_output_row"] = np.arange(backed.n_obs, dtype=np.int64)
        obs["dogma_sampled_obs_name"] = backed.obs_names.astype(str)
        backed.file.close()
        loaded.append(
            {
                "source": source,
                "path": path,
                "matrix": matrix,
                "var": var,
                "obs": obs,
                "expression_source": expression_source,
            }
        )

    common_genes = ordered_gene_intersection(
        [entry["var"].index for entry in loaded]
    )
    matrices: list[sparse.csr_matrix] = []
    observations: list[pd.DataFrame] = []
    source_records: list[dict[str, Any]] = []
    offset = 0
    for entry in loaded:
        indexer = entry["var"].index.get_indexer(common_genes)
        if np.any(indexer < 0):
            raise RuntimeError("Internal gene alignment error")
        matrices.append(entry["matrix"][:, indexer])
        observations.append(entry["obs"])
        n_cells = len(entry["obs"])
        source_records.append(
            {
                "output_file": entry["source"].output_relative,
                "expression_source": entry["expression_source"],
                "start": offset,
                "end": offset + n_cells,
                "n_cells": n_cells,
            }
        )
        offset += n_cells

    combined = sparse.vstack(matrices, format="csr", dtype=np.float32)
    combined_obs = pd.concat(observations, axis=0, ignore_index=True)
    combined_obs.index = pd.Index(
        [f"{spec.group_id}:{index}" for index in range(len(combined_obs))],
        name="pkl_row",
    )
    combined_var = loaded[0]["var"].loc[common_genes].copy()
    del loaded, matrices, observations
    gc.collect()
    return combined, combined_obs, combined_var, source_records


def compute_pca100(
    raw_expression: sparse.csr_matrix,
    obs: pd.DataFrame,
    var: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any]]:
    gene_nnz = np.asarray(raw_expression.getnnz(axis=0)).ravel()
    gene_keep = gene_nnz >= args.min_cells_per_gene
    if not gene_keep.any():
        raise ValueError("No genes pass the PCA minimum-cell filter")

    working = ad.AnnData(
        X=raw_expression[:, gene_keep].copy(),
        obs=obs.copy(),
        var=var.iloc[np.flatnonzero(gene_keep)].copy(),
    )
    working.var_names_make_unique()
    sc.pp.normalize_total(working, target_sum=1e4)
    sc.pp.log1p(working)
    n_hvg = min(args.hvg, working.n_vars)
    sc.pp.highly_variable_genes(working, n_top_genes=n_hvg, inplace=True)
    hvg_mask = working.var["highly_variable"].to_numpy()
    if not hvg_mask.any():
        raise ValueError("No highly variable genes selected for PCA100")
    working = working[:, hvg_mask].copy()
    sc.pp.scale(working, max_value=10)

    actual_components = min(
        args.pca_components,
        working.n_obs - 1,
        working.n_vars - 1,
    )
    if actual_components != args.pca_components:
        raise ValueError(
            f"Cannot produce PCA{args.pca_components}; only {actual_components} "
            "components are available"
        )
    sc.tl.pca(
        working,
        n_comps=actual_components,
        svd_solver="arpack",
        random_state=args.random_state,
    )
    coordinates = np.asarray(working.obsm["X_pca"], dtype=np.float32)
    feature_ids = working.var_names.astype(str).tolist()
    symbols = gene_symbols(working.var).astype(str).tolist()
    metadata = {
        "pca_key": PCA_KEY,
        "components": int(actual_components),
        "pipeline": (
            "original counts -> filter genes expressed in >=3 sampled cells -> "
            "normalize_total(1e4) -> log1p -> top-2000 HVG -> scale(max_value=10) "
            "-> PCA100"
        ),
        "min_cells_per_gene": int(args.min_cells_per_gene),
        "genes_after_filter": int(gene_keep.sum()),
        "hvg_count": int(hvg_mask.sum()),
        "feature_gene_ids": feature_ids,
        "feature_gene_symbols": symbols,
        "explained_variance": np.asarray(
            working.uns["pca"]["variance"], dtype=np.float32
        ),
        "explained_variance_ratio": np.asarray(
            working.uns["pca"]["variance_ratio"], dtype=np.float32
        ),
        "loadings": np.asarray(working.varm["PCs"], dtype=np.float32),
        "scaled_feature_mean": working.var["mean"].to_numpy(dtype=np.float32),
        "scaled_feature_std": working.var["std"].to_numpy(dtype=np.float32),
        "random_state": int(args.random_state),
    }
    del working
    gc.collect()
    return coordinates, metadata


def write_h5ad_pca(
    path: Path,
    coordinates: np.ndarray,
    metadata_json: str,
    overwrite: bool,
) -> None:
    temporary_key = "__dogma_tmp_pca100"
    temporary_uns_key = "__dogma_tmp_pca100_json"
    with h5py.File(path, "r+") as handle:
        obsm = handle.require_group("obsm")
        uns = handle.require_group("uns")
        if PCA_KEY in obsm and not overwrite:
            raise FileExistsError(
                f"{path} already contains obsm['{PCA_KEY}']; pass --overwrite"
            )
        if PCA_UNS_KEY in uns and not overwrite:
            raise FileExistsError(
                f"{path} already contains uns['{PCA_UNS_KEY}']; pass --overwrite"
            )
        for group, key in (
            (obsm, temporary_key),
            (uns, temporary_uns_key),
        ):
            if key in group:
                del group[key]

        ad.io.write_elem(obsm, temporary_key, coordinates)
        ad.io.write_elem(uns, temporary_uns_key, metadata_json)
        if PCA_KEY in obsm:
            del obsm[PCA_KEY]
        if PCA_UNS_KEY in uns:
            del uns[PCA_UNS_KEY]
        obsm.move(temporary_key, PCA_KEY)
        uns.move(temporary_uns_key, PCA_UNS_KEY)


def write_graph2_combined_h5ad(
    args: argparse.Namespace,
) -> dict[str, Any]:
    output_path = args.sample_root / GRAPH2_COMBINED_RELATIVE
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Combined graph2 h5ad already exists: {output_path}; pass --overwrite"
        )

    source_adatas: list[ad.AnnData] = []
    source_keys: list[str] = []
    source_records: list[dict[str, Any]] = []
    organ_pca_metadata: dict[str, dict[str, Any]] = {}
    offset = 0
    for organ, output_file in GRAPH2_COMBINED_SOURCES:
        source_path = args.sample_root / output_file
        if not source_path.exists():
            raise FileNotFoundError(f"Missing graph2 organ h5ad: {source_path}")
        current = ad.read_h5ad(source_path)
        if PCA_KEY not in current.obsm or current.obsm[PCA_KEY].shape[1] != 100:
            raise ValueError(f"Missing PCA100 features in {source_path}")
        if PCA_UNS_KEY not in current.uns:
            raise ValueError(f"Missing PCA100 metadata in {source_path}")
        pca_metadata = json.loads(str(current.uns[PCA_UNS_KEY]))
        organ_pca_metadata[organ] = pca_metadata
        current.obs["dogma_graph2_source_file"] = output_file
        source_adatas.append(current)
        source_keys.append(organ)
        source_records.append(
            {
                "organ": organ,
                "output_file": output_file,
                "start": offset,
                "end": offset + current.n_obs,
                "n_cells": int(current.n_obs),
                "raw_expression_pkl": pca_metadata["group_pkl"],
            }
        )
        offset += current.n_obs

    combined = ad.concat(
        source_adatas,
        axis=0,
        join="inner",
        merge="same",
        uns_merge=None,
        label="dogma_graph2_organ",
        keys=source_keys,
        index_unique="::",
    )
    expected_cells = sum(int(record["n_cells"]) for record in source_records)
    if combined.n_obs != expected_cells:
        raise RuntimeError(
            f"Combined graph2 cell count mismatch: {combined.n_obs} != {expected_cells}"
        )
    if PCA_KEY not in combined.obsm or combined.obsm[PCA_KEY].shape != (
        expected_cells,
        args.pca_components,
    ):
        raise RuntimeError("Combined graph2 PCA coordinates are missing or malformed")

    combined.uns["dogma_combined_graph2_json"] = json.dumps(
        {
            "group_id": "graph2",
            "benchmark": "graph2",
            "species": "Homo_sapiens",
            "pca_scope": "per_organ",
            "source_files": [record["output_file"] for record in source_records],
            "source_ranges": list(source_records),
            "cells": expected_cells,
            "genes": int(combined.n_vars),
            "pca_key": PCA_KEY,
        },
        sort_keys=True,
    )
    combined.uns[PCA_UNS_KEY] = json.dumps(
        {
            "group_id": "graph2",
            "benchmark": "graph2",
            "species": "Homo_sapiens",
            "pca_key": PCA_KEY,
            "components": int(args.pca_components),
            "group_row_start": 0,
            "group_row_end": expected_cells,
            "pca_scope": "per_organ",
            "organ_pca_metadata": organ_pca_metadata,
            "random_state": int(args.random_state),
        },
        sort_keys=True,
        default=json_ready,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    if temporary.exists():
        temporary.unlink()
    combined.write_h5ad(temporary, compression="gzip")
    os.replace(temporary, output_path)
    output_bytes = output_path.stat().st_size
    print(
        f"  Wrote combined graph2 h5ad {output_path}: {combined.n_obs} cells, "
        f"{combined.n_vars} genes, {output_bytes / 1024**2:.1f} MiB",
        flush=True,
    )
    record = {
        "output_file": str(GRAPH2_COMBINED_RELATIVE),
        "cells": int(combined.n_obs),
        "genes": int(combined.n_vars),
        "pca_shape": list(combined.obsm[PCA_KEY].shape),
        "output_bytes": int(output_bytes),
        "derived_combined": True,
        "pca_scope": "per_organ",
    }
    del combined, source_adatas
    gc.collect()
    return record


def pkl_cell_metadata(obs: pd.DataFrame) -> pd.DataFrame:
    desired = (
        "dogma_sampled_output_file",
        "dogma_sampled_output_row",
        "dogma_sampled_obs_name",
        "dogma_source_file",
        "dogma_original_row",
        "dogma_original_obs_name",
        "dogma_species",
        "dogma_benchmark",
        "dogma_sampling_group",
        "dogma_leiden",
        "dogma_sampling_stratum",
        "cell_type",
        "cell_type_ontology_term_id",
        "donor_id",
        "tissue",
        "sex",
        "development_stage",
    )
    columns = [column for column in desired if column in obs.columns]
    result = obs.loc[:, columns].copy()
    for column in result.select_dtypes(include="category").columns:
        result[column] = result[column].astype(str)
    return result


def write_group_pkl(
    spec: GroupSpec,
    raw_expression: sparse.csr_matrix,
    obs: pd.DataFrame,
    var: pd.DataFrame,
    source_records: Sequence[dict[str, Any]],
    coordinates: np.ndarray,
    pca_metadata: dict[str, Any],
    sample_root: Path,
    overwrite: bool,
) -> tuple[Path, int]:
    output_dir = sample_root / "expression_pkl"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{spec.group_id}_raw_expression_pca100.pkl"
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"PKL already exists: {output_path}; pass --overwrite")

    symbols = gene_symbols(var).astype(str).to_numpy()
    payload = {
        "format_version": 1,
        "group_id": spec.group_id,
        "benchmark": spec.benchmark,
        "species": spec.species,
        "display_name": spec.display_name,
        "matrix_format": "scipy.sparse.csr_matrix",
        "X_raw": raw_expression,
        "cell_metadata": pkl_cell_metadata(obs),
        "gene_ids": var.index.astype(str).to_numpy(),
        "gene_symbols": symbols,
        "source_ranges": list(source_records),
        "pca100": coordinates,
        "pca_metadata": pca_metadata,
        "lookup_note": (
            "X_raw[row, col] maps row through cell_metadata.iloc[row] and col "
            "through gene_ids[col]/gene_symbols[col]."
        ),
    }
    temporary = output_path.with_name(output_path.name + ".tmp")
    if temporary.exists():
        temporary.unlink()
    with temporary.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, output_path)
    return output_path, output_path.stat().st_size


def process_group(spec: GroupSpec, args: argparse.Namespace) -> dict[str, Any]:
    start = time.time()
    print("\n" + "=" * 88, flush=True)
    print(f"PCA100 + expression PKL: {spec.group_id}", flush=True)
    print("=" * 88, flush=True)
    raw_expression, obs, var, source_records = read_sampled_group(
        spec, args.sample_root
    )
    print(
        f"  Combined sampled matrix: {raw_expression.shape[0]} cells x "
        f"{raw_expression.shape[1]} genes",
        flush=True,
    )
    coordinates, pca_metadata = compute_pca100(raw_expression, obs, var, args)
    pkl_path, pkl_bytes = write_group_pkl(
        spec,
        raw_expression,
        obs,
        var,
        source_records,
        coordinates,
        pca_metadata,
        args.sample_root,
        args.overwrite,
    )

    offset = 0
    h5ad_rows: list[dict[str, Any]] = []
    for source_record in source_records:
        n_cells = int(source_record["n_cells"])
        source_coordinates = coordinates[offset : offset + n_cells]
        h5ad_path = args.sample_root / source_record["output_file"]
        h5ad_metadata = {
            "group_id": spec.group_id,
            "benchmark": spec.benchmark,
            "species": spec.species,
            "pca_key": PCA_KEY,
            "components": int(args.pca_components),
            "group_pkl": str(pkl_path.relative_to(args.sample_root)),
            "group_row_start": offset,
            "group_row_end": offset + n_cells,
            "pipeline": pca_metadata["pipeline"],
            "feature_gene_ids": pca_metadata["feature_gene_ids"],
            "feature_gene_symbols": pca_metadata["feature_gene_symbols"],
            "explained_variance": pca_metadata["explained_variance"],
            "explained_variance_ratio": pca_metadata[
                "explained_variance_ratio"
            ],
            "random_state": int(args.random_state),
        }
        write_h5ad_pca(
            h5ad_path,
            source_coordinates,
            json.dumps(h5ad_metadata, sort_keys=True, default=json_ready),
            args.overwrite,
        )
        h5ad_rows.append(
            {
                "output_file": source_record["output_file"],
                "cells": n_cells,
                "pca_shape": list(source_coordinates.shape),
            }
        )
        print(
            f"  Added {PCA_KEY} {source_coordinates.shape} to {h5ad_path}",
            flush=True,
        )
        offset += n_cells

    elapsed = time.time() - start
    result = {
        "group_id": spec.group_id,
        "benchmark": spec.benchmark,
        "species": spec.species,
        "cells": int(raw_expression.shape[0]),
        "genes": int(raw_expression.shape[1]),
        "pca_components": int(coordinates.shape[1]),
        "pca_explained_variance_ratio_sum": float(
            np.sum(pca_metadata["explained_variance_ratio"])
        ),
        "pkl_file": str(pkl_path.relative_to(args.sample_root)),
        "pkl_bytes": int(pkl_bytes),
        "h5ad_outputs": h5ad_rows,
        "elapsed_seconds": float(elapsed),
    }
    print(
        f"  Wrote {pkl_path} ({pkl_bytes / 1024**2:.1f} MiB) in "
        f"{elapsed / 60:.1f} min",
        flush=True,
    )
    del raw_expression, obs, var, coordinates, pca_metadata
    gc.collect()
    return result


def write_summary(
    results: Sequence[dict[str, Any]],
    args: argparse.Namespace,
    graph2_combined: dict[str, Any] | None = None,
) -> None:
    payload = {
        "created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "sample_root": str(args.sample_root.resolve()),
        "parameters": {
            key: json_ready(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "groups": list(results),
        "derived_outputs": [graph2_combined] if graph2_combined is not None else [],
    }
    (args.sample_root / "pca100_expression_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=json_ready) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(results).drop(columns=["h5ad_outputs"]).to_csv(
        args.sample_root / "pca100_expression_by_group.csv", index=False
    )
    readme_path = args.sample_root / "README.md"
    pca_section = """
## PCA100 and original expression

Every sampled h5ad stores post-sampling coordinates in
`obsm["X_scRNA_pca100"]`. PCA is fitted per benchmark domain from
original counts using normalization to 1e4, log1p, 2,000 HVGs, scaling, and
100 components. The three graph2 organs each use their own PCA100 fit. Their
combined species-level view is written to
`graph2/Homo_sapiens.h5ad`; the three source-level files are retained.

`expression_pkl/` contains one PKL per group. Each PKL includes `X_raw` as an
exact CSR expression matrix, `cell_metadata`, `gene_ids`, `gene_symbols`,
`pca100`, PCA loadings, and explained-variance metadata. Matrix row `i` maps to
`cell_metadata.iloc[i]`; column `j` maps to `gene_ids[j]` and
`gene_symbols[j]`.
""".lstrip()
    existing = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""
    if "## PCA100 and original expression" not in existing:
        separator = "\n" if existing.endswith("\n") or not existing else "\n\n"
        readme_path.write_text(existing + separator + pca_section, encoding="utf-8")


def main() -> None:
    args = parse_args()
    validate_args(args)
    sc.settings.n_jobs = args.n_jobs
    selected_groups = set(args.groups or [spec.group_id for spec in GROUP_SPECS])
    specs = [spec for spec in GROUP_SPECS if spec.group_id in selected_groups]
    if not specs:
        raise ValueError("No groups selected")
    print(f"Sample root: {args.sample_root.resolve()}", flush=True)
    print(f"Groups: {', '.join(spec.group_id for spec in specs)}", flush=True)
    results = [process_group(spec, args) for spec in specs]
    processed_ids = {result["group_id"] for result in results}
    graph2_ids = {"graph2_lung", "graph2_small_intestine", "graph2_tongue"}
    graph2_combined = None
    if graph2_ids.issubset(processed_ids):
        graph2_combined = write_graph2_combined_h5ad(args)
        legacy_pkl = (
            args.sample_root
            / "expression_pkl"
            / "graph2_human_raw_expression_pca100.pkl"
        )
        if legacy_pkl.exists():
            legacy_pkl.unlink()
    write_summary(results, args, graph2_combined)
    print("\nPCA100 and expression PKLs complete", flush=True)


if __name__ == "__main__":
    main()
