#!/usr/bin/env python3
"""
Build a multi-species edgeless graph for graph1 directly from raw h5ad files.

Pipeline per species:
1. Load h5ad and preserve all obs metadata.
2. Normalize/log-transform and cluster with Leiden using HVG + PCA.
3. Sample cells per cluster with a target of roughly 2000 cells per species.
4. Run a second PCA only on the sampled cells of that species.
5. Extract species-specific HVG200 genes, map them onto the GO graph, and
   compute an extra 200-dimensional GO-term score feature block.
6. Concatenate per-species PCA100 and GO200, then merge all sampled species
   into a single edgeless PyG graph.

The final graph intentionally does not perform a cross-species joint PCA.
Each node keeps species-specific PCA features, while GO scores are appended as
additional node features.
"""

from __future__ import annotations

import argparse
import gc
import json
import pickle
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from scipy import sparse
from sklearn.decomposition import PCA
from torch_geometric.data import Data

from go_feature_utils import (
    GOFeatureResources,
    compute_go_features_for_species,
    load_go_feature_resources,
    register_go_feature_args,
)

warnings.filterwarnings("ignore")


@dataclass(frozen=True)
class DatasetSpec:
    file_name: str
    species_label: str
    display_name: str


SCRIPT_PATH = Path(__file__).resolve()
WORKSPACE_ROOT = SCRIPT_PATH.parents[3]
DOGMA_ROOT = WORKSPACE_ROOT / "data"
DEFAULT_INPUT_DIR = DOGMA_ROOT / "datasets" / "graph1"
DEFAULT_OUTPUT_DIR = DOGMA_ROOT / "graph1" / "graph_from_h5ad"
DEFAULT_GO_OBO = DOGMA_ROOT / "dogma_code" / "graph2" / "go-basic.obo"
DEFAULT_GO_RESOURCE_DIR = DOGMA_ROOT / "resources" / "go"
DEFAULT_GENE_INFO_PATH = DEFAULT_GO_RESOURCE_DIR / "gene_info.gz"
DEFAULT_GENE2GO_PATH = DEFAULT_GO_RESOURCE_DIR / "gene2go.gz"

DATASET_SPECS: Sequence[DatasetSpec] = (
    DatasetSpec("Chimpanzee.h5ad", "Pan_troglodytes", "Chimpanzee"),
    DatasetSpec("Mus musculus.h5ad", "Mus_musculus", "Mus musculus"),
    DatasetSpec("marmoset.h5ad", "Callithrix_jacchus", "Marmoset"),
)

TEXT_FALLBACKS: Dict[str, Sequence[str]] = {
    "cell_type": ("cell_type", "final_identity", "new_identity", "BICCN_subclass_label", "BICCN_cluster_label"),
    "tissue": ("tissue", "tissue_type", "anatomical_position"),
    "development_stage": ("development_stage", "new_age"),
    "sex": ("sex",),
    "assay": ("assay",),
    "disease": ("disease",),
}

REQUIRED_TEXT_FIELDS: Sequence[str] = (
    "species",
    "source_file",
    "original_obs_name",
    "cell_type",
    "cell_type_ontology_term_id",
    "tissue",
    "tissue_ontology_term_id",
    "development_stage",
    "development_stage_ontology_term_id",
    "sex",
    "sex_ontology_term_id",
    "assay",
    "assay_ontology_term_id",
    "disease",
    "disease_ontology_term_id",
    "donor_id",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build graph1 edgeless graph from raw h5ad files")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing graph1 raw h5ad files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write graph outputs",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        choices=[spec.file_name for spec in DATASET_SPECS],
        help="Optional subset of datasets to process",
    )
    parser.add_argument("--target-cells-per-species", type=int, default=2000)
    parser.add_argument("--min-cells-per-cluster", type=int, default=30)
    parser.add_argument("--max-cells-per-cluster", type=int, default=50)
    parser.add_argument("--cluster-hvg", type=int, default=500)
    parser.add_argument("--cluster-pca-components", type=int, default=50)
    parser.add_argument("--feature-pca-components", type=int, default=100)
    register_go_feature_args(
        parser,
        default_go_obo=DEFAULT_GO_OBO,
        default_gene_info=DEFAULT_GENE_INFO_PATH,
        default_gene2go=DEFAULT_GENE2GO_PATH,
    )
    parser.add_argument("--leiden-resolution", type=float, default=1.0)
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--skip-invalid-files",
        action="store_true",
        help="Skip missing or unreadable h5ad files instead of failing",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing output directory",
    )
    return parser.parse_args()


def normalize_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if pd.isna(value):
        return None
    return value


def to_python_record(record: Dict[str, Any]) -> Dict[str, Any]:
    return {key: normalize_scalar(value) for key, value in record.items()}


def ensure_text_column(obs: pd.DataFrame, dest: str, fallback_columns: Sequence[str], default: str = "unknown") -> None:
    if dest in obs.columns and obs[dest].notna().any():
        series = obs[dest]
    else:
        series = None
        for candidate in fallback_columns:
            if candidate in obs.columns and obs[candidate].notna().any():
                series = obs[candidate]
                break
    if series is None:
        obs[dest] = default
        return

    normalized = series.astype(object)
    normalized = normalized.where(pd.notna(normalized), default)
    obs[dest] = normalized.astype(str)


def maybe_fill_from_ontology(obs: pd.DataFrame, text_field: str, ontology_field: str) -> None:
    if text_field not in obs.columns:
        obs[text_field] = "unknown"
    mask = obs[text_field].isin(["unknown", "", "nan", "None"])
    if ontology_field in obs.columns:
        fallback = obs[ontology_field].astype(object).where(pd.notna(obs[ontology_field]), "unknown").astype(str)
        obs.loc[mask, text_field] = fallback.loc[mask]


def infer_species_label(spec: DatasetSpec) -> str:
    return spec.species_label


def estimate_cluster_target(n_clusters: int, target_cells: int, min_cells: int, max_cells: int) -> int:
    if n_clusters <= 0:
        return max_cells
    estimate = int(round(target_cells / n_clusters))
    # Prioritize getting each species close to the target total cell count.
    # Keep the lower bound, but do not hard-cap the upper bound at max_cells.
    # Otherwise datasets with many clusters can never approach the requested total.
    return max(min_cells, estimate)


def to_dense_float32(matrix: Any) -> np.ndarray:
    if sparse.issparse(matrix):
        dense = matrix.toarray()
    else:
        dense = np.asarray(matrix)
    return dense.astype(np.float32, copy=False)


def get_output_paths(output_dir: Path) -> Dict[str, Path]:
    return {
        "graph_pt": output_dir / "edgeless_cell_graph.pt",
        "cell_metadata_list": output_dir / "cell_metadata_edgeless.pkl",
        "cell_metadata_dict": output_dir / "cell_metadata_dict.pkl",
        "cell_id_mapping": output_dir / "cell_id_mapping_edgeless.pkl",
        "species_mapping": output_dir / "species_mapping_edgeless.pkl",
        "species_ranges": output_dir / "species_cell_ranges.pkl",
        "raw_mapping": output_dir / "raw_h5ad_mapping.pkl",
        "summary": output_dir / "graph_summary.txt",
        "stats_json": output_dir / "run_stats.json",
    }


def validate_output_dir(output_dir: Path, overwrite: bool) -> None:
    paths = get_output_paths(output_dir)
    existing = [path for path in paths.values() if path.exists()]
    if existing and not overwrite:
        existing_names = ", ".join(path.name for path in existing)
        raise FileExistsError(
            f"Output directory '{output_dir}' already contains graph outputs: {existing_names}. "
            "Use --overwrite to replace them or choose another --output-dir."
        )


def add_required_metadata(obs: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    obs = obs.copy()
    obs["species"] = infer_species_label(spec)
    obs["source_file"] = spec.file_name
    obs["original_obs_name"] = obs["original_obs_name"].astype(str)

    for field, candidates in TEXT_FALLBACKS.items():
        ensure_text_column(obs, field, candidates)

    ontology_pairs = (
        ("cell_type", "cell_type_ontology_term_id"),
        ("tissue", "tissue_ontology_term_id"),
        ("development_stage", "development_stage_ontology_term_id"),
        ("sex", "sex_ontology_term_id"),
        ("assay", "assay_ontology_term_id"),
        ("disease", "disease_ontology_term_id"),
    )
    for text_field, ontology_field in ontology_pairs:
        if ontology_field not in obs.columns:
            obs[ontology_field] = "unknown"
        obs[ontology_field] = obs[ontology_field].astype(object).where(pd.notna(obs[ontology_field]), "unknown").astype(str)
        maybe_fill_from_ontology(obs, text_field, ontology_field)

    if "donor_id" not in obs.columns:
        obs["donor_id"] = "unknown"
    obs["donor_id"] = obs["donor_id"].astype(object).where(pd.notna(obs["donor_id"]), "unknown").astype(str)

    return obs


def run_feature_pca(sampled_matrix: Any, n_components: int, random_state: int) -> tuple[np.ndarray, np.ndarray]:
    dense = to_dense_float32(sampled_matrix)
    actual_components = min(n_components, dense.shape[0], dense.shape[1])
    if actual_components < 1:
        raise ValueError("Not enough cells or genes to compute PCA features")

    pca = PCA(n_components=actual_components, random_state=random_state)
    features = pca.fit_transform(dense).astype(np.float32)

    if actual_components < n_components:
        padded = np.zeros((features.shape[0], n_components), dtype=np.float32)
        padded[:, :actual_components] = features
        features = padded

    explained = getattr(pca, "explained_variance_ratio_", np.array([], dtype=np.float32))
    return features, explained.astype(np.float32, copy=False)


def process_species(spec: DatasetSpec, args: argparse.Namespace, go_resources: GOFeatureResources | None) -> Dict[str, Any]:
    file_path = args.input_dir / spec.file_name
    start_time = time.time()

    print("\n" + "=" * 80)
    print(f"Processing {spec.display_name}")
    print(f"Input file: {file_path}")
    print("=" * 80)

    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")

    try:
        adata = sc.read_h5ad(file_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to read '{file_path}': {exc}") from exc

    adata.obs_names_make_unique()
    adata.var_names_make_unique()
    adata.obs["original_obs_name"] = adata.obs_names.astype(str)
    adata.obs["original_cell_index"] = np.arange(adata.n_obs, dtype=np.int64)
    adata.obs = add_required_metadata(adata.obs, spec)

    original_n_cells = int(adata.n_obs)
    original_n_genes = int(adata.n_vars)
    print(f"Loaded shape: {adata.shape}")

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    cluster_hvg = min(args.cluster_hvg, max(1, adata.n_vars))
    sc.pp.highly_variable_genes(adata, n_top_genes=cluster_hvg, inplace=True)
    hvg_mask = adata.var["highly_variable"].to_numpy()
    if hvg_mask.sum() == 0:
        raise ValueError(f"No highly variable genes found for {spec.display_name}")

    cluster_adata = adata[:, hvg_mask].copy()
    sc.pp.scale(cluster_adata, max_value=10)

    cluster_pca_components = min(
        args.cluster_pca_components,
        max(1, cluster_adata.n_obs - 1),
        max(1, cluster_adata.n_vars - 1),
    )
    sc.tl.pca(cluster_adata, n_comps=cluster_pca_components, random_state=args.random_state)
    neighbor_count = min(args.n_neighbors, max(1, cluster_adata.n_obs - 1))
    sc.pp.neighbors(cluster_adata, n_neighbors=neighbor_count, n_pcs=cluster_pca_components, random_state=args.random_state)
    sc.tl.leiden(
        cluster_adata,
        resolution=args.leiden_resolution,
        key_added="leiden_cluster",
        random_state=args.random_state,
    )

    adata.obs["leiden_cluster"] = cluster_adata.obs["leiden_cluster"].astype(str).values
    cluster_counts = adata.obs["leiden_cluster"].value_counts().sort_index()
    n_clusters = len(cluster_counts)
    cluster_target = estimate_cluster_target(
        n_clusters=n_clusters,
        target_cells=args.target_cells_per_species,
        min_cells=args.min_cells_per_cluster,
        max_cells=args.max_cells_per_cluster,
    )

    print(f"Found {n_clusters} clusters")
    print(f"Cluster target for sampling: {cluster_target} cells")

    rng = np.random.default_rng(args.random_state)
    sampled_indices: List[int] = []
    cluster_mapping: Dict[str, Dict[str, Any]] = {}

    cluster_ids = sorted(cluster_counts.index, key=lambda value: int(value) if str(value).isdigit() else str(value))
    for cluster_id in cluster_ids:
        mask = adata.obs["leiden_cluster"] == cluster_id
        cluster_indices = np.flatnonzero(mask.to_numpy())
        sample_size = min(cluster_target, len(cluster_indices))

        if sample_size < len(cluster_indices):
            chosen = np.sort(rng.choice(cluster_indices, size=sample_size, replace=False))
        else:
            chosen = np.sort(cluster_indices)

        sampled_indices.extend(chosen.tolist())
        cluster_mapping[str(cluster_id)] = {
            "cluster_size": int(len(cluster_indices)),
            "sampled_size": int(sample_size),
            "sampling_ratio": float(sample_size / len(cluster_indices)),
            "sampled_indices": chosen.tolist(),
        }
        print(f"  Cluster {cluster_id}: {len(cluster_indices)} -> {sample_size}")

    sampled_indices = sorted(sampled_indices)
    sampled_adata = adata[sampled_indices].copy()

    pca_features, explained_ratio = run_feature_pca(
        sampled_matrix=sampled_adata.X,
        n_components=args.feature_pca_components,
        random_state=args.random_state,
    )
    go_features, go_feature_metadata = compute_go_features_for_species(
        adata=adata,
        sampled_adata=sampled_adata,
        species_label=spec.species_label,
        go_hvg=args.go_hvg,
        go_feature_dim=args.go_feature_dim,
        resources=go_resources,
    )
    combined_features = np.concatenate([pca_features, go_features], axis=1).astype(np.float32, copy=False)

    sampled_obs = sampled_adata.obs.copy()
    sampled_obs["species_feature_index"] = np.arange(sampled_adata.n_obs, dtype=np.int64)
    sampled_obs["feature_space"] = "per_species_sampled_pca_plus_go"
    sampled_obs["pca_feature_dim"] = int(pca_features.shape[1])
    sampled_obs["go_feature_dim"] = int(go_features.shape[1])
    sampled_obs["feature_dim"] = int(combined_features.shape[1])

    mapping_records: List[Dict[str, Any]] = []
    cluster_rank_counters: Dict[str, int] = {cluster_id: 0 for cluster_id in cluster_mapping}
    for local_idx, (_, row) in enumerate(sampled_obs.iterrows()):
        cluster_id = str(row["leiden_cluster"])
        cluster_rank_counters[cluster_id] += 1
        mapping_records.append(
            {
                "species": infer_species_label(spec),
                "source_file": spec.file_name,
                "source_path": str(file_path),
                "source_obs_name": str(row["original_obs_name"]),
                "source_row_index": int(row["original_cell_index"]),
                "cluster_id": cluster_id,
                "cluster_size": int(cluster_mapping[cluster_id]["cluster_size"]),
                "sampled_within_cluster_rank": int(cluster_rank_counters[cluster_id] - 1),
                "species_feature_index": int(local_idx),
                "pca_feature_dim": int(pca_features.shape[1]),
                "go_feature_dim": int(go_features.shape[1]),
                "feature_dim": int(combined_features.shape[1]),
            }
        )

    stats = {
        "species": infer_species_label(spec),
        "display_name": spec.display_name,
        "source_file": spec.file_name,
        "original_n_cells": original_n_cells,
        "original_n_genes": original_n_genes,
        "n_clusters": n_clusters,
        "cluster_target": int(cluster_target),
        "sampled_n_cells": int(sampled_adata.n_obs),
        "sampling_ratio": float(sampled_adata.n_obs / original_n_cells),
        "feature_dim": int(combined_features.shape[1]),
        "pca_feature_dim": int(pca_features.shape[1]),
        "go_feature_dim": int(go_features.shape[1]),
        "feature_pca_explained_variance_sum": float(explained_ratio.sum()) if explained_ratio.size else 0.0,
        "go_hvg": int(args.go_hvg),
        "go_feature_summary": {
            "n_hvg_symbols": int(len(go_feature_metadata["hvg_symbols"])),
            "n_hvg_symbols_with_go": int(len(go_feature_metadata["annotated_hvg_symbols"])),
            "selected_go_terms": int(len(go_feature_metadata["selected_terms"])),
        },
        "runtime_seconds": float(time.time() - start_time),
        "cluster_stats": {
            cluster_id: {
                key: value
                for key, value in info.items()
                if key != "sampled_indices"
            }
            for cluster_id, info in cluster_mapping.items()
        },
    }

    del cluster_adata
    del sampled_adata
    del adata
    gc.collect()

    return {
        "spec": spec,
        "features": combined_features,
        "pca_features": pca_features,
        "go_features": go_features,
        "obs": sampled_obs,
        "mapping_records": mapping_records,
        "stats": stats,
        "go_feature_metadata": go_feature_metadata,
    }


def build_graph(results: Sequence[Dict[str, Any]], args: argparse.Namespace) -> Dict[str, Any]:
    all_features: List[np.ndarray] = []
    all_pca_features: List[np.ndarray] = []
    all_go_features: List[np.ndarray] = []
    all_obs: List[pd.DataFrame] = []
    mapping_records: List[Dict[str, Any]] = []
    species_ranges: Dict[str, Dict[str, int]] = {}
    per_species_stats: Dict[str, Dict[str, Any]] = {}
    go_feature_metadata: Dict[str, Dict[str, Any]] = {}

    graph_index = 0
    for result in results:
        spec: DatasetSpec = result["spec"]
        features = result["features"]
        pca_features = result["pca_features"]
        go_features = result["go_features"]
        obs = result["obs"].copy()
        stats = result["stats"]

        start = graph_index
        end = start + len(obs)
        species_ranges[spec.species_label] = {
            "start": start,
            "end": end,
            "count": len(obs),
        }

        obs["graph_index"] = np.arange(start, end, dtype=np.int64)
        obs["cell_id"] = [f"cell_{idx}" for idx in range(start, end)]
        obs.index = obs["cell_id"]

        species_records = result["mapping_records"]
        for local_idx, record in enumerate(species_records):
            record["graph_index"] = int(start + local_idx)
            record["cell_id"] = obs["cell_id"].iloc[local_idx]
            mapping_records.append(to_python_record(record))

        all_features.append(features)
        all_pca_features.append(pca_features)
        all_go_features.append(go_features)
        all_obs.append(obs)
        per_species_stats[spec.species_label] = stats
        go_feature_metadata[spec.species_label] = result["go_feature_metadata"]
        graph_index = end

    combined_features = np.vstack(all_features).astype(np.float32)
    combined_pca_features = np.vstack(all_pca_features).astype(np.float32)
    combined_go_features = np.vstack(all_go_features).astype(np.float32)
    combined_obs = pd.concat(all_obs, axis=0, join="outer", sort=False)

    for field in REQUIRED_TEXT_FIELDS:
        if field not in combined_obs.columns:
            combined_obs[field] = "unknown"
        combined_obs[field] = combined_obs[field].astype(object).where(pd.notna(combined_obs[field]), "unknown")
        combined_obs[field] = combined_obs[field].astype(str)

    combined_obs["graph_index"] = combined_obs["graph_index"].astype(np.int64)
    combined_obs["original_cell_index"] = combined_obs["original_cell_index"].astype(np.int64)
    combined_obs["species_feature_index"] = combined_obs["species_feature_index"].astype(np.int64)
    combined_obs["pca_feature_dim"] = combined_obs["pca_feature_dim"].astype(np.int64)
    combined_obs["go_feature_dim"] = combined_obs["go_feature_dim"].astype(np.int64)
    combined_obs["feature_dim"] = combined_obs["feature_dim"].astype(np.int64)

    graph_data = Data(
        x=torch.from_numpy(combined_features),
        edge_index=torch.empty((2, 0), dtype=torch.long),
        num_nodes=int(combined_features.shape[0]),
    )
    graph_data.pca_x = torch.from_numpy(combined_pca_features)
    graph_data.go_x = torch.from_numpy(combined_go_features)
    graph_data.obs = combined_obs
    graph_data.cell_ids = combined_obs.index.tolist()
    graph_data.source_files = [result["spec"].file_name for result in results]
    graph_data.species_cell_ranges = species_ranges
    graph_data.sampling_params = {
        "target_cells_per_species": args.target_cells_per_species,
        "min_cells_per_cluster": args.min_cells_per_cluster,
        "max_cells_per_cluster": args.max_cells_per_cluster,
        "cluster_hvg": args.cluster_hvg,
        "cluster_pca_components": args.cluster_pca_components,
        "feature_pca_components": args.feature_pca_components,
        "go_hvg": args.go_hvg,
        "go_feature_dim": args.go_feature_dim,
        "go_obo_path": str(args.go_obo_path),
        "gene_info_path": str(args.gene_info_path),
        "gene2go_path": str(args.gene2go_path),
        "leiden_resolution": args.leiden_resolution,
        "n_neighbors": args.n_neighbors,
        "random_state": args.random_state,
        "feature_space": "per_species_sampled_pca_plus_go",
    }
    graph_data.feature_slices = {
        "pca": [0, int(combined_pca_features.shape[1])],
        "go": [int(combined_pca_features.shape[1]), int(combined_features.shape[1])],
    }
    graph_data.per_species_stats = per_species_stats
    graph_data.go_feature_metadata = go_feature_metadata
    graph_data.raw_h5ad_mapping = mapping_records

    metadata_list = {
        column: [normalize_scalar(value) for value in combined_obs[column].tolist()]
        for column in combined_obs.columns
    }
    metadata_dict = {
        cell_id: to_python_record(record)
        for cell_id, record in combined_obs.to_dict(orient="index").items()
    }
    cell_id_mapping = {
        "cell_id_to_index": {cell_id: int(idx) for idx, cell_id in enumerate(combined_obs.index)},
        "index_to_cell_id": {int(idx): cell_id for idx, cell_id in enumerate(combined_obs.index)},
    }
    species_mapping = {
        "species_list": [result["spec"].species_label for result in results],
        "species_to_index": {result["spec"].species_label: idx for idx, result in enumerate(results)},
        "index_to_species": {idx: result["spec"].species_label for idx, result in enumerate(results)},
    }
    raw_mapping = {
        "records": mapping_records,
        "cell_id_to_mapping": {record["cell_id"]: record for record in mapping_records},
    }

    return {
        "graph_data": graph_data,
        "combined_obs": combined_obs,
        "metadata_list": metadata_list,
        "metadata_dict": metadata_dict,
        "cell_id_mapping": cell_id_mapping,
        "species_mapping": species_mapping,
        "species_ranges": species_ranges,
        "raw_mapping": raw_mapping,
        "per_species_stats": per_species_stats,
        "go_feature_metadata": go_feature_metadata,
    }


def write_summary(output_path: Path, graph_bundle: Dict[str, Any], args: argparse.Namespace) -> None:
    graph_data: Data = graph_bundle["graph_data"]
    per_species_stats: Dict[str, Dict[str, Any]] = graph_bundle["per_species_stats"]

    lines = [
        "Graph1 Edgeless Graph Summary",
        "=" * 80,
        f"Generated at: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Total nodes: {graph_data.num_nodes}",
        f"Feature dimension: {graph_data.x.shape[1]}",
        "Edges: 0 (edgeless graph)",
        "",
        "Sampling parameters:",
        f"  - target_cells_per_species: {args.target_cells_per_species}",
        f"  - min_cells_per_cluster: {args.min_cells_per_cluster}",
        f"  - max_cells_per_cluster: {args.max_cells_per_cluster}",
        f"  - cluster_hvg: {args.cluster_hvg}",
        f"  - cluster_pca_components: {args.cluster_pca_components}",
        f"  - feature_pca_components: {args.feature_pca_components}",
        f"  - go_hvg: {args.go_hvg}",
        f"  - go_feature_dim: {args.go_feature_dim}",
        f"  - leiden_resolution: {args.leiden_resolution}",
        f"  - n_neighbors: {args.n_neighbors}",
        f"  - random_state: {args.random_state}",
        "",
        "Per-species statistics:",
    ]

    for species, stats in per_species_stats.items():
        lines.extend(
            [
                f"{species}:",
                f"  - source_file: {stats['source_file']}",
                f"  - original_n_cells: {stats['original_n_cells']}",
                f"  - original_n_genes: {stats['original_n_genes']}",
                f"  - n_clusters: {stats['n_clusters']}",
                f"  - cluster_target: {stats['cluster_target']}",
                f"  - sampled_n_cells: {stats['sampled_n_cells']}",
                f"  - sampling_ratio: {stats['sampling_ratio']:.4f}",
                f"  - pca_feature_dim: {stats['pca_feature_dim']}",
                f"  - go_feature_dim: {stats['go_feature_dim']}",
                f"  - feature_pca_explained_variance_sum: {stats['feature_pca_explained_variance_sum']:.4f}",
                f"  - go_terms_selected: {stats['go_feature_summary']['selected_go_terms']}",
                f"  - hvg_symbols_with_go: {stats['go_feature_summary']['n_hvg_symbols_with_go']}",
                f"  - runtime_seconds: {stats['runtime_seconds']:.2f}",
            ]
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_outputs(output_dir: Path, graph_bundle: Dict[str, Any], args: argparse.Namespace) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = get_output_paths(output_dir)

    torch.save(graph_bundle["graph_data"], paths["graph_pt"])

    with paths["species_ranges"].open("wb") as handle:
        pickle.dump(graph_bundle["species_ranges"], handle)
    with paths["cell_metadata_list"].open("wb") as handle:
        pickle.dump(graph_bundle["metadata_list"], handle)
    with paths["cell_metadata_dict"].open("wb") as handle:
        pickle.dump(graph_bundle["metadata_dict"], handle)
    with paths["cell_id_mapping"].open("wb") as handle:
        pickle.dump(graph_bundle["cell_id_mapping"], handle)
    with paths["species_mapping"].open("wb") as handle:
        pickle.dump(graph_bundle["species_mapping"], handle)
    with paths["raw_mapping"].open("wb") as handle:
        pickle.dump(graph_bundle["raw_mapping"], handle)

    write_summary(paths["summary"], graph_bundle, args)
    paths["stats_json"].write_text(json.dumps(graph_bundle["per_species_stats"], indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    args.go_obo_path = args.go_obo_path.resolve()
    args.gene_info_path = args.gene_info_path.resolve()
    args.gene2go_path = args.gene2go_path.resolve()

    selected_specs = [spec for spec in DATASET_SPECS if args.datasets is None or spec.file_name in args.datasets]
    if not selected_specs:
        raise ValueError("No datasets selected for processing")

    print("=" * 80)
    print("Build Graph1 Edgeless Graph From Raw h5ad")
    print("=" * 80)
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Datasets: {[spec.file_name for spec in selected_specs]}")
    print(f"GO feature dim: {args.go_feature_dim}")
    print("=" * 80)

    validate_output_dir(output_dir, overwrite=args.overwrite)
    go_resources = None
    if args.go_feature_dim > 0:
        go_resources = load_go_feature_resources(
            go_obo_path=args.go_obo_path,
            gene_info_path=args.gene_info_path,
            gene2go_path=args.gene2go_path,
        )

    results: List[Dict[str, Any]] = []
    failed: List[str] = []
    overall_start = time.time()

    for spec in selected_specs:
        try:
            results.append(process_species(spec, args, go_resources))
        except Exception as exc:
            message = f"{spec.file_name}: {exc}"
            if args.skip_invalid_files:
                print(f"\nWARNING: skipping invalid dataset: {message}\n")
                failed.append(message)
                continue
            raise

    if not results:
        failed_message = "\n".join(failed) if failed else "No datasets processed successfully"
        raise RuntimeError(f"Unable to build graph.\n{failed_message}")

    graph_bundle = build_graph(results, args)
    save_outputs(output_dir, graph_bundle, args)

    print("\n" + "=" * 80)
    print("Graph build complete")
    print("=" * 80)
    print(f"Total nodes: {graph_bundle['graph_data'].num_nodes}")
    print(f"Feature dimension: {graph_bundle['graph_data'].x.shape[1]}")
    print(f"Runtime: {time.time() - overall_start:.2f}s")
    if failed:
        print(f"Skipped datasets: {failed}")
    print(f"Saved outputs to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
