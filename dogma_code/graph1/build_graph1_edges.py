#!/usr/bin/env python3
"""
Build graph1 edges on top of the edgeless multi-species graph.

Design:
1. Intra-species edges:
   - Use each species' full PCA100 node features already stored in the graph.
   - Build mutual nearest-neighbor (MNN) edges inside each species only.
2. Cross-species edges:
   - Do not compare the per-species PCA spaces directly.
   - Return to the raw h5ad files and construct a temporary bridge space from
     shared normalized gene symbols for each species pair.
   - Match Leiden clusters across species using centroid similarity plus marker
     overlap in the shared gene space.
   - Generate cell-level candidate edges only inside matched cluster pairs.
   - Divergence time controls the number of cross-species edges per species
     pair, not edge weights.

The final graph remains unweighted. Edge metadata is stored separately as
categorical tensors.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import pickle
import sys
import time
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from torch_geometric.data import Data

warnings.filterwarnings("ignore")


SCRIPT_PATH = Path(__file__).resolve()
WORKSPACE_ROOT = SCRIPT_PATH.parents[3]
DOGMA_ROOT = WORKSPACE_ROOT / "data"
GRAPH2_CODE_DIR = SCRIPT_PATH.parents[1] / "graph2"
if str(GRAPH2_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(GRAPH2_CODE_DIR))

from build_graph2_edges import (  # noqa: E402
    OntologyGraph,
    build_ontology_edges as build_cell_type_ontology_edges,
    load_ontology_graph,
)

DEFAULT_INPUT_DIR = DOGMA_ROOT / "datasets" / "graph1"
DEFAULT_GRAPH_PT = DOGMA_ROOT / "graph1" / "graph_from_h5ad" / "edgeless_cell_graph.pt"
DEFAULT_OUTPUT_DIR = DOGMA_ROOT / "graph1" / "graph_with_species_prior_edges"
DEFAULT_ONTOLOGY_OWL = DOGMA_ROOT / "cl.owl"

EDGE_TYPE_TO_ID = {
    "intra_species_mnn": 0,
    "cross_species_expression": 1,
    "cell_type_ontology": 2,
}

DEFAULT_DIVERGENCE_TIMES_MYA = {
    tuple(sorted(("Pan_troglodytes", "Callithrix_jacchus"))): 43.0,
    tuple(sorted(("Pan_troglodytes", "Mus_musculus"))): 94.0,
    tuple(sorted(("Callithrix_jacchus", "Mus_musculus"))): 91.0,
    tuple(sorted(("Homo_sapiens", "Pan_troglodytes"))): 6.5,
    tuple(sorted(("Homo_sapiens", "Callithrix_jacchus"))): 43.0,
    tuple(sorted(("Homo_sapiens", "Mus_musculus"))): 90.0,
}

GENE_SYMBOL_PRIORITY = (
    "feature_name",
    "gene_short_name",
    "gene_name",
    "gene_symbols",
    "symbol",
    "gene_id",
    "gene_ids",
)

BRIDGE_CACHE_VERSION = 1
BRIDGE_CACHE_LOCK_STALE_SECONDS = 6 * 3600
BRIDGE_CACHE_POLL_SECONDS = 2.0


@dataclass
class SpeciesCells:
    species: str
    source_file: str
    raw_path: Path
    graph_indices: np.ndarray
    original_row_indices: np.ndarray
    leiden_clusters: np.ndarray
    cell_ids: List[str]
    symbol_to_var_index: Dict[str, int]
    n_total_genes: int
    n_valid_symbols: int


@dataclass
class ClusterProfiles:
    cluster_ids: List[str]
    cell_indices: Dict[str, np.ndarray]
    centroids: np.ndarray
    marker_sets: Dict[str, set[int]]
    cluster_sizes: Dict[str, int]


@dataclass
class SpeciesPairExpressionCache:
    pair: Tuple[str, str]
    shared_gene_count: int
    selected_gene_count: int
    expr_a: np.ndarray
    expr_b: np.ndarray


@dataclass
class GraphBuildCache:
    pair_cache_dir: Path
    max_bridge_genes_limit: int
    intra_species_neighbors: Dict[str, np.ndarray]
    pair_expression_cache: Dict[Tuple[str, str], SpeciesPairExpressionCache]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build graph1 edges from the edgeless graph")
    parser.add_argument("--graph-pt", type=Path, default=DEFAULT_GRAPH_PT)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--ontology-owl-path", type=Path, default=DEFAULT_ONTOLOGY_OWL)
    parser.add_argument("--intra-species-k", type=int, default=15)
    parser.add_argument("--cluster-min-cells", type=int, default=10)
    parser.add_argument("--cluster-match-top-k", type=int, default=2)
    parser.add_argument("--cluster-marker-top-n", type=int, default=100)
    parser.add_argument("--cluster-similarity-threshold", type=float, default=0.18)
    parser.add_argument("--cluster-expression-weight", type=float, default=0.8)
    parser.add_argument("--cluster-marker-weight", type=float, default=0.2)
    parser.add_argument("--bridge-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=10)
    parser.add_argument("--max-bridge-genes", type=int, default=4000)
    parser.add_argument("--min-shared-genes", type=int, default=1000)
    parser.add_argument("--cross-species-total-edges", type=int, default=None)
    parser.add_argument("--cross-species-edges-per-node", type=float, default=1.0)
    parser.add_argument("--max-cross-degree-per-node", type=int, default=8)
    parser.add_argument("--divergence-tau", type=float, default=45.0)
    parser.add_argument(
        "--ontology-top-k",
        type=int,
        default=5000,
        help="Global top-k ontology edges ranked by PCA cosine similarity.",
    )
    parser.add_argument(
        "--ontology-sample-ratio",
        type=float,
        default=None,
        help="Legacy fallback used only when --ontology-top-k is not set.",
    )
    parser.add_argument("--ontology-min-distance", type=int, default=1)
    parser.add_argument("--ontology-max-distance", type=int, default=3)
    parser.add_argument(
        "--max-ontology-degree-per-node",
        type=int,
        default=None,
        help="Legacy compatibility argument. Ignored when ontology edges are selected by global PCA top-k.",
    )
    parser.add_argument(
        "--divergence-times-json",
        type=Path,
        default=None,
        help="Optional JSON overriding divergence times in MYA. Keys may use 'A|B'.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def get_output_paths(output_dir: Path) -> Dict[str, Path]:
    return {
        "graph_pt": output_dir / "cell_graph_with_edges.pt",
        "summary": output_dir / "edge_summary.txt",
        "stats_json": output_dir / "edge_stats.json",
        "edge_metadata": output_dir / "edge_metadata.pkl",
    }


def validate_output_dir(output_dir: Path, overwrite: bool) -> None:
    paths = get_output_paths(output_dir)
    existing = [path for path in paths.values() if path.exists()]
    if existing and not overwrite:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(
            f"Output directory '{output_dir}' already contains edge outputs: {names}. "
            "Use --overwrite or choose another --output-dir."
        )


def canonical_pair(species_a: str, species_b: str) -> Tuple[str, str]:
    return tuple(sorted((species_a, species_b)))


def to_dense_float32(matrix: Any) -> np.ndarray:
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    else:
        matrix = np.asarray(matrix)
    return matrix.astype(np.float32, copy=False)


def normalize_log1p(matrix: np.ndarray) -> np.ndarray:
    totals = matrix.sum(axis=1, keepdims=True)
    totals[totals <= 0] = 1.0
    normalized = matrix * (1e4 / totals)
    return np.log1p(normalized).astype(np.float32, copy=False)


def zscore_genes(matrix: np.ndarray) -> np.ndarray:
    mean = matrix.mean(axis=0, keepdims=True)
    std = matrix.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    z = (matrix - mean) / std
    return z.astype(np.float32, copy=False)


def get_default_bridge_cache_dir(graph_pt: Path) -> Path:
    return graph_pt.parent / f"{graph_pt.stem}_bridge_cache_v{BRIDGE_CACHE_VERSION}"


def make_species_pair_cache_dir_name(
    species_a: SpeciesCells,
    species_b: SpeciesCells,
    *,
    gene_limit: int,
) -> str:
    raw_stats_a = species_a.raw_path.stat()
    raw_stats_b = species_b.raw_path.stat()
    payload = {
        "version": BRIDGE_CACHE_VERSION,
        "pair": [species_a.species, species_b.species],
        "raw_paths": [str(species_a.raw_path.resolve()), str(species_b.raw_path.resolve())],
        "raw_stats": [
            {
                "size": raw_stats_a.st_size,
                "mtime_ns": raw_stats_a.st_mtime_ns,
                "cells": int(len(species_a.graph_indices)),
            },
            {
                "size": raw_stats_b.st_size,
                "mtime_ns": raw_stats_b.st_mtime_ns,
                "cells": int(len(species_b.graph_indices)),
            },
        ],
        "gene_limit": int(gene_limit),
    }
    digest = hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return f"{species_a.species}__{species_b.species}__top{gene_limit}_{digest}"


def is_species_pair_cache_ready(pair_cache_dir: Path) -> bool:
    manifest_path = pair_cache_dir / "manifest.json"
    expr_a_path = pair_cache_dir / "expr_a.npy"
    expr_b_path = pair_cache_dir / "expr_b.npy"
    return manifest_path.exists() and expr_a_path.exists() and expr_b_path.exists()


def load_species_pair_expression_cache(pair_cache_dir: Path) -> SpeciesPairExpressionCache:
    manifest = json.loads((pair_cache_dir / "manifest.json").read_text(encoding="utf-8"))
    pair = tuple(str(item) for item in manifest["pair"])
    return SpeciesPairExpressionCache(
        pair=(pair[0], pair[1]),
        shared_gene_count=int(manifest["shared_gene_count"]),
        selected_gene_count=int(manifest["selected_gene_count"]),
        expr_a=np.load(pair_cache_dir / "expr_a.npy", mmap_mode="r"),
        expr_b=np.load(pair_cache_dir / "expr_b.npy", mmap_mode="r"),
    )


def acquire_species_pair_cache_lock(lock_path: Path) -> bool:
    if lock_path.exists():
        lock_age = time.time() - lock_path.stat().st_mtime
        if lock_age > BRIDGE_CACHE_LOCK_STALE_SECONDS:
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass

    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(f"{os.getpid()}\n{time.time()}\n")
        return True
    except FileExistsError:
        return False


def load_or_create_species_pair_expression_cache(
    species_a: SpeciesCells,
    species_b: SpeciesCells,
    *,
    cache_root: Path,
    gene_limit: int,
    min_shared_genes: int,
) -> SpeciesPairExpressionCache:
    pair_cache_dir = cache_root / make_species_pair_cache_dir_name(species_a, species_b, gene_limit=gene_limit)
    lock_path = pair_cache_dir / "build.lock"
    pair_cache_dir.mkdir(parents=True, exist_ok=True)

    if is_species_pair_cache_ready(pair_cache_dir):
        print(f"Loaded bridge cache: {species_a.species}|{species_b.species}")
        return load_species_pair_expression_cache(pair_cache_dir)

    while not acquire_species_pair_cache_lock(lock_path):
        if is_species_pair_cache_ready(pair_cache_dir):
            print(f"Loaded bridge cache: {species_a.species}|{species_b.species}")
            return load_species_pair_expression_cache(pair_cache_dir)
        print(f"Waiting for bridge cache build to finish: {species_a.species}|{species_b.species}")
        time.sleep(BRIDGE_CACHE_POLL_SECONDS)

    try:
        if is_species_pair_cache_ready(pair_cache_dir):
            print(f"Loaded bridge cache: {species_a.species}|{species_b.species}")
            return load_species_pair_expression_cache(pair_cache_dir)

        print(
            f"Building bridge cache: {species_a.species}|{species_b.species} "
            f"(gene_limit={gene_limit})"
        )
        shared_symbols = sorted(set(species_a.symbol_to_var_index) & set(species_b.symbol_to_var_index))
        shared_gene_count = int(len(shared_symbols))
        selected_gene_count = min(shared_gene_count, int(gene_limit))

        if shared_gene_count < min_shared_genes or selected_gene_count == 0:
            expr_a_selected = np.empty((len(species_a.graph_indices), 0), dtype=np.float32)
            expr_b_selected = np.empty((len(species_b.graph_indices), 0), dtype=np.float32)
        else:
            expr_a_full = load_species_expression_for_genes(species_a, shared_symbols)
            expr_b_full = load_species_expression_for_genes(species_b, shared_symbols)
            score = expr_a_full.var(axis=0) + expr_b_full.var(axis=0)
            ranked_indices = np.argsort(score)[::-1][:selected_gene_count]
            expr_a_selected = np.ascontiguousarray(expr_a_full[:, ranked_indices], dtype=np.float32)
            expr_b_selected = np.ascontiguousarray(expr_b_full[:, ranked_indices], dtype=np.float32)
            del expr_a_full
            del expr_b_full
            gc.collect()

        manifest = {
            "version": BRIDGE_CACHE_VERSION,
            "pair": [species_a.species, species_b.species],
            "shared_gene_count": shared_gene_count,
            "selected_gene_count": selected_gene_count,
            "gene_limit": int(gene_limit),
            "min_shared_genes": int(min_shared_genes),
        }

        manifest_tmp = pair_cache_dir / "manifest.json.tmp"
        expr_a_tmp = pair_cache_dir / "expr_a.tmp.npy"
        expr_b_tmp = pair_cache_dir / "expr_b.tmp.npy"
        manifest_path = pair_cache_dir / "manifest.json"
        expr_a_path = pair_cache_dir / "expr_a.npy"
        expr_b_path = pair_cache_dir / "expr_b.npy"

        np.save(expr_a_tmp, expr_a_selected)
        np.save(expr_b_tmp, expr_b_selected)
        manifest_tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        os.replace(expr_a_tmp, expr_a_path)
        os.replace(expr_b_tmp, expr_b_path)
        os.replace(manifest_tmp, manifest_path)
        print(f"Bridge cache ready: {species_a.species}|{species_b.species}")
        return load_species_pair_expression_cache(pair_cache_dir)
    finally:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def prepare_graph_build_cache(
    graph_data: Data,
    species_cells_map: Dict[str, SpeciesCells],
    *,
    graph_pt: Path,
    max_bridge_genes_limit: int,
    max_intra_species_k: int,
) -> GraphBuildCache:
    base_feature_tensor = graph_data.pca_x if hasattr(graph_data, "pca_x") else graph_data.x
    feature_matrix = base_feature_tensor.detach().cpu().numpy().astype(np.float32, copy=False)

    intra_species_neighbors: Dict[str, np.ndarray] = {}
    for species, species_cells in species_cells_map.items():
        species_features = feature_matrix[species_cells.graph_indices]
        actual_k = min(max_intra_species_k, len(species_cells.graph_indices) - 1)
        if actual_k < 1:
            intra_species_neighbors[species] = np.empty((len(species_cells.graph_indices), 0), dtype=np.int32)
            continue
        nbrs = NearestNeighbors(n_neighbors=actual_k + 1, metric="cosine")
        nbrs.fit(species_features)
        _, neighbor_indices = nbrs.kneighbors(species_features)
        intra_species_neighbors[species] = neighbor_indices[:, 1:].astype(np.int32, copy=False)

    cache_dir = get_default_bridge_cache_dir(graph_pt)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return GraphBuildCache(
        pair_cache_dir=cache_dir,
        max_bridge_genes_limit=int(max_bridge_genes_limit),
        intra_species_neighbors=intra_species_neighbors,
        pair_expression_cache={},
    )


def normalize_gene_symbol(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().upper()
    if not text or text in {"NAN", "NONE"}:
        return ""
    if text.startswith("ENS"):
        return ""
    return text


def get_gene_symbol_series(var: pd.DataFrame) -> pd.Series:
    for column in GENE_SYMBOL_PRIORITY:
        if column in var.columns and var[column].notna().any():
            return var[column].astype(str)
    return pd.Series(var.index.astype(str), index=var.index)


def build_symbol_to_var_index(raw_path: Path) -> Tuple[Dict[str, int], int, int]:
    adata = sc.read_h5ad(raw_path, backed="r")
    try:
        symbols = get_gene_symbol_series(adata.var)
        mapping: Dict[str, int] = {}
        for idx, value in enumerate(symbols.tolist()):
            symbol = normalize_gene_symbol(value)
            if not symbol:
                continue
            mapping.setdefault(symbol, idx)
        return mapping, int(adata.n_vars), len(mapping)
    finally:
        adata.file.close()


def load_divergence_times(path: Path | None) -> Dict[Tuple[str, str], float]:
    lookup = dict(DEFAULT_DIVERGENCE_TIMES_MYA)
    if path is None:
        return lookup

    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    for key, value in payload.items():
        if isinstance(key, str) and "|" in key:
            species_a, species_b = [item.strip() for item in key.split("|", 1)]
        elif isinstance(value, dict):
            species_a = str(value["species_a"]).strip()
            species_b = str(value["species_b"]).strip()
            value = value["divergence_mya"]
        else:
            raise ValueError(
                "Invalid divergence JSON format. Use {'SpeciesA|SpeciesB': 43.0, ...}."
            )
        lookup[canonical_pair(species_a, species_b)] = float(value)
    return lookup


def load_graph(graph_path: Path) -> Data:
    graph_data = torch.load(graph_path, weights_only=False)
    if not isinstance(graph_data, Data):
        raise TypeError(f"Expected a torch_geometric.data.Data object, got {type(graph_data)}")
    if not hasattr(graph_data, "obs"):
        raise ValueError("Input graph is missing the obs metadata table")
    return graph_data


def resolve_h5ad_path(input_dir: Path, reference: str) -> Path | None:
    reference_path = Path(reference)
    candidates = [reference_path] if reference_path.is_absolute() else [
        input_dir / reference_path,
        input_dir / reference_path.name,
        input_dir.parent / reference_path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return None


def collect_species_cells(graph_data: Data, input_dir: Path) -> Dict[str, SpeciesCells]:
    obs = graph_data.obs.copy()
    if "graph_index" not in obs.columns:
        raise ValueError("Graph metadata is missing graph_index")
    required = {"species", "leiden_cluster"}
    missing = sorted(required - set(obs.columns))
    if missing:
        raise ValueError(f"Graph metadata is missing required fields: {missing}")

    source_options: List[Tuple[str, str]] = []
    if {"sampled_h5ad_file", "sampled_h5ad_row"}.issubset(obs.columns):
        source_options.append(("sampled_h5ad_file", "sampled_h5ad_row"))
    if {"source_file", "original_cell_index"}.issubset(obs.columns):
        source_options.append(("source_file", "original_cell_index"))
    if not source_options:
        raise ValueError(
            "Graph metadata must provide either sampled_h5ad_file/sampled_h5ad_row "
            "or source_file/original_cell_index"
        )

    species_map: Dict[str, SpeciesCells] = {}
    for species, group in obs.groupby("species", sort=False):
        group = group.sort_values("graph_index")
        selected_source: Tuple[str, Path, np.ndarray] | None = None
        attempted: List[str] = []
        for source_column, row_column in source_options:
            source_files = group[source_column].dropna().astype(str).unique().tolist()
            if len(source_files) != 1:
                attempted.append(f"{source_column}={source_files}")
                continue
            resolved_path = resolve_h5ad_path(input_dir, source_files[0])
            attempted.append(f"{source_column}={source_files[0]}")
            if resolved_path is None:
                continue
            rows = pd.to_numeric(group[row_column], errors="raise").to_numpy(dtype=np.int64)
            selected_source = (source_files[0], resolved_path, rows)
            break

        if selected_source is None:
            raise FileNotFoundError(
                f"No usable h5ad mapping found for {species} under {input_dir}. "
                f"Tried: {attempted}"
            )

        source_file, raw_path, row_indices = selected_source
        adata = sc.read_h5ad(raw_path, backed="r")
        try:
            n_obs = int(adata.n_obs)
        finally:
            adata.file.close()
        if row_indices.size and (int(row_indices.min()) < 0 or int(row_indices.max()) >= n_obs):
            raise IndexError(
                f"Mapped rows for {species} are outside {raw_path} with n_obs={n_obs}: "
                f"min={int(row_indices.min())}, max={int(row_indices.max())}"
            )

        symbol_to_var_index, n_total_genes, n_valid_symbols = build_symbol_to_var_index(raw_path)
        species_map[species] = SpeciesCells(
            species=str(species),
            source_file=source_file,
            raw_path=raw_path,
            graph_indices=group["graph_index"].to_numpy(dtype=np.int64),
            original_row_indices=row_indices,
            leiden_clusters=group["leiden_cluster"].astype(str).to_numpy(),
            cell_ids=group.index.astype(str).tolist(),
            symbol_to_var_index=symbol_to_var_index,
            n_total_genes=n_total_genes,
            n_valid_symbols=n_valid_symbols,
        )
    return species_map


def find_intra_species_mnn(features: np.ndarray, global_indices: np.ndarray, k: int) -> List[Tuple[int, int]]:
    if len(global_indices) <= 1:
        return []
    actual_k = min(k, len(global_indices) - 1)
    if actual_k < 1:
        return []

    nbrs = NearestNeighbors(n_neighbors=actual_k + 1, metric="cosine")
    nbrs.fit(features)
    _, indices = nbrs.kneighbors(features)

    undirected_edges: List[Tuple[int, int]] = []
    for i in range(len(global_indices)):
        neighbors_i = set(indices[i][1:])
        for j in neighbors_i:
            if j <= i:
                continue
            neighbors_j = set(indices[j][1:])
            if i in neighbors_j:
                undirected_edges.append((int(global_indices[i]), int(global_indices[j])))
    return undirected_edges


def find_intra_species_mnn_from_neighbor_index(
    neighbor_indices: np.ndarray,
    global_indices: np.ndarray,
    k: int,
) -> List[Tuple[int, int]]:
    if len(global_indices) <= 1:
        return []
    actual_k = min(k, neighbor_indices.shape[1], len(global_indices) - 1)
    if actual_k < 1:
        return []

    truncated = neighbor_indices[:, :actual_k]
    neighbor_sets = [set(int(idx) for idx in row.tolist()) for row in truncated]

    undirected_edges: List[Tuple[int, int]] = []
    for i in range(len(global_indices)):
        for j in truncated[i]:
            local_j = int(j)
            if local_j <= i:
                continue
            if i in neighbor_sets[local_j]:
                undirected_edges.append((int(global_indices[i]), int(global_indices[local_j])))
    return undirected_edges


def largest_remainder_round(weights: Sequence[float], total: int) -> List[int]:
    if total <= 0 or not weights:
        return [0] * len(weights)
    weights_arr = np.asarray(weights, dtype=np.float64)
    if np.any(weights_arr < 0):
        raise ValueError("Weights must be non-negative")
    weight_sum = weights_arr.sum()
    if weight_sum <= 0:
        weights_arr = np.ones_like(weights_arr, dtype=np.float64)
        weight_sum = weights_arr.sum()

    raw = weights_arr / weight_sum * total
    floor = np.floor(raw).astype(int)
    remainder = total - int(floor.sum())
    if remainder > 0:
        order = np.argsort(-(raw - floor))
        for idx in order[:remainder]:
            floor[idx] += 1
    return floor.tolist()


def allocate_cross_species_budgets(
    species_list: Sequence[str],
    total_edges: int,
    tau: float,
    divergence_lookup: Dict[Tuple[str, str], float],
) -> Dict[Tuple[str, str], Dict[str, float]]:
    species_pairs = [
        canonical_pair(species_list[i], species_list[j])
        for i in range(len(species_list))
        for j in range(i + 1, len(species_list))
    ]
    similarities: List[float] = []
    pair_times: List[float] = []

    for pair in species_pairs:
        if pair not in divergence_lookup:
            raise ValueError(
                f"Missing divergence time for pair {pair}. "
                "Use --divergence-times-json to provide it."
            )
        divergence_mya = float(divergence_lookup[pair])
        pair_times.append(divergence_mya)
        similarities.append(math.exp(-divergence_mya / tau))

    allocations = largest_remainder_round(similarities, total_edges)
    result: Dict[Tuple[str, str], Dict[str, float]] = {}
    for pair, divergence_mya, similarity, budget in zip(species_pairs, pair_times, similarities, allocations):
        result[pair] = {
            "divergence_mya": divergence_mya,
            "similarity": float(similarity),
            "budget": int(budget),
        }
    return result


def subset_backed_matrix(
    raw_path: Path,
    row_indices: np.ndarray,
    col_indices: np.ndarray,
) -> np.ndarray:
    adata = sc.read_h5ad(raw_path, backed="r")
    try:
        row_order = np.argsort(row_indices)
        col_order = np.argsort(col_indices)
        sorted_rows = row_indices[row_order].tolist()
        sorted_cols = col_indices[col_order].tolist()
        matrix = adata[sorted_rows, sorted_cols].X
    finally:
        adata.file.close()

    dense = to_dense_float32(matrix)
    row_inverse = np.argsort(row_order)
    col_inverse = np.argsort(col_order)
    return dense[row_inverse][:, col_inverse]


def load_species_expression_for_genes(species_cells: SpeciesCells, gene_symbols: Sequence[str]) -> np.ndarray:
    col_indices = np.asarray([species_cells.symbol_to_var_index[symbol] for symbol in gene_symbols], dtype=np.int64)
    matrix = subset_backed_matrix(
        raw_path=species_cells.raw_path,
        row_indices=species_cells.original_row_indices,
        col_indices=col_indices,
    )
    matrix = normalize_log1p(matrix)
    return matrix


def select_bridge_genes(
    species_a_matrix: np.ndarray,
    species_b_matrix: np.ndarray,
    gene_symbols: Sequence[str],
    max_genes: int,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    if len(gene_symbols) <= max_genes:
        return species_a_matrix, species_b_matrix, list(gene_symbols)

    score = species_a_matrix.var(axis=0) + species_b_matrix.var(axis=0)
    top_indices = np.argsort(score)[-max_genes:]
    top_indices.sort()
    selected_symbols = [gene_symbols[idx] for idx in top_indices]
    return species_a_matrix[:, top_indices], species_b_matrix[:, top_indices], selected_symbols


def build_cluster_profiles(
    matrix_z: np.ndarray,
    clusters: np.ndarray,
    min_cells: int,
    marker_top_n: int,
) -> ClusterProfiles:
    cell_indices: Dict[str, np.ndarray] = {}
    cluster_sizes: Dict[str, int] = {}
    ordered_clusters: List[str] = []

    unique_clusters = sorted(set(clusters.tolist()), key=lambda value: int(value) if str(value).isdigit() else str(value))
    for cluster_id in unique_clusters:
        mask = np.flatnonzero(clusters == cluster_id)
        if len(mask) < min_cells:
            continue
        ordered_clusters.append(cluster_id)
        cell_indices[cluster_id] = mask
        cluster_sizes[cluster_id] = int(len(mask))

    if not ordered_clusters:
        return ClusterProfiles([], {}, np.empty((0, matrix_z.shape[1]), dtype=np.float32), {}, {})

    centroids = np.vstack([matrix_z[cell_indices[cluster_id]].mean(axis=0) for cluster_id in ordered_clusters]).astype(np.float32)
    marker_sets: Dict[str, set[int]] = {}
    top_n = min(marker_top_n, matrix_z.shape[1])
    for cluster_id, centroid in zip(ordered_clusters, centroids):
        if top_n == 0:
            marker_sets[cluster_id] = set()
            continue
        marker_indices = np.argsort(centroid)[-top_n:]
        marker_sets[cluster_id] = set(int(idx) for idx in marker_indices.tolist())

    return ClusterProfiles(
        cluster_ids=ordered_clusters,
        cell_indices=cell_indices,
        centroids=centroids,
        marker_sets=marker_sets,
        cluster_sizes=cluster_sizes,
    )


def find_matched_cluster_pairs(
    profiles_a: ClusterProfiles,
    profiles_b: ClusterProfiles,
    top_k: int,
    similarity_threshold: float,
    expression_weight: float,
    marker_weight: float,
) -> List[Dict[str, Any]]:
    if not profiles_a.cluster_ids or not profiles_b.cluster_ids:
        return []

    expr_similarity = cosine_similarity(profiles_a.centroids, profiles_b.centroids).astype(np.float32)
    expr_similarity = np.clip(expr_similarity, -1.0, 1.0)

    marker_overlap = np.zeros_like(expr_similarity, dtype=np.float32)
    for i, cluster_a in enumerate(profiles_a.cluster_ids):
        markers_a = profiles_a.marker_sets[cluster_a]
        denom_a = max(1, len(markers_a))
        for j, cluster_b in enumerate(profiles_b.cluster_ids):
            markers_b = profiles_b.marker_sets[cluster_b]
            overlap = len(markers_a & markers_b)
            marker_overlap[i, j] = overlap / float(min(denom_a, max(1, len(markers_b))))

    combined = expression_weight * np.clip(expr_similarity, 0.0, None) + marker_weight * marker_overlap

    top_k_a = min(top_k, combined.shape[1])
    top_k_b = min(top_k, combined.shape[0])
    top_targets_per_a = np.argsort(-combined, axis=1)[:, :top_k_a]
    top_sources_per_b = np.argsort(-combined, axis=0)[:top_k_b, :]

    matched_pairs: List[Dict[str, Any]] = []
    for i, cluster_a in enumerate(profiles_a.cluster_ids):
        for j in top_targets_per_a[i]:
            if combined[i, j] < similarity_threshold:
                continue
            if i not in top_sources_per_b[:, j]:
                continue
            cluster_b = profiles_b.cluster_ids[j]
            matched_pairs.append(
                {
                    "cluster_a": cluster_a,
                    "cluster_b": cluster_b,
                    "score": float(combined[i, j]),
                    "expression_similarity": float(expr_similarity[i, j]),
                    "marker_overlap": float(marker_overlap[i, j]),
                    "cells_a": int(profiles_a.cluster_sizes[cluster_a]),
                    "cells_b": int(profiles_b.cluster_sizes[cluster_b]),
                }
            )

    matched_pairs.sort(key=lambda item: item["score"], reverse=True)
    return matched_pairs


def generate_cluster_pair_candidates(
    matrix_a_z: np.ndarray,
    matrix_b_z: np.ndarray,
    cluster_cells_a: np.ndarray,
    cluster_cells_b: np.ndarray,
    global_indices_a: np.ndarray,
    global_indices_b: np.ndarray,
    bridge_k: int,
    candidate_k: int,
    cluster_score: float,
) -> List[Tuple[int, int, float]]:
    if len(cluster_cells_a) == 0 or len(cluster_cells_b) == 0:
        return []

    sub_a = matrix_a_z[cluster_cells_a]
    sub_b = matrix_b_z[cluster_cells_b]
    mutual_k_a = min(bridge_k, len(sub_b))
    mutual_k_b = min(bridge_k, len(sub_a))
    if mutual_k_a < 1 or mutual_k_b < 1:
        return []

    nbrs_b = NearestNeighbors(n_neighbors=mutual_k_a, metric="cosine")
    nbrs_b.fit(sub_b)
    dist_ab, idx_ab = nbrs_b.kneighbors(sub_a)

    nbrs_a = NearestNeighbors(n_neighbors=mutual_k_b, metric="cosine")
    nbrs_a.fit(sub_a)
    dist_ba, idx_ba = nbrs_a.kneighbors(sub_b)

    reverse_lookup: List[Dict[int, float]] = []
    for row_idx in range(len(sub_b)):
        reverse_lookup.append({int(local_a): float(dist_ba[row_idx, pos]) for pos, local_a in enumerate(idx_ba[row_idx])})

    candidates: Dict[Tuple[int, int], float] = {}
    for local_a in range(len(sub_a)):
        for pos, local_b in enumerate(idx_ab[local_a]):
            local_b = int(local_b)
            if local_a not in reverse_lookup[local_b]:
                continue
            sim_ab = 1.0 - float(dist_ab[local_a, pos])
            sim_ba = 1.0 - reverse_lookup[local_b][local_a]
            score = cluster_score * ((sim_ab + sim_ba) / 2.0)
            global_a = int(global_indices_a[cluster_cells_a[local_a]])
            global_b = int(global_indices_b[cluster_cells_b[local_b]])
            pair = (min(global_a, global_b), max(global_a, global_b))
            candidates[pair] = max(candidates.get(pair, -np.inf), score)

    extra_k_a = min(candidate_k, len(sub_b))
    extra_k_b = min(candidate_k, len(sub_a))
    if extra_k_a > 0 and extra_k_b > 0:
        extra_dist_ab, extra_idx_ab = nbrs_b.kneighbors(sub_a, n_neighbors=extra_k_a)
        extra_dist_ba, extra_idx_ba = nbrs_a.kneighbors(sub_b, n_neighbors=extra_k_b)

        for local_a in range(len(sub_a)):
            for pos, local_b in enumerate(extra_idx_ab[local_a]):
                global_a = int(global_indices_a[cluster_cells_a[local_a]])
                global_b = int(global_indices_b[cluster_cells_b[int(local_b)]])
                pair = (min(global_a, global_b), max(global_a, global_b))
                score = cluster_score * (1.0 - float(extra_dist_ab[local_a, pos]))
                candidates[pair] = max(candidates.get(pair, -np.inf), score)

        for local_b in range(len(sub_b)):
            for pos, local_a in enumerate(extra_idx_ba[local_b]):
                global_a = int(global_indices_a[cluster_cells_a[int(local_a)]])
                global_b = int(global_indices_b[cluster_cells_b[local_b]])
                pair = (min(global_a, global_b), max(global_a, global_b))
                score = cluster_score * (1.0 - float(extra_dist_ba[local_b, pos]))
                candidates[pair] = max(candidates.get(pair, -np.inf), score)

    ranked = [(src, dst, float(score)) for (src, dst), score in candidates.items()]
    ranked.sort(key=lambda item: item[2], reverse=True)
    return ranked


def select_cross_species_edges(
    ranked_candidates: Sequence[Tuple[int, int, float]],
    budget: int,
    cross_degree: Dict[int, int],
    max_cross_degree_per_node: int,
) -> List[Tuple[int, int]]:
    selected: List[Tuple[int, int]] = []
    seen: set[Tuple[int, int]] = set()
    for src, dst, _ in ranked_candidates:
        if len(selected) >= budget:
            break
        pair = (min(src, dst), max(src, dst))
        if pair in seen:
            continue
        if cross_degree[src] >= max_cross_degree_per_node or cross_degree[dst] >= max_cross_degree_per_node:
            continue
        selected.append(pair)
        seen.add(pair)
        cross_degree[src] += 1
        cross_degree[dst] += 1
    return selected


def make_disabled_ontology_stats() -> Dict[str, Any]:
    return {
        "n_dataset_cell_types": 0,
        "n_dataset_cell_types_active": 0,
        "n_valid_cell_types": 0,
        "dataset_terms_missing_from_graph": [],
        "dataset_terms_excluded": [],
        "dataset_term_coverage": 0.0,
        "selection_strategy": "disabled",
        "requested_top_k": None,
        "resolved_top_k": 0,
        "legacy_sample_ratio": None,
        "used_legacy_sample_ratio": False,
        "deprecated_requested_max_degree_per_node": None,
        "n_candidate_cell_type_pairs": 0,
        "n_candidate_cell_edges": 0,
        "n_selected_cell_type_pairs": 0,
        "min_distance": None,
        "max_distance": None,
        "top_similarity": {
            "max": 0.0,
            "min": 0.0,
            "mean": 0.0,
        },
        "ontology_edge_degree": {
            "max": 0,
            "mean_nonzero": 0.0,
            "num_nodes_with_ontology_edges": 0,
        },
        "pair_stats": {},
    }


def build_species_agnostic_ontology_edges(
    graph_data: Data,
    ontology_graph: OntologyGraph,
    *,
    feature_matrix: np.ndarray,
    top_k: int | None,
    sample_ratio: float | None,
    min_distance: int,
    max_distance: int,
    max_degree_per_node: int | None,
) -> Tuple[List[Tuple[int, int]], Dict[str, Any]]:
    # The ontology candidate generation depends only on cell_type CL distance.
    # We only reuse species labels here for metadata bookkeeping after selection.
    temp_graph = Data(num_nodes=int(graph_data.num_nodes))
    temp_graph.obs = graph_data.obs.copy()
    if "species" not in temp_graph.obs.columns:
        raise ValueError("Graph metadata is missing species, required for ontology edge metadata bookkeeping")
    temp_graph.obs["organ"] = temp_graph.obs["species"].astype(str)

    ontology_edges, ontology_stats = build_cell_type_ontology_edges(
        temp_graph,
        ontology_graph,
        feature_matrix=feature_matrix,
        top_k=top_k,
        sample_ratio=sample_ratio,
        min_distance=min_distance,
        max_distance=max_distance,
        max_degree_per_node=max_degree_per_node,
    )
    for pair_stats in ontology_stats.get("pair_stats", {}).values():
        pair_stats["species_touched"] = pair_stats.pop("organs_touched", [])
    return ontology_edges, ontology_stats


def build_cross_species_edges_for_pair(
    species_a: SpeciesCells,
    species_b: SpeciesCells,
    args: argparse.Namespace,
    pair_cache: SpeciesPairExpressionCache | None = None,
) -> Tuple[List[Tuple[int, int, float]], Dict[str, Any]]:
    requested_gene_count = int(args.max_bridge_genes)
    used_precomputed_bridge_cache = False

    if pair_cache is not None:
        shared_gene_count = int(pair_cache.shared_gene_count)
        if shared_gene_count < args.min_shared_genes:
            return [], {
                "shared_gene_symbols": shared_gene_count,
                "bridge_genes_used": 0,
                "matched_cluster_pairs": [],
                "candidate_edges": 0,
                "selected_edges": 0,
                "skip_reason": "insufficient_shared_genes",
                "used_precomputed_bridge_cache": True,
            }
        available_gene_count = int(pair_cache.selected_gene_count)
        if available_gene_count >= min(requested_gene_count, shared_gene_count):
            gene_count = min(requested_gene_count, available_gene_count)
            expr_a = np.asarray(pair_cache.expr_a[:, :gene_count], dtype=np.float32)
            expr_b = np.asarray(pair_cache.expr_b[:, :gene_count], dtype=np.float32)
            bridge_genes_used = int(gene_count)
            used_precomputed_bridge_cache = True
        else:
            pair_cache = None

    if pair_cache is None:
        shared_symbols = sorted(set(species_a.symbol_to_var_index) & set(species_b.symbol_to_var_index))
        shared_gene_count = int(len(shared_symbols))
        if shared_gene_count < args.min_shared_genes:
            return [], {
                "shared_gene_symbols": shared_gene_count,
                "bridge_genes_used": 0,
                "matched_cluster_pairs": [],
                "candidate_edges": 0,
                "selected_edges": 0,
                "skip_reason": "insufficient_shared_genes",
                "used_precomputed_bridge_cache": False,
            }

        expr_a = load_species_expression_for_genes(species_a, shared_symbols)
        expr_b = load_species_expression_for_genes(species_b, shared_symbols)
        expr_a, expr_b, bridge_genes = select_bridge_genes(expr_a, expr_b, shared_symbols, requested_gene_count)
        bridge_genes_used = int(len(bridge_genes))

    if expr_a.shape[1] == 0 or expr_b.shape[1] == 0:
        return [], {
            "shared_gene_symbols": shared_gene_count,
            "bridge_genes_used": 0,
            "matched_cluster_pairs": [],
            "candidate_edges": 0,
            "selected_edges": 0,
            "skip_reason": "no_selected_bridge_genes",
            "used_precomputed_bridge_cache": used_precomputed_bridge_cache,
        }

    expr_a_z = zscore_genes(expr_a)
    expr_b_z = zscore_genes(expr_b)

    profiles_a = build_cluster_profiles(
        matrix_z=expr_a_z,
        clusters=species_a.leiden_clusters,
        min_cells=args.cluster_min_cells,
        marker_top_n=args.cluster_marker_top_n,
    )
    profiles_b = build_cluster_profiles(
        matrix_z=expr_b_z,
        clusters=species_b.leiden_clusters,
        min_cells=args.cluster_min_cells,
        marker_top_n=args.cluster_marker_top_n,
    )

    matched_cluster_pairs = find_matched_cluster_pairs(
        profiles_a=profiles_a,
        profiles_b=profiles_b,
        top_k=args.cluster_match_top_k,
        similarity_threshold=args.cluster_similarity_threshold,
        expression_weight=args.cluster_expression_weight,
        marker_weight=args.cluster_marker_weight,
    )

    ranked_candidates: List[Tuple[int, int, float]] = []
    for record in matched_cluster_pairs:
        cluster_a = record["cluster_a"]
        cluster_b = record["cluster_b"]
        candidates = generate_cluster_pair_candidates(
            matrix_a_z=expr_a_z,
            matrix_b_z=expr_b_z,
            cluster_cells_a=profiles_a.cell_indices[cluster_a],
            cluster_cells_b=profiles_b.cell_indices[cluster_b],
            global_indices_a=species_a.graph_indices,
            global_indices_b=species_b.graph_indices,
            bridge_k=args.bridge_k,
            candidate_k=args.candidate_k,
            cluster_score=record["score"],
        )
        ranked_candidates.extend(candidates)

    unique_candidates: Dict[Tuple[int, int], float] = {}
    for src, dst, score in ranked_candidates:
        pair = (min(src, dst), max(src, dst))
        unique_candidates[pair] = max(unique_candidates.get(pair, -np.inf), score)
    ranked_unique_candidates = [(src, dst, float(score)) for (src, dst), score in unique_candidates.items()]
    ranked_unique_candidates.sort(key=lambda item: item[2], reverse=True)

    stats = {
        "shared_gene_symbols": shared_gene_count,
        "bridge_genes_used": bridge_genes_used,
        "matched_cluster_pairs": matched_cluster_pairs,
        "candidate_edges": int(len(ranked_unique_candidates)),
        "selected_edges": 0,
        "skip_reason": None,
        "used_precomputed_bridge_cache": used_precomputed_bridge_cache,
    }

    del expr_a
    del expr_b
    del expr_a_z
    del expr_b_z
    gc.collect()

    return ranked_unique_candidates, stats


def build_edge_bundle(
    graph_data: Data,
    species_cells_map: Dict[str, SpeciesCells],
    args: argparse.Namespace,
    divergence_lookup: Dict[Tuple[str, str], float],
    ontology_graph: OntologyGraph | None = None,
    build_cache: GraphBuildCache | None = None,
) -> Dict[str, Any]:
    base_feature_tensor = graph_data.pca_x if hasattr(graph_data, "pca_x") else graph_data.x
    x = base_feature_tensor.detach().cpu().numpy().astype(np.float32, copy=False)
    species_list = list(species_cells_map.keys())
    obs_by_graph_index = graph_data.obs.sort_values("graph_index")
    species_by_graph_index = obs_by_graph_index["species"].astype(str).to_numpy()

    intra_edges: List[Tuple[int, int]] = []
    intra_stats: Dict[str, Dict[str, int]] = {}
    for species, species_cells in species_cells_map.items():
        features = x[species_cells.graph_indices]
        neighbor_indices = None if build_cache is None else build_cache.intra_species_neighbors.get(species)
        if neighbor_indices is not None:
            edges = find_intra_species_mnn_from_neighbor_index(
                neighbor_indices=neighbor_indices,
                global_indices=species_cells.graph_indices,
                k=args.intra_species_k,
            )
        else:
            edges = find_intra_species_mnn(
                features=features,
                global_indices=species_cells.graph_indices,
                k=args.intra_species_k,
            )
        intra_edges.extend(edges)
        intra_stats[species] = {
            "nodes": int(len(species_cells.graph_indices)),
            "undirected_mnn_edges": int(len(edges)),
        }

    total_nodes = int(graph_data.num_nodes)
    if args.cross_species_total_edges is not None:
        total_cross_edges = int(args.cross_species_total_edges)
    else:
        total_cross_edges = int(round(total_nodes * args.cross_species_edges_per_node / 2.0))

    pair_budgets = allocate_cross_species_budgets(
        species_list=species_list,
        total_edges=total_cross_edges,
        tau=args.divergence_tau,
        divergence_lookup=divergence_lookup,
    )

    cross_degree: Dict[int, int] = defaultdict(int)
    cross_edges: List[Tuple[int, int]] = []
    cross_stats: Dict[str, Dict[str, Any]] = {}

    for species_pair, budget_info in sorted(pair_budgets.items(), key=lambda item: item[1]["budget"], reverse=True):
        species_a_name, species_b_name = species_pair
        species_a = species_cells_map[species_a_name]
        species_b = species_cells_map[species_b_name]
        pair_cache = None
        if build_cache is not None:
            pair_cache = build_cache.pair_expression_cache.get(species_pair)
            if pair_cache is None:
                pair_cache = load_or_create_species_pair_expression_cache(
                    species_a,
                    species_b,
                    cache_root=build_cache.pair_cache_dir,
                    gene_limit=build_cache.max_bridge_genes_limit,
                    min_shared_genes=int(args.min_shared_genes),
                )
                build_cache.pair_expression_cache[species_pair] = pair_cache

        ranked_candidates, pair_stats = build_cross_species_edges_for_pair(
            species_a=species_a,
            species_b=species_b,
            args=args,
            pair_cache=pair_cache,
        )
        selected_edges = select_cross_species_edges(
            ranked_candidates=ranked_candidates,
            budget=int(budget_info["budget"]),
            cross_degree=cross_degree,
            max_cross_degree_per_node=args.max_cross_degree_per_node,
        )
        cross_edges.extend(selected_edges)

        pair_key = f"{species_a_name}|{species_b_name}"
        cross_stats[pair_key] = {
            "budget": int(budget_info["budget"]),
            "divergence_mya": float(budget_info["divergence_mya"]),
            "similarity": float(budget_info["similarity"]),
            "shared_gene_symbols": int(pair_stats["shared_gene_symbols"]),
            "bridge_genes_used": int(pair_stats["bridge_genes_used"]),
            "candidate_edges": int(pair_stats["candidate_edges"]),
            "selected_edges": int(len(selected_edges)),
            "matched_cluster_pairs": pair_stats["matched_cluster_pairs"],
            "skip_reason": pair_stats["skip_reason"],
        }

    ontology_top_k = getattr(args, "ontology_top_k", None)
    ontology_sample_ratio = getattr(args, "ontology_sample_ratio", None)
    if ontology_graph is not None and (ontology_top_k is not None or ontology_sample_ratio is not None):
        ontology_edges, ontology_stats = build_species_agnostic_ontology_edges(
            graph_data,
            ontology_graph,
            feature_matrix=x,
            top_k=(int(ontology_top_k) if ontology_top_k is not None else None),
            sample_ratio=(float(ontology_sample_ratio) if ontology_sample_ratio is not None else None),
            min_distance=int(getattr(args, "ontology_min_distance", 1)),
            max_distance=int(getattr(args, "ontology_max_distance", 3)),
            max_degree_per_node=(
                int(getattr(args, "max_ontology_degree_per_node"))
                if getattr(args, "max_ontology_degree_per_node", None) is not None
                else None
            ),
        )
    else:
        ontology_edges = []
        ontology_stats = make_disabled_ontology_stats()

    undirected_edges: List[Tuple[int, int]] = []
    edge_type_ids: List[int] = []
    edge_species_pair_ids: List[int] = []
    species_pair_mapping: Dict[int, str] = {}
    pair_to_id: Dict[str, int] = {}

    def get_species_pair_id(label: str) -> int:
        if label not in pair_to_id:
            next_id = len(pair_to_id)
            pair_to_id[label] = next_id
            species_pair_mapping[next_id] = label
        return pair_to_id[label]

    for src, dst in intra_edges:
        species_label = f"{species_by_graph_index[src]}|{species_by_graph_index[dst]}"
        undirected_edges.append((src, dst))
        edge_type_ids.append(EDGE_TYPE_TO_ID["intra_species_mnn"])
        edge_species_pair_ids.append(get_species_pair_id(species_label))

    for src, dst in cross_edges:
        species_pair = canonical_pair(species_by_graph_index[src], species_by_graph_index[dst])
        pair_label = f"{species_pair[0]}|{species_pair[1]}"
        undirected_edges.append((src, dst))
        edge_type_ids.append(EDGE_TYPE_TO_ID["cross_species_expression"])
        edge_species_pair_ids.append(get_species_pair_id(pair_label))

    for src, dst in ontology_edges:
        species_pair = canonical_pair(species_by_graph_index[src], species_by_graph_index[dst])
        pair_label = f"{species_pair[0]}|{species_pair[1]}"
        undirected_edges.append((int(src), int(dst)))
        edge_type_ids.append(EDGE_TYPE_TO_ID["cell_type_ontology"])
        edge_species_pair_ids.append(get_species_pair_id(pair_label))

    directed_edges: List[Tuple[int, int]] = []
    directed_type_ids: List[int] = []
    directed_species_pair_ids: List[int] = []
    for (src, dst), edge_type_id, pair_id in zip(undirected_edges, edge_type_ids, edge_species_pair_ids):
        directed_edges.append((src, dst))
        directed_edges.append((dst, src))
        directed_type_ids.extend((edge_type_id, edge_type_id))
        directed_species_pair_ids.extend((pair_id, pair_id))

    if directed_edges:
        edge_index = torch.tensor(directed_edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    edge_type_tensor = torch.tensor(directed_type_ids, dtype=torch.long)
    edge_species_pair_tensor = torch.tensor(directed_species_pair_ids, dtype=torch.long)

    cross_degree_values = list(cross_degree.values())
    edge_stats = {
        "num_nodes": total_nodes,
        "total_undirected_edges": int(len(undirected_edges)),
        "total_directed_edges": int(edge_index.shape[1]),
        "intra_species": intra_stats,
        "cross_species": cross_stats,
        "ontology": ontology_stats,
        "cross_species_total_budget": int(total_cross_edges),
        "cross_species_selected_edges": int(len(cross_edges)),
        "cross_species_degree": {
            "max": int(max(cross_degree_values, default=0)),
            "mean_nonzero": float(np.mean(cross_degree_values)) if cross_degree_values else 0.0,
            "num_nodes_with_cross_edges": int(len(cross_degree_values)),
        },
        "edge_type_counts": {
            "intra_species_mnn_undirected": int(len(intra_edges)),
            "cross_species_expression_undirected": int(len(cross_edges)),
            "cell_type_ontology_undirected": int(len(ontology_edges)),
        },
    }

    edge_metadata = {
        "undirected_edges": undirected_edges,
        "undirected_edge_type_ids": edge_type_ids,
        "undirected_edge_species_pair_ids": edge_species_pair_ids,
        "edge_type_mapping": {value: key for key, value in EDGE_TYPE_TO_ID.items()},
        "edge_species_pair_mapping": species_pair_mapping,
    }

    return {
        "edge_index": edge_index,
        "edge_type": edge_type_tensor,
        "edge_species_pair_id": edge_species_pair_tensor,
        "edge_stats": edge_stats,
        "edge_metadata": edge_metadata,
        "edge_species_pair_mapping": species_pair_mapping,
    }


def write_summary(path: Path, stats: Dict[str, Any], args: argparse.Namespace) -> None:
    lines = [
        "Graph1 Edge Construction Summary",
        "=" * 80,
        f"Generated at: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Input graph: {args.graph_pt}",
        f"Output directory: {args.output_dir}",
        "",
        "Parameters:",
        f"  - intra_species_k: {args.intra_species_k}",
        f"  - cluster_min_cells: {args.cluster_min_cells}",
        f"  - cluster_match_top_k: {args.cluster_match_top_k}",
        f"  - cluster_marker_top_n: {args.cluster_marker_top_n}",
        f"  - cluster_similarity_threshold: {args.cluster_similarity_threshold}",
        f"  - bridge_k: {args.bridge_k}",
        f"  - candidate_k: {args.candidate_k}",
        f"  - max_bridge_genes: {args.max_bridge_genes}",
        f"  - min_shared_genes: {args.min_shared_genes}",
        f"  - cross_species_total_budget: {stats['cross_species_total_budget']}",
        f"  - max_cross_degree_per_node: {args.max_cross_degree_per_node}",
        f"  - divergence_tau: {args.divergence_tau}",
        f"  - ontology_owl_path: {getattr(args, 'ontology_owl_path', 'disabled')}",
        f"  - ontology_top_k: {getattr(args, 'ontology_top_k', None)}",
        f"  - ontology_sample_ratio: {getattr(args, 'ontology_sample_ratio', None)}",
        f"  - ontology_min_distance: {getattr(args, 'ontology_min_distance', None)}",
        f"  - ontology_max_distance: {getattr(args, 'ontology_max_distance', None)}",
        "",
        "Edge counts:",
        f"  - total_undirected_edges: {stats['total_undirected_edges']}",
        f"  - total_directed_edges: {stats['total_directed_edges']}",
        f"  - intra_species_mnn_undirected: {stats['edge_type_counts']['intra_species_mnn_undirected']}",
        f"  - cross_species_expression_undirected: {stats['edge_type_counts']['cross_species_expression_undirected']}",
        f"  - cell_type_ontology_undirected: {stats['edge_type_counts']['cell_type_ontology_undirected']}",
        "",
        "Cross-species degree:",
        f"  - max: {stats['cross_species_degree']['max']}",
        f"  - mean_nonzero: {stats['cross_species_degree']['mean_nonzero']:.4f}",
        f"  - num_nodes_with_cross_edges: {stats['cross_species_degree']['num_nodes_with_cross_edges']}",
        "",
        "Intra-species stats:",
    ]

    for species, species_stats in stats["intra_species"].items():
        lines.append(f"  - {species}: nodes={species_stats['nodes']}, mnn_edges={species_stats['undirected_mnn_edges']}")

    lines.extend(["", "Cross-species stats:"])
    for pair_label, pair_stats in stats["cross_species"].items():
        lines.append(
            "  - "
            f"{pair_label}: budget={pair_stats['budget']}, selected={pair_stats['selected_edges']}, "
            f"shared_genes={pair_stats['shared_gene_symbols']}, bridge_genes={pair_stats['bridge_genes_used']}, "
            f"matched_clusters={len(pair_stats['matched_cluster_pairs'])}, divergence_mya={pair_stats['divergence_mya']}"
        )
        if pair_stats["skip_reason"]:
            lines.append(f"      skip_reason={pair_stats['skip_reason']}")

    ontology_stats = stats["ontology"]
    lines.extend(
        [
            "",
            "Ontology stats:",
            f"  - selection_strategy: {ontology_stats['selection_strategy']}",
            f"  - requested_top_k: {ontology_stats['requested_top_k']}",
            f"  - resolved_top_k: {ontology_stats['resolved_top_k']}",
            f"  - n_candidate_cell_type_pairs: {ontology_stats['n_candidate_cell_type_pairs']}",
            f"  - n_candidate_cell_edges: {ontology_stats['n_candidate_cell_edges']}",
            f"  - n_selected_cell_type_pairs: {ontology_stats['n_selected_cell_type_pairs']}",
            f"  - dataset_term_coverage: {ontology_stats['dataset_term_coverage']:.4f}",
            f"  - ontology_degree_max: {ontology_stats['ontology_edge_degree']['max']}",
            f"  - ontology_degree_mean_nonzero: {ontology_stats['ontology_edge_degree']['mean_nonzero']:.4f}",
            f"  - ontology_nodes_with_edges: {ontology_stats['ontology_edge_degree']['num_nodes_with_ontology_edges']}",
        ]
    )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    validate_output_dir(args.output_dir, args.overwrite)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = get_output_paths(args.output_dir)

    start_time = time.time()
    divergence_lookup = load_divergence_times(args.divergence_times_json)
    ontology_enabled = args.ontology_top_k is not None or args.ontology_sample_ratio is not None
    ontology_graph = load_ontology_graph(args.ontology_owl_path) if ontology_enabled else None

    print("=" * 80)
    print("Loading edgeless graph")
    print(f"Graph path: {args.graph_pt}")
    print("=" * 80)
    graph_data = load_graph(args.graph_pt)

    print("Collecting sampled cells and raw h5ad mappings...")
    species_cells_map = collect_species_cells(graph_data, args.input_dir)
    for species, cells in species_cells_map.items():
        print(
            f"  {species}: sampled_cells={len(cells.graph_indices)}, "
            f"source_file={cells.source_file}, valid_gene_symbols={cells.n_valid_symbols}/{cells.n_total_genes}"
        )

    if ontology_enabled and ontology_graph is not None:
        print(f"\nLoaded ontology graph: {args.ontology_owl_path} ({len(ontology_graph.nodes)} terms)")
    else:
        print("\nOntology edges disabled")

    print("\nConstructing intra-species, cross-species, and ontology edges...")
    edge_bundle = build_edge_bundle(
        graph_data=graph_data,
        species_cells_map=species_cells_map,
        args=args,
        divergence_lookup=divergence_lookup,
        ontology_graph=ontology_graph,
    )

    edge_bundle["edge_stats"]["runtime_seconds"] = float(time.time() - start_time)

    graph_data.edge_index = edge_bundle["edge_index"]
    graph_data.edge_type = edge_bundle["edge_type"]
    graph_data.edge_species_pair_id = edge_bundle["edge_species_pair_id"]
    graph_data.edge_type_mapping = {value: key for key, value in EDGE_TYPE_TO_ID.items()}
    graph_data.edge_species_pair_mapping = edge_bundle["edge_species_pair_mapping"]
    graph_data.edge_build_params = {
        "graph_pt": str(args.graph_pt),
        "input_dir": str(args.input_dir),
        "intra_species_k": args.intra_species_k,
        "cluster_min_cells": args.cluster_min_cells,
        "cluster_match_top_k": args.cluster_match_top_k,
        "cluster_marker_top_n": args.cluster_marker_top_n,
        "cluster_similarity_threshold": args.cluster_similarity_threshold,
        "cluster_expression_weight": args.cluster_expression_weight,
        "cluster_marker_weight": args.cluster_marker_weight,
        "bridge_k": args.bridge_k,
        "candidate_k": args.candidate_k,
        "max_bridge_genes": args.max_bridge_genes,
        "min_shared_genes": args.min_shared_genes,
        "cross_species_total_edges": args.cross_species_total_edges,
        "cross_species_edges_per_node": args.cross_species_edges_per_node,
        "max_cross_degree_per_node": args.max_cross_degree_per_node,
        "divergence_tau": args.divergence_tau,
        "ontology_owl_path": str(args.ontology_owl_path),
        "ontology_top_k": args.ontology_top_k,
        "ontology_sample_ratio": args.ontology_sample_ratio,
        "ontology_min_distance": args.ontology_min_distance,
        "ontology_max_distance": args.ontology_max_distance,
        "max_ontology_degree_per_node": args.max_ontology_degree_per_node,
        "random_state": args.random_state,
        "bridge_space": "shared_normalized_gene_symbol_log1p_zscore",
        "cross_species_strategy": "cluster_match_then_cell_pairing",
        "divergence_controls": "edge_budget_only",
        "ontology_strategy": "cell_type_distance_then_global_pca_top_k",
        "ontology_scope": "cell_type_only_not_species_restricted",
    }
    graph_data.edge_build_stats = edge_bundle["edge_stats"]

    print("\nSaving outputs...")
    torch.save(graph_data, output_paths["graph_pt"])
    with output_paths["edge_metadata"].open("wb") as handle:
        pickle.dump(edge_bundle["edge_metadata"], handle)
    with output_paths["stats_json"].open("w", encoding="utf-8") as handle:
        json.dump(edge_bundle["edge_stats"], handle, ensure_ascii=False, indent=2)
    write_summary(output_paths["summary"], edge_bundle["edge_stats"], args)

    elapsed = edge_bundle["edge_stats"]["runtime_seconds"]
    print("\nDone.")
    print(f"Output graph: {output_paths['graph_pt']}")
    print(f"Undirected edges: {edge_bundle['edge_stats']['total_undirected_edges']}")
    print(f"Directed edges: {edge_bundle['edge_stats']['total_directed_edges']}")
    print(f"Ontology edges: {edge_bundle['edge_stats']['edge_type_counts']['cell_type_ontology_undirected']}")
    print(f"Runtime: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
