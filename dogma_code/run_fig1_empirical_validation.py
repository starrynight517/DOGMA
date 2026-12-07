#!/usr/bin/env python3
"""Run an auditable, paper-inspired Figure 1 empirical proxy on Graph3.

This program reproduces the *controlled architecture proxy* described in
Appendix G of arXiv:2602.01839.  It is deliberately separate from the frozen
DOGMA downstream evaluator: proxy accuracy, proxy timing, and proxy memory must
not be reported as the locked DOGMA result.

Four configurations are measured on the same paper train/validation/test split:

* Cell Token GNN (200 cells, hidden width 128)
* Cell Token Transformer (200 cells, hidden width 256, FFN ratio 4)
* Gene Token GNN (top-200 training-ranked shared HVGs, hidden width 512)
* Gene Token Transformer (about 2,000 training-ranked shared HVGs, width 64)

The inference benchmark times prepared forward passes.  Input loading, HVG
selection, batch assembly, and graph preparation are excluded.  CUDA calls are
synchronized and warm-up iterations are excluded.  CUDA allocated/reserved
memory is reported when CUDA is used; CPU runs record those fields as null.

The topology audit derives DOGMA statistics from a real frozen artifact and
scMoGNN-style bipartite statistics from concrete feature matrices.  It does not
claim that the analytical bipartite materialization is a native upstream
scMoGNN runtime trace.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import nn


SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[1]
PACKAGE_ROOT = SCRIPT_PATH.parents[2]
DEFAULT_DATA_ROOT = PACKAGE_ROOT / "data" / "datasets_sampled_leiden"
PAPER_ALIGNED_RATIO1_ARTIFACT = (
    PROJECT_ROOT
    / "runs"
    / "fig4_paper_protocol_pca50_v3"
    / "artifacts"
    / "data_efficiency"
    / "graph3"
    / "ratio_1"
    / "frozen_transport_graph"
)
PAPER_ALIGNED_FALLBACK_ARTIFACT = (
    PROJECT_ROOT
    / "runs"
    / "leakage_safe_pca50_go200_hcao_seed42"
    / "graph3"
    / "frozen_transport_graph"
)
DEFAULT_ARTIFACT = (
    PAPER_ALIGNED_RATIO1_ARTIFACT
    if PAPER_ALIGNED_RATIO1_ARTIFACT.is_dir()
    else PAPER_ALIGNED_FALLBACK_ARTIFACT
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs" / "fig1_empirical_validation_graph3"

PAPER_URL = "https://arxiv.org/pdf/2602.01839"
PAPER_REFERENCE: dict[str, Any] = {
    "source": "arXiv:2602.01839v2, Appendix G (reference only)",
    "url": PAPER_URL,
    "reference_only_not_local_measurement": True,
    "cell_token_count": 200,
    "gene_gnn_hvg_count": 200,
    "gene_transformer_token_description": "all expressed genes, approximately 2,000+",
    "models": {
        "cell_token_gnn": {
            "hidden_dim": 128,
            "reported_parameter_scale": "approximately 1.0M",
            "reported_inference_scale": "10^0",
        },
        "cell_token_transformer": {
            "hidden_dim": 256,
            "ffn_ratio": 4,
            "reported_parameter_scale": "approximately 3.5M",
            "reported_inference_scale": "10^0",
        },
        "gene_token_gnn": {
            "hidden_dim": 512,
            "reported_parameter_scale": "approximately 3.2M",
            "reported_inference_scale": "10^1",
        },
        "gene_token_transformer": {
            "hidden_dim": 64,
            "reported_parameter_scale": "approximately 0.5M",
            "reported_inference_scale": "10^2",
        },
    },
    "parameter_annotation_conflict": {
        "figure_1c_visual_annotation": {
            "gene_token_gnn": "0.5M",
            "gene_token_transformer": "3.2M",
        },
        "appendix_g_text": {
            "gene_token_gnn": "approximately 3.2M",
            "gene_token_transformer": "approximately 0.5M",
        },
        "resolution_for_this_runner": (
            "Follow Appendix G's architecture descriptions (wide d=512 Gene GNN and narrow d=64 "
            "Gene Transformer), report exact locally counted parameters, and do not silently choose "
            "either conflicting paper annotation as a measured value."
        ),
    },
    "paper_hardware": "single NVIDIA RTX PRO 6000 GPU",
}

MODEL_NAMES = (
    "cell_token_gnn",
    "cell_token_transformer",
    "gene_token_gnn",
    "gene_token_transformer",
)


class GPUContaminationError(RuntimeError):
    """Raised when a formal CUDA measurement cannot verify an idle GPU."""


def enforce_gpu_isolation(
    preflight: Mapping[str, Any], *, allow_busy_gpu: bool
) -> None:
    if preflight.get("busy") and not allow_busy_gpu:
        raise GPUContaminationError(
            str(preflight.get("warning") or "Selected GPU is not idle")
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a concrete CUDA device")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--cell-token-count", type=int, default=200)
    parser.add_argument("--gene-gnn-tokens", type=int, default=200)
    parser.add_argument("--gene-transformer-tokens", type=int, default=2000)
    parser.add_argument("--gene-batch-size", type=int, default=8)
    parser.add_argument("--transformer-gene-batch-size", type=int, default=4)
    parser.add_argument("--gene-graph-k", type=int, default=10)
    parser.add_argument("--cell-graph-k", type=int, default=10)
    parser.add_argument("--timing-repeats", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--busy-gpu-utilization-threshold", type=float, default=20.0)
    parser.add_argument("--busy-gpu-memory-fraction-threshold", type=float, default=0.10)
    parser.add_argument(
        "--allow-busy-gpu",
        action="store_true",
        help=(
            "Permit a busy GPU for debugging. Such output is marked contaminated "
            "and is not formal Figure 1 evidence."
        ),
    )
    parser.add_argument("--max-train-cells", type=int, default=None)
    parser.add_argument("--max-validation-cells", type=int, default=None)
    parser.add_argument("--max-test-cells", type=int, default=None)
    parser.add_argument("--plot", action="store_true", help="Write an optional local-measurement plot")
    parser.add_argument("--smoke", action="store_true", help="Small, CPU-capable protocol validation")
    return parser.parse_args(argv)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested ({requested}) but CUDA is unavailable")
    return device


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash_strings(values: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def parameter_bytes(model: nn.Module) -> int:
    return sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def _quantile(values: np.ndarray, probability: float) -> float:
    if not values.size:
        return 0.0
    return float(np.quantile(values.astype(np.float64), probability))


def directed_graph_topology_stats(
    src: np.ndarray,
    dst: np.ndarray,
    n_nodes: int,
    *,
    name: str,
    provenance: str,
) -> dict[str, Any]:
    """Derive directed homogeneous-graph statistics from concrete endpoints."""

    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    if src.shape != dst.shape:
        raise ValueError("src and dst must have identical shapes")
    if n_nodes < 0:
        raise ValueError("n_nodes must be non-negative")
    if src.size and (src.min() < 0 or dst.min() < 0 or src.max() >= n_nodes or dst.max() >= n_nodes):
        raise ValueError("edge endpoint outside [0, n_nodes)")

    out_degree = np.bincount(src, minlength=n_nodes)
    in_degree = np.bincount(dst, minlength=n_nodes)
    total_degree = out_degree + in_degree
    edges = int(src.size)
    possible = n_nodes * max(n_nodes - 1, 0)
    return {
        "name": name,
        "measurement_kind": "derived_from_materialized_topology",
        "provenance": provenance,
        "node_count": int(n_nodes),
        "directed_edge_count": edges,
        "self_loop_count": int(np.count_nonzero(src == dst)),
        "directed_density_excluding_diagonal_denominator": float(edges / possible) if possible else 0.0,
        "isolated_node_count": int(np.count_nonzero(total_degree == 0)),
        "out_degree_mean": float(out_degree.mean()) if n_nodes else 0.0,
        "out_degree_median": _quantile(out_degree, 0.5),
        "out_degree_p95": _quantile(out_degree, 0.95),
        "out_degree_p99": _quantile(out_degree, 0.99),
        "out_degree_max": int(out_degree.max()) if n_nodes else 0,
        "in_degree_mean": float(in_degree.mean()) if n_nodes else 0.0,
        "in_degree_p99": _quantile(in_degree, 0.99),
        "in_degree_max": int(in_degree.max()) if n_nodes else 0,
        "estimated_coo_int64_float32_bytes": int(edges * (2 * 8 + 4)),
    }


def feature_bipartite_topology_stats(
    matrix: sp.spmatrix | np.ndarray,
    *,
    name: str,
    provenance: str,
) -> dict[str, Any]:
    """Derive a cell-feature bipartite topology without hard-coded counts.

    Every finite non-zero matrix entry is one undirected cell-feature incidence,
    represented as two directed messages for comparison with message-passing
    graphs.  The function calculates counts and degrees without materializing a
    potentially huge edge list.
    """

    if sp.issparse(matrix):
        binary = sp.csr_matrix(matrix, copy=True)
        if binary.data.size:
            finite = np.isfinite(binary.data)
            binary.data = np.where(finite & (binary.data != 0), 1, 0).astype(np.int8)
            binary.eliminate_zeros()
        cell_degree = np.diff(binary.indptr).astype(np.int64)
        feature_degree = np.asarray(binary.getnnz(axis=0), dtype=np.int64).ravel()
        incidences = int(binary.nnz)
        cells, features = binary.shape
    else:
        array = np.asarray(matrix)
        if array.ndim != 2:
            raise ValueError("feature matrix must be two-dimensional")
        nonzero = np.isfinite(array) & (array != 0)
        cell_degree = nonzero.sum(axis=1, dtype=np.int64)
        feature_degree = nonzero.sum(axis=0, dtype=np.int64)
        incidences = int(nonzero.sum())
        cells, features = array.shape

    possible = int(cells * features)
    all_degree = np.concatenate((cell_degree, feature_degree))
    max_is_cell = bool(cell_degree.size and cell_degree.max() >= (feature_degree.max() if feature_degree.size else -1))
    return {
        "name": name,
        "measurement_kind": "analytical_bipartite_materialization",
        "native_upstream_runtime_trace": False,
        "provenance": provenance,
        "cell_node_count": int(cells),
        "feature_node_count": int(features),
        "node_count": int(cells + features),
        "nonzero_cell_feature_incidences": incidences,
        "directed_edge_count": int(2 * incidences),
        "bipartite_density": float(incidences / possible) if possible else 0.0,
        "cell_degree_mean": float(cell_degree.mean()) if cell_degree.size else 0.0,
        "cell_degree_p99": _quantile(cell_degree, 0.99),
        "cell_degree_max": int(cell_degree.max()) if cell_degree.size else 0,
        "feature_degree_mean": float(feature_degree.mean()) if feature_degree.size else 0.0,
        "feature_degree_p99": _quantile(feature_degree, 0.99),
        "feature_degree_max": int(feature_degree.max()) if feature_degree.size else 0,
        "all_node_degree_p99": _quantile(all_degree, 0.99),
        "max_degree_node_partition": "cell" if max_is_cell else "feature",
        "estimated_coo_int64_float32_bytes": int(2 * incidences * (2 * 8 + 4)),
    }


def cosine_knn_adjacency(features: torch.Tensor, k: int) -> torch.Tensor:
    """Build a label-free, symmetrized dense kNN interaction matrix."""

    if features.ndim != 2:
        raise ValueError("features must have shape [tokens, features]")
    n = features.shape[0]
    if n == 0:
        return features.new_zeros((0, 0))
    normalized = F.normalize(features.float(), p=2, dim=1, eps=1e-8)
    similarity = normalized @ normalized.T
    neighbors = min(max(int(k), 0) + 1, n)
    indices = similarity.topk(neighbors, dim=1, largest=True, sorted=False).indices
    adjacency = features.new_zeros((n, n), dtype=torch.float32)
    adjacency.scatter_(1, indices, 1.0)
    adjacency = torch.maximum(adjacency, adjacency.T)
    adjacency.fill_diagonal_(1.0)
    degree = adjacency.sum(dim=1).clamp_min(1.0)
    inverse_sqrt = degree.rsqrt()
    return inverse_sqrt[:, None] * adjacency * inverse_sqrt[None, :]


def correlation_gene_adjacency(train_expression: np.ndarray, k: int) -> torch.Tensor:
    """Construct a top-k absolute-correlation gene graph using train cells only."""

    values = np.asarray(train_expression, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("train_expression must be [cells, genes] with at least one gene")
    centered = values - values.mean(axis=0, keepdims=True)
    scale = np.sqrt(np.square(centered).sum(axis=0, keepdims=True)).clip(min=1e-8)
    normalized = centered / scale
    correlation = np.abs(normalized.T @ normalized)
    np.fill_diagonal(correlation, 1.0)
    genes = correlation.shape[0]
    neighbors = min(max(int(k), 0) + 1, genes)
    top = np.argpartition(correlation, kth=max(genes - neighbors, 0), axis=1)[:, -neighbors:]
    adjacency = np.zeros_like(correlation, dtype=np.float32)
    rows = np.repeat(np.arange(genes), neighbors)
    adjacency[rows, top.reshape(-1)] = 1.0
    adjacency = np.maximum(adjacency, adjacency.T)
    np.fill_diagonal(adjacency, 1.0)
    degree = adjacency.sum(axis=1).clip(min=1.0)
    inverse_sqrt = np.power(degree, -0.5)
    adjacency = inverse_sqrt[:, None] * adjacency * inverse_sqrt[None, :]
    return torch.from_numpy(adjacency)


class DenseGraphBlock(nn.Module):
    def __init__(self, hidden_dim: int, ffn_ratio: int) -> None:
        super().__init__()
        self.message = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * ffn_ratio),
            nn.GELU(),
            nn.Linear(hidden_dim * ffn_ratio, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        message = torch.matmul(adjacency, x)
        x = self.norm1(x + self.message(message))
        return self.norm2(x + self.ffn(x))


class CellTokenGNN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        classes: int,
        hidden_dim: int = 128,
        layers: int = 6,
        ffn_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList(DenseGraphBlock(hidden_dim, ffn_ratio) for _ in range(layers))
        self.classifier = nn.Linear(hidden_dim, classes)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(x)
        for block in self.blocks:
            x = block(x, adjacency)
        return self.classifier(x)


class CellTokenTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        classes: int,
        max_tokens: int = 200,
        hidden_dim: int = 256,
        layers: int = 4,
        heads: int = 8,
        ffn_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.position = nn.Parameter(torch.zeros(max_tokens, hidden_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * ffn_ratio,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze = x.ndim == 2
        if squeeze:
            x = x.unsqueeze(0)
        if x.shape[1] > self.position.shape[0]:
            raise ValueError(f"received {x.shape[1]} tokens; max_tokens={self.position.shape[0]}")
        x = self.input_projection(x) + self.position[: x.shape[1]]
        logits = self.classifier(self.norm(self.encoder(x)))
        return logits.squeeze(0) if squeeze else logits


class GeneTokenGNN(nn.Module):
    def __init__(
        self,
        classes: int,
        hidden_dim: int = 512,
        layers: int = 4,
        ffn_ratio: int = 1,
    ) -> None:
        super().__init__()
        self.value_projection = nn.Linear(1, hidden_dim)
        self.blocks = nn.ModuleList(DenseGraphBlock(hidden_dim, ffn_ratio) for _ in range(layers))
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, classes)

    def forward(self, expression: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        if expression.ndim == 1:
            expression = expression.unsqueeze(0)
        x = self.value_projection(expression.unsqueeze(-1))
        for block in self.blocks:
            x = block(x, adjacency)
        return self.classifier(self.norm(x).mean(dim=1))


class GeneTokenTransformer(nn.Module):
    def __init__(
        self,
        tokens: int,
        classes: int,
        hidden_dim: int = 64,
        layers: int = 8,
        heads: int = 4,
        ffn_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.value_projection = nn.Linear(1, hidden_dim)
        self.gene_embedding = nn.Parameter(torch.zeros(tokens, hidden_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * ffn_ratio,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, classes)

    def forward(self, expression: torch.Tensor) -> torch.Tensor:
        if expression.ndim == 1:
            expression = expression.unsqueeze(0)
        if expression.shape[1] != self.gene_embedding.shape[0]:
            raise ValueError("expression token count does not match initialized gene tokens")
        x = self.value_projection(expression.unsqueeze(-1)) + self.gene_embedding.unsqueeze(0)
        return self.classifier(self.norm(self.encoder(x)).mean(dim=1))


@dataclass
class GeneData:
    standardized_expression: np.ndarray
    selected_gene_names: list[str]
    selected_raw_sparse: sp.csr_matrix
    audit: dict[str, Any]


@dataclass
class PreparedBenchmark:
    cell_features: torch.Tensor
    labels: torch.Tensor
    label_names: list[str]
    splits: dict[str, np.ndarray]
    artifact_node_indices: np.ndarray
    nodes: pd.DataFrame
    dogma_topology: dict[str, Any]
    adapter_bipartite_topology: dict[str, Any]
    artifact_audit: dict[str, Any]


def _canonical_gene_map(var: pd.DataFrame) -> dict[str, int]:
    column = "feature_name" if "feature_name" in var.columns else None
    raw = np.asarray(var[column] if column else var.index).astype(str)
    mapping: dict[str, int] = {}
    for index, name in enumerate(raw):
        canonical = name.strip().upper()
        if canonical and canonical != "NAN" and canonical not in mapping:
            mapping[canonical] = index
    return mapping


def _normalize_sparse_counts(matrix: sp.spmatrix | np.ndarray) -> sp.csr_matrix:
    sparse = sp.csr_matrix(matrix, dtype=np.float32)
    sparse.eliminate_zeros()
    totals = np.asarray(sparse.sum(axis=1), dtype=np.float64).ravel()
    factors = np.divide(1e4, totals, out=np.zeros_like(totals), where=totals > 0)
    sparse = sp.diags(factors.astype(np.float32)) @ sparse
    sparse = sp.csr_matrix(sparse, dtype=np.float32)
    sparse.data = np.log1p(sparse.data)
    return sparse


def _discover_graph3_assets(data_root: Path) -> dict[str, Path]:
    import anndata as ad

    graph_dir = data_root / "graph3"
    paths = sorted(graph_dir.glob("*.h5ad"))
    if not paths:
        raise FileNotFoundError(f"No Graph3 h5ad files found under {graph_dir}")
    mapping: dict[str, Path] = {}
    for path in paths:
        handle = ad.read_h5ad(path, backed="r")
        try:
            if "dogma_sampling_group" not in handle.obs.columns:
                raise KeyError(f"{path} lacks obs['dogma_sampling_group']")
            groups = pd.unique(handle.obs["dogma_sampling_group"].astype(str))
            if len(groups) != 1:
                raise ValueError(f"{path} has {len(groups)} sampling groups, expected one")
            mapping[str(groups[0])] = path
        finally:
            handle.file.close()
    return mapping


def load_shared_hvg_expression(
    nodes: pd.DataFrame,
    data_root: Path,
    token_count: int,
    *,
    seed: int,
    smoke: bool,
) -> GeneData:
    """Load real sampled expression and rank shared genes on paper-train only."""

    import anndata as ad

    if token_count <= 0:
        raise ValueError("token_count must be positive")
    assets = _discover_graph3_assets(data_root)
    required_datasets = sorted(nodes["dataset"].astype(str).unique())
    missing = sorted(set(required_datasets) - set(assets))
    if missing:
        raise KeyError(f"No sampled h5ad mapped for datasets: {missing}")

    gene_maps: dict[str, dict[str, int]] = {}
    obs_maps: dict[str, dict[str, int]] = {}
    for dataset in required_datasets:
        handle = ad.read_h5ad(assets[dataset], backed="r")
        try:
            gene_maps[dataset] = _canonical_gene_map(handle.var)
            obs_maps[dataset] = {str(name): index for index, name in enumerate(handle.obs_names)}
        finally:
            handle.file.close()

    shared = set.intersection(*(set(gene_maps[dataset]) for dataset in required_datasets))
    shared_names = sorted(shared)
    total_shared = len(shared_names)
    if not shared_names:
        raise ValueError("No shared gene symbols across Graph3 sampled assets")

    ranked_candidates = shared_names
    candidate_policy = "all shared genes"
    if smoke and len(ranked_candidates) > max(256, token_count * 4):
        limit = max(256, token_count * 4)
        ranked_candidates = sorted(
            ranked_candidates,
            key=lambda gene: hashlib.sha256(f"{seed}:{gene}".encode("utf-8")).digest(),
        )[:limit]
        candidate_policy = "deterministic hash subset for smoke protocol validation"

    n_cells = len(nodes)
    matrices: list[tuple[np.ndarray, sp.csr_matrix]] = []
    train_sum = np.zeros(len(ranked_candidates), dtype=np.float64)
    train_square_sum = np.zeros(len(ranked_candidates), dtype=np.float64)
    train_count = 0

    for dataset in required_datasets:
        subset = nodes.loc[nodes["dataset"].astype(str) == dataset]
        source_ids = subset["source_cell_id"].astype(str).tolist()
        try:
            rows = np.asarray([obs_maps[dataset][source_id] for source_id in source_ids], dtype=np.int64)
        except KeyError as exc:
            raise KeyError(f"Source cell {exc.args[0]!r} missing from {assets[dataset]}") from exc
        columns = np.asarray([gene_maps[dataset][gene] for gene in ranked_candidates], dtype=np.int64)
        handle = ad.read_h5ad(assets[dataset], backed="r")
        try:
            # CSR-backed h5ad slicing is most reliable when the row selection is
            # applied first and the (much smaller) gene selection second.
            selected = handle.X[rows, :]
            selected = selected[:, columns]
            normalized = _normalize_sparse_counts(selected)
        finally:
            handle.file.close()

        local_train = subset["paper_split"].astype(str).to_numpy() == "train"
        train_matrix = normalized[local_train]
        train_sum += np.asarray(train_matrix.sum(axis=0)).ravel()
        train_square_sum += np.asarray(train_matrix.power(2).sum(axis=0)).ravel()
        train_count += int(local_train.sum())
        matrices.append((subset.index.to_numpy(dtype=np.int64), normalized))

    if train_count == 0:
        raise ValueError("No paper-train cells available for HVG ranking")
    mean = train_sum / train_count
    variance = np.maximum(train_square_sum / train_count - np.square(mean), 0.0)
    actual_tokens = min(int(token_count), len(ranked_candidates))
    order = np.lexsort((np.asarray(ranked_candidates), -variance))[:actual_tokens]
    selected_names = [ranked_candidates[index] for index in order]

    raw_sparse = sp.lil_matrix((n_cells, actual_tokens), dtype=np.float32)
    for row_indices, matrix in matrices:
        raw_sparse[row_indices, :] = matrix[:, order]
    raw_sparse = raw_sparse.tocsr()

    train_mask = nodes["paper_split"].astype(str).to_numpy() == "train"
    training = raw_sparse[train_mask]
    selected_mean = np.asarray(training.mean(axis=0)).ravel().astype(np.float32)
    second_moment = np.asarray(training.power(2).mean(axis=0)).ravel().astype(np.float32)
    selected_std = np.sqrt(np.maximum(second_moment - np.square(selected_mean), 1e-6))
    dense = raw_sparse.toarray().astype(np.float32, copy=False)
    dense = (dense - selected_mean[None, :]) / selected_std[None, :]
    if not np.isfinite(dense).all():
        raise ValueError("Non-finite values after train-only expression standardization")

    audit = {
        "source": "sampled Graph3 h5ad X matrices",
        "asset_paths": {dataset: str(assets[dataset].resolve()) for dataset in required_datasets},
        "asset_bytes": {dataset: int(assets[dataset].stat().st_size) for dataset in required_datasets},
        "asset_total_bytes": int(sum(assets[dataset].stat().st_size for dataset in required_datasets)),
        "asset_sha256": {dataset: sha256_file(assets[dataset]) for dataset in required_datasets},
        "normalization": "per-cell total=1e4 then log1p",
        "ranking": "variance on active paper-train cells only",
        "standardization": "mean/std on active paper-train cells only",
        "shared_gene_count": int(total_shared),
        "ranked_candidate_count": int(len(ranked_candidates)),
        "candidate_policy": candidate_policy,
        "requested_token_count": int(token_count),
        "actual_token_count": int(actual_tokens),
        "selected_gene_sha256": stable_hash_strings(selected_names),
        "training_cells_used_for_ranking": int(train_count),
    }
    return GeneData(dense, selected_names, raw_sparse, audit)


def _stratified_cap(
    indices: np.ndarray,
    labels: np.ndarray,
    cap: int | None,
    seed: int,
) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    if cap is None or cap >= len(indices):
        return np.sort(indices)
    if cap <= 0:
        raise ValueError("split caps must be positive")
    rng = np.random.default_rng(seed)
    buckets: dict[str, list[int]] = {}
    for index in indices:
        buckets.setdefault(str(labels[index]), []).append(int(index))
    for bucket in buckets.values():
        rng.shuffle(bucket)
    selected: list[int] = []
    keys = sorted(buckets)
    while len(selected) < cap and keys:
        next_keys: list[str] = []
        for key in keys:
            if buckets[key] and len(selected) < cap:
                selected.append(buckets[key].pop())
            if buckets[key]:
                next_keys.append(key)
        keys = next_keys
    return np.sort(np.asarray(selected, dtype=np.int64))


def _label_free_cap(indices: np.ndarray, cap: int | None, seed: int) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    if cap is None or cap >= len(indices):
        return np.sort(indices)
    if cap <= 0:
        raise ValueError("split caps must be positive")
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(indices, size=cap, replace=False).astype(np.int64))


def _validate_fig1_artifact_contract(
    manifest: Mapping[str, Any], nodes: pd.DataFrame
) -> dict[str, Any]:
    config = manifest.get("config", {})
    features = manifest.get("node_features", {})
    slices = features.get("feature_slices", {})
    errors: list[str] = []
    if str(manifest.get("benchmark")) != "graph3":
        errors.append("benchmark must be graph3")
    if len(nodes) != 10_000:
        errors.append(f"node count must be 10000, got {len(nodes)}")
    if str(features.get("feature_space")) != "pca50_go200":
        errors.append("feature_space must be pca50_go200")
    if list(slices.get("pca", [])) != [0, 50]:
        errors.append(f"PCA slice must be [0, 50], got {slices.get('pca')}")
    if list(slices.get("go", [])) != [50, 250]:
        errors.append(f"GO slice must be [50, 250], got {slices.get('go')}")
    expected_config = {
        "pca_feature_dim": 50,
        "go_hvg": 200,
        "go_feature_dim": 200,
        "ontology_visibility_protocol": "paper_supervised",
        "ontology_edge_dropout": 0.0,
    }
    for key, expected in expected_config.items():
        actual = config.get(key)
        if isinstance(expected, float):
            try:
                matches = math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-12)
            except (TypeError, ValueError):
                matches = False
        else:
            matches = actual == expected
        if not matches:
            errors.append(f"config.{key} must be {expected!r}, got {actual!r}")
    try:
        ratio_matches = math.isclose(
            float(config.get("reference_cell_ratio")), 1.0, rel_tol=0.0, abs_tol=1e-12
        )
    except (TypeError, ValueError):
        ratio_matches = False
    if not ratio_matches:
        errors.append(
            "config.reference_cell_ratio must be 1.0, got "
            f"{config.get('reference_cell_ratio')!r}"
        )
    if "paper_split" not in nodes.columns:
        errors.append("nodes must contain paper_split")
        split_counts: dict[str, int] = {}
    else:
        split_counts = {
            str(key): int(value)
            for key, value in nodes["paper_split"].astype(str).value_counts().items()
        }
        expected_splits = {"train": 5001, "validation": 2000, "test": 2999}
        if split_counts != expected_splits:
            errors.append(
                f"paper_split counts must be {expected_splits}, got {split_counts}"
            )
    if errors:
        raise ValueError(
            "Figure 1(c) requires the canonical Graph3 100% PCA50+GO200 artifact: "
            + "; ".join(errors)
        )
    return {
        "validated": True,
        "benchmark": "graph3",
        "node_count": 10_000,
        "paper_split_counts": split_counts,
        "reference_cell_ratio": 1.0,
        "feature_space": "pca50_go200",
        "ontology_visibility_protocol": "paper_supervised",
        "integrity_verification": "FrozenTransportGraph.load(verify_hashes=False)",
    }


def prepare_benchmark(
    artifact: Path,
    *,
    seed: int,
    split_caps: Mapping[str, int | None],
) -> PreparedBenchmark:
    nodes_path = artifact / "nodes.parquet"
    edges_path = artifact / "edges.parquet"
    graph_path = artifact / "graph.pt"
    manifest_path = artifact / "manifest.json"
    for path in (nodes_path, edges_path, graph_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    from dogma.freeze.artifact import FrozenTransportGraph

    frozen = FrozenTransportGraph.load(artifact.resolve(), verify_hashes=False)
    manifest = frozen.manifest
    feature_spec = manifest.get("node_features", {})
    feature_space = str(feature_spec.get("feature_space", "unspecified_feature_space"))

    nodes_full = frozen.nodes.copy()
    nodes_full = nodes_full.sort_values("node_index").reset_index(drop=True)
    artifact_contract = _validate_fig1_artifact_contract(manifest, nodes_full)
    expected = np.arange(len(nodes_full), dtype=np.int64)
    if not np.array_equal(nodes_full["node_index"].to_numpy(dtype=np.int64), expected):
        raise ValueError("nodes.parquet node_index is not contiguous and sorted")
    for required in ("paper_split", "cell_type", "dataset", "source_cell_id"):
        if required not in nodes_full.columns:
            raise KeyError(f"nodes.parquet lacks {required!r}")

    labels_full = nodes_full["cell_type"].fillna("unknown").astype(str).to_numpy()
    full_splits = {
        split: np.flatnonzero(nodes_full["paper_split"].astype(str).to_numpy() == split).astype(np.int64)
        for split in ("train", "validation", "test")
    }
    selected_by_split = {
        "train": _stratified_cap(full_splits["train"], labels_full, split_caps.get("train"), seed),
        "validation": _label_free_cap(
            full_splits["validation"], split_caps.get("validation"), seed + 1
        ),
        "test": _label_free_cap(full_splits["test"], split_caps.get("test"), seed + 2),
    }
    active = np.sort(np.concatenate(tuple(selected_by_split.values())))
    active_lookup = {int(original): local for local, original in enumerate(active)}
    splits = {
        split: np.asarray([active_lookup[int(index)] for index in selected_by_split[split]], dtype=np.int64)
        for split in ("train", "validation", "test")
    }
    nodes = nodes_full.iloc[active].copy().reset_index(drop=True)

    label_names = sorted(
        nodes_full.iloc[full_splits["train"]]["cell_type"].fillna("unknown").astype(str).unique()
    )
    label_to_index = {label: index for index, label in enumerate(label_names)}
    active_label_values = nodes["cell_type"].fillna("unknown").astype(str).tolist()
    unseen = sorted(set(active_label_values) - set(label_to_index))
    if unseen:
        raise ValueError(
            "Validation/test contain classes absent from paper-train; refusing to derive the classifier "
            f"vocabulary from held-out labels: {unseen}"
        )
    labels = torch.as_tensor(
        [label_to_index[label] for label in active_label_values],
        dtype=torch.long,
    )

    graph = torch.load(graph_path, map_location="cpu", weights_only=False)
    if hasattr(graph, "node_types") and "cell" in graph.node_types:
        full_features = graph["cell"].x
    elif hasattr(graph, "x"):
        full_features = graph.x
    else:
        raise ValueError(f"Cannot locate cell features in {graph_path}")
    full_features = torch.as_tensor(full_features, dtype=torch.float32).cpu()
    if full_features.shape[0] != len(nodes_full):
        raise ValueError("graph.pt feature rows do not match nodes.parquet")
    declared_feature_dim = feature_spec.get("feature_dim")
    if declared_feature_dim is not None and int(declared_feature_dim) != int(full_features.shape[1]):
        raise ValueError(
            "manifest node feature dimension does not match graph.pt: "
            f"{declared_feature_dim} != {full_features.shape[1]}"
        )
    cell_features = full_features[torch.as_tensor(active, dtype=torch.long)].contiguous()

    edges = frozen.edges.loc[:, ["src", "dst", "is_message_passing_edge"]].copy()
    edges = edges.loc[edges["is_message_passing_edge"].astype(bool)]
    dogma_topology = directed_graph_topology_stats(
        edges["src"].to_numpy(),
        edges["dst"].to_numpy(),
        len(nodes_full),
        name="dogma_frozen_graph3",
        provenance=str(edges_path.resolve()),
    )
    adapter_bipartite = feature_bipartite_topology_stats(
        full_features.numpy(),
        name=f"scmognn_feature_bipartite_{feature_space}_audit",
        provenance=(
            f"{graph_path.resolve()} cell.x ({feature_space}); analytical nonzero cell-feature "
            "construction for a scMoGNN-style audit, not a native upstream runtime or a claim that "
            "the local scMoGNN reproduction consumed this exact feature view"
        ),
    )

    artifact_audit = {
        "path": str(artifact.resolve()),
        "artifact_hash": manifest.get("artifact_hash"),
        "manifest_sha256": sha256_file(manifest_path),
        "nodes_sha256": sha256_file(nodes_path),
        "edges_sha256": sha256_file(edges_path),
        "graph_sha256": sha256_file(graph_path),
        "file_bytes": {
            "manifest": int(manifest_path.stat().st_size),
            "nodes": int(nodes_path.stat().st_size),
            "edges": int(edges_path.stat().st_size),
            "graph": int(graph_path.stat().st_size),
        },
        "manifest_counts": manifest.get("counts", {}),
        "feature_space": feature_space,
        "node_features": feature_spec,
        "protocol_contract": artifact_contract,
        "full_split_counts": {split: int(len(values)) for split, values in full_splits.items()},
        "measured_split_counts": {split: int(len(values)) for split, values in splits.items()},
        "split_cap_policy": (
            "paper-train cap is train-label stratified; validation/test caps are deterministic label-free "
            "subsets; no cap is applied in the default full protocol"
        ),
        "classifier_vocabulary_source": "paper-train cell_type labels only",
    }
    return PreparedBenchmark(
        cell_features=cell_features,
        labels=labels,
        label_names=label_names,
        splits=splits,
        artifact_node_indices=active,
        nodes=nodes,
        dogma_topology=dogma_topology,
        adapter_bipartite_topology=adapter_bipartite,
        artifact_audit=artifact_audit,
    )


def _state_dict_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _chunks(indices: np.ndarray, size: int, *, shuffle: bool, seed: int) -> list[np.ndarray]:
    values = np.asarray(indices, dtype=np.int64).copy()
    if shuffle:
        np.random.default_rng(seed).shuffle(values)
    return [values[start : start + size] for start in range(0, len(values), size)]


def evaluate_cell_model(
    model: nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    indices: np.ndarray,
    *,
    token_count: int,
    graph_k: int,
    is_gnn: bool,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    correct = 0
    count = 0
    loss_sum = 0.0
    with torch.inference_mode():
        for chunk in _chunks(indices, token_count, shuffle=False, seed=0):
            index = torch.as_tensor(chunk, dtype=torch.long)
            x = features[index].to(device)
            target = labels[index].to(device)
            logits = model(x, cosine_knn_adjacency(x, graph_k)) if is_gnn else model(x)
            loss_sum += float(F.cross_entropy(logits, target, reduction="sum"))
            correct += int((logits.argmax(dim=-1) == target).sum())
            count += len(chunk)
    return (correct / count if count else math.nan, loss_sum / count if count else math.nan)


def train_cell_model(
    model: nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    splits: Mapping[str, np.ndarray],
    *,
    token_count: int,
    graph_k: int,
    is_gnn: bool,
    epochs: int,
    patience: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    best_state = _state_dict_cpu(model)
    best_accuracy = -math.inf
    best_epoch = 0
    stale = 0
    started = time.perf_counter()
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_count = 0
        for chunk in _chunks(splits["train"], token_count, shuffle=True, seed=seed + epoch):
            index = torch.as_tensor(chunk, dtype=torch.long)
            x = features[index].to(device)
            target = labels[index].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, cosine_knn_adjacency(x, graph_k)) if is_gnn else model(x)
            loss = F.cross_entropy(logits, target)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach()) * len(chunk)
            train_count += len(chunk)
        validation_accuracy, validation_loss = evaluate_cell_model(
            model,
            features,
            labels,
            splits["validation"],
            token_count=token_count,
            graph_k=graph_k,
            is_gnn=is_gnn,
            device=device,
        )
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss / max(train_count, 1),
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
            }
        )
        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            best_epoch = epoch
            best_state = _state_dict_cpu(model)
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    elapsed = time.perf_counter() - started
    model.load_state_dict(best_state)
    model.to(device)
    test_accuracy, test_loss = evaluate_cell_model(
        model,
        features,
        labels,
        splits["test"],
        token_count=token_count,
        graph_k=graph_k,
        is_gnn=is_gnn,
        device=device,
    )
    return {
        "best_epoch": int(best_epoch),
        "best_validation_accuracy": float(best_accuracy),
        "test_accuracy": float(test_accuracy),
        "test_cross_entropy": float(test_loss),
        "training_seconds": float(elapsed),
        "epochs_completed": int(len(history)),
        "history": history,
    }


def evaluate_gene_model(
    model: nn.Module,
    expression: torch.Tensor,
    labels: torch.Tensor,
    indices: np.ndarray,
    *,
    batch_size: int,
    adjacency: torch.Tensor | None,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    correct = 0
    count = 0
    loss_sum = 0.0
    adjacency_device = adjacency.to(device) if adjacency is not None else None
    with torch.inference_mode():
        for chunk in _chunks(indices, batch_size, shuffle=False, seed=0):
            index = torch.as_tensor(chunk, dtype=torch.long)
            x = expression[index].to(device)
            target = labels[index].to(device)
            logits = model(x, adjacency_device) if adjacency_device is not None else model(x)
            loss_sum += float(F.cross_entropy(logits, target, reduction="sum"))
            correct += int((logits.argmax(dim=-1) == target).sum())
            count += len(chunk)
    return (correct / count if count else math.nan, loss_sum / count if count else math.nan)


def train_gene_model(
    model: nn.Module,
    expression: torch.Tensor,
    labels: torch.Tensor,
    splits: Mapping[str, np.ndarray],
    *,
    batch_size: int,
    adjacency: torch.Tensor | None,
    epochs: int,
    patience: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    model.to(device)
    adjacency_device = adjacency.to(device) if adjacency is not None else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    best_state = _state_dict_cpu(model)
    best_accuracy = -math.inf
    best_epoch = 0
    stale = 0
    started = time.perf_counter()
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_count = 0
        for chunk in _chunks(splits["train"], batch_size, shuffle=True, seed=seed + epoch):
            index = torch.as_tensor(chunk, dtype=torch.long)
            x = expression[index].to(device)
            target = labels[index].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, adjacency_device) if adjacency_device is not None else model(x)
            loss = F.cross_entropy(logits, target)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach()) * len(chunk)
            train_count += len(chunk)
        validation_accuracy, validation_loss = evaluate_gene_model(
            model,
            expression,
            labels,
            splits["validation"],
            batch_size=batch_size,
            adjacency=adjacency,
            device=device,
        )
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss / max(train_count, 1),
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
            }
        )
        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            best_epoch = epoch
            best_state = _state_dict_cpu(model)
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    elapsed = time.perf_counter() - started
    model.load_state_dict(best_state)
    model.to(device)
    test_accuracy, test_loss = evaluate_gene_model(
        model,
        expression,
        labels,
        splits["test"],
        batch_size=batch_size,
        adjacency=adjacency,
        device=device,
    )
    return {
        "best_epoch": int(best_epoch),
        "best_validation_accuracy": float(best_accuracy),
        "test_accuracy": float(test_accuracy),
        "test_cross_entropy": float(test_loss),
        "training_seconds": float(elapsed),
        "epochs_completed": int(len(history)),
        "history": history,
    }


def measure_prepared_forward(
    model: nn.Module,
    forward: Callable[[], torch.Tensor],
    *,
    device: torch.device,
    warmup: int,
    repeats: int,
    cells_per_forward: int,
    isolation_check: Callable[[str], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Time an already-prepared model call; synchronization encloses each call."""

    if warmup < 0 or repeats <= 0:
        raise ValueError("warmup must be >=0 and repeats must be >0")
    model.eval()
    cuda = device.type == "cuda"
    synchronize = (lambda: torch.cuda.synchronize(device)) if cuda else (lambda: None)

    with torch.inference_mode():
        if cuda:
            # Training allocations are no longer live here.  Release their
            # cached blocks before establishing the prepared-inference baseline.
            torch.cuda.empty_cache()
        for _ in range(warmup):
            _ = forward()
        synchronize()

        if cuda:
            baseline_allocated = torch.cuda.memory_allocated(device)
            baseline_reserved = torch.cuda.memory_reserved(device)
            torch.cuda.reset_peak_memory_stats(device)
        else:
            baseline_allocated = None
            baseline_reserved = None

        samples_ms: list[float] = []
        for repeat_index in range(repeats):
            if isolation_check is not None:
                isolation_check(f"repeat_{repeat_index}:before")
            synchronize()
            start = time.perf_counter_ns()
            _ = forward()
            synchronize()
            samples_ms.append((time.perf_counter_ns() - start) / 1e6)
            if isolation_check is not None:
                isolation_check(f"repeat_{repeat_index}:after")

    array = np.asarray(samples_ms, dtype=np.float64)
    result: dict[str, Any] = {
        "scope": "prepared_forward_only",
        "warmup_iterations_excluded": int(warmup),
        "timed_iterations": int(repeats),
        "cuda_synchronized": bool(cuda),
        "cells_per_forward": int(cells_per_forward),
        "mean_ms": float(array.mean()),
        "median_ms": float(np.median(array)),
        "p95_ms": float(np.quantile(array, 0.95)),
        "std_ms": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "mean_ms_per_cell": float(array.mean() / max(cells_per_forward, 1)),
        "samples_ms": samples_ms,
        "cuda_memory_available": bool(cuda),
        "cuda_baseline_allocated_bytes": baseline_allocated,
        "cuda_baseline_reserved_bytes": baseline_reserved,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else None,
    }
    if cuda:
        result["cuda_peak_incremental_allocated_bytes"] = max(
            int(result["cuda_peak_allocated_bytes"]) - int(baseline_allocated), 0
        )
        result["cuda_peak_incremental_reserved_bytes"] = max(
            int(result["cuda_peak_reserved_bytes"]) - int(baseline_reserved), 0
        )
    else:
        result["cuda_peak_incremental_allocated_bytes"] = None
        result["cuda_peak_incremental_reserved_bytes"] = None
    return result


def _normalize_gpu_uuid(value: str) -> str:
    return value.strip().lower().removeprefix("gpu-").replace("-", "")


def cuda_preflight_snapshot(
    device: torch.device,
    *,
    utilization_threshold: float,
    memory_fraction_threshold: float,
    check_device_load: bool = True,
) -> dict[str, Any]:
    """Capture hardware identity and fail closed when isolation is unverifiable."""

    if not 0 <= utilization_threshold <= 100:
        raise ValueError("GPU utilization threshold must be in [0, 100]")
    if not 0 <= memory_fraction_threshold <= 1:
        raise ValueError("GPU memory fraction threshold must be in [0, 1]")
    if device.type != "cuda":
        return {
            "performed": False,
            "reason": "resolved device is CPU",
            "device_load_checked": False,
            "busy": False,
            "warning": None,
        }

    properties = torch.cuda.get_device_properties(device)
    hardware_uuid = str(properties.uuid)
    snapshot: dict[str, Any] = {
        "performed": True,
        "logical_device": str(device),
        "hardware_uuid": hardware_uuid,
        "hardware_name": properties.name,
        "hardware_total_memory_bytes": int(properties.total_memory),
        "pci_domain_id": int(properties.pci_domain_id),
        "pci_bus_id": int(properties.pci_bus_id),
        "pci_device_id": int(properties.pci_device_id),
        "utilization_threshold_percent": float(utilization_threshold),
        "memory_fraction_threshold": float(memory_fraction_threshold),
        "device_load_checked": bool(check_device_load),
        "nvidia_smi_available": False,
        "busy": False,
        "busy_reasons": [],
        "warning": None,
    }
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        rows = list(csv.reader(completed.stdout.splitlines(), skipinitialspace=True))
        target = next(
            (row for row in rows if len(row) >= 6 and _normalize_gpu_uuid(row[1]) == _normalize_gpu_uuid(hardware_uuid)),
            None,
        )
        if target is None:
            reason = "hardware UUID was not present in nvidia-smi output"
            snapshot["nvidia_smi_error"] = reason
            snapshot["busy_reasons"] = [reason]
            snapshot["busy"] = True
            snapshot["warning"] = "GPU isolation could not be verified: " + reason
            return snapshot
        used_mib = float(target[3])
        total_mib = float(target[4])
        utilization = float(target[5])
        memory_fraction = used_mib / total_mib if total_mib else math.nan
        snapshot.update(
            {
                "nvidia_smi_available": True,
                "nvidia_smi_index": int(target[0]),
                "nvidia_smi_uuid": target[1],
                "nvidia_smi_name": target[2],
                "memory_used_mib_before_run": used_mib,
                "memory_total_mib": total_mib,
                "memory_fraction_before_run": memory_fraction,
                "utilization_gpu_percent_before_run": utilization,
            }
        )
        reasons: list[str] = []
        if check_device_load and utilization >= utilization_threshold:
            reasons.append(f"GPU utilization {utilization:.1f}% >= {utilization_threshold:.1f}%")
        if (
            check_device_load
            and math.isfinite(memory_fraction)
            and memory_fraction >= memory_fraction_threshold
        ):
            reasons.append(
                f"GPU memory occupancy {memory_fraction:.1%} >= {memory_fraction_threshold:.1%}"
            )
        process_command = [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ]
        external_processes: list[dict[str, Any]] = []
        try:
            process_result = subprocess.run(
                process_command,
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
            for row in csv.reader(
                process_result.stdout.splitlines(), skipinitialspace=True
            ):
                if len(row) < 4 or _normalize_gpu_uuid(row[0]) != _normalize_gpu_uuid(
                    hardware_uuid
                ):
                    continue
                pid = int(row[1])
                if pid == os.getpid():
                    continue
                try:
                    used_memory_mib: float | None = float(row[3])
                except ValueError:
                    used_memory_mib = None
                external_processes.append(
                    {
                        "pid": pid,
                        "process_name": row[2],
                        "used_memory_mib": used_memory_mib,
                    }
                )
            snapshot["compute_process_query_available"] = True
        except (
            OSError,
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            ValueError,
            csv.Error,
        ) as exc:
            snapshot["compute_process_query_available"] = False
            snapshot["compute_process_query_error"] = f"{type(exc).__name__}: {exc}"
            reasons.append(
                "active compute-process query could not be verified: "
                + snapshot["compute_process_query_error"]
            )
        snapshot["external_compute_processes"] = external_processes
        if external_processes:
            reasons.append(
                "external compute processes on selected GPU: "
                + ", ".join(str(item["pid"]) for item in external_processes)
            )
        snapshot["busy_reasons"] = reasons
        snapshot["busy"] = bool(reasons)
        if reasons:
            snapshot["warning"] = (
                "Selected GPU is busy or isolation could not be verified; "
                "local timing/memory may be confounded: "
                + "; ".join(reasons)
            )
    except (
        OSError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        ValueError,
        csv.Error,
    ) as exc:
        reason = f"nvidia-smi GPU query failed: {type(exc).__name__}: {exc}"
        snapshot["nvidia_smi_error"] = reason
        snapshot["busy_reasons"] = [reason]
        snapshot["busy"] = True
        snapshot["warning"] = "GPU isolation could not be verified: " + reason
    return snapshot


def _device_metadata(
    device: torch.device,
    preflight: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "requested_type": device.type,
        "resolved_device": str(device),
        "torch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        metadata.update(
            {
                "cuda_device_name": torch.cuda.get_device_name(device),
                "cuda_device_capability": list(torch.cuda.get_device_capability(device)),
                "cuda_device_total_memory_bytes": int(properties.total_memory),
                "cuda_device_uuid": str(properties.uuid),
                "cuda_pci_domain_id": int(properties.pci_domain_id),
                "cuda_pci_bus_id": int(properties.pci_bus_id),
                "cuda_pci_device_id": int(properties.pci_device_id),
            }
        )
    else:
        metadata["cuda_device_name"] = None
        metadata["cuda_device_uuid"] = None
    metadata["preflight"] = dict(preflight) if preflight is not None else None
    return metadata


def _local_result_row(result: Mapping[str, Any]) -> dict[str, Any]:
    timing = result["timing"]
    return {
        "measurement_scope": "local_paper_inspired_controlled_proxy",
        "protocol_mode": result["protocol_mode"],
        "model": result["model"],
        "tokenization": result["tokenization"],
        "architecture": result["architecture"],
        "token_count": result["token_count"],
        "hidden_dim": result["hidden_dim"],
        "layers": result.get("layers"),
        "ffn_ratio": result.get("ffn_ratio"),
        "trainable_parameters": result["trainable_parameters"],
        "trainable_parameter_bytes": result["trainable_parameter_bytes"],
        "best_epoch": result["fit"]["best_epoch"],
        "best_validation_accuracy": result["fit"]["best_validation_accuracy"],
        "test_accuracy": result["fit"]["test_accuracy"],
        "test_cross_entropy": result["fit"]["test_cross_entropy"],
        "training_seconds": result["fit"]["training_seconds"],
        "prepared_forward_mean_ms": timing["mean_ms"],
        "prepared_forward_median_ms": timing["median_ms"],
        "prepared_forward_p95_ms": timing["p95_ms"],
        "prepared_forward_mean_ms_per_cell": timing["mean_ms_per_cell"],
        "cells_per_forward": timing["cells_per_forward"],
        "prepared_forward_input_bytes": result["prepared_forward_input_bytes"],
        "cuda_peak_allocated_bytes": timing["cuda_peak_allocated_bytes"],
        "cuda_peak_reserved_bytes": timing["cuda_peak_reserved_bytes"],
        "cuda_peak_incremental_allocated_bytes": timing["cuda_peak_incremental_allocated_bytes"],
        "cuda_peak_incremental_reserved_bytes": timing["cuda_peak_incremental_reserved_bytes"],
        "device": result["device"],
        "seed": result["seed"],
    }


def _flatten_topology_row(stats: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "name",
        "measurement_kind",
        "native_upstream_runtime_trace",
        "node_count",
        "cell_node_count",
        "feature_node_count",
        "directed_edge_count",
        "nonzero_cell_feature_incidences",
        "directed_density_excluding_diagonal_denominator",
        "bipartite_density",
        "out_degree_mean",
        "out_degree_p99",
        "out_degree_max",
        "cell_degree_mean",
        "cell_degree_p99",
        "cell_degree_max",
        "feature_degree_mean",
        "feature_degree_p99",
        "feature_degree_max",
        "estimated_coo_int64_float32_bytes",
        "provenance",
    )
    return {key: stats.get(key) for key in keys}


def write_outputs(summary: Mapping[str, Any], output_dir: Path, *, plot: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=True, indent=2, allow_nan=False)

    rows = [_local_result_row(result) for result in summary["local_measurements"]["models"]]
    with (output_dir / "model_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["measurement_scope"])
        writer.writeheader()
        writer.writerows(rows)

    topology_rows = [_flatten_topology_row(item) for item in summary["topology_audit"]]
    with (output_dir / "topology_stats.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(topology_rows[0]))
        writer.writeheader()
        writer.writerows(topology_rows)

    selected = summary["data_audit"].get("selected_genes", {})
    with (output_dir / "selected_genes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "rank", "gene"])
        writer.writeheader()
        for model_name, names in selected.items():
            for rank, gene in enumerate(names, start=1):
                writer.writerow({"model": model_name, "rank": rank, "gene": gene})

    report_lines = [
        "# Figure 1 empirical proxy validation",
        "",
        "## Claim boundary",
        "",
        summary["claim_boundary"],
        "",
        "The Appendix G values below are paper references. Every number in the local table is a local measurement.",
        "",
        "## Local controlled proxy",
        "",
        "| Model | Tokens | Parameters | Validation accuracy | Test accuracy | Prepared forward (ms) | CUDA peak allocated | CUDA peak reserved |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        allocated = row["cuda_peak_allocated_bytes"]
        reserved = row["cuda_peak_reserved_bytes"]
        report_lines.append(
            "| {model} | {tokens:,} | {params:,} | {val:.4f} | {test:.4f} | {time:.3f} | {allocated} | {reserved} |".format(
                model=row["model"],
                tokens=int(row["token_count"]),
                params=int(row["trainable_parameters"]),
                val=float(row["best_validation_accuracy"]),
                test=float(row["test_accuracy"]),
                time=float(row["prepared_forward_mean_ms"]),
                allocated="n/a (CPU)" if allocated is None else f"{int(allocated) / 2**20:.1f} MiB",
                reserved="n/a (CPU)" if reserved is None else f"{int(reserved) / 2**20:.1f} MiB",
            )
        )
    report_lines.extend(
        [
            "",
            "Timing is prepared-forward only: warm-up, data loading, HVG ranking, and graph preparation are excluded.",
            "",
            "## Topology audit",
            "",
            "| Object | Nodes | Directed edges | Construction |",
            "|---|---:|---:|---|",
        ]
    )
    for item in summary["topology_audit"]:
        report_lines.append(
            f"| {item['name']} | {int(item['node_count']):,} | {int(item['directed_edge_count']):,} | {item['measurement_kind']} |"
        )
    report_lines.extend(
        [
            "",
            "The scMoGNN rows are analytical feature-bipartite constructions derived from concrete matrices, not native upstream runtime traces. They must not be paired with frozen DOGMA accuracy or interpreted as measured CUDA memory.",
            "",
            "## Paper reference (not re-measured)",
            "",
            f"Source: {PAPER_REFERENCE['source']} ({PAPER_REFERENCE['url']})",
            "",
            "Appendix G describes approximately 1.0M / 3.5M / 3.2M / 0.5M parameters and relative inference scales 10^0 / 10^0 / 10^1 / 10^2 for the four configurations. These reference values are not copied into the local metric columns.",
            "",
            "Paper annotation conflict: Figure 1(c) visually labels Gene Token GNN as 0.5M and Gene Token Transformer as 3.2M, while Appendix G assigns 3.2M to Gene Token GNN and 0.5M to Gene Token Transformer. This runner follows the Appendix architecture widths and reports exact measured parameter counts instead of resolving the paper inconsistency silently.",
            "",
            "## Protocol",
            "",
            f"- Mode: `{summary['protocol']['mode']}`",
            f"- Device: `{summary['protocol']['device']['resolved_device']}`",
            f"- Seed: `{summary['protocol']['seed']}`",
            f"- Task: `{summary['protocol']['task']}`",
            f"- Split: `{summary['protocol']['split']}`",
            f"- Output directory: `{summary['protocol']['output_dir']}`",
            f"- Artifact feature space: `{summary['data_audit']['artifact']['feature_space']}`",
            f"- Active cell-feature tensor: `{summary['data_audit']['input_footprint']['cell_feature_shape']}` ({summary['data_audit']['input_footprint']['cell_feature_bytes'] / 2**20:.1f} MiB)",
            f"- Active standardized gene tensor: `{summary['data_audit']['input_footprint']['gene_expression_shape']}` ({summary['data_audit']['input_footprint']['gene_expression_bytes'] / 2**20:.1f} MiB)",
            "",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")

    if plot and rows:
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        colors = ["#b54135", "#3776a8", "#666666", "#929292"][: len(rows)]
        for row, color in zip(rows, colors):
            axes[0].scatter(
                row["trainable_parameters"] / 1e6,
                row["test_accuracy"],
                color=color,
                s=65,
                label=row["model"].replace("_", " "),
            )
        axes[0].set_xlabel("Locally measured trainable parameters (M)")
        axes[0].set_ylabel("Local Graph3 test accuracy")
        axes[0].legend(fontsize=7)
        axes[0].grid(alpha=0.2)
        axes[1].bar(
            [row["model"].replace("_token_", "\n") for row in rows],
            [row["prepared_forward_mean_ms_per_cell"] for row in rows],
            color=colors,
        )
        axes[1].set_yscale("log")
        axes[1].set_ylabel("Prepared forward time (ms/cell, log scale)")
        axes[1].tick_params(axis="x", labelsize=7)
        axes[1].grid(axis="y", alpha=0.2)
        figure.suptitle("Local paper-inspired controlled proxy (not frozen DOGMA downstream)")
        figure.tight_layout()
        figure.savefig(output_dir / "fig1_proxy_local.png", dpi=180)
        plt.close(figure)


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.cpu_threads <= 0:
        raise ValueError("--cpu-threads must be positive")
    for name in (
        "epochs",
        "patience",
        "cell_token_count",
        "gene_gnn_tokens",
        "gene_transformer_tokens",
        "gene_batch_size",
        "transformer_gene_batch_size",
        "timing_repeats",
    ):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative")
    torch.set_num_threads(args.cpu_threads)
    seed_everything(args.seed)
    device = resolve_device("cpu" if args.smoke and args.device == "auto" else args.device)
    device_preflight = cuda_preflight_snapshot(
        device,
        utilization_threshold=args.busy_gpu_utilization_threshold,
        memory_fraction_threshold=args.busy_gpu_memory_fraction_threshold,
    )
    device_preflight["phase"] = "initial_before_training"
    isolation_snapshots: list[dict[str, Any]] = [device_preflight]
    enforce_gpu_isolation(
        device_preflight, allow_busy_gpu=bool(args.allow_busy_gpu)
    )
    if device_preflight.get("warning"):
        warnings.warn(str(device_preflight["warning"]), RuntimeWarning, stacklevel=2)

    def capture_timing_isolation(model_name: str, boundary: str) -> dict[str, Any]:
        snapshot = cuda_preflight_snapshot(
            device,
            utilization_threshold=args.busy_gpu_utilization_threshold,
            memory_fraction_threshold=args.busy_gpu_memory_fraction_threshold,
            # Once this process owns CUDA allocations, aggregate device load cannot
            # distinguish self-use. External process enumeration remains mandatory.
            check_device_load=False,
        )
        snapshot["phase"] = f"{model_name}:{boundary}"
        isolation_snapshots.append(snapshot)
        enforce_gpu_isolation(snapshot, allow_busy_gpu=bool(args.allow_busy_gpu))
        return snapshot

    epochs = args.epochs
    patience = args.patience
    cell_tokens = args.cell_token_count
    gene_gnn_tokens = args.gene_gnn_tokens
    gene_transformer_tokens = args.gene_transformer_tokens
    timing_repeats = args.timing_repeats
    warmup = args.warmup
    caps = {
        "train": args.max_train_cells,
        "validation": args.max_validation_cells,
        "test": args.max_test_cells,
    }
    if args.smoke:
        epochs = min(epochs, 1)
        patience = 1
        cell_tokens = min(cell_tokens, 32)
        gene_gnn_tokens = min(gene_gnn_tokens, 32)
        gene_transformer_tokens = min(gene_transformer_tokens, 64)
        timing_repeats = min(timing_repeats, 3)
        warmup = min(warmup, 1)
        caps = {
            "train": min(caps["train"] or 64, 64),
            "validation": min(caps["validation"] or 32, 32),
            "test": min(caps["test"] or 32, 32),
        }

    benchmark = prepare_benchmark(args.artifact, seed=args.seed, split_caps=caps)
    classes = len(benchmark.label_names)
    models_requested = list(dict.fromkeys(args.models))
    needs_gene = any(name.startswith("gene_") for name in models_requested)
    max_gene_tokens = max(
        [
            gene_gnn_tokens if "gene_token_gnn" in models_requested else 0,
            gene_transformer_tokens if "gene_token_transformer" in models_requested else 0,
        ]
    )
    gene_data = (
        load_shared_hvg_expression(
            benchmark.nodes,
            args.data_root,
            max_gene_tokens,
            seed=args.seed,
            smoke=args.smoke,
        )
        if needs_gene
        else None
    )

    raw_expression_topology = None
    if gene_data is not None:
        raw_expression_topology = feature_bipartite_topology_stats(
            gene_data.selected_raw_sparse,
            name="scmognn_shared_hvg_expression_bipartite_proxy",
            provenance=(
                "sampled Graph3 h5ad X, selected shared genes ranked by active paper-train variance; "
                "analytical construction, not a native upstream runtime trace"
            ),
        )
        raw_expression_topology["cell_scope"] = (
            "all paper-split cells" if len(benchmark.nodes) == 10000 else "smoke/capped active paper-split subset"
        )
        raw_expression_topology["gene_selection_audit"] = gene_data.audit

    results: list[dict[str, Any]] = []
    selected_gene_outputs: dict[str, list[str]] = {}
    labels = benchmark.labels

    for model_offset, model_name in enumerate(models_requested):
        seed_everything(args.seed + model_offset)
        if model_name == "cell_token_gnn":
            model = CellTokenGNN(benchmark.cell_features.shape[1], classes)
            fit = train_cell_model(
                model,
                benchmark.cell_features,
                labels,
                benchmark.splits,
                token_count=cell_tokens,
                graph_k=args.cell_graph_k,
                is_gnn=True,
                epochs=epochs,
                patience=patience,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                seed=args.seed,
                device=device,
            )
            timing_indices = benchmark.splits["test"][:cell_tokens]
            timing_x = benchmark.cell_features[timing_indices].to(device)
            timing_adjacency = cosine_knn_adjacency(timing_x, args.cell_graph_k)
            timing = measure_prepared_forward(
                model,
                lambda: model(timing_x, timing_adjacency),
                device=device,
                warmup=warmup,
                repeats=timing_repeats,
                cells_per_forward=len(timing_indices),
                isolation_check=(
                    (lambda boundary: capture_timing_isolation(model_name, boundary))
                    if device.type == "cuda"
                    else None
                ),
            )
            metadata = {
                "model": model_name,
                "tokenization": "cell",
                "architecture": "dense normalized kNN GNN controlled proxy",
                "token_count": int(cell_tokens),
                "hidden_dim": 128,
                "layers": 6,
                "ffn_ratio": 4,
                "graph_construction": "within-batch cosine top-k; no labels; prepared before timed forward",
            }
            prepared_forward_input_bytes = int(
                timing_x.numel() * timing_x.element_size()
                + timing_adjacency.numel() * timing_adjacency.element_size()
            )
        elif model_name == "cell_token_transformer":
            model = CellTokenTransformer(
                benchmark.cell_features.shape[1], classes, max_tokens=cell_tokens
            )
            fit = train_cell_model(
                model,
                benchmark.cell_features,
                labels,
                benchmark.splits,
                token_count=cell_tokens,
                graph_k=args.cell_graph_k,
                is_gnn=False,
                epochs=epochs,
                patience=patience,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                seed=args.seed,
                device=device,
            )
            timing_indices = benchmark.splits["test"][:cell_tokens]
            timing_x = benchmark.cell_features[timing_indices].to(device)
            timing = measure_prepared_forward(
                model,
                lambda: model(timing_x),
                device=device,
                warmup=warmup,
                repeats=timing_repeats,
                cells_per_forward=len(timing_indices),
                isolation_check=(
                    (lambda boundary: capture_timing_isolation(model_name, boundary))
                    if device.type == "cuda"
                    else None
                ),
            )
            metadata = {
                "model": model_name,
                "tokenization": "cell",
                "architecture": "Transformer encoder controlled proxy",
                "token_count": int(cell_tokens),
                "hidden_dim": 256,
                "layers": 4,
                "ffn_ratio": 4,
            }
            prepared_forward_input_bytes = int(timing_x.numel() * timing_x.element_size())
        elif model_name == "gene_token_gnn":
            assert gene_data is not None
            actual = min(gene_gnn_tokens, gene_data.standardized_expression.shape[1])
            expression = torch.from_numpy(gene_data.standardized_expression[:, :actual])
            adjacency = correlation_gene_adjacency(
                expression[torch.as_tensor(benchmark.splits["train"])].numpy(), args.gene_graph_k
            )
            model = GeneTokenGNN(classes)
            fit = train_gene_model(
                model,
                expression,
                labels,
                benchmark.splits,
                batch_size=min(args.gene_batch_size, 4 if args.smoke else args.gene_batch_size),
                adjacency=adjacency,
                epochs=epochs,
                patience=patience,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                seed=args.seed,
                device=device,
            )
            timing_indices = benchmark.splits["test"][:1]
            timing_x = expression[timing_indices].to(device)
            timing_adjacency = adjacency.to(device)
            timing = measure_prepared_forward(
                model,
                lambda: model(timing_x, timing_adjacency),
                device=device,
                warmup=warmup,
                repeats=timing_repeats,
                cells_per_forward=len(timing_indices),
                isolation_check=(
                    (lambda boundary: capture_timing_isolation(model_name, boundary))
                    if device.type == "cuda"
                    else None
                ),
            )
            selected_gene_outputs[model_name] = gene_data.selected_gene_names[:actual]
            metadata = {
                "model": model_name,
                "tokenization": "gene",
                "architecture": "shared top-k absolute-correlation gene GNN controlled proxy",
                "token_count": int(actual),
                "hidden_dim": 512,
                "layers": 4,
                "ffn_ratio": 1,
                "graph_construction": "absolute gene correlation on active paper-train cells only",
            }
            prepared_forward_input_bytes = int(
                timing_x.numel() * timing_x.element_size()
                + timing_adjacency.numel() * timing_adjacency.element_size()
            )
        elif model_name == "gene_token_transformer":
            assert gene_data is not None
            actual = min(gene_transformer_tokens, gene_data.standardized_expression.shape[1])
            expression = torch.from_numpy(gene_data.standardized_expression[:, :actual])
            model = GeneTokenTransformer(actual, classes)
            batch_size = min(
                args.transformer_gene_batch_size,
                2 if args.smoke else args.transformer_gene_batch_size,
            )
            fit = train_gene_model(
                model,
                expression,
                labels,
                benchmark.splits,
                batch_size=batch_size,
                adjacency=None,
                epochs=epochs,
                patience=patience,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                seed=args.seed,
                device=device,
            )
            timing_indices = benchmark.splits["test"][:1]
            timing_x = expression[timing_indices].to(device)
            timing = measure_prepared_forward(
                model,
                lambda: model(timing_x),
                device=device,
                warmup=warmup,
                repeats=timing_repeats,
                cells_per_forward=len(timing_indices),
                isolation_check=(
                    (lambda boundary: capture_timing_isolation(model_name, boundary))
                    if device.type == "cuda"
                    else None
                ),
            )
            selected_gene_outputs[model_name] = gene_data.selected_gene_names[:actual]
            metadata = {
                "model": model_name,
                "tokenization": "gene",
                "architecture": "Transformer encoder controlled proxy",
                "token_count": int(actual),
                "hidden_dim": 64,
                "layers": 8,
                "ffn_ratio": 4,
            }
            prepared_forward_input_bytes = int(timing_x.numel() * timing_x.element_size())
        else:
            raise AssertionError(model_name)

        results.append(
            {
                **metadata,
                "measurement_scope": "local_paper_inspired_controlled_proxy",
                "protocol_mode": "smoke_protocol_validation" if args.smoke else "full_local_measurement",
                "not_frozen_dogma_downstream": True,
                "trainable_parameters": int(count_parameters(model)),
                "trainable_parameter_bytes": int(parameter_bytes(model)),
                "prepared_forward_input_bytes": prepared_forward_input_bytes,
                "seed": int(args.seed),
                "fit": fit,
                "timing": timing,
                "device": str(device),
            }
        )
        model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    topology_audit = [benchmark.dogma_topology, benchmark.adapter_bipartite_topology]
    if raw_expression_topology is not None:
        topology_audit.append(raw_expression_topology)
    summary: dict[str, Any] = {
        "schema_version": 1,
        "complete": len(results) == len(models_requested),
        "expected_models": len(models_requested),
        "completed_models": len(results),
        "claim_boundary": (
            "This is a paper-inspired Appendix G controlled proxy on local Graph3 sampled assets. "
            "It is not the locked DOGMA downstream head, and its accuracy, timing, or memory "
            "must not be presented as frozen DOGMA downstream performance."
        ),
        "paper_reference": PAPER_REFERENCE,
        "protocol": {
            "mode": "smoke_protocol_validation" if args.smoke else "full_local_measurement",
            "output_dir": str(args.output_dir.resolve()),
            "task": "Graph3/Multi supervised cell-type classification",
            "split": "frozen artifact paper_split train/validation/test (50/20/30); optional caps preserve membership",
            "validation_usage": "checkpoint selection only",
            "test_usage": "evaluated once after validation selection; never used for HVG/graph construction",
            "seed": int(args.seed),
            "epochs_requested": int(epochs),
            "patience": int(patience),
            "device": _device_metadata(device, device_preflight),
            "warnings": [device_preflight["warning"]] if device_preflight.get("warning") else [],
            "contamination_guard": {
                "status": (
                    "not_applicable_cpu"
                    if device.type != "cuda"
                    else (
                        "busy_gpu_override_contaminated_not_formal_evidence"
                        if any(snapshot.get("busy") for snapshot in isolation_snapshots)
                        else "passed_isolated_gpu_all_timing_boundaries"
                    )
                ),
                "allow_busy_gpu": bool(args.allow_busy_gpu),
                "snapshots": isolation_snapshots,
            },
            "cpu_threads": int(args.cpu_threads),
            "configuration": {
                "models": models_requested,
                "learning_rate": float(args.learning_rate),
                "weight_decay": float(args.weight_decay),
                "cell_token_count": int(cell_tokens),
                "gene_gnn_tokens": int(gene_gnn_tokens),
                "gene_transformer_tokens": int(gene_transformer_tokens),
                "cell_graph_k": int(args.cell_graph_k),
                "gene_graph_k": int(args.gene_graph_k),
                "gene_batch_size": int(args.gene_batch_size),
                "transformer_gene_batch_size": int(args.transformer_gene_batch_size),
                "split_caps": caps,
            },
            "timing": {
                "scope": "prepared forward only",
                "warmup": int(warmup),
                "repeats": int(timing_repeats),
                "cuda_synchronize": bool(device.type == "cuda"),
            },
        },
        "data_audit": {
            "artifact": benchmark.artifact_audit,
            "active_artifact_node_index_sha256": hashlib.sha256(
                benchmark.artifact_node_indices.tobytes()
            ).hexdigest(),
            "label_class_count": int(classes),
            "gene_data": gene_data.audit if gene_data is not None else None,
            "input_footprint": {
                "cell_feature_shape": list(benchmark.cell_features.shape),
                "cell_feature_bytes": int(
                    benchmark.cell_features.numel() * benchmark.cell_features.element_size()
                ),
                "gene_expression_shape": (
                    list(gene_data.standardized_expression.shape) if gene_data is not None else [0, 0]
                ),
                "gene_expression_bytes": (
                    int(gene_data.standardized_expression.nbytes) if gene_data is not None else 0
                ),
                "gene_selected_sparse_nnz": (
                    int(gene_data.selected_raw_sparse.nnz) if gene_data is not None else 0
                ),
                "note": (
                    "Exact resident input arrays only; training activations and attention workspaces are "
                    "device/kernel dependent and are captured by CUDA peak metrics rather than estimated."
                ),
            },
            "selected_genes": selected_gene_outputs,
        },
        "local_measurements": {
            "scope": "paper-inspired controlled proxy; values below are locally measured",
            "models": results,
        },
        "topology_audit": topology_audit,
        "topology_claim_boundary": (
            "DOGMA is read from the frozen artifact. scMoGNN-style rows are analytical feature-bipartite "
            "constructions from actual matrices, not native upstream runtime traces or CUDA measurements."
        ),
    }
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary = run(args)
    write_outputs(summary, args.output_dir, plot=args.plot)
    print(json.dumps({"output_dir": str(args.output_dir.resolve()), "models": len(summary["local_measurements"]["models"])}, indent=2))


if __name__ == "__main__":
    main()
