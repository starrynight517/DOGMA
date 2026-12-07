"""Load benchmark assets into aligned node, expression, and feature tables."""

from __future__ import annotations

import pickle
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from dogma.utils import file_sha256, normalize_text, semantic_hash

from .go_features import compute_group_go_features, load_resources

from .qc import scan_capabilities
from .schema import CapabilityReport


@dataclass
class ExpressionGroup:
    group_id: str
    benchmark: str
    species: str
    path: Path
    raw_expression: sparse.csr_matrix
    gene_symbols: np.ndarray
    global_indices: np.ndarray
    domains: np.ndarray


@dataclass
class BenchmarkData:
    benchmark: str
    nodes: pd.DataFrame
    features: np.ndarray
    expression_groups: tuple[ExpressionGroup, ...]
    capability_report: CapabilityReport
    data_hash: str
    feature_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return int(self.features.shape[0])

    @property
    def statistical_features(self) -> np.ndarray:
        """PCA-only coordinates used by paper-compatible topology builders."""

        start, stop = self.feature_metadata.get("feature_slices", {}).get(
            "pca", (0, self.features.shape[1])
        )
        return self.features[:, int(start) : int(stop)]


EXTRA_OBS_FIELDS = (
    "batch",
    "Experiment",
    "genotype",
    "sample_weeks",
    "mean_pseudotime",
    "Pseudotime_bin",
    "curve1",
    "curve2",
    "Lineage_by_genotype",
    "Lineage_by_genotypeSlingshot",
)


def _load_extra_obs(data_root: Path, source_ranges: list[dict[str, Any]]) -> pd.DataFrame:
    """Collect optional observation fields while preserving sampled row identity."""

    frames: list[pd.DataFrame] = []
    for source in source_ranges:
        path = data_root / str(source["output_file"])
        adata = ad.read_h5ad(path, backed="r")
        fields = [field for field in EXTRA_OBS_FIELDS if field in adata.obs.columns]
        frame = adata.obs.loc[:, fields].copy()
        frame["dogma_sampled_output_row"] = np.arange(len(frame), dtype=np.int64)
        frame["dogma_sampled_output_file"] = str(source["output_file"])
        frames.append(frame.reset_index(drop=True))
        adata.file.close()
    return pd.concat(frames, ignore_index=True, sort=False)


def _coalesce(frame: pd.DataFrame, columns: tuple[str, ...], default: str = "unknown") -> pd.Series:
    """Select the first normalized, non-default value across candidate columns."""

    result = pd.Series([default] * len(frame), index=frame.index, dtype="object")
    for column in columns:
        if column not in frame:
            continue
        values = frame[column].map(lambda value: normalize_text(value, default=default))
        mask = result.eq(default) & values.ne(default)
        result.loc[mask] = values.loc[mask]
    return result


def _prepare_nodes(
    payload: dict[str, Any],
    data_root: Path,
    global_offset: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Build canonical node metadata and align it with the source PCA rows."""

    metadata = payload["cell_metadata"].copy().reset_index(drop=True)
    extras = _load_extra_obs(data_root, payload["source_ranges"])
    # File and sampled-row provenance form a stable key across concatenated assets.
    key = ["dogma_sampled_output_file", "dogma_sampled_output_row"]
    metadata = metadata.merge(extras, how="left", on=key, validate="one_to_one")

    n_cells = len(metadata)
    global_indices = np.arange(global_offset, global_offset + n_cells, dtype=np.int64)
    nodes = pd.DataFrame(index=np.arange(n_cells))
    nodes["node_index"] = global_indices
    nodes["source_cell_id"] = metadata["dogma_sampled_obs_name"].map(normalize_text)
    nodes["dataset"] = str(payload["group_id"])
    nodes["benchmark"] = str(payload["benchmark"])
    nodes["domain"] = metadata["dogma_sampled_output_file"].astype(str)
    nodes["species"] = str(payload["species"])
    nodes["donor"] = _coalesce(metadata, ("donor_id",))
    nodes["batch"] = _coalesce(metadata, ("batch", "Experiment"))
    nodes["condition"] = _coalesce(metadata, ("genotype",), default="observed")
    nodes["cell_type"] = _coalesce(metadata, ("cell_type",))
    nodes["cell_type_ontology_term_id"] = _coalesce(
        metadata, ("cell_type_ontology_term_id",)
    )
    nodes["development_stage"] = _coalesce(metadata, ("development_stage",))
    nodes["sex"] = _coalesce(metadata, ("sex",))
    nodes["tissue"] = _coalesce(metadata, ("tissue",))
    nodes["leiden"] = _coalesce(metadata, ("dogma_leiden",))
    for field in (
        "sample_weeks",
        "mean_pseudotime",
        "Pseudotime_bin",
        "curve1",
        "curve2",
        "Lineage_by_genotype",
        "Lineage_by_genotypeSlingshot",
    ):
        nodes[field] = metadata[field] if field in metadata else np.nan
    nodes["node_id"] = [
        f"{payload['benchmark']}:{domain}:{cell_id}"
        for domain, cell_id in zip(nodes["domain"], nodes["source_cell_id"])
    ]
    # Add the global row index only when source identifiers are not unique.
    if nodes["node_id"].duplicated().any():
        nodes["node_id"] = [
            f"{node_id}:{idx}" for idx, node_id in zip(global_indices, nodes["node_id"])
        ]
    features = np.asarray(payload["pca100"], dtype=np.float32)
    if features.shape[0] != n_cells:
        raise ValueError(f"PCA row mismatch for {payload['group_id']}")
    return nodes, features


def load_benchmark(
    data_root: Path,
    benchmark: str,
    *,
    pca_feature_dim: int = 100,
    go_hvg: int = 200,
    go_feature_dim: int = 0,
    go_obo_path: Path | None = None,
    gene_info_path: Path | None = None,
    gene2go_path: Path | None = None,
) -> BenchmarkData:
    """Load a benchmark and optionally append GO-derived expression features."""

    if benchmark not in {"graph1", "graph2", "graph3"}:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    pkl_root = data_root / "expression_pkl"
    paths = sorted(pkl_root.glob(f"{benchmark}_*_raw_expression_pca100.pkl"))
    if not paths:
        raise FileNotFoundError(f"No expression PKLs found for {benchmark} under {pkl_root}")
    if not 1 <= int(pca_feature_dim) <= 100:
        raise ValueError("pca_feature_dim must be in [1, 100]")
    if int(go_feature_dim) < 0:
        raise ValueError("go_feature_dim must be non-negative")

    go_resources = None
    resource_records: dict[str, dict[str, Any]] = {}
    if int(go_feature_dim) > 0:
        resource_paths = {
            "go_obo": go_obo_path,
            "gene_info": gene_info_path,
            "gene2go": gene2go_path,
        }
        missing_paths = [name for name, path in resource_paths.items() if path is None]
        if missing_paths:
            raise ValueError(f"GO feature paths are required: {missing_paths}")
        resolved_paths = {name: Path(path).resolve() for name, path in resource_paths.items()}
        for name, path in resolved_paths.items():
            if not path.exists():
                raise FileNotFoundError(f"Missing GO feature resource {name}: {path}")
            resource_records[name] = {
                "path": str(path),
                "sha256": file_sha256(path),
            }
        go_resources = load_resources(
            resolved_paths["go_obo"],
            resolved_paths["gene_info"],
            resolved_paths["gene2go"],
        )

    nodes_parts: list[pd.DataFrame] = []
    feature_parts: list[np.ndarray] = []
    groups: list[ExpressionGroup] = []
    file_records: list[dict[str, Any]] = []
    group_feature_metadata: dict[str, dict[str, Any]] = {}
    offset = 0
    for path in paths:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        nodes, pca100 = _prepare_nodes(payload, data_root, offset)
        global_indices = nodes["node_index"].to_numpy(dtype=np.int64)
        raw_expression = payload["X_raw"]
        if not sparse.issparse(raw_expression):
            raw_expression = sparse.csr_matrix(raw_expression)
        group = ExpressionGroup(
            group_id=str(payload["group_id"]),
            benchmark=str(payload["benchmark"]),
            species=str(payload["species"]),
            path=path,
            raw_expression=raw_expression.tocsr().astype(np.float32),
            gene_symbols=np.asarray(payload["gene_symbols"]).astype(str),
            global_indices=global_indices,
            domains=nodes["domain"].to_numpy(dtype=str),
        )
        groups.append(group)

        requested_pca_dim = int(pca_feature_dim)
        if pca100.ndim != 2 or pca100.shape[1] < requested_pca_dim:
            raise ValueError(
                f"PCA feature mismatch for {group.group_id}: "
                f"source shape={pca100.shape}, requested={requested_pca_dim}"
            )
        # The primary PCA100 path keeps the source matrix intact. Slicing is
        # retained only for explicit lower-dimensional ablations.
        pca_features = (
            pca100
            if requested_pca_dim == pca100.shape[1]
            else pca100[:, :requested_pca_dim]
        ).astype(np.float32, copy=False)
        if int(go_feature_dim) > 0:
            if go_resources is None:
                raise AssertionError("GO resources were not loaded")
            go_features, go_metadata = compute_group_go_features(
                group.raw_expression,
                group.gene_symbols,
                group.species,
                go_hvg=int(go_hvg),
                go_feature_dim=int(go_feature_dim),
                resources=go_resources,
            )
        else:
            go_features = np.zeros((len(nodes), 0), dtype=np.float32)
            go_metadata = {
                "enabled": False,
                "feature_dim": 0,
                "selected_terms": [],
            }
        features = np.concatenate([pca_features, go_features], axis=1).astype(
            np.float32, copy=False
        )
        group_feature_metadata[group.group_id] = {
            "species": group.species,
            "cells": int(len(nodes)),
            "pca_feature_dim": int(pca_feature_dim),
            "go_feature_dim": int(go_feature_dim),
            "go_hvg": int(go_hvg),
            "selected_go_terms": list(go_metadata.get("selected_terms", [])),
            "selected_go_term_names": list(go_metadata.get("selected_term_names", [])),
            "annotated_hvg_symbols": list(go_metadata.get("annotated_hvg_symbols", [])),
            "hvg_symbols": list(go_metadata.get("hvg_symbols", [])),
        }
        nodes_parts.append(nodes)
        feature_parts.append(features)
        file_records.append(
            {
                "path": str(path.resolve()),
                "sha256": file_sha256(path),
                "cells": int(features.shape[0]),
                "genes": int(raw_expression.shape[1]),
            }
        )
        offset += len(nodes)

    nodes = pd.concat(nodes_parts, ignore_index=True, sort=False)
    features = np.concatenate(feature_parts, axis=0).astype(np.float32, copy=False)
    if not np.array_equal(nodes["node_index"].to_numpy(), np.arange(len(nodes))):
        raise AssertionError("Node indices are not contiguous")
    capability_report = scan_capabilities(data_root)
    metadata_columns = [
        "node_id",
        "domain",
        "species",
        "donor",
        "batch",
        "condition",
        "cell_type",
        "cell_type_ontology_term_id",
        "development_stage",
        "sex",
        "tissue",
        "sample_weeks",
        "mean_pseudotime",
        "Lineage_by_genotype",
    ]
    metadata_bytes = nodes[metadata_columns].to_csv(
        index=False, float_format="%.12g", lineterminator="\n"
    ).encode("utf-8")
    benchmark_capabilities = [
        asset
        for asset in capability_report.to_dict()["assets"]
        if str(asset["asset"]).startswith(f"{benchmark}/")
    ]
    # Hash inputs, aligned metadata, features, and capabilities for auditability.
    data_hash = semantic_hash(
        {
            "benchmark": benchmark,
            "files": file_records,
            "node_metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
            "features_sha256": hashlib.sha256(features.tobytes(order="C")).hexdigest(),
            "feature_config": {
                "pca_feature_dim": int(pca_feature_dim),
                "go_hvg": int(go_hvg),
                "go_feature_dim": int(go_feature_dim),
                "resources": resource_records,
                "groups": group_feature_metadata,
            },
            "benchmark_capabilities": benchmark_capabilities,
        }
    )
    return BenchmarkData(
        benchmark=benchmark,
        nodes=nodes,
        features=features,
        expression_groups=tuple(groups),
        capability_report=capability_report,
        data_hash=data_hash,
        feature_metadata={
            "feature_space": (
                f"pca{int(pca_feature_dim)}_go{int(go_feature_dim)}"
                if int(go_feature_dim) > 0
                else f"pca{int(pca_feature_dim)}"
            ),
            "feature_dim": int(features.shape[1]),
            "feature_slices": {
                "pca": [0, int(pca_feature_dim)],
                "go": [int(pca_feature_dim), int(features.shape[1])],
            },
            "pca_source": (
                "post_sampling_scRNA_pca100"
                if int(pca_feature_dim) == 100
                else "truncated_post_sampling_scRNA_pca100"
            ),
            "go_hvg": int(go_hvg),
            "go_feature_dim": int(go_feature_dim),
            "resources": resource_records,
            "groups": group_feature_metadata,
        },
    )
