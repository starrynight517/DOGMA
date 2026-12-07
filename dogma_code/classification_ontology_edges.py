#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

SCRIPT_PATH = Path(__file__).resolve()
DOGMA_CODE_DIR = SCRIPT_PATH.parent
DOGMA_ROOT = DOGMA_CODE_DIR.parent
GRAPH2_CODE_DIR = DOGMA_CODE_DIR / "graph2"
if str(GRAPH2_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(GRAPH2_CODE_DIR))

from build_graph2_edges import build_ontology_edges, load_ontology_graph  # noqa: E402


ONTOLOGY_EDGE_TYPE_NAME = "cell_type_ontology"
ONTOLOGY_LABEL_FIELD = "cell_type_ontology_term_id"


def _empty_edge_index() -> torch.Tensor:
    return torch.empty((2, 0), dtype=torch.long)


def _as_int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    return int(value)


def _as_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    return float(value)


def get_ontology_build_params(graph_data: Data) -> Dict[str, Any]:
    params = dict(getattr(graph_data, "edge_build_params", {}) or {})
    edge_stats = getattr(graph_data, "edge_build_stats", {}) or {}
    ontology_stats = edge_stats.get("ontology", {}) if isinstance(edge_stats, dict) else {}
    edge_type_counts = edge_stats.get("edge_type_counts", {}) if isinstance(edge_stats, dict) else {}
    rebuild_disabled = bool(params.get("ontology_rebuild_disabled", False))

    top_k = _as_int_or_none(params.get("ontology_top_k", ontology_stats.get("requested_top_k")))
    sample_ratio = _as_float_or_none(params.get("ontology_sample_ratio", ontology_stats.get("legacy_sample_ratio")))
    if rebuild_disabled:
        top_k = None
        sample_ratio = None
    elif top_k is None and sample_ratio is None:
        fallback_count = edge_type_counts.get("cell_type_ontology_undirected")
        if fallback_count is not None and int(fallback_count) > 0:
            top_k = int(fallback_count)

    min_distance = _as_int_or_none(params.get("ontology_min_distance", ontology_stats.get("min_distance")))
    max_distance = _as_int_or_none(params.get("ontology_max_distance", ontology_stats.get("max_distance")))
    max_degree = _as_int_or_none(
        params.get("max_ontology_degree_per_node", ontology_stats.get("deprecated_requested_max_degree_per_node"))
    )

    return {
        "top_k": top_k,
        "sample_ratio": sample_ratio,
        "min_distance": 1 if min_distance is None else int(min_distance),
        "max_distance": 3 if max_distance is None else int(max_distance),
        "max_degree_per_node": max_degree,
        "rebuild_disabled": rebuild_disabled,
    }


def has_enabled_ontology_edges(graph_data: Data) -> bool:
    params = get_ontology_build_params(graph_data)
    return params["top_k"] is not None or params["sample_ratio"] is not None


def infer_ontology_edge_type_ids(graph_data: Data) -> set[int]:
    edge_type_ids: set[int] = set()
    mapping = getattr(graph_data, "edge_type_mapping", None)
    if isinstance(mapping, dict):
        for key, value in mapping.items():
            if value == ONTOLOGY_EDGE_TYPE_NAME:
                edge_type_ids.add(int(key))
            elif key == ONTOLOGY_EDGE_TYPE_NAME:
                edge_type_ids.add(int(value))
    if edge_type_ids:
        return edge_type_ids

    params = getattr(graph_data, "edge_build_params", {}) or {}
    if "intra_organ_k" in params:
        return {1}
    if "intra_species_k" in params or "cross_species_total_edges" in params or "cross_species_edges_per_node" in params:
        return {2}

    edge_type = getattr(graph_data, "edge_type", None)
    if edge_type is not None and edge_type.numel() > 0:
        unique_types = set(int(value) for value in edge_type.detach().cpu().unique().tolist())
        if 2 in unique_types:
            return {2}
        if 1 in unique_types:
            return {1}
    return set()


def strip_ontology_edges(graph_data: Data) -> Tuple[torch.Tensor, Dict[str, int]]:
    edge_index = getattr(graph_data, "edge_index", None)
    if edge_index is None or edge_index.numel() == 0:
        return _empty_edge_index(), {"kept_directed_edges": 0, "removed_directed_edges": 0}

    edge_type = getattr(graph_data, "edge_type", None)
    if edge_type is None:
        if has_enabled_ontology_edges(graph_data):
            raise ValueError("Cannot remove ontology edges because graph_data.edge_type is missing.")
        return edge_index.detach().cpu().long().clone(), {
            "kept_directed_edges": int(edge_index.shape[1]),
            "removed_directed_edges": 0,
        }

    if int(edge_type.numel()) != int(edge_index.shape[1]):
        raise ValueError(
            f"edge_type length ({int(edge_type.numel())}) does not match edge_index columns ({int(edge_index.shape[1])})."
        )

    ontology_type_ids = infer_ontology_edge_type_ids(graph_data)
    if not ontology_type_ids:
        if has_enabled_ontology_edges(graph_data):
            raise ValueError("Cannot infer the edge_type id for cell_type_ontology edges.")
        return edge_index.detach().cpu().long().clone(), {
            "kept_directed_edges": int(edge_index.shape[1]),
            "removed_directed_edges": 0,
        }

    edge_type_cpu = edge_type.detach().cpu().long()
    keep_mask = torch.tensor(
        [int(edge_type_id) not in ontology_type_ids for edge_type_id in edge_type_cpu.tolist()],
        dtype=torch.bool,
    )
    kept = edge_index.detach().cpu().long()[:, keep_mask].clone()
    removed = int(edge_index.shape[1] - kept.shape[1])
    return kept, {"kept_directed_edges": int(kept.shape[1]), "removed_directed_edges": removed}


def _directed_edge_index_from_undirected_pairs(pairs: Sequence[Tuple[int, int]]) -> torch.Tensor:
    directed: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for src, dst in pairs:
        src_i = int(src)
        dst_i = int(dst)
        if src_i == dst_i:
            continue
        for edge in ((src_i, dst_i), (dst_i, src_i)):
            if edge not in seen:
                directed.append(edge)
                seen.add(edge)
    if not directed:
        return _empty_edge_index()
    return torch.tensor(directed, dtype=torch.long).t().contiguous()


def _coalesce_directed_edge_index(edge_index: torch.Tensor) -> torch.Tensor:
    if edge_index is None or edge_index.numel() == 0:
        return _empty_edge_index()
    unique_edges = sorted({(int(src), int(dst)) for src, dst in edge_index.detach().cpu().long().t().tolist()})
    if not unique_edges:
        return _empty_edge_index()
    return torch.tensor(unique_edges, dtype=torch.long).t().contiguous()


def _training_obs_for_nodes(graph_data: Data, train_idx: Sequence[int]) -> pd.DataFrame:
    if not hasattr(graph_data, "obs"):
        raise ValueError("graph_data is missing .obs; cannot rebuild split-safe ontology edges.")
    obs = graph_data.obs.copy()
    if ONTOLOGY_LABEL_FIELD not in obs.columns:
        raise KeyError(f"Missing ontology label field: {ONTOLOGY_LABEL_FIELD}")

    train_nodes = np.asarray(train_idx, dtype=np.int64)
    if "graph_index" not in obs.columns:
        obs["graph_index"] = np.arange(len(obs), dtype=np.int64)

    graph_index_values = obs["graph_index"].to_numpy(dtype=np.int64)
    train_set = set(int(idx) for idx in train_nodes.tolist())
    train_obs = obs[np.isin(graph_index_values, list(train_set))].copy()

    if len(train_obs) != len(train_set):
        train_obs = obs.iloc[train_nodes].copy()
        train_obs["graph_index"] = train_nodes

    if "organ" not in train_obs.columns:
        if "species" in train_obs.columns:
            train_obs["organ"] = train_obs["species"].astype(str)
        else:
            train_obs["organ"] = "unknown"
    return train_obs


def build_split_safe_ontology_edge_index(
    graph_data: Data,
    train_idx: Sequence[int],
    ontology_graph: Any | None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    params = get_ontology_build_params(graph_data)
    nonontology_edge_index, strip_stats = strip_ontology_edges(graph_data)

    stats: Dict[str, Any] = {
        **strip_stats,
        "ontology_undirected_edges": 0,
        "ontology_directed_edges": 0,
        "train_nodes_used_for_ontology": int(len(set(int(idx) for idx in np.asarray(train_idx, dtype=np.int64).tolist()))),
        "ontology_top_k": params["top_k"],
        "ontology_sample_ratio": params["sample_ratio"],
        "ontology_min_distance": params["min_distance"],
        "ontology_max_distance": params["max_distance"],
    }

    if ontology_graph is None or (params["top_k"] is None and params["sample_ratio"] is None):
        return _coalesce_directed_edge_index(nonontology_edge_index), stats

    temp_graph = Data(num_nodes=int(graph_data.num_nodes))
    temp_graph.obs = _training_obs_for_nodes(graph_data, train_idx)
    feature_tensor = graph_data.pca_x if hasattr(graph_data, "pca_x") else graph_data.x
    feature_matrix = feature_tensor.detach().cpu().numpy().astype(np.float32, copy=False)

    ontology_edges, ontology_stats = build_ontology_edges(
        graph_data=temp_graph,
        ontology_graph=ontology_graph,
        feature_matrix=feature_matrix,
        top_k=params["top_k"],
        sample_ratio=params["sample_ratio"],
        min_distance=int(params["min_distance"]),
        max_distance=int(params["max_distance"]),
        max_degree_per_node=params["max_degree_per_node"],
    )
    ontology_edge_index = _directed_edge_index_from_undirected_pairs(ontology_edges)
    if nonontology_edge_index.numel() > 0 and ontology_edge_index.numel() > 0:
        combined = torch.cat([nonontology_edge_index, ontology_edge_index], dim=1)
    elif ontology_edge_index.numel() > 0:
        combined = ontology_edge_index
    else:
        combined = nonontology_edge_index

    stats.update(
        {
            "ontology_undirected_edges": int(len(ontology_edges)),
            "ontology_directed_edges": int(ontology_edge_index.shape[1]),
            "ontology_candidate_cell_edges": int(ontology_stats.get("n_candidate_cell_edges", 0)),
            "ontology_candidate_cell_type_pairs": int(ontology_stats.get("n_candidate_cell_type_pairs", 0)),
        }
    )
    return _coalesce_directed_edge_index(combined), stats


def resolve_ontology_owl_path(graph_data: Data, graph_pt: Path | None = None) -> Path | None:
    params = getattr(graph_data, "edge_build_params", {}) or {}
    raw_path = params.get("ontology_owl_path")
    if raw_path:
        path = Path(raw_path)
        if path.exists():
            return path

    if graph_pt is not None:
        parts = {part.lower() for part in graph_pt.resolve().parts}
        if "graph2" in parts:
            return DOGMA_ROOT / "hcao.owl"
        if "graph1" in parts or "graph3" in parts:
            return DOGMA_ROOT / "cl.owl"

    if "intra_organ_k" in params:
        return DOGMA_ROOT / "hcao.owl"
    if "intra_species_k" in params or "cross_species_total_edges" in params or "cross_species_edges_per_node" in params:
        return DOGMA_ROOT / "cl.owl"
    return None


def load_ontology_graph_for_graph(graph_data: Data, graph_pt: Path | None = None) -> Any | None:
    if not has_enabled_ontology_edges(graph_data):
        return None
    ontology_path = resolve_ontology_owl_path(graph_data, graph_pt)
    if ontology_path is None:
        raise ValueError("Cannot resolve ontology_owl_path for split-safe ontology edge rebuilding.")
    if not ontology_path.exists():
        raise FileNotFoundError(f"Ontology file not found: {ontology_path}")
    return load_ontology_graph(ontology_path)
