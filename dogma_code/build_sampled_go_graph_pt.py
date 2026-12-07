#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch_geometric.data import Data

from dogma.config import (
    DEFAULT_GENE2GO_PATH,
    DEFAULT_GENE_INFO_PATH,
    DEFAULT_GO_OBO_PATH,
)
from dogma.data.registry import load_benchmark


SCRIPT_PATH = Path(__file__).resolve()
WORKSPACE_ROOT = SCRIPT_PATH.parents[2]
DEFAULT_DATA_ROOT = WORKSPACE_ROOT / "data" / "datasets_sampled_leiden"
DEFAULT_INPUT_DIR = DEFAULT_DATA_ROOT / "graph_pt"
DEFAULT_OUTPUT_DIR = DEFAULT_DATA_ROOT / "graph_pt_pca100_go200"
GRAPH_NAMES = ("graph1", "graph2", "graph3")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build cell-matched PCA+GO graph tensors for DOGMA and matched comparison"
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--graphs", nargs="*", choices=GRAPH_NAMES, default=list(GRAPH_NAMES))
    parser.add_argument("--pca-feature-dim", type=int, default=100)
    parser.add_argument("--go-hvg", type=int, default=200)
    parser.add_argument("--go-feature-dim", type=int, default=200)
    parser.add_argument("--go-obo-path", type=Path, default=DEFAULT_GO_OBO_PATH)
    parser.add_argument("--gene-info-path", type=Path, default=DEFAULT_GENE_INFO_PATH)
    parser.add_argument("--gene2go-path", type=Path, default=DEFAULT_GENE2GO_PATH)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _graph_to_registry_indices(graph: Data, nodes) -> np.ndarray:
    obs = graph.obs
    required = {"sampled_h5ad_file", "dogma_original_obs_name", "cell_type"}
    missing = required.difference(obs.columns)
    if missing:
        raise KeyError(f"Graph metadata is missing mapping fields: {sorted(missing)}")
    registry_keys = list(
        zip(nodes["domain"].astype(str), nodes["source_cell_id"].astype(str))
    )
    graph_keys = list(
        zip(
            obs["sampled_h5ad_file"].astype(str),
            obs["dogma_original_obs_name"].astype(str),
        )
    )
    if len(set(registry_keys)) != len(registry_keys) or len(set(graph_keys)) != len(graph_keys):
        raise ValueError("Cell mapping keys must be unique in both inputs")
    lookup = {key: index for index, key in enumerate(registry_keys)}
    missing_keys = [key for key in graph_keys if key not in lookup]
    if missing_keys:
        raise ValueError(f"Could not map {len(missing_keys)} graph cells; first={missing_keys[0]}")
    indices = np.asarray([lookup[key] for key in graph_keys], dtype=np.int64)
    if len(np.unique(indices)) != len(indices) or len(indices) != len(nodes):
        raise ValueError("Graph-to-registry cell mapping is not bijective")
    mapped_labels = nodes.iloc[indices]["cell_type"].astype(str).to_numpy()
    graph_labels = obs["cell_type"].astype(str).to_numpy()
    if not np.array_equal(mapped_labels, graph_labels):
        raise ValueError("Cell labels differ after graph-to-registry mapping")
    return indices


def _scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    try:
        if bool(np.isnan(value)):
            return None
    except (TypeError, ValueError):
        pass
    return value


def build_one(args: argparse.Namespace, benchmark: str) -> dict[str, Any]:
    source_path = args.input_dir / f"{benchmark}.pt"
    output_path = args.output_dir / f"{benchmark}.pt"
    if not source_path.exists():
        raise FileNotFoundError(source_path)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {output_path}; pass --overwrite")

    data = load_benchmark(
        args.data_root,
        benchmark,
        pca_feature_dim=args.pca_feature_dim,
        go_hvg=args.go_hvg,
        go_feature_dim=args.go_feature_dim,
        go_obo_path=args.go_obo_path,
        gene_info_path=args.gene_info_path,
        gene2go_path=args.gene2go_path,
    )
    graph = torch.load(source_path, map_location="cpu", weights_only=False)
    if not isinstance(graph, Data):
        raise TypeError(f"Expected PyG Data in {source_path}, got {type(graph)}")
    indices = _graph_to_registry_indices(graph, data.nodes)
    combined = data.features[indices].astype(np.float32, copy=False)
    pca_end = int(args.pca_feature_dim)
    pca = combined[:, :pca_end]
    go = combined[:, pca_end:]

    old_pca = graph.pca_x.detach().cpu().numpy()[:, :pca_end]
    if not np.array_equal(old_pca, pca):
        max_difference = float(np.max(np.abs(old_pca - pca)))
        raise ValueError(f"PCA provenance mismatch for {benchmark}; max difference={max_difference}")

    graph.x = torch.from_numpy(combined.copy())
    graph.pca_x = torch.from_numpy(pca.copy())
    graph.go_x = torch.from_numpy(go.copy())
    graph.feature_space = data.feature_metadata["feature_space"]
    graph.feature_dim = int(combined.shape[1])
    graph.feature_slices = dict(data.feature_metadata["feature_slices"])
    graph.go_feature_metadata = data.feature_metadata
    graph.node_feature_data_hash = data.data_hash
    graph.obs = graph.obs.copy()
    graph.obs["feature_space"] = graph.feature_space
    graph.obs["pca_feature_dim"] = int(pca.shape[1])
    graph.obs["go_feature_dim"] = int(go.shape[1])
    graph.obs["feature_dim"] = int(combined.shape[1])
    graph.cell_metadata = {
        column: [_scalar(value) for value in graph.obs[column].tolist()]
        for column in graph.obs.columns
    }
    graph.sampling_params = dict(getattr(graph, "sampling_params", {}) or {})
    graph.sampling_params.update(
        {
            "pca_components": int(pca.shape[1]),
            "go_hvg": int(args.go_hvg),
            "go_feature_dim": int(go.shape[1]),
            "feature_space": graph.feature_space,
            "go_obo_path": str(args.go_obo_path.resolve()),
            "gene_info_path": str(args.gene_info_path.resolve()),
            "gene2go_path": str(args.gene2go_path.resolve()),
        }
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    if temporary.exists():
        temporary.unlink()
    torch.save(graph, temporary)
    os.replace(temporary, output_path)

    loaded = torch.load(output_path, map_location="cpu", weights_only=False)
    expected_shape = (int(graph.num_nodes), pca_end + int(args.go_feature_dim))
    if tuple(loaded.x.shape) != expected_shape:
        raise ValueError(f"Saved feature shape mismatch: {tuple(loaded.x.shape)} != {expected_shape}")
    if tuple(loaded.pca_x.shape) != (expected_shape[0], pca_end):
        raise ValueError("Saved PCA feature shape mismatch")
    if tuple(loaded.go_x.shape) != (expected_shape[0], int(args.go_feature_dim)):
        raise ValueError("Saved GO feature shape mismatch")
    if not torch.isfinite(loaded.x).all():
        raise ValueError("Saved graph contains non-finite node features")

    return {
        "benchmark": benchmark,
        "source": str(source_path.resolve()),
        "output": str(output_path.resolve()),
        "nodes": int(loaded.num_nodes),
        "feature_shape": list(loaded.x.shape),
        "pca_shape": list(loaded.pca_x.shape),
        "go_shape": list(loaded.go_x.shape),
        "feature_space": str(loaded.feature_space),
        "cell_mapping_bijective": True,
        "pca_matches_original_source": bool(pca_end == graph.pca_x.shape[1]),
        "data_hash": str(data.data_hash),
        "features_sha256": hashlib.sha256(combined.tobytes(order="C")).hexdigest(),
    }


def main() -> None:
    args = parse_args()
    results = []
    for benchmark in args.graphs:
        print(f"Building {benchmark} PCA+GO graph tensor...", flush=True)
        result = build_one(args, benchmark)
        results.append(result)
        print(f"  {benchmark}: {tuple(result['feature_shape'])}", flush=True)
    summary = {
        "feature_protocol": f"PCA{args.pca_feature_dim}+GO{args.go_feature_dim}",
        "go_hvg": int(args.go_hvg),
        "graphs": results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "build_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Done: {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
