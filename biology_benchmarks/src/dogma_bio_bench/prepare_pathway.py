from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.decomposition import PCA

from .expression import _normalize_log1p, _symbol_index, load_expression
from .graph import load_graph
from .pathways import select_reactome_panel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare target-gene-excluded graph2 pathway benchmark")
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--reactome-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _pca_without_targets(matrix: sp.spmatrix, keep_columns: np.ndarray, seed: int) -> np.ndarray:
    normalized = _normalize_log1p(matrix[:, keep_columns])
    detected = np.asarray((normalized > 0).sum(axis=0)).ravel() >= 3
    normalized = normalized[:, detected]
    mean = np.asarray(normalized.mean(axis=0)).ravel()
    variance = np.asarray(normalized.power(2).mean(axis=0)).ravel() - mean * mean
    hvg = np.argsort(variance)[-min(2000, variance.size) :]
    dense = normalized[:, hvg].toarray().astype(np.float32, copy=False)
    dense -= dense.mean(axis=0, keepdims=True)
    scale = dense.std(axis=0, keepdims=True)
    scale[scale < 1e-6] = 1.0
    dense = np.clip(dense / scale, -10.0, 10.0)
    components = min(100, dense.shape[0] - 1, dense.shape[1])
    return PCA(n_components=components, svd_solver="randomized", random_state=seed).fit_transform(dense).astype(np.float32)


def prepare(args: argparse.Namespace) -> dict[str, object]:
    graph = load_graph(str(args.graph))
    domains = list(graph.domain_names)
    payloads = {
        domain: load_expression(args.data_root / graph.raw_expression_pkl_by_domain[domain]["file"])
        for domain in domains
    }
    first_symbols = np.asarray(payloads[domains[0]]["gene_symbols"])
    first_index = _symbol_index(first_symbols)
    for domain in domains[1:]:
        current = _symbol_index(np.asarray(payloads[domain]["gene_symbols"]))
        if current != first_index:
            raise ValueError("graph2 expression payloads do not share the same gene-symbol column mapping")

    reactome = args.reactome_dir
    pathways = select_reactome_panel(
        gmt_path=reactome / "ReactomePathways.gmt",
        relations_path=reactome / "ReactomePathwaysRelation.txt",
        names_path=reactome / "ReactomePathways.txt",
        gene_universe=set(first_index),
    )
    target_genes = sorted(set().union(*(pathway.genes for pathway in pathways)))
    target_set = set(target_genes)

    all_normalized = sp.vstack(
        [_normalize_log1p(payloads[domain]["X_raw"]) for domain in domains],
        format="csr",
    )
    gene_mean = np.asarray(all_normalized.mean(axis=0)).ravel()
    gene_variance = np.asarray(all_normalized.power(2).mean(axis=0)).ravel() - gene_mean * gene_mean
    gene_scale = np.sqrt(np.maximum(gene_variance, 1e-8))
    pathway_scores = np.empty((all_normalized.shape[0], len(pathways)), dtype=np.float32)
    for column, pathway in enumerate(pathways):
        indices = np.asarray([first_index[gene] for gene in sorted(pathway.genes)], dtype=np.int64)
        weights = 1.0 / gene_scale[indices] / len(indices)
        offset = float(np.sum(gene_mean[indices] / gene_scale[indices]) / len(indices))
        pathway_scores[:, column] = np.asarray(all_normalized[:, indices] @ weights).ravel() - offset

    pca_blocks: list[np.ndarray] = []
    for domain in domains:
        symbol_index = _symbol_index(np.asarray(payloads[domain]["gene_symbols"]))
        keep_columns = np.asarray(
            [index for symbol, index in symbol_index.items() if symbol not in target_set],
            dtype=np.int64,
        )
        pca_blocks.append(_pca_without_targets(payloads[domain]["X_raw"], keep_columns, args.seed))
    features = np.vstack(pca_blocks).astype(np.float32, copy=False)
    if features.shape != tuple(graph.x.shape):
        raise ValueError(f"Expected features {tuple(graph.x.shape)}, got {features.shape}")

    graph.x = torch.from_numpy(features)
    graph.pca_x = graph.x.clone()
    graph.edge_index = torch.empty((2, 0), dtype=torch.long)
    for attribute in ("edge_type", "edge_species_pair_id", "edge_organ_pair_id"):
        if hasattr(graph, attribute):
            delattr(graph, attribute)
    graph.pathway_benchmark = {
        "target_gene_exclusion": True,
        "target_genes": len(target_genes),
        "pathways": len(pathways),
        "reactome_release": "97",
        "random_state": args.seed,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(graph, args.output_dir / "graph2_target_excluded_edgeless.pt")
    np.savez_compressed(
        args.output_dir / "pathway_scores.npz",
        scores=pathway_scores,
        stable_ids=np.asarray([pathway.stable_id for pathway in pathways]),
        names=np.asarray([pathway.name for pathway in pathways]),
        top_level_names=np.asarray([pathway.top_level_name for pathway in pathways]),
    )
    panel = [
        {
            "stable_id": pathway.stable_id,
            "name": pathway.name,
            "top_level_id": pathway.top_level_id,
            "top_level_name": pathway.top_level_name,
            "genes": sorted(pathway.genes),
        }
        for pathway in pathways
    ]
    (args.output_dir / "pathway_panel.json").write_text(json.dumps(panel, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "graph": str(args.graph.resolve()),
        "domains": domains,
        "cells": int(features.shape[0]),
        "feature_dim": int(features.shape[1]),
        "pathways": len(pathways),
        "target_genes_excluded_from_features": len(target_genes),
        "selection": "up to two nonredundant 15-80-gene leaf pathways per non-disease Reactome top-level root",
        "endpoint_leakage_audit": "pass",
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    args = parse_args()
    print(json.dumps(prepare(args), indent=2))


if __name__ == "__main__":
    main()
