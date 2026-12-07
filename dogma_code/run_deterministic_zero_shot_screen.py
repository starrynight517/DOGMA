#!/usr/bin/env python3
"""Validation-only deterministic zero-shot decoding with optional DOGMA diffusion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sparse
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, normalize

from dogma.downstream.evaluation import _method_edges
from dogma.freeze.artifact import FrozenTransportGraph
from run_foundation_fixed_protocol import aligned_embedding


VIEWS = ("pca_go", "scgpt", "sccello", "foundation_concat", "all_concat")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--views", nargs="+", choices=VIEWS, default=list(VIEWS))
    parser.add_argument("--training-scopes", nargs="+", choices=("all_seen", "paper_train"), default=["all_seen", "paper_train"])
    parser.add_argument("--k-values", nargs="+", type=int, default=[1, 5, 10, 15, 20, 30, 50])
    parser.add_argument("--temperatures", nargs="+", type=float, default=[0.05, 0.1, 0.2, 0.5])
    parser.add_argument("--diffusion-top-k", type=int, default=12)
    parser.add_argument("--diffusion-alphas", nargs="+", type=float, default=[0.1, 0.25, 0.5, 0.75])
    parser.add_argument("--diffusion-steps", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--bridge-scale", type=float, default=0.03)
    return parser.parse_args()


def standardize_view(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    transformed = StandardScaler().fit(values[reference]).transform(values)
    return normalize(transformed).astype(np.float32)


def combined_view(parts: list[np.ndarray]) -> np.ndarray:
    scale = 1.0 / np.sqrt(len(parts))
    return np.ascontiguousarray(np.concatenate([part * scale for part in parts], axis=1))


def dogma_adjacencies(
    artifact: FrozenTransportGraph, bridge_scale: float
) -> dict[str, sparse.csr_matrix]:
    frame = _method_edges(artifact, "dogma")
    weight = frame["transition_prob_mean"].to_numpy(dtype=np.float64)
    if "relation_type" in frame:
        bridge = frame["relation_type"].astype(str).str.endswith("_bridge").to_numpy()
        weight[bridge] *= bridge_scale
    n_nodes = len(artifact.nodes)
    matrix = sparse.csr_matrix(
        (
            weight,
            (
                frame["src"].to_numpy(dtype=np.int64),
                frame["dst"].to_numpy(dtype=np.int64),
            ),
        ),
        shape=(n_nodes, n_nodes),
    )

    def row_normalize(values: sparse.csr_matrix) -> sparse.csr_matrix:
        row_sum = np.asarray(values.sum(axis=1)).ravel()
        inverse = np.zeros_like(row_sum)
        nonzero = row_sum > 0.0
        inverse[nonzero] = 1.0 / row_sum[nonzero]
        return sparse.diags(inverse) @ values

    directed = row_normalize(matrix)
    symmetric = row_normalize(matrix.maximum(matrix.T))
    return {"directed": directed, "symmetric": symmetric}


def class_scores(
    neighbors: np.ndarray,
    similarities: np.ndarray,
    neighbor_classes: np.ndarray,
    n_classes: int,
    temperature: float | None,
) -> np.ndarray:
    if temperature is None:
        weights = np.ones_like(similarities, dtype=np.float64)
    else:
        logits = similarities / temperature
        logits -= logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
    output = np.zeros((len(neighbors), n_classes), dtype=np.float64)
    rows = np.repeat(np.arange(len(neighbors)), neighbors.shape[1])
    np.add.at(output, (rows, neighbor_classes[neighbors].reshape(-1)), weights.reshape(-1))
    output /= output.sum(axis=1, keepdims=True).clip(min=1e-12)
    return output.astype(np.float32)


def metrics(truth: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    assignment = scores.argmax(axis=1)
    return {
        "ari": float(adjusted_rand_score(truth, assignment)),
        "ami": float(adjusted_mutual_info_score(truth, assignment)),
    }


def main() -> None:
    args = parse_args()
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    benchmark = str(artifact.manifest["benchmark"])
    nodes = artifact.nodes
    labels = nodes["cell_type"].astype(str).to_numpy()
    split = nodes["paper_split"].astype(str).to_numpy()
    paper_train = np.flatnonzero(split == "train").astype(np.int64)
    outer_validation = np.flatnonzero(split == "validation").astype(np.int64)
    seen_classes = tuple(artifact.manifest["seen_classes"])
    unseen_classes = tuple(artifact.manifest["unseen_classes"])
    unseen_validation = np.intersect1d(
        np.flatnonzero(np.isin(labels, unseen_classes)), outer_validation
    )
    raw = {
        "pca_go": np.stack(nodes["latent_mean"].map(np.asarray)).astype(np.float32),
    }
    needs_foundation = any(
        view in {"scgpt", "sccello", "foundation_concat", "all_concat"}
        for view in args.views
    )
    if needs_foundation:
        raw.update(
            {
                "scgpt": aligned_embedding(
                    artifact, args.baseline_root, "scgpt", benchmark
                ),
                "sccello": aligned_embedding(
                    artifact, args.baseline_root, "sccello", benchmark
                ),
            }
        )
    class_lookup = {label: index for index, label in enumerate(seen_classes)}
    adjacencies = dogma_adjacencies(artifact, args.bridge_scale)
    base_candidates: list[dict[str, Any]] = []
    base_scores: dict[int, np.ndarray] = {}
    base_train: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    candidate_id = 0
    for scope in args.training_scopes:
        seen = np.flatnonzero(np.isin(labels, seen_classes)).astype(np.int64)
        if scope == "paper_train":
            seen = np.intersect1d(seen, paper_train, assume_unique=True)
        seen_class_ids = np.asarray([class_lookup[labels[index]] for index in seen])
        normalized = {
            name: standardize_view(values, seen) for name, values in raw.items()
        }
        if needs_foundation:
            normalized["foundation_concat"] = combined_view(
                [normalized["scgpt"], normalized["sccello"]]
            )
            normalized["all_concat"] = combined_view(
                [normalized["pca_go"], normalized["scgpt"], normalized["sccello"]]
            )
        for view_name in args.views:
            values = normalized[view_name]
            max_k = min(max(args.k_values), len(seen))
            distances, neighbor_rows = NearestNeighbors(
                n_neighbors=max_k, metric="cosine", algorithm="brute", n_jobs=-1
            ).fit(values[seen]).kneighbors(values)
            similarities = np.clip(1.0 - distances, -1.0, 1.0)
            prototypes = np.stack(
                [
                    normalize(
                        values[seen[seen_class_ids == class_id]].mean(
                            axis=0, keepdims=True
                        )
                    )[0]
                    for class_id in range(len(seen_classes))
                ]
            )
            prototype_scores = values @ prototypes.T
            prototype_scores -= prototype_scores.max(axis=1, keepdims=True)
            prototype_scores = np.exp(prototype_scores / 0.1)
            prototype_scores /= prototype_scores.sum(axis=1, keepdims=True)
            result = metrics(labels[unseen_validation], prototype_scores[unseen_validation])
            base_candidates.append(
                {
                    "candidate_id": candidate_id,
                    "scope": scope,
                    "view": view_name,
                    "decoder": "prototype",
                    "k": 0,
                    "temperature": 0.1,
                    **result,
                }
            )
            base_scores[candidate_id] = prototype_scores.astype(np.float32)
            base_train[candidate_id] = (seen, seen_class_ids)
            candidate_id += 1
            for k in args.k_values:
                resolved_k = min(int(k), max_k)
                for temperature in (None, *args.temperatures):
                    scores = class_scores(
                        neighbor_rows[:, :resolved_k],
                        similarities[:, :resolved_k],
                        seen_class_ids,
                        len(seen_classes),
                        temperature,
                    )
                    result = metrics(labels[unseen_validation], scores[unseen_validation])
                    base_candidates.append(
                        {
                            "candidate_id": candidate_id,
                            "scope": scope,
                            "view": view_name,
                            "decoder": "knn_majority" if temperature is None else "knn_softmax",
                            "k": resolved_k,
                            "temperature": 0.0 if temperature is None else temperature,
                            **result,
                        }
                    )
                    base_scores[candidate_id] = scores
                    base_train[candidate_id] = (seen, seen_class_ids)
                    candidate_id += 1

    base_frame = pd.DataFrame(base_candidates).sort_values("ari", ascending=False)
    diffusion_rows: list[dict[str, Any]] = []
    top_ids = base_frame.head(args.diffusion_top_k)["candidate_id"].astype(int).tolist()
    requested_steps = set(args.diffusion_steps)
    for base_id in top_ids:
        initial = base_scores[base_id]
        seen, seen_class_ids = base_train[base_id]
        clamped = np.zeros((len(seen), len(seen_classes)), dtype=np.float32)
        clamped[np.arange(len(seen)), seen_class_ids] = 1.0
        base_row = base_frame.loc[base_frame["candidate_id"] == base_id].iloc[0]
        for graph_mode, adjacency in adjacencies.items():
            for alpha in args.diffusion_alphas:
                scores = initial.copy()
                for step in range(1, max(requested_steps) + 1):
                    scores = (1.0 - alpha) * initial + alpha * (adjacency @ scores)
                    scores[seen] = clamped
                    if step not in requested_steps:
                        continue
                    result = metrics(labels[unseen_validation], scores[unseen_validation])
                    diffusion_rows.append(
                        {
                            **base_row.to_dict(),
                            "graph_mode": graph_mode,
                            "diffusion_alpha": alpha,
                            "diffusion_steps": step,
                            "ari": result["ari"],
                            "ami": result["ami"],
                        }
                    )
    diffusion_frame = pd.DataFrame(diffusion_rows).sort_values("ari", ascending=False)
    best_base = base_frame.iloc[0].to_dict()
    best_diffusion = diffusion_frame.iloc[0].to_dict() if not diffusion_frame.empty else None
    summary = {
        "benchmark": benchmark,
        "selection_split": "validation",
        "test_labels_used": False,
        "stochastic_training": False,
        "best_base": best_base,
        "best_diffusion": best_diffusion,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base_frame.to_csv(args.output_dir / "base_decoders.csv", index=False)
    diffusion_frame.to_csv(args.output_dir / "diffusion_decoders.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
