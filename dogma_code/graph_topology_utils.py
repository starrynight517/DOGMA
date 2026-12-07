"""Shared within-domain neighbor graph utilities for DOGMA evaluation scripts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from dogma.downstream.evaluation import GraphInputs
from dogma.downstream.pyg_export import message_passing_edges
from dogma.freeze.artifact import FrozenTransportGraph

METHODS = ("knn", "mnn")


def topology_features(artifact: FrozenTransportGraph) -> np.ndarray:
    features = np.stack(artifact.nodes["latent_mean"].map(np.asarray)).astype(np.float32)
    feature_slices = artifact.manifest.get("node_features", {}).get("feature_slices", {})
    pca_slice = feature_slices.get("pca", [0, min(100, features.shape[1])])
    start, stop = map(int, pca_slice)
    if not 0 <= start < stop <= features.shape[1]:
        raise ValueError(f"Invalid PCA feature slice: {pca_slice}")
    return normalize(features[:, start:stop], norm="l2").astype(np.float32)


def neighbor_frame(
    artifact: FrozenTransportGraph,
    features: np.ndarray,
    method: str,
    k: int,
) -> pd.DataFrame:
    if method not in METHODS:
        raise ValueError(method)
    rows: list[tuple[int, int]] = []
    domains = artifact.nodes["domain"].astype(str).to_numpy()
    for domain in sorted(np.unique(domains).tolist()):
        global_indices = np.flatnonzero(domains == domain)
        if len(global_indices) <= 1:
            continue
        resolved_k = min(int(k), len(global_indices) - 1)
        model = NearestNeighbors(
            n_neighbors=resolved_k + 1,
            metric="cosine",
            algorithm="brute",
            n_jobs=-1,
        )
        local_neighbors = model.fit(features[global_indices]).kneighbors(
            features[global_indices], return_distance=False
        )[:, 1:]
        neighbor_sets = [set(row.tolist()) for row in local_neighbors]
        for local_src, neighbors in enumerate(local_neighbors):
            for local_dst in neighbors:
                if method == "mnn" and local_src not in neighbor_sets[int(local_dst)]:
                    continue
                rows.append(
                    (int(global_indices[local_src]), int(global_indices[int(local_dst)]))
                )
    frame = pd.DataFrame(rows, columns=["src", "dst"])
    if frame.empty:
        raise ValueError(f"No {method} edges were constructed for k={k}")
    degrees = frame.groupby("src", observed=True)["dst"].transform("size").to_numpy(dtype=float)
    frame["transition_prob_mean"] = np.reciprocal(degrees).astype(np.float32)
    return frame


def graph_inputs(
    frame: pd.DataFrame,
    n_nodes: int,
    device: torch.device,
    name: str,
) -> GraphInputs:
    edge_index, edge_weight = message_passing_edges(frame, n_nodes, symmetrize=True)
    return GraphInputs(
        name=name,
        edge_index=torch.as_tensor(edge_index, dtype=torch.long, device=device),
        edge_weight=torch.as_tensor(edge_weight, dtype=torch.float32, device=device),
    )
