"""Convert DOGMA edge tables into PyTorch Geometric graph representations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from torch_geometric.data import HeteroData


def build_heterodata(
    features: np.ndarray,
    edges: pd.DataFrame,
    conditions: pd.DataFrame,
) -> HeteroData:
    """Build a typed cell graph while retaining posterior and flux attributes."""
    graph = HeteroData()
    graph["cell"].x = torch.as_tensor(features, dtype=torch.float32)
    condition_lookup = dict(
        zip(conditions["condition"].astype(str), conditions["condition_id"].astype(int))
    )
    for relation_type, frame in edges.groupby("relation_type", sort=True):
        relation = graph[("cell", str(relation_type), "cell")]
        relation.edge_index = torch.as_tensor(
            frame[["src", "dst"]].to_numpy().T, dtype=torch.long
        )
        relation.edge_prob = torch.as_tensor(
            frame["transition_prob_mean"].to_numpy(), dtype=torch.float32
        )
        relation.edge_interval = torch.as_tensor(
            frame[["transition_prob_q05", "transition_prob_q95"]].to_numpy(),
            dtype=torch.float32,
        )
        relation.mass_flux = torch.as_tensor(
            frame["mass_flux_mean"].to_numpy(), dtype=torch.float32
        )
        relation.condition_id = torch.as_tensor(
            [condition_lookup[str(value)] for value in frame["condition"]],
            dtype=torch.long,
        )
    return graph


def message_passing_edges(
    edges: pd.DataFrame,
    n_nodes: int,
    *,
    symmetrize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return coalesced edge indices and weights for homogeneous GNN layers."""
    matrix = sparse.coo_matrix(
        (
            edges["transition_prob_mean"].to_numpy(dtype=np.float64),
            (edges["src"].to_numpy(dtype=int), edges["dst"].to_numpy(dtype=int)),
        ),
        shape=(n_nodes, n_nodes),
    ).tocsr()
    if symmetrize:
        matrix = matrix.maximum(matrix.T)
    matrix.setdiag(0.0)
    matrix.eliminate_zeros()
    coo = matrix.tocoo()
    edge_index = np.vstack((coo.row, coo.col)).astype(np.int64)
    return edge_index, coo.data.astype(np.float32)
