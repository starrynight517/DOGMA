from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.data import Data


def load_graph(path: str) -> Data:
    graph = torch.load(path, weights_only=False, map_location="cpu")
    if not isinstance(graph, Data):
        raise TypeError(f"Expected torch_geometric.data.Data, got {type(graph)!r}")
    if graph.edge_index.ndim != 2 or graph.edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, E]")
    return graph


def edge_type_names(graph: Data) -> np.ndarray:
    if not hasattr(graph, "edge_type"):
        return np.full(graph.edge_index.shape[1], "untyped", dtype=object)
    mapping = {int(key): str(value) for key, value in graph.edge_type_mapping.items()}
    return np.asarray([mapping[int(value)] for value in graph.edge_type.cpu().numpy()], dtype=object)


def adjacency(
    graph: Data,
    *,
    include_edge_types: Iterable[str] | None = None,
    query_nodes: Sequence[int] | np.ndarray | None = None,
    hide_query_ontology: bool = False,
    nodes: Sequence[int] | np.ndarray | None = None,
) -> sp.csr_matrix:
    edge_index = graph.edge_index.detach().cpu().numpy()
    names = edge_type_names(graph)
    mask = np.ones(edge_index.shape[1], dtype=bool)

    if include_edge_types is not None:
        allowed = set(include_edge_types)
        mask &= np.asarray([name in allowed for name in names], dtype=bool)

    if hide_query_ontology and query_nodes is not None:
        query_mask = np.zeros(int(graph.num_nodes), dtype=bool)
        query_mask[np.asarray(query_nodes, dtype=np.int64)] = True
        ontology = np.asarray(["ontology" in name for name in names], dtype=bool)
        incident = query_mask[edge_index[0]] | query_mask[edge_index[1]]
        mask &= ~(ontology & incident)

    selected = edge_index[:, mask]
    if nodes is None:
        n_nodes = int(graph.num_nodes)
        rows, cols = selected
    else:
        node_array = np.asarray(nodes, dtype=np.int64)
        old_to_new = np.full(int(graph.num_nodes), -1, dtype=np.int64)
        old_to_new[node_array] = np.arange(node_array.size, dtype=np.int64)
        keep = (old_to_new[selected[0]] >= 0) & (old_to_new[selected[1]] >= 0)
        rows = old_to_new[selected[0, keep]]
        cols = old_to_new[selected[1, keep]]
        n_nodes = int(node_array.size)

    matrix = sp.coo_matrix(
        (np.ones(rows.size, dtype=np.float32), (rows, cols)),
        shape=(n_nodes, n_nodes),
    ).tocsr()
    matrix.data[:] = 1.0
    matrix = matrix.maximum(matrix.T).tocsr()
    matrix.setdiag(0)
    matrix.eliminate_zeros()
    return matrix


def cosine_knn_adjacency(features: np.ndarray, k: int = 15) -> sp.csr_matrix:
    from sklearn.neighbors import NearestNeighbors

    features = np.asarray(features, dtype=np.float32)
    if features.shape[0] < 2:
        return sp.csr_matrix((features.shape[0], features.shape[0]), dtype=np.float32)
    actual_k = min(int(k), features.shape[0] - 1)
    model = NearestNeighbors(n_neighbors=actual_k + 1, metric="cosine")
    model.fit(features)
    indices = model.kneighbors(return_distance=False)[:, 1:]
    rows = np.repeat(np.arange(features.shape[0]), actual_k)
    cols = indices.reshape(-1)
    matrix = sp.coo_matrix(
        (np.ones(rows.size, dtype=np.float32), (rows, cols)),
        shape=(features.shape[0], features.shape[0]),
    ).tocsr()
    matrix = matrix.maximum(matrix.T).tocsr()
    matrix.data[:] = 1.0
    return matrix


def lazy_random_walk(adjacency_matrix: sp.csr_matrix) -> sp.csr_matrix:
    matrix = adjacency_matrix.astype(np.float64, copy=True)
    degree = np.asarray(matrix.sum(axis=1)).ravel()
    inverse = np.zeros_like(degree)
    nonzero = degree > 0
    inverse[nonzero] = 1.0 / degree[nonzero]
    transition = sp.diags(inverse) @ matrix
    return (0.5 * sp.eye(matrix.shape[0], format="csr") + 0.5 * transition).tocsr()
