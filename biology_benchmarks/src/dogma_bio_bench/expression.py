from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors


def _symbol_index(symbols: np.ndarray) -> dict[str, int]:
    result: dict[str, int] = {}
    for index, value in enumerate(symbols):
        symbol = str(value).strip().upper()
        if symbol and symbol not in {"NAN", "NONE"}:
            result.setdefault(symbol, index)
    return result


def _normalize_log1p(matrix: sp.spmatrix) -> sp.csr_matrix:
    result = matrix.tocsr().astype(np.float32, copy=True)
    totals = np.asarray(result.sum(axis=1)).ravel()
    scale = np.zeros_like(totals, dtype=np.float32)
    nonzero = totals > 0
    scale[nonzero] = 1.0e4 / totals[nonzero]
    result = sp.diags(scale) @ result
    result.data = np.log1p(result.data)
    return result.tocsr()


def _column_variance(matrix: sp.csr_matrix) -> np.ndarray:
    mean = np.asarray(matrix.mean(axis=0)).ravel()
    second = np.asarray(matrix.power(2).mean(axis=0)).ravel()
    return np.maximum(second - mean * mean, 0.0)


def load_expression(path: Path) -> dict[str, object]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    required = {"X_raw", "gene_symbols", "cell_metadata", "species"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"Expression PKL is missing {sorted(missing)}: {path}")
    return payload


def bridge_knn_predict(
    reference_payload: dict[str, object],
    query_payload: dict[str, object],
    reference_labels: np.ndarray,
    *,
    max_genes: int = 4000,
    k: int = 20,
) -> tuple[np.ndarray, dict[str, int]]:
    ref, query, diagnostics = bridge_expression_features(
        reference_payload,
        query_payload,
        max_genes=max_genes,
    )
    predictions = weighted_knn_predict(ref, query, reference_labels, k=k)
    return predictions, {**diagnostics, "k": min(k, ref.shape[0])}


def bridge_expression_features(
    reference_payload: dict[str, object],
    query_payload: dict[str, object],
    *,
    max_genes: int = 4000,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    ref_index = _symbol_index(np.asarray(reference_payload["gene_symbols"]))
    query_index = _symbol_index(np.asarray(query_payload["gene_symbols"]))
    shared = sorted(set(ref_index) & set(query_index))
    if len(shared) < 100:
        raise ValueError(f"Only {len(shared)} shared gene symbols")

    ref_cols = np.asarray([ref_index[symbol] for symbol in shared], dtype=np.int64)
    query_cols = np.asarray([query_index[symbol] for symbol in shared], dtype=np.int64)
    ref_sparse = _normalize_log1p(reference_payload["X_raw"][:, ref_cols])
    query_sparse = _normalize_log1p(query_payload["X_raw"][:, query_cols])
    variance = _column_variance(ref_sparse) + _column_variance(query_sparse)
    keep = np.argsort(variance)[-min(max_genes, variance.size) :]
    ref = ref_sparse[:, keep].toarray().astype(np.float32, copy=False)
    query = query_sparse[:, keep].toarray().astype(np.float32, copy=False)
    for matrix in (ref, query):
        matrix -= matrix.mean(axis=0, keepdims=True)
        scale = matrix.std(axis=0, keepdims=True)
        scale[scale < 1e-6] = 1.0
        matrix /= scale

    return ref, query, {"shared_genes": len(shared), "genes_used": int(keep.size)}


def weighted_knn_predict(
    reference: np.ndarray,
    query: np.ndarray,
    reference_labels: np.ndarray,
    *,
    k: int = 20,
) -> np.ndarray:
    reference = np.asarray(reference, dtype=np.float32)
    query = np.asarray(query, dtype=np.float32)
    reference_labels = np.asarray(reference_labels, dtype=object)
    if reference.shape[0] != reference_labels.size:
        raise ValueError("Reference feature and label counts differ")
    if reference.shape[0] == 0:
        raise ValueError("At least one labeled reference cell is required")
    actual_k = min(k, reference.shape[0])
    model = NearestNeighbors(n_neighbors=actual_k, metric="cosine")
    model.fit(reference)
    distances, indices = model.kneighbors(query)
    similarities = np.maximum(1.0 - distances, 0.0) + 1e-6
    predictions: list[object] = []
    for neighbor_indices, weights in zip(indices, similarities):
        totals: dict[object, float] = {}
        for node, weight in zip(neighbor_indices, weights):
            label = reference_labels[node]
            totals[label] = totals.get(label, 0.0) + float(weight)
        predictions.append(max(totals, key=totals.get))
    return np.asarray(predictions, dtype=object)
