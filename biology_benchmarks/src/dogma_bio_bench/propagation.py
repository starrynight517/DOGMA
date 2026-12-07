from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .graph import lazy_random_walk


def _iterate_clamped(
    adjacency: sp.csr_matrix,
    initial: np.ndarray,
    labels: np.ndarray,
    labeled_mask: np.ndarray,
    *,
    max_iter: int = 500,
    tolerance: float = 1e-8,
) -> tuple[np.ndarray, int, float]:
    transition = lazy_random_walk(adjacency)
    values = np.asarray(initial, dtype=np.float64).copy()
    labels = np.asarray(labels, dtype=np.float64)
    labeled_mask = np.asarray(labeled_mask, dtype=bool)
    values[labeled_mask] = labels[labeled_mask]
    delta = float("inf")
    for iteration in range(1, max_iter + 1):
        updated = transition @ values
        updated[labeled_mask] = labels[labeled_mask]
        delta = float(np.max(np.abs(updated - values)))
        values = updated
        if delta <= tolerance:
            break
    return values, iteration, delta


def propagate_regression(
    adjacency: sp.csr_matrix,
    targets: np.ndarray,
    labeled_mask: np.ndarray,
    *,
    max_iter: int = 500,
) -> tuple[np.ndarray, dict[str, float | int]]:
    targets = np.asarray(targets, dtype=np.float64)
    if targets.ndim == 1:
        targets = targets[:, None]
    labeled_mask = np.asarray(labeled_mask, dtype=bool)
    if not labeled_mask.any():
        raise ValueError("At least one labeled node is required")

    train = targets[labeled_mask]
    center = np.nanmean(train, axis=0)
    scale = np.nanstd(train, axis=0)
    scale[scale < 1e-8] = 1.0
    standardized = (targets - center) / scale
    initial = np.zeros_like(standardized)
    values, iterations, delta = _iterate_clamped(
        adjacency,
        initial,
        standardized,
        labeled_mask,
        max_iter=max_iter,
    )
    prediction = values * scale + center
    return prediction.squeeze(), {"iterations": iterations, "final_delta": delta}


def propagate_classification(
    adjacency: sp.csr_matrix,
    labels: np.ndarray,
    labeled_mask: np.ndarray,
    *,
    classes: np.ndarray | None = None,
    max_iter: int = 500,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]]:
    labels = np.asarray(labels, dtype=object)
    labeled_mask = np.asarray(labeled_mask, dtype=bool)
    if classes is None:
        classes = np.asarray(sorted(set(labels[labeled_mask].tolist())), dtype=object)
    if classes.size == 0:
        raise ValueError("At least one training class is required")
    class_to_index = {value: index for index, value in enumerate(classes.tolist())}
    one_hot = np.zeros((labels.size, classes.size), dtype=np.float64)
    for node in np.flatnonzero(labeled_mask):
        if labels[node] in class_to_index:
            one_hot[node, class_to_index[labels[node]]] = 1.0

    prior = one_hot[labeled_mask].mean(axis=0)
    initial = np.broadcast_to(prior, one_hot.shape).copy()
    scores, iterations, delta = _iterate_clamped(
        adjacency,
        initial,
        one_hot,
        labeled_mask,
        max_iter=max_iter,
    )
    prediction = classes[np.argmax(scores, axis=1)]
    return prediction, scores, {"iterations": iterations, "final_delta": delta}
