"""Label-free stability helpers for downstream graph clustering."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import adjusted_rand_score


def partition_agreement_matrix(memberships: list[np.ndarray]) -> np.ndarray:
    """Return pairwise label-invariant agreement between candidate partitions."""
    if not memberships:
        raise ValueError("At least one partition is required")
    size = len(np.asarray(memberships[0]))
    if any(len(np.asarray(item)) != size for item in memberships):
        raise ValueError("All partitions must contain the same number of cells")
    agreement = np.eye(len(memberships), dtype=np.float64)
    for left in range(len(memberships)):
        for right in range(left + 1, len(memberships)):
            value = float(adjusted_rand_score(memberships[left], memberships[right]))
            agreement[left, right] = value
            agreement[right, left] = value
    return agreement


def partition_medoid(
    memberships: list[np.ndarray],
) -> tuple[np.ndarray, int, np.ndarray]:
    """Select the partition with highest mean agreement, without using labels."""
    agreement = partition_agreement_matrix(memberships)
    if len(memberships) == 1:
        scores = np.ones(1, dtype=np.float64)
    else:
        scores = (agreement.sum(axis=1) - 1.0) / (len(memberships) - 1)
    index = int(np.argmax(scores))
    return np.asarray(memberships[index], dtype=np.int64).copy(), index, scores


def aligned_partition_consensus(
    memberships: list[np.ndarray],
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    """Majority consensus after label-free alignment to the partition medoid."""
    medoid, medoid_index, scores = partition_medoid(memberships)
    reference_labels = np.unique(medoid)
    aligned = []
    for membership in memberships:
        membership = np.asarray(membership)
        mapping: dict[int, int] = {}
        for label in np.unique(membership):
            indices = membership == label
            values, counts = np.unique(medoid[indices], return_counts=True)
            mapping[int(label)] = int(values[int(np.argmax(counts))])
        aligned.append(
            np.asarray([mapping[int(label)] for label in membership], dtype=np.int64)
        )
    votes = np.stack(aligned)
    output = np.empty(len(medoid), dtype=np.int64)
    confidence = np.empty(len(medoid), dtype=np.float64)
    for cell in range(len(medoid)):
        counts = np.asarray(
            [(votes[:, cell] == label).sum() for label in reference_labels],
            dtype=np.int64,
        )
        maximum = int(counts.max())
        winners = reference_labels[counts == maximum]
        output[cell] = (
            medoid[cell] if medoid[cell] in winners else int(winners.min())
        )
        confidence[cell] = maximum / len(memberships)
    return output, medoid_index, scores, confidence
