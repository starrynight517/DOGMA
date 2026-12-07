"""Deterministic split helpers for standard, zero-shot, and donor-held-out tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .schema import SplitDefinition


def paper_stratified_split(labels: np.ndarray, seed: int) -> SplitDefinition:
    """Create per-class train/validation/test partitions near a 50/20/30 ratio."""

    labels = labels.astype(str)
    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    validation_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    for label in sorted(np.unique(labels)):
        class_indices = np.flatnonzero(labels == label)
        class_indices = class_indices[rng.permutation(len(class_indices))]
        count = len(class_indices)
        # Keep tiny classes usable while avoiding empty training partitions.
        if count == 1:
            n_validation, n_test = 0, 0
        elif count == 2:
            n_validation, n_test = 0, 1
        else:
            n_validation = max(1, int(round(0.20 * count)))
            n_test = max(1, int(round(0.30 * count)))
            if n_validation + n_test >= count:
                n_validation = 1
                n_test = 1
        validation_parts.append(class_indices[:n_validation])
        test_parts.append(class_indices[n_validation : n_validation + n_test])
        train_parts.append(class_indices[n_validation + n_test :])
    train = np.concatenate(train_parts)
    validation = np.concatenate(validation_parts)
    test = np.concatenate(test_parts)
    return SplitDefinition(
        seed=seed,
        train_indices=np.sort(train),
        validation_indices=np.sort(validation),
        test_indices=np.sort(test),
    )


def zero_shot_class_split(
    labels: np.ndarray,
    seed: int,
    seen_ratio: float,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Partition entire classes into seen and unseen groups."""

    counts = pd.Series(labels.astype(str)).value_counts()
    classes = np.asarray(sorted(counts.index.tolist()), dtype=object)
    if len(classes) < 3:
        raise ValueError("Strict zero-shot evaluation requires at least three classes")
    rng = np.random.default_rng(seed)
    shuffled = classes[rng.permutation(len(classes))]
    n_seen = int(round(len(classes) * seen_ratio))
    n_seen = min(max(2, n_seen), len(classes) - 1)
    seen = tuple(sorted(str(value) for value in shuffled[:n_seen]))
    unseen = tuple(sorted(str(value) for value in shuffled[n_seen:]))
    return seen, unseen


def reference_visibility(
    labels: np.ndarray,
    *,
    seed: int,
    seen_classes: tuple[str, ...],
    reference_ratio: float,
) -> np.ndarray:
    """Mark a sampled reference subset from seen classes as visible."""

    labels = labels.astype(str)
    visible = np.zeros(len(labels), dtype=bool)
    rng = np.random.default_rng(seed)
    for label in seen_classes:
        candidates = np.flatnonzero(labels == label)
        if candidates.size == 0:
            continue
        count = max(1, int(round(reference_ratio * candidates.size)))
        selected = rng.choice(candidates, size=min(count, candidates.size), replace=False)
        visible[selected] = True
    return visible


def nested_stratified_subset(
    indices: np.ndarray,
    labels: np.ndarray,
    *,
    ratio: float,
    seed: int,
) -> np.ndarray:
    """Return a deterministic class-stratified prefix for nested ratio audits."""

    if not 0 < ratio <= 1:
        raise ValueError("ratio must be in (0, 1]")
    indices = np.asarray(indices, dtype=np.int64)
    labels = np.asarray(labels).astype(str)
    if indices.size == 0:
        return indices.copy()
    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    for label in sorted(np.unique(labels[indices])):
        class_indices = np.sort(indices[labels[indices] == label])
        ordered = class_indices[rng.permutation(len(class_indices))]
        count = len(class_indices) if ratio == 1 else max(
            1, int(round(ratio * len(class_indices)))
        )
        selected.append(ordered[:count])
    return np.sort(np.concatenate(selected)).astype(np.int64, copy=False)


def donor_held_out_split(labels: np.ndarray, donors: np.ndarray, seed: int) -> SplitDefinition:
    """Split by donor so no donor appears in more than one partition."""

    indices = np.arange(len(labels), dtype=np.int64)
    outer = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    train_val_pos, test_pos = next(outer.split(indices, labels, donors))
    train_val = indices[train_val_pos]
    test = indices[test_pos]
    inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + 991)
    train_pos, val_pos = next(
        inner.split(train_val, labels[train_val], donors[train_val])
    )
    return SplitDefinition(
        seed=seed,
        train_indices=np.sort(train_val[train_pos]),
        validation_indices=np.sort(train_val[val_pos]),
        test_indices=np.sort(test),
        protocol="donor_held_out_56_19_25",
    )
