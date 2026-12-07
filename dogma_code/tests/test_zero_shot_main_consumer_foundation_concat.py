from __future__ import annotations

import numpy as np
import pytest

from run_zero_shot_main_consumer_foundation_concat import (
    balanced_base_concat,
    paired_bootstrap_ari,
    standardize_l2_by_domain,
    validate_selection,
)


def test_domain_standardization_uses_only_reference_cells() -> None:
    values = np.asarray(
        [
            [1.0, 2.0],
            [3.0, 6.0],
            [1000.0, -900.0],
            [10.0, 4.0],
            [14.0, 8.0],
            [-700.0, 1200.0],
        ],
        dtype=np.float32,
    )
    domains = np.asarray(["a", "a", "a", "b", "b", "b"])
    transformed, audit = standardize_l2_by_domain(
        values, domains, np.asarray([0, 1, 3, 4])
    )
    np.testing.assert_allclose(np.linalg.norm(transformed, axis=1), 1.0)
    assert audit["domains"]["a"]["reference_cells"] == 2
    assert audit["domains"]["b"]["reference_cells"] == 2
    assert audit["domains"]["a"]["max_abs_pre_l2_train_mean"] == pytest.approx(0.0)


def test_balanced_concat_gives_equal_unit_block_contribution() -> None:
    parts = [
        np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
        np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
    ]
    observed = balanced_base_concat(parts)
    np.testing.assert_allclose(np.linalg.norm(observed, axis=1), 1.0)
    expected_block_norm = 1.0 / np.sqrt(3.0)
    for start in (0, 2, 4):
        np.testing.assert_allclose(
            np.linalg.norm(observed[:, start : start + 2], axis=1),
            expected_block_norm,
        )


def test_paired_bootstrap_reuses_indices_and_lock_validation() -> None:
    truth = np.asarray(["a", "a", "b", "b", "c", "c"])
    control = np.asarray([0, 0, 1, 1, 2, 2])
    samples = paired_bootstrap_ari(
        truth,
        control,
        control.copy(),
        truth,
        n_bootstrap=25,
        rng=np.random.default_rng(7),
    )
    np.testing.assert_array_equal(samples["candidate_minus_control"], 0.0)

    selection = {
        "benchmark": "graph1",
        "task": "zero_shot",
        "selection_split": "validation",
        "test_labels_used": False,
        "foundation_embeddings_loaded": False,
        "training_scope": "paper_train",
        "objective_metric": "ari",
    }
    validate_selection(selection, "graph1")
    selection["test_labels_used"] = True
    with pytest.raises(ValueError, match="test_labels_unused"):
        validate_selection(selection, "graph1")
