from __future__ import annotations

import numpy as np
import pytest

from run_graph2_main_consumer_foundation_concat import (
    EXPECTED_PARAMS,
    bijective_alignment_order,
    paired_summary,
    train_only_standardize,
    validate_locked_selection,
)


def test_key_only_alignment_requires_a_bijection_and_reorders() -> None:
    artifact = [("d0", "a"), ("d1", "b"), ("d0", "c")]
    source = [("d0", "c"), ("d0", "a"), ("d1", "b")]
    np.testing.assert_array_equal(
        bijective_alignment_order(artifact, source, source_name="test"),
        np.asarray([1, 2, 0]),
    )
    with pytest.raises(ValueError, match="Duplicate stable cell keys"):
        bijective_alignment_order(artifact, source[:2] + [source[0]], source_name="test")
    with pytest.raises(ValueError, match="Non-bijective"):
        bijective_alignment_order(artifact, source[:2] + [("d9", "x")], source_name="test")


def test_foundation_standardization_is_fit_on_train_only() -> None:
    features = np.asarray([[1.0, 10.0], [3.0, 14.0], [1000.0, -900.0]], dtype=np.float32)
    observed, audit = train_only_standardize(features, np.asarray([0, 1]))
    np.testing.assert_allclose(observed[:2], [[-1.0, -1.0], [1.0, 1.0]])
    assert audit["fit_cells"] == 2
    assert audit["max_abs_train_mean"] == pytest.approx(0.0)


def test_selection_lock_and_paired_reporting() -> None:
    selection = {
        "benchmark": "graph2",
        "selection_split": "validation",
        "test_labels_used": False,
        "node_feature_space": "pca100_go200",
        "foundation_embeddings_loaded": False,
        "best_params": dict(EXPECTED_PARAMS),
    }
    assert all(validate_locked_selection(selection).values())
    selection["best_params"]["local_k"] = 15
    with pytest.raises(ValueError, match="params_exact"):
        validate_locked_selection(selection)

    summary = paired_summary(np.asarray([0.01, 0.02, -0.01, 0.0]))
    assert summary["wins"] == 2
    assert summary["ties"] == 1
    assert summary["losses"] == 1
    assert len(summary["normal_ci95"]) == 2
