from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from run_gse156476_perturb_open_set import (
    METHODS,
    _balanced_weights,
    _neighbor_jaccard,
    _validate_framework_semantics,
    calibrate_methods,
    evaluate_method,
)


def test_vectorized_signed_logit_matches_idea5_core() -> None:
    _validate_framework_semantics()


def test_neighbor_jaccard_is_row_aligned() -> None:
    left = np.array([[0, 1, 2], [2, 3, 4]])
    right = np.array([[1, 2, 3], [2, 3, 4]])
    observed = _neighbor_jaccard(left, right)
    assert np.allclose(observed, [0.5, 1.0])


def test_inner_weights_balance_known_and_unknown_per_target_block() -> None:
    frame = pd.DataFrame(
        {
            "inner_unknown": ["A"] * 5 + ["B"] * 6,
            "is_unknown": [True, True, False, False, False]
            + [True, True, True, False, False, False],
        }
    )
    weights = _balanced_weights(frame)
    weighted = frame.assign(weight=weights).groupby(
        ["inner_unknown", "is_unknown"]
    ).weight.sum()
    assert np.allclose(weighted.to_numpy(), 0.25)
    assert np.isclose(weights.sum(), 1.0)


def test_calibrated_methods_are_finite_and_use_all_frozen_methods() -> None:
    rng = np.random.default_rng(42)
    rows = []
    for inner in ("A", "B", "C"):
        for is_unknown in (False, True):
            for _ in range(20):
                direction = -1.0 if is_unknown else 1.0
                rows.append(
                    {
                        "inner_unknown": inner,
                        "is_unknown": is_unknown,
                        "peak_similarity": direction + rng.normal(scale=0.2),
                        "motif_support": direction + rng.normal(scale=0.2),
                        "view_jaccard": direction + rng.normal(scale=0.2),
                        "mahalanobis_distance": -direction + rng.normal(scale=0.2),
                        "energy": direction + rng.normal(scale=0.2),
                        "max_softmax": direction + rng.normal(scale=0.2),
                    }
                )
    calibration = pd.DataFrame(rows)
    test = calibration.iloc[:15].drop(columns=["inner_unknown", "is_unknown"])
    calibration_scores, test_scores, diagnostics = calibrate_methods(calibration, test)
    assert set(calibration_scores) == set(METHODS)
    assert set(test_scores) == set(METHODS)
    assert len(diagnostics) == 3
    assert all(np.isfinite(values).all() for values in test_scores.values())


def test_threshold_uses_calibration_known_scores_only() -> None:
    calibration_score = np.array([0.1, 0.2, 0.8, 0.9])
    calibration_unknown = np.array([True, True, False, False])
    test_score = np.array([0.05, 0.85, 0.95, 0.10])
    test_unknown = np.array([True, False, False, True])
    metrics, reject, threshold = evaluate_method(
        "toy",
        calibration_score,
        calibration_unknown,
        test_score,
        test_unknown,
        np.array([2.0, 1.0, 0.5, 3.0]),
        np.array([2.0, 0.5, 0.2, 2.5]),
    )
    assert np.isclose(threshold, 0.81)
    assert reject.tolist() == [True, False, False, True]
    assert metrics["known_retention"] == 1.0
    assert metrics["unknown_recall"] == 1.0
