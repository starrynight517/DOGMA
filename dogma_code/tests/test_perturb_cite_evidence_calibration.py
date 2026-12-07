from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_perturb_cite_evidence_calibration import (
    METHODS,
    _bootstrap_mean,
    _loo_signal_variance,
    _pair_fusion,
    robust_vs_cell_count_shrunk_deltas,
)


def test_pair_fusion_is_finite_and_conflict_shrinks() -> None:
    contexts = 24
    first = np.linspace(-0.5, 0.5, contexts)
    second = first + 0.02
    first[-1] = 1.0
    second[-1] = -1.0
    values = np.column_stack([first, second])
    counts = np.column_stack(
        [np.full(contexts, 100.0), np.full(contexts, 80.0)]
    )
    nt_scale = np.full(contexts, 0.05)

    result = _pair_fusion(values, counts, nt_scale)

    assert set(result.predictions) == set(METHODS)
    assert all(np.isfinite(value).all() for value in result.predictions.values())
    assert all((value > 0).all() for value in result.variances.values())
    assert result.components["conflict_z"][-1] > result.components["conflict_z"][0]
    assert abs(result.predictions["calibrated_conflict_fusion"][-1]) <= abs(
        result.predictions["robust_reliability_fusion"][-1]
    )


def test_pair_fusion_rejects_nonpositive_counts() -> None:
    values = np.ones((5, 2))
    counts = np.ones((5, 2))
    counts[0, 0] = 0
    nt_scale = np.ones(5)
    try:
        _pair_fusion(values, counts, nt_scale)
    except ValueError as error:
        assert "positive" in str(error)
    else:
        raise AssertionError("Nonpositive guide counts must be rejected")


def test_cell_count_shrunk_uses_only_count_weights_nt_noise_and_signal_prior() -> None:
    contexts = 12
    values = np.column_stack(
        [np.linspace(-0.4, 0.5, contexts), np.linspace(-0.3, 0.6, contexts)]
    )
    counts = np.column_stack(
        [np.linspace(60.0, 120.0, contexts), np.linspace(140.0, 80.0, contexts)]
    )
    nt_scale = np.linspace(0.03, 0.07, contexts)

    result = _pair_fusion(values, counts, nt_scale)

    weights = counts / counts.sum(axis=1, keepdims=True)
    count_mean = np.sum(weights * values, axis=1)
    signal_variance = _loo_signal_variance(count_mean, nt_scale)
    noise_variance = nt_scale**2 * np.sum(weights**2, axis=1)
    shrinkage = signal_variance / (signal_variance + noise_variance)
    expected_variance = (
        signal_variance * noise_variance / (signal_variance + noise_variance)
    )
    np.testing.assert_allclose(
        result.predictions["cell_count_shrunk"], shrinkage * count_mean
    )
    np.testing.assert_allclose(
        result.variances["cell_count_shrunk"], expected_variance
    )
    np.testing.assert_allclose(
        result.components["cell_count_noise_variance"], noise_variance
    )
    assert np.all(np.abs(result.predictions["cell_count_shrunk"]) <= np.abs(count_mean))


def test_target_bootstrap_is_deterministic() -> None:
    values = np.asarray([0.1, 0.2, 0.4, 0.8])
    first = _bootstrap_mean(values, 200, 42)
    second = _bootstrap_mean(values, 200, 42)
    assert first == second
    assert first["mean"] == np.mean(values)


def test_shrinkage_control_contrast_includes_interval_width() -> None:
    records = []
    for target_index in range(6):
        for method, offset, width in [
            ("cell_count_shrunk", 0.0, 0.08),
            ("robust_reliability_fusion", 0.01, 0.18),
        ]:
            records.append(
                {
                    "method": method,
                    "target": f"target_{target_index}",
                    "effect_rho": 0.4 + offset,
                    "mae": 0.05 - offset,
                    "large_effect_direction_accuracy": 0.9,
                    "interval_coverage": 0.6 + 10 * offset,
                    "interval_mean_width": width,
                }
            )
    result = robust_vs_cell_count_shrunk_deltas(
        pd.DataFrame(records), 0.9, 200, 42
    )

    assert result["mae_improvement"]["mean"] > 0
    assert np.isclose(result["interval_width_increase"]["mean"], 0.1)
