from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aggregate_pca100_multimask_robustness import (
    METADATA_TASKS,
    MODEL_SEEDS,
    _benjamini_hochberg,
    _hierarchical_bootstrap,
    _mask_level_tests,
    _metadata_average,
)


def _bootstrap_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "mask_seed": mask,
                "seed": seed,
                "value": 0.8,
                "delta": -0.1,
                "retention": 0.9,
            }
            for mask in (2401, 3401, 4401, 5401, 6401)
            for seed in MODEL_SEEDS
        ]
    )


def test_hierarchical_bootstrap_preserves_constant_statistics() -> None:
    result = _hierarchical_bootstrap(
        _bootstrap_frame(), repeats=257, seed=42
    )

    assert result["value_ci95_low"] == pytest.approx(0.8)
    assert result["value_ci95_high"] == pytest.approx(0.8)
    assert result["delta_ci95_low"] == pytest.approx(-0.1)
    assert result["delta_ci95_high"] == pytest.approx(-0.1)
    assert result["retention_ci95_low"] == pytest.approx(0.9)
    assert result["retention_ci95_high"] == pytest.approx(0.9)


def test_hierarchical_bootstrap_rejects_missing_model_seed() -> None:
    frame = _bootstrap_frame()
    frame = frame.loc[
        ~(
            frame["mask_seed"].eq(2401)
            & frame["seed"].eq(max(MODEL_SEEDS))
        )
    ]

    with pytest.raises(ValueError, match="Unbalanced model seeds"):
        _hierarchical_bootstrap(frame, repeats=10, seed=42)


def test_hierarchical_bootstrap_interval_contains_observed_mean() -> None:
    frame = _bootstrap_frame()
    frame["value"] += np.tile(np.linspace(-0.05, 0.05, len(MODEL_SEEDS)), 5)
    result = _hierarchical_bootstrap(frame, repeats=2_000, seed=42)

    assert result["value_ci95_low"] < frame["value"].mean()
    assert result["value_ci95_high"] > frame["value"].mean()


def test_metadata_average_uses_each_graphs_locked_metric() -> None:
    rows = []
    for benchmark, metric in (("graph1", "macro_f1"), ("graph2", "accuracy")):
        for task in METADATA_TASKS:
            rows.append(
                {
                    "mask_seed": 2401,
                    "benchmark": benchmark,
                    "condition_id": "full",
                    "track": "baseline",
                    "target": "none",
                    "mode": "baseline",
                    "level": 0.0,
                    "seed": 42,
                    "task": task,
                    "selection_metric": metric,
                    "accuracy": 0.8,
                    "macro_f1": 0.3,
                }
            )

    result = _metadata_average(pd.DataFrame(rows)).set_index("benchmark")

    assert result.loc["graph1", "selection_metric"] == "macro_f1"
    assert result.loc["graph1", "metadata_score"] == pytest.approx(0.3)
    assert result.loc["graph2", "selection_metric"] == "accuracy"
    assert result.loc["graph2", "metadata_score"] == pytest.approx(0.8)


def test_six_consistent_masks_reach_exact_two_sided_threshold() -> None:
    result = _mask_level_tests(
        pd.Series([-0.01, -0.02, -0.03, -0.04, -0.05, -0.06])
    )

    assert result["mask_wilcoxon_p"] == pytest.approx(0.03125)
    assert result["mask_sign_p"] == pytest.approx(0.03125)


def test_benjamini_hochberg_is_monotone_in_rank() -> None:
    p_values = pd.Series([0.04, 0.001, 0.03, 0.8])
    adjusted = _benjamini_hochberg(p_values)

    assert np.allclose(adjusted, [0.0533333333, 0.004, 0.0533333333, 0.8])
