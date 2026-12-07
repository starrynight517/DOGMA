import numpy as np
import pandas as pd

from dogma_bio_bench.post_transcriptional import _cognate_predictions
from dogma_bio_bench.minimal_panel import (
    _donor_oof_residuals,
    _select_residual_panel,
)
from dogma_bio_bench.lineage_fate import _lineage_proportions
from dogma_bio_bench.protein_effect_discovery import (
    _control_assignments,
    _disjoint_control_masks,
    _rank_method,
)
from dogma_bio_bench.protein_transfer import _safe_nanmean, _strata_labels
from dogma_bio_bench.virtual_flow import _gmm_gate, _quadrant_labels


def test_safe_nanmean_handles_all_missing_values():
    assert np.isnan(_safe_nanmean([float("nan")]))
    assert _safe_nanmean([1.0, float("nan"), 3.0]) == 2.0


def test_cognate_prediction_uses_matching_transcript_only():
    train_x = np.asarray([[0.0, 2.0], [1.0, 1.0], [2.0, 0.0], [3.0, -1.0]])
    train_y = np.column_stack([2.0 * train_x[:, 0] + 1.0, -3.0 * train_x[:, 1] + 2.0])
    query_x = np.asarray([[4.0, -2.0], [5.0, -3.0]])
    prediction = _cognate_predictions(train_x, query_x, train_y, alpha=1e-10)
    expected = np.column_stack([2.0 * query_x[:, 0] + 1.0, -3.0 * query_x[:, 1] + 2.0])
    np.testing.assert_allclose(prediction, expected, atol=1e-8)


def test_control_assignment_uses_disjoint_b6_donors_when_available():
    donors = np.asarray(["B6_r1", "B6_r2", "Q_r1", "Q_r2", "B6_r3", "R_r1"])
    genotypes = np.asarray(["B6", "B6", "Q", "Q", "B6", "R"])
    experiments = np.asarray(["E1", "E1", "E1", "E1", "E2", "E2"])
    assignments = _control_assignments(donors, genotypes, experiments)
    assert assignments["Q_r1"] == ("B6_r1",)
    assert assignments["Q_r2"] == ("B6_r2",)
    assert assignments["R_r1"] == ("B6_r3",)


def test_control_cell_splits_are_disjoint_and_stratified():
    donors = np.asarray(["B6_r1"] * 8 + ["Q_r1", "Q_r2"])
    genotypes = np.asarray(["B6"] * 8 + ["Q", "Q"])
    experiments = np.asarray(["E"] * 10)
    strata = np.asarray(["A"] * 4 + ["B"] * 4 + ["A", "B"])
    masks, _ = _disjoint_control_masks(donors, genotypes, experiments, strata, seed=42)
    assert not np.any(masks["Q_r1"] & masks["Q_r2"])
    assert masks["Q_r1"].sum() == 4
    assert masks["Q_r2"].sum() == 4
    assert set(strata[masks["Q_r1"]]) == {"A", "B"}
    assert set(strata[masks["Q_r2"]]) == {"A", "B"}


def test_rna_kmeans_strata_are_deterministic():
    obs = pd.DataFrame({"known": ["a", "b", "c", "d"]})
    features = np.asarray([[0.0], [0.1], [10.0], [10.1]])
    first = _strata_labels(obs, features, "rna_kmeans_2", seed=7)
    second = _strata_labels(obs, features, "rna_kmeans_2", seed=7)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(_strata_labels(obs, features, "known", seed=7), obs.known)


def test_rank_method_requires_two_replicates_and_correct_direction():
    rows = []
    for donor, truth, prediction in (
        ("G_r1", [1.0, -1.2, 0.1], [0.9, -0.8, 2.0]),
        ("G_r2", [1.1, -1.0, -0.1], [1.0, -0.9, 2.1]),
    ):
        for protein, true_effect, predicted_effect in zip(
            ["P1", "P2", "P3"], truth, prediction, strict=True
        ):
            rows.append(
                {
                    "genotype": "G",
                    "held_out_donor": donor,
                    "cell_type": "T",
                    "protein": protein,
                    "independent_true_effect": true_effect,
                    "predicted_effect": predicted_effect,
                }
            )
    metrics, ranking = _rank_method(pd.DataFrame(rows), top_k=2, min_abs_effect=0.5)
    assert metrics["n_true_replicated_strong"] == 2
    assert metrics["top_k_replicated_strong_precision"] == 0.5
    assert not bool(ranking.loc[ranking.protein == "P3", "true_replicated_strong"].item())


def test_virtual_flow_gate_is_fit_between_separated_modes():
    values = np.concatenate(
        [np.linspace(-0.2, 0.2, 40), np.linspace(2.8, 3.2, 40)]
    )
    gate = _gmm_gate(values, seed=7)
    assert 0.2 < gate["threshold"] < 2.8
    assert gate["separation"] > 10.0


def test_virtual_flow_quadrants_preserve_marker_direction():
    labels = _quadrant_labels(
        np.asarray([False, True, False, True]),
        np.asarray([False, False, True, True]),
    )
    np.testing.assert_array_equal(
        labels,
        ["both_low", "first_high", "second_high", "both_high"],
    )


def test_minimal_panel_residuals_are_donor_out_of_fold():
    features = np.arange(12, dtype=float).reshape(-1, 1)
    targets = np.column_stack([features[:, 0], features[:, 0] ** 2])
    donors = np.asarray(["a"] * 4 + ["b"] * 4 + ["c"] * 4)
    residuals = _donor_oof_residuals(features, targets, donors, alpha=1.0)
    assert residuals.shape == targets.shape
    assert np.isfinite(residuals).all()
    assert not np.allclose(residuals, 0.0)


def test_minimal_panel_greedy_selects_independent_residual_axes():
    first = np.asarray([0.0, 1.0, 2.0, 3.0])
    second = np.asarray([0.0, 0.0, 1.0, 1.0])
    residuals = np.column_stack([10.0 * first, first, 5.0 * second])
    selected = _select_residual_panel(residuals, panel_size=2)
    assert set(selected.tolist()) == {0, 2}


def test_lineage_proportions_form_four_exclusive_states():
    proportions = _lineage_proportions(
        np.asarray([False, True, False, True]),
        np.asarray([False, False, True, True]),
    )
    assert set(proportions) == {
        "double_negative",
        "CD4_single_positive",
        "CD8_single_positive",
        "double_positive",
    }
    assert all(value == 0.25 for value in proportions.values())
