import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from run_reference_calibrated_open_set import (
    EXPECTED_PROTOCOL_SHA256,
    NeighborBlock,
    _calibrated_scores,
    _controlled_inference,
    _metric_values,
    _temperature,
    _tie_averaged_aurc,
    _validate_natural_endpoint_inventory,
    _validate_source_natural_features,
    _weighted_percentile,
)


def test_open_set_protocol_is_pinned_and_frozen() -> None:
    root = Path(__file__).resolve().parents[2]
    path = root / "protocols" / "open_set_abstention_gse229169_v1.json"
    protocol = __import__("json").loads(path.read_text(encoding="utf-8"))
    assert protocol["status"] == "frozen_before_open_set_scores"
    assert protocol["reference_only_calibration"]["no_query_calibration"] is True
    assert len(protocol["controlled_open_set_endpoint"]["holdout_families"]) == 12


def test_weighted_percentile_gives_each_reference_donor_equal_mass() -> None:
    reference = np.asarray([0.0, 1.0, 2.0, 10.0])
    donors = np.asarray(["large", "large", "large", "small"])
    observed = _weighted_percentile(np.asarray([2.0, 10.0]), reference, donors)
    assert np.allclose(observed, [0.5, 1.0])


def test_threshold_is_derived_only_from_calibration_block() -> None:
    target_family = np.asarray(["A", "A", "B", "B"])
    calibration = NeighborBlock(
        source_indices=np.asarray([0, 1]),
        source_donors=np.asarray(["d1", "d2"]),
        destination_indices=np.asarray([[0, 0, 0, 0, 0, 0, 0, 0],
                                        [2, 2, 2, 2, 2, 2, 2, 2]]),
        similarities=np.asarray([[0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2],
                                 [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]]),
    )
    first_query = NeighborBlock(
        source_indices=np.asarray([0]),
        source_donors=np.asarray([], dtype=str),
        destination_indices=np.asarray([[0, 0, 0, 0, 0, 0, 0, 0]]),
        similarities=np.asarray([[0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]]),
    )
    shifted_query = NeighborBlock(
        source_indices=np.asarray([0]),
        source_donors=np.asarray([], dtype=str),
        destination_indices=first_query.destination_indices,
        similarities=first_query.similarities - 100.0,
    )
    _, _, first_threshold, _ = _calibrated_scores(
        first_query, calibration, target_family
    )
    _, _, shifted_threshold, _ = _calibrated_scores(
        shifted_query, calibration, target_family
    )
    assert first_threshold == shifted_threshold


def test_all_frozen_score_sensitivities_are_calibrated_reference_only() -> None:
    target_family = np.asarray(["A", "A", "B", "B"])
    calibration = NeighborBlock(
        source_indices=np.asarray([0, 1]),
        source_donors=np.asarray(["d1", "d2"]),
        destination_indices=np.asarray(
            [
                [0, 0, 0, 0, 0, 0, 0, 0],
                [2, 2, 2, 2, 2, 2, 2, 2],
            ]
        ),
        similarities=np.asarray(
            [
                [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2],
                [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
            ]
        ),
    )
    query = NeighborBlock(
        source_indices=np.asarray([0]),
        source_donors=np.asarray([], dtype=str),
        destination_indices=np.asarray([[0, 0, 0, 0, 0, 0, 0, 0]]),
        similarities=np.asarray([[0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]]),
    )
    calibration_scores, query_scores, _, _ = _calibrated_scores(
        query, calibration, target_family
    )
    for column in ("accepted", "accepted_distance", "accepted_family"):
        assert calibration_scores[column].dtype == bool
        assert query_scores[column].dtype == bool


def test_open_set_metrics_reward_rejection_and_preserve_known_accuracy() -> None:
    confidence = np.asarray([0.9, 0.8, 0.2, 0.1])
    accepted = confidence >= 0.5
    predicted = np.asarray(["A", "B", "A", "B"])
    truth = np.asarray(["A", "B", "", ""])
    unknown = truth == ""
    values = _metric_values(confidence, accepted, predicted, truth, unknown)
    assert values["auroc"] == 1.0
    assert values["unknown_rejection"] == 1.0
    assert values["known_coverage"] == 1.0
    assert values["accepted_known_accuracy"] == 1.0
    assert values["open_set_selective_risk"] == 0.0


def test_aurc_is_invariant_to_order_inside_confidence_ties() -> None:
    confidence = np.asarray([0.8, 0.8, 0.2, 0.2])
    errors = np.asarray([False, True, False, True])
    permuted = np.asarray([1, 0, 3, 2])
    first = _tie_averaged_aurc(confidence, errors)
    second = _tie_averaged_aurc(confidence[permuted], errors[permuted])
    assert first == second


def test_natural_endpoint_inventory_must_match_frozen_subclass_counts() -> None:
    protocol = {
        "natural_unmatched_endpoint": {
            "known_cells": 2,
            "unmatched_cells": 2,
            "unmatched_query_subclasses": {"X": 1, "Y": 1},
        }
    }
    raw = np.asarray(["A", "B", "X", "Y"])
    family = np.asarray(["A", "B", "", ""])
    _validate_natural_endpoint_inventory(raw, family, protocol)
    bad = np.asarray(["A", "B", "X", "X"])
    with __import__("pytest").raises(ValueError):
        _validate_natural_endpoint_inventory(bad, family, protocol)


def test_natural_feature_ranking_must_match_pinned_source_artifact() -> None:
    features = pd.DataFrame(
        {
            "rank": [1, 2],
            "gene_symbol": ["A", "B"],
            "retained_target_donor_balanced_variance": [2.0, 1.0],
            "used_by_1200_gene_methods": [True, False],
        }
    )
    source_format = features.rename(
        columns={
            "retained_target_donor_balanced_variance": (
                "target_donor_balanced_variance"
            ),
            "used_by_1200_gene_methods": "used_by_narrow_methods",
        }
    )
    expected = hashlib.sha256(
        source_format.to_csv(index=False).encode("utf-8")
    ).hexdigest()
    protocol = {
        "source_experiment": {"target_ranked_features_sha256": expected}
    }
    _validate_source_natural_features(features, protocol)
    changed = features.copy()
    changed.loc[0, "gene_symbol"] = "C"
    with __import__("pytest").raises(ValueError):
        _validate_source_natural_features(changed, protocol)


def test_controlled_outer_bootstrap_preserves_constant_block_values() -> None:
    cube = np.full((3, 2, 5, 8), 0.25)
    draws = _controlled_inference(cube, replicates=100, seed=42)
    assert draws.shape == (100, 8)
    assert np.allclose(draws, 0.25)


def test_temperature_has_positive_floor() -> None:
    calibration = NeighborBlock(
        source_indices=np.asarray([0]),
        source_donors=np.asarray(["d"]),
        destination_indices=np.zeros((1, 8), dtype=int),
        similarities=np.ones((1, 8)),
    )
    assert _temperature(calibration) == 1e-6
