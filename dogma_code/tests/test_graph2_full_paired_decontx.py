from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from run_graph2_full_paired_decontx import (
    CONSTRUCTION_METADATA_COLUMNS,
    ENDPOINTS,
    FORBIDDEN_ENDPOINT_COLUMNS,
    PRIMARY_DONOR,
    REPLICATION_DONOR,
    _assert_label_free_metadata,
    _attach_endpoints,
    _canonical_frame_hash,
    _endpoint_labels,
    _gates,
    _permute_within_tasks,
    _stable_sample,
    _top_indices,
)


def _construction_metadata() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cell_index": [0, 1],
            "cell_id": ["cell-a", "cell-b"],
            "author_row": [10, 20],
            "organ": ["Lung", "Tongue"],
            "donor_id": [PRIMARY_DONOR, PRIMARY_DONOR],
            "protocol": ["10x", "smartseq"],
        }
    ).loc[:, list(CONSTRUCTION_METADATA_COLUMNS)]


def test_construction_metadata_allowlist_excludes_all_endpoints() -> None:
    construction = _construction_metadata()

    _assert_label_free_metadata(construction)
    assert not (set(construction.columns) & FORBIDDEN_ENDPOINT_COLUMNS)

    contaminated = construction.assign(broad_cell_class=["a", "b"])
    with pytest.raises(ValueError, match="forbidden endpoint"):
        _assert_label_free_metadata(contaminated)


def test_endpoint_attachment_is_separate_and_aligns_by_cell_index() -> None:
    construction = _construction_metadata()
    endpoints = pd.DataFrame(
        {
            "cell_index": [1, 0],
            "broad_cell_class": ["second-broad", "first-broad"],
            "free_annotation": ["second-free", "first-free"],
        }
    )

    attached = _attach_endpoints(construction, endpoints)

    assert not (set(construction.columns) & set(ENDPOINTS))
    assert attached["broad_cell_class"].tolist() == ["first-broad", "second-broad"]
    assert attached["free_annotation"].tolist() == ["first-free", "second-free"]


def test_endpoint_attachment_rejects_contaminated_construction() -> None:
    construction = _construction_metadata().assign(cell_type=["a", "b"])
    endpoints = pd.DataFrame(
        {
            "cell_index": [0, 1],
            "broad_cell_class": ["a", "b"],
            "free_annotation": ["x", "y"],
        }
    )

    with pytest.raises(ValueError, match="forbidden endpoint"):
        _attach_endpoints(construction, endpoints)


def test_canonical_selection_hash_is_row_order_invariant() -> None:
    construction = _construction_metadata()
    first = _canonical_frame_hash(
        construction, CONSTRUCTION_METADATA_COLUMNS, ("cell_index",)
    )
    second = _canonical_frame_hash(
        construction.iloc[::-1], CONSTRUCTION_METADATA_COLUMNS, ("cell_index",)
    )

    assert first == second


def test_stable_sample_is_label_free_and_ordered() -> None:
    indices = np.asarray([9, 3, 7, 2, 5])
    names = np.asarray(["e", "b", "d", "a", "c"])
    first = _stable_sample(indices, names, 3, seed=42)
    second = _stable_sample(indices, names, 3, seed=42)

    assert np.array_equal(first, second)
    assert len(first) == 3
    assert np.all(np.diff(first) >= 0)


def test_top_indices_uses_exact_budget_and_deterministic_ties() -> None:
    selected = _top_indices(np.asarray([0.2, 0.9, 0.9, 0.1]), 2)

    assert selected.tolist() == [1, 2]


def test_permutation_never_moves_evidence_between_source_tasks() -> None:
    values = np.asarray([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
    tasks = pd.Series(["a", "a", "a", "b", "b", "b"])
    permuted = _permute_within_tasks(values, tasks, seed=7)

    assert sorted(permuted[:3]) == [1.0, 2.0, 3.0]
    assert sorted(permuted[3:]) == [10.0, 20.0, 30.0]


def test_endpoint_extremes_are_the_only_calibration_labels() -> None:
    labels = _endpoint_labels(np.asarray([-1.0, -0.6, -0.59, 0.0, 0.59, 0.6, 1.0]))

    assert labels.tolist() == [0, 0, -1, -1, -1, 1, 1]


def test_gate_requires_both_endpoints_in_both_donors() -> None:
    rows = []
    for endpoint in ENDPOINTS:
        for donor in (PRIMARY_DONOR, REPLICATION_DONOR):
            for left, right in (
                ("raw_decont_equal_dense_knn", "raw_dense_knn"),
                ("dogma_posterior_crossfit", "dogma_expression"),
                ("dogma_posterior_crossfit", "raw_decont_equal_dense_knn"),
                ("dogma_posterior_crossfit", "dogma_posterior_decont_permuted"),
            ):
                rows.append(
                    {
                        "endpoint": endpoint,
                        "donor": donor,
                        "left_method": left,
                        "right_method": right,
                        "delta": 0.01,
                    }
                )
    audit = pd.DataFrame(
        [
            {"donor": PRIMARY_DONOR},
            {"donor": REPLICATION_DONOR},
        ]
    )
    gates = _gates(pd.DataFrame(rows), audit)

    assert gates["decont_component_replicated"]
    assert gates["dogma_posterior_incremental"]
    assert not gates["confirmatory_generalization_claim_capable"]

    rows[0]["delta"] = -0.001
    gates = _gates(pd.DataFrame(rows), audit)
    assert not gates["decont_component_replicated"]
