import numpy as np
import pandas as pd
import pytest

from run_graph3_m1_region_holdout import METHODS
from run_graph3_macaque_m1_external_query import (
    ENDPOINT,
    _attach_exact_outcomes,
    _destination_matrix,
    _paired_two_way_bootstrap,
    _validate_support,
)


def _quota_support(quota: int = 2) -> pd.DataFrame:
    rows = []
    for method in METHODS:
        for source in range(2):
            for target_donor, destinations in (
                ("t1", (0, 1)),
                ("t2", (2, 3)),
            ):
                for rank, destination in enumerate(destinations[:quota]):
                    rows.append(
                        {
                            "scope": "scope",
                            "method": method,
                            "src_index": source,
                            "dst_index": destination,
                            "src_cell_id": f"s{source}",
                            "dst_cell_id": f"t{destination}",
                            "src_donor": "s1" if source == 0 else "s2",
                            "dst_donor": target_donor,
                            "rank": rank,
                        }
                    )
    return pd.DataFrame(rows)


def test_support_enforces_quota_for_each_source_target_donor_block() -> None:
    support = _quota_support()

    _validate_support(support, quota=2)

    broken = support.drop(support.index[0])
    with pytest.raises(AssertionError, match="source cell x target donor"):
        _validate_support(broken, quota=2)


def test_support_rejects_hidden_endpoint_columns() -> None:
    support = _quota_support()
    support["BICCN_subclass_label"] = "L5 IT"

    with pytest.raises(AssertionError, match="Outcome metadata leaked"):
        _validate_support(support, quota=2)


def test_exact_outcomes_are_attached_only_to_post_support_copy() -> None:
    support = pd.DataFrame(
        {
            "target_dataset": ["marmoset", "macaque"],
            "src_index": [0, 1],
            "dst_index": [1, 0],
        }
    )

    outcomes = _attach_exact_outcomes(
        support,
        np.asarray(["L5 IT", "L6 CT"]),
        {
            "marmoset": np.asarray(["L6 CT", "L5 IT"]),
            "macaque": np.asarray(["L6 CT"]),
        },
    )

    assert ENDPOINT not in support.columns
    assert outcomes[ENDPOINT].tolist() == [1.0, 1.0]


def test_destination_matrix_retains_exact_source_quota() -> None:
    support = _quota_support()

    matrix = _destination_matrix(
        support,
        method="graph3_expression",
        target_donor="t1",
        n_query_cells=2,
        quota=2,
    )

    assert matrix.tolist() == [[0, 1], [0, 1]]


def test_two_way_bootstrap_is_exactly_paired_for_identical_methods() -> None:
    rows = []
    for method in METHODS:
        for source_donor, values in (
            ("s1", (0.0, 1.0)),
            ("s2", (0.25, 0.75)),
        ):
            for target_donor, offset in (("t1", 0.0), ("t2", 0.1)):
                for cell, value in enumerate(values):
                    rows.append(
                        {
                            "scope": "scope",
                            "method": method,
                            "src_donor": source_donor,
                            "dst_donor": target_donor,
                            "src_index": int((source_donor == "s2") * 2 + cell),
                            "precision": value + offset,
                        }
                    )

    _, deltas, _ = _paired_two_way_bootstrap(
        pd.DataFrame(rows), replicates=200, seed=42
    )

    assert np.allclose(deltas["precision_delta"], 0.0)
    assert np.allclose(deltas["ci95_low"], 0.0)
    assert np.allclose(deltas["ci95_high"], 0.0)
