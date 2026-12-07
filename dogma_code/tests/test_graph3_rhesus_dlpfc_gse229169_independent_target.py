import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import run_graph3_rhesus_dlpfc_gse229169_independent_target as runner
from run_graph3_rhesus_dlpfc_gse229169_independent_target import (
    ESTIMANDS,
    EXPECTED_PROTOCOL_SHA256,
    METHODS,
    REQUIRED_COMPARATORS,
    ROBUST_FAMILIES,
    _assert_protocol_preserved,
    _bootstrap_draws,
    _decision,
    _draw_target_family_correspondence,
    _point_from_cubes,
    _stable_target_sample,
    _target_standardized_cosine,
    _validate_robust_family_inventory,
    _validate_shared_symbol_inventory,
    _validate_support,
)
from run_graph3_rhesus_dlpfc_fixed_external import ExpressionAsset


def test_target_sampling_merges_dheni_and_rejects_endpoint_columns() -> None:
    metadata = pd.DataFrame(
        {
            "cell": [f"c{i}" for i in range(16)],
            "orig.ident": ["Dheni"] * 4
            + ["Dheni_neun"] * 4
            + ["Mac3"] * 4
            + ["R2"] * 4,
        }
    )
    mapping = {
        "Dheni": "merged",
        "Dheni_neun": "merged",
        "Mac3": "mac3",
        "R2": "r2",
    }

    first, audit = _stable_target_sample(
        metadata, mapping, ["merged", "mac3", "r2"], cells_per_donor=2
    )
    second, _ = _stable_target_sample(
        metadata, mapping, ["merged", "mac3", "r2"], cells_per_donor=2
    )

    assert np.array_equal(first, second)
    assert audit.groupby("biological_donor").size().to_dict() == {
        "mac3": 2,
        "merged": 2,
        "r2": 2,
    }
    assert len(audit[audit["biological_donor"].eq("merged")]) == 2
    with pytest.raises(ValueError, match="only cell/orig.ident"):
        _stable_target_sample(
            metadata.assign(subclass="ODC"),
            mapping,
            ["merged", "mac3", "r2"],
            cells_per_donor=2,
        )


def test_shared_symbol_count_and_ordered_hash_are_both_enforced(monkeypatch) -> None:
    symbols = np.asarray(["A", "B", "C"])
    expected_hash = hashlib.sha256(b"A\nB\nC").hexdigest()
    monkeypatch.setattr(runner, "EXPECTED_SHARED_SYMBOLS", 3)
    monkeypatch.setattr(runner, "EXPECTED_SHARED_SYMBOL_SHA256", expected_hash)

    _validate_shared_symbol_inventory(symbols)
    with pytest.raises(ValueError, match="count differs"):
        _validate_shared_symbol_inventory(symbols[:2])
    with pytest.raises(ValueError, match="ordered shared-symbol hash differs"):
        _validate_shared_symbol_inventory(symbols[::-1])


def _synthetic_robust_inventory():
    query_donors = np.concatenate(
        [np.repeat(donor, 20 * len(ROBUST_FAMILIES)) for donor in ("q1", "q2", "q3", "q4")]
    )
    query_family = np.tile(np.repeat(ROBUST_FAMILIES, 20), 4)
    target_donors = np.concatenate(
        [np.repeat(donor, 20 * len(ROBUST_FAMILIES)) for donor in ("t1", "t2", "t3")]
    )
    target_family = np.tile(np.repeat(ROBUST_FAMILIES, 20), 3)
    counts = {
        "query": {
            family: {donor: 20 for donor in ("q1", "q2", "q3", "q4")}
            for family in ROBUST_FAMILIES
        },
        "target": {
            family: {donor: 20 for donor in ("t1", "t2", "t3")}
            for family in ROBUST_FAMILIES
        },
    }
    protocol = {
        "canonical_subclass_endpoint": {
            "robust_families": list(ROBUST_FAMILIES),
            "robust_family_threshold_cells_every_donor": 20,
            "robust_family_inventory_counts": counts,
        }
    }
    return query_family, target_family, query_donors, target_donors, protocol


def test_robust_family_inventory_requires_threshold_in_every_donor() -> None:
    query_family, target_family, query_donors, target_donors, protocol = (
        _synthetic_robust_inventory()
    )
    _validate_robust_family_inventory(
        query_family, target_family, query_donors, target_donors, protocol
    )

    keep = np.ones(len(target_family), dtype=bool)
    victim = np.flatnonzero((target_donors == "t1") & (target_family == "ASC"))[0]
    keep[victim] = False
    with pytest.raises(ValueError, match="donor counts differ"):
        _validate_robust_family_inventory(
            query_family,
            target_family[keep],
            query_donors,
            target_donors[keep],
            protocol,
        )


def test_robust_macro_stratified_bootstrap_never_drops_rare_family() -> None:
    # The 100-cell family always scores zero and the one-cell family always scores one.
    # A non-stratified bootstrap can omit the rare family; the frozen macro cannot.
    cube = np.zeros((101, 1, len(METHODS)), dtype=np.float64)
    cube[-1, :, :] = 1.0
    families = [np.asarray(["ASC"] * 100 + ["L2-5 IT"])]
    expected = ("ASC", "L2-5 IT")

    point = _point_from_cubes([cube], families, "robust_family_macro", expected)
    draws = _bootstrap_draws(
        [cube],
        families,
        "robust_family_macro",
        expected,
        replicates=200,
        seed=42,
    )

    assert np.allclose(point, 0.5)
    assert np.allclose(draws, 0.5)
    assert not np.isclose(cube.mean(), 0.5)


def test_target_zscored_cosine_uses_supplied_target_transform() -> None:
    expression = __import__("scipy").sparse.csr_matrix(
        np.asarray([[2.0, 4.0], [6.0, 2.0]], dtype=np.float32)
    )
    mean = np.asarray([2.0, 2.0], dtype=np.float32)
    scale = np.asarray([2.0, 1.0], dtype=np.float32)

    observed = _target_standardized_cosine(expression, mean, scale)
    expected = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)

    assert np.allclose(observed, expected)


def test_correspondence_null_is_bijective_coherent_and_compartment_preserving() -> None:
    compartments = {
        "ASC": "glial",
        "MGC": "glial",
        "L2-5 IT": "excitatory",
        "L6 CT": "excitatory",
    }
    correspondence = _draw_target_family_correspondence(
        compartments, compartments, np.random.default_rng(7)
    )

    assert set(correspondence) == set(compartments)
    assert len(set(correspondence.values())) == len(compartments)
    for source, destination in correspondence.items():
        assert compartments[source] == compartments[destination]
    cells = np.asarray(["ASC", "ASC", "MGC", "L2-5 IT"])
    renamed = np.asarray([correspondence[value] for value in cells])
    assert renamed[0] == renamed[1]


def _quota_support(quota: int = 2) -> pd.DataFrame:
    rows = []
    for method in METHODS:
        for source in range(2):
            for target_donor, destinations in (("t1", (0, 1)), ("t2", (2, 3))):
                for rank, destination in enumerate(destinations[:quota]):
                    rows.append(
                        {
                            "scope": runner.SCOPE,
                            "target_dataset": runner.TARGET_DATASET,
                            "method": method,
                            "src_index": source,
                            "dst_index": destination,
                            "src_cell_id": f"s{source}",
                            "dst_cell_id": f"t{destination}",
                            "src_donor": "q1" if source == 0 else "q2",
                            "dst_donor": target_donor,
                            "rank": rank,
                        }
                    )
    return pd.DataFrame(rows)


def test_support_has_all_six_methods_exact_quota_and_no_endpoints() -> None:
    support = _quota_support()
    _validate_support(support, quota=2)
    with pytest.raises(AssertionError, match="exactly eight"):
        _validate_support(support.drop(support.index[0]), quota=2)
    with pytest.raises(AssertionError, match="Outcome metadata leaked"):
        _validate_support(support.assign(subclass="ODC"), quota=2)


def _fake_asset(donors: list[str]) -> ExpressionAsset:
    n = len(donors)
    return ExpressionAsset(
        name="fake",
        path=Path("fake"),
        species="Macaca_mulatta",
        cell_ids=np.asarray([f"c{i}" for i in range(n)]),
        donors=np.asarray(donors),
        gene_symbols=np.asarray(["G"]),
        matrix=__import__("scipy").sparse.csr_matrix((n, 1)),
        original_indices=np.arange(n),
    )


def test_v3_decision_requires_both_comparators_exclusion_and_all_donor_diagnostics() -> None:
    delta_rows = []
    for analysis in ("full", "exclude_L2_5_IT"):
        for comparator in REQUIRED_COMPARATORS:
            for estimand in ESTIMANDS:
                delta_rows.append(
                    {
                        "analysis": analysis,
                        "left": "fixed_target_pca_knn_1200",
                        "right": comparator,
                        "estimand": estimand,
                        "precision_delta": 0.1,
                        "ci95_low": 0.01,
                    }
                )
    diagnostic_rows = []
    inventory = {
        "query_donor_axis": [f"q{i}" for i in range(4)],
        "target_donor_axis": [f"t{i}" for i in range(3)],
        "donor_pair": [f"p{i}" for i in range(12)],
        "leave_one_query_donor_out": [f"q{i}" for i in range(4)],
        "leave_one_target_donor_out": [f"t{i}" for i in range(3)],
    }
    for analysis in ("full", "exclude_L2_5_IT"):
        for comparator in REQUIRED_COMPARATORS:
            for diagnostic, units in inventory.items():
                for unit in units:
                    diagnostic_rows.append(
                        {
                            "analysis": analysis,
                            "left": "fixed_target_pca_knn_1200",
                            "right": comparator,
                            "diagnostic": diagnostic,
                            "unit": unit,
                            "precision_delta": 0.1,
                        }
                    )
    controls = pd.DataFrame(
        {
            "method": ["fixed_target_pca_knn_1200"] * len(ESTIMANDS),
            "estimand": ESTIMANDS,
            "p_greater_equal": [0.001, 0.002, 0.003],
        }
    )
    query = _fake_asset(["q1", "q2", "q3", "q4"])
    target = _fake_asset(["t1", "t2", "t3"])

    passed = _decision(
        pd.DataFrame(delta_rows),
        pd.DataFrame(diagnostic_rows),
        controls,
        query,
        target,
    )
    assert passed["independent_target_representation_external_validity_passed"]

    broken = pd.DataFrame(delta_rows)
    mask = (
        broken["analysis"].eq("exclude_L2_5_IT")
        & broken["right"].eq("target_zscored_cosine_knn_1200")
        & broken["estimand"].eq("cell_weighted")
    )
    broken.loc[mask, "ci95_low"] = -0.01
    failed = _decision(
        broken,
        pd.DataFrame(diagnostic_rows),
        controls,
        query,
        target,
    )
    assert not failed["exclude_L2_5_IT_both_comparators_passed"]
    assert not failed["independent_target_representation_external_validity_passed"]
