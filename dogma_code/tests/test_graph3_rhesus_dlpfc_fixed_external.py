from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dogma.evidence.ontology import OntologyIndex
from run_graph3_rhesus_dlpfc_fixed_external import (
    ENDPOINTS,
    EXPECTED_PROTOCOL_SHA256,
    METHODS,
    PRIMARY_SCOPE,
    _attach_outcomes,
    _posthoc_term_robustness,
    _sha256,
    _stable_digest,
    _stable_sample_indices,
    _topk_cosine,
    _unique_symbol_map,
    _validate_support,
    _paired_two_way_bootstrap,
)


def _quota_support(quota: int = 2) -> pd.DataFrame:
    rows = []
    for method in METHODS:
        for source in range(2):
            for target_donor, destinations in (("t1", (0, 1)), ("t2", (2, 3))):
                for rank, destination in enumerate(destinations[:quota]):
                    rows.append(
                        {
                            "scope": "scope",
                            "target_dataset": "target",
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


def test_stable_sampling_uses_exact_per_donor_hash_quota() -> None:
    cell_ids = np.asarray([f"cell-{index}" for index in range(12)])
    donors = np.asarray(["d1"] * 6 + ["d2"] * 6)

    first, audit = _stable_sample_indices(cell_ids, donors, ["d1", "d2"], 2)
    second, _ = _stable_sample_indices(cell_ids, donors, ["d1", "d2"], 2)

    assert np.array_equal(first, second)
    assert audit.groupby("donor_id").size().to_dict() == {"d1": 2, "d2": 2}
    for donor in ("d1", "d2"):
        local = np.flatnonzero(donors == donor)
        expected = sorted(local, key=lambda index: (_stable_digest(cell_ids[index]), cell_ids[index]))[:2]
        assert set(first[np.isin(first, local)]) == set(expected)


def test_unique_symbol_contract_removes_duplicates_and_exclusions() -> None:
    symbols = np.asarray(
        ["GeneA", "GENEA", "GENEB", "RPL10", "MT-CO1", "XIST", "GENEC"]
    )

    result = _unique_symbol_map(symbols)

    assert result == {"GENEB": 2, "GENEC": 6}


def test_cosine_ties_break_by_target_cell_identifier() -> None:
    query = np.asarray([[1.0, 0.0]], dtype=np.float32)
    target = np.asarray(
        [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32
    )
    cell_ids = np.asarray(["z", "a", "m"])

    destination, scores = _topk_cosine(query, target, cell_ids, quota=2)

    assert destination.tolist() == [[1, 2]]
    assert np.allclose(scores, 1.0)


def test_support_enforces_quota_and_rejects_outcomes() -> None:
    support = _quota_support()
    _validate_support(support, quota=2)

    with pytest.raises(AssertionError, match="exactly eight"):
        _validate_support(support.drop(support.index[0]), quota=2)

    leaked = support.copy()
    leaked["cell_type_ontology_term_id"] = "CL:1"
    with pytest.raises(AssertionError, match="Outcome metadata leaked"):
        _validate_support(leaked, quota=2)


def test_outcomes_attach_only_to_post_support_copy() -> None:
    support = pd.DataFrame(
        {
            "target_dataset": ["target", "target"],
            "src_index": [0, 1],
            "dst_index": [0, 1],
        }
    )
    ontology = OntologyIndex(
        adjacency={"CL:1": {"CL:2"}, "CL:2": {"CL:1"}, "CL:3": set()},
        nodes={"CL:1", "CL:2", "CL:3"},
        source=Path("fake.owl"),
    )

    outcomes = _attach_outcomes(
        support,
        np.asarray(["CL:1", "CL:3"]),
        {"target": np.asarray(["CL:2", "CL:3"])},
        ontology,
    )

    assert not set(ENDPOINTS).intersection(support.columns)
    assert outcomes["ontology_distance_le_2"].tolist() == [1.0, 1.0]
    assert outcomes["exact_cell_ontology_term"].tolist() == [0.0, 1.0]


def test_two_way_bootstrap_is_paired_for_identical_methods() -> None:
    rows = []
    for endpoint in ENDPOINTS:
        for method in METHODS:
            for source_donor, values in (("s1", (0.0, 1.0)), ("s2", (0.25, 0.75))):
                for target_donor, offset in (("t1", 0.0), ("t2", 0.1)):
                    for cell, value in enumerate(values):
                        rows.append(
                            {
                                "scope": "scope",
                                "endpoint": endpoint,
                                "method": method,
                                "src_donor": source_donor,
                                "dst_donor": target_donor,
                                "src_index": int((source_donor == "s2") * 2 + cell),
                                "precision": value + offset,
                            }
                        )

    _, deltas = _paired_two_way_bootstrap(
        pd.DataFrame(rows), replicates=200, seed=42
    )

    assert np.allclose(deltas["precision_delta"], 0.0)
    assert np.allclose(deltas["ci95_low"], 0.0)
    assert np.allclose(deltas["ci95_high"], 0.0)


def test_posthoc_term_audit_reports_cell_weighted_and_exact_coverage() -> None:
    rows = []
    for endpoint in ENDPOINTS:
        for method, values in (
            ("fixed_target_pca_knn_1200", (1.0, 0.8)),
            ("direct_cosine_knn_4000", (0.5, 0.6)),
        ):
            for source, value in enumerate(values):
                rows.append(
                    {
                        "scope": PRIMARY_SCOPE,
                        "endpoint": endpoint,
                        "method": method,
                        "src_donor": f"s{source}",
                        "dst_donor": "t1",
                        "src_index": source,
                        "src_cell_id": f"cell{source}",
                        "precision": value,
                    }
                )

    result, audit = _posthoc_term_robustness(
        pd.DataFrame(rows),
        np.asarray(["CL:1", "CL:2"]),
        {"graph3_marmoset_mtg": np.asarray(["CL:1", "CL:1", "CL:3"])},
        {"graph3_marmoset_mtg": np.asarray(["t1", "t2", "t2"])},
    )

    aggregate = result[result["summary_type"].eq("cell_weighted")].iloc[0]
    first = result[result["query_ontology_term"].eq("CL:1")].iloc[0]
    assert np.isclose(aggregate["distance2_delta"], 0.35)
    assert first["target_exact_term_cells"] == 2
    assert first["target_exact_term_donors"] == 2
    assert audit["analysis_status"] == "post_hoc_descriptive"
    assert audit["affects_frozen_gates"] is False
