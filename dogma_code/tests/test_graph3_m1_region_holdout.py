from pathlib import Path

import numpy as np
import pandas as pd

from dogma.evidence.ontology import OntologyIndex
from run_graph3_m1_region_holdout import (
    ENDPOINTS,
    METHODS,
    FrozenParameters,
    _attach_outcomes,
    _bootstrap_tables,
    _cross_neighbor_union,
    _edge_overlap_audit,
    _posterior_candidate_scores,
    _top_targets,
)


def test_cross_neighbor_union_keeps_reverse_only_candidate_and_marks_mutual() -> None:
    query = np.asarray([[1.0, 0.2], [1.0, 0.0]], dtype=np.float32)
    target = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    candidates, forward, _ = _cross_neighbor_union(query, target, k=1)

    assert forward[0].tolist() == [0]
    assert set(candidates[0]) == {0, 1}
    assert candidates[0][1][1] is False
    assert candidates[1][0][1] is True


def test_posterior_scores_are_reproducible_for_a_frozen_seed() -> None:
    candidates = {0: (0.8, True), 1: (0.7, False), 2: (0.6, False)}
    params = FrozenParameters(posterior_samples=32)

    first = _posterior_candidate_scores(
        candidates,
        query_species="Callithrix_jacchus",
        target_species="Macaca_mulatta",
        params=params,
        rng=np.random.default_rng(42),
    )
    second = _posterior_candidate_scores(
        candidates,
        query_species="Callithrix_jacchus",
        target_species="Macaca_mulatta",
        params=params,
        rng=np.random.default_rng(42),
    )

    assert first == second
    assert np.isclose(sum(value[0] for value in first.values()), 1.0)
    assert all(q05 <= mean for mean, q05 in first.values())


def test_top_targets_uses_stable_target_tie_break() -> None:
    assert _top_targets({4: 0.5, 2: 0.5, 3: 0.6}, 2) == [(3, 0.6), (2, 0.5)]


def test_attach_outcomes_uses_ontology_only_after_support() -> None:
    support = pd.DataFrame(
        {
            "target_dataset": ["graph3_macaque_mtg", "graph3_marmoset_mtg"],
            "src_index": [0, 1],
            "dst_index": [0, 0],
        }
    )
    ontology = OntologyIndex(
        adjacency={"CL:1": {"CL:2"}, "CL:2": {"CL:1"}, "CL:3": set()},
        nodes={"CL:1", "CL:2", "CL:3"},
        source=Path("fake.owl"),
    )

    result = _attach_outcomes(
        support,
        np.asarray(["CL:1", "CL:3"]),
        np.asarray(["CL:2"]),
        np.asarray(["CL:3"]),
        ontology,
    )

    assert result["ontology_distance_le_2"].tolist() == [1.0, 1.0]
    assert result["exact_cell_ontology_term"].tolist() == [0.0, 1.0]


def test_hierarchical_bootstrap_is_exactly_paired_for_identical_methods() -> None:
    rows = []
    for endpoint in ENDPOINTS:
        for method in METHODS:
            for donor, values in (("d1", (0.0, 1.0)), ("d2", (0.25, 0.75))):
                for cell, value in enumerate(values):
                    rows.append(
                        {
                            "scope": "scope",
                            "endpoint": endpoint,
                            "method": method,
                            "src_donor": donor,
                            "src_index": int((donor == "d2") * 2 + cell),
                            "precision": value,
                        }
                    )

    _, deltas, _ = _bootstrap_tables(pd.DataFrame(rows), replicates=200, seed=42)

    assert np.allclose(deltas["precision_delta"], 0.0)
    assert np.allclose(deltas["ci95_low"], 0.0)
    assert np.allclose(deltas["ci95_high"], 0.0)


def test_edge_overlap_audit_detects_exact_equivalence() -> None:
    rows = []
    for method in METHODS:
        for source, target in ((0, 2), (1, 3)):
            rows.append(
                {
                    "scope": "scope",
                    "method": method,
                    "src_index": source,
                    "dst_index": target,
                }
            )

    audit = _edge_overlap_audit(pd.DataFrame(rows))

    assert audit["exactly_identical"].all()
    assert np.allclose(audit["jaccard"], 1.0)
