from __future__ import annotations

import numpy as np
import pandas as pd

from run_graph2_decontx_cross_organ_audit import _make_tasks, _top_positions


def _candidate_rows() -> pd.DataFrame:
    rows = []
    for dst in range(10, 22):
        rows.append(
            {
                "task_id": "0|organ_b",
                "src": 0,
                "dst": dst,
                "src_domain": "organ_a",
                "dst_domain": "organ_b",
                "src_donor_id": "d1",
                "dst_donor_id": "d2" if dst % 2 else "d1",
                "src_protocol": "10x",
                "dst_protocol": "10x",
                "src_ontology_visible": False,
                "dst_ontology_visible": False,
            }
        )
    return pd.DataFrame(rows)


def test_cross_k_budget_is_exactly_capped_per_task() -> None:
    candidates = _candidate_rows()
    capped = _make_tasks(candidates, "both_ontology_hidden", "cross_k_capped", 8)
    original = _make_tasks(
        candidates, "both_ontology_hidden", "canonical_original_degree", 8
    )

    assert capped.loc[0, "candidate_degree"] == 12
    assert capped.loc[0, "quota"] == 8
    assert original.loc[0, "quota"] == 12


def test_cross_donor_scope_applies_before_budget() -> None:
    tasks = _make_tasks(
        _candidate_rows(), "cross_donor_both_hidden", "cross_k_capped", 8
    )

    assert tasks.loc[0, "candidate_degree"] == 6
    assert tasks.loc[0, "quota"] == 6


def test_top_positions_respects_eligibility_and_quota() -> None:
    score = np.asarray([0.1, 0.9, 0.8, 0.7, 0.6])
    eligible = np.asarray([True, False, True, True, False])

    selected = _top_positions(score, eligible, 2)

    assert selected.tolist() == [2, 3]
