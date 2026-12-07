from __future__ import annotations

import pandas as pd

from run_author_cross_species_endpoint_audit import _attach_endpoints
from run_biological_edge_calibration import (
    _frame_sha256,
    _paired_comparisons as _protein_paired_comparisons,
    _pairwise_source_differences,
)
from run_cross_protocol_blood_state_audit import _select_dogma as _select_protocol_dogma
from run_cross_protocol_blood_state_audit import _tasks as _protocol_tasks
from run_cross_domain_homology_audit import _destination_null
from run_cross_species_antibody_panel_design import (
    _bayesian_block_summary,
    _canonical_key,
    _fixed_endpoint_mask,
    _fixed_never_measured_endpoint_names,
    _paired_improvement,
    _shared_marker_table,
)
from run_dogma_matched_cross_edge_semantics import _common_sources, _select_dogma


def test_degenerate_destination_permutation_null_has_unit_p_value() -> None:
    pool = pd.DataFrame(
        {
            "node_index": [0, 1],
            "cell_type": ["A", "B"],
            "ontology_visible": [False, False],
        }
    )
    edges = pd.DataFrame(
        {
            "dst": [0, 1],
            "src_cell_type": ["A", "A"],
            "transition_prob_mean": [0.5, 0.5],
            "exact_state_match": [1.0, 0.0],
        }
    )
    random_expected, null_mean, null_low, null_high, p_value = _destination_null(
        edges,
        pool,
        hidden_only=True,
        permutations=100,
        seed=42,
    )
    assert random_expected == 0.5
    assert null_mean == 0.5
    assert null_low == 0.5
    assert null_high == 0.5
    assert p_value == 1.0


def test_matched_cross_edge_selection_preserves_frozen_source_quota() -> None:
    candidates = pd.DataFrame(
        {
            "src": [0, 0, 0, 1, 1],
            "dst": [10, 11, 12, 10, 11],
            "transition_prob_mean": [0.1, 0.9, 0.5, 0.2, 0.8],
            "src_ontology_visible": [False] * 5,
            "dst_ontology_visible": [False, False, True, False, False],
        }
    )
    scoped, quota = _common_sources(
        candidates, "both_ontology_hidden", edges_per_source=2
    )
    selected = _select_dogma(
        scoped,
        quota,
        method="dogma_posterior",
        edges_per_source=2,
    )
    assert quota.to_dict() == {0: 2, 1: 2}
    assert selected.groupby("src").size().to_dict() == quota.to_dict()
    assert selected.loc[selected.src.eq(0), "dst"].tolist() == [11, 10]


def test_author_endpoints_are_joined_only_by_source_cell_identifier() -> None:
    nodes = pd.DataFrame(
        {
            "source_cell_id": ["macaque_a", "marmoset_b"],
            "local_index": [0, 1],
            "CrossSpeciesCluster": ["shared_state", "shared_state"],
            "Subclass": ["class_a", "class_a"],
            "Cluster": ["fine_a", "fine_b"],
        }
    )
    edges = pd.DataFrame(
        {
            "src_source_cell_id": ["macaque_a"],
            "dst_source_cell_id": ["marmoset_b"],
            "method": ["dogma_posterior"],
            "scope": ["both_ontology_hidden"],
            "src": [0],
        }
    )
    outcomes = _attach_endpoints(edges, nodes).set_index("endpoint")
    assert outcomes.at["CrossSpeciesCluster", "exact_match"] == 1.0
    assert outcomes.at["Subclass", "exact_match"] == 1.0
    assert outcomes.at["Cluster", "exact_match"] == 0.0


def test_cross_protocol_tasks_match_budget_and_remove_same_donor_edges() -> None:
    candidates = pd.DataFrame(
        {
            "src": [0, 0, 0, 0, 1],
            "dst": [10, 11, 12, 13, 14],
            "dst_assay": ["SS2", "SS2", "SS2", "5prime", "SS2"],
            "src_author_donor": ["A", "A", "A", "A", "B"],
            "dst_author_donor": ["A", "B", "C", "C", "C"],
            "transition_prob_mean": [0.99, 0.8, 0.9, 0.7, 0.6],
        }
    )
    scoped, tasks = _protocol_tasks(candidates, scope="cross_donor", cap=2)
    assert not scoped.src_author_donor.eq(scoped.dst_author_donor).any()
    quota = tasks.set_index(["src", "dst_assay"])["quota"].to_dict()
    assert quota == {(0, "5prime"): 1, (0, "SS2"): 2, (1, "SS2"): 1}
    selected = _select_protocol_dogma(
        scoped,
        method="dogma_posterior",
        scope="cross_donor",
    )
    assert selected.groupby(["src", "dst_assay"]).size().to_dict() == quota
    assert selected.loc[
        selected.src.eq(0) & selected.dst_assay.eq("SS2"), "dst"
    ].tolist() == [12, 11]


def test_cross_species_panel_aliases_are_explicit_and_one_to_one() -> None:
    mouse = pd.Series(["CD134(OX-40)", "CD8a", "integrinb7", "Notch1"]).to_numpy()
    shared = _shared_marker_table(
        mouse, ["CD134", "CD8", "Integrin-B7", "NOTCH1"]
    )
    assert shared.human_protein.tolist() == [
        "CD134",
        "CD8",
        "Integrin-B7",
        "NOTCH1",
    ]
    assert _canonical_key("CD62P(P-selectin)") == "cd62p"


def test_bayesian_block_lower_bound_penalizes_conflicted_evidence() -> None:
    import numpy as np

    rng = np.random.default_rng(42)
    stable = _bayesian_block_summary(
        np.asarray([0.6, 0.6, 0.6]), draws=5000, rng=rng
    )
    conflicted = _bayesian_block_summary(
        np.asarray([1.0, 1.0, -0.4]), draws=5000, rng=rng
    )
    assert stable["posterior_q05"] > conflicted["posterior_q05"]


def test_panel_paired_improvement_flips_mae_direction() -> None:
    import numpy as np

    left = pd.Series([0.4, 0.5], index=["a", "b"])
    right = pd.Series([0.5, 0.7], index=["a", "b"])
    result = _paired_improvement(
        left,
        right,
        metric="all_mae_over_train_sd",
        replicates=100,
        seed=42,
    )
    assert np.isclose(result["mean"], 0.15)


def test_fixed_panel_endpoint_excludes_every_deployable_candidate_by_name() -> None:
    import numpy as np

    assay_names = ["panel_a", "target_x", "panel_b", "target_y"]
    fixed_names = _fixed_never_measured_endpoint_names(
        assay_names, ["panel_a", "panel_b"]
    )
    assert fixed_names == ["target_x", "target_y"]
    mask = _fixed_endpoint_mask(np.asarray(assay_names), fixed_names)
    assert mask.tolist() == [False, True, False, True]


def test_fixed_panel_endpoint_api_accepts_names_not_human_values() -> None:
    import inspect

    parameters = inspect.signature(_fixed_never_measured_endpoint_names).parameters
    assert list(parameters) == ["human_assay_names", "deployable_panel_candidates"]


def test_protein_comparison_pairs_common_sources_before_block_aggregation() -> None:
    source = pd.DataFrame(
        {
            "method": ["dogma_posterior", "dogma_posterior", "mnn", "mnn"],
            "src": [1, 2, 1, 3],
            "src_donor": ["d1", "d2", "d1", "d3"],
            "src_condition": ["g1", "g2", "g1", "g3"],
            "protein_cosine_clr": [0.8, 0.9, 0.3, 0.1],
        }
    )
    paired = _pairwise_source_differences(
        source, "dogma_posterior", "mnn", "protein_cosine_clr"
    )
    assert paired.src.tolist() == [1]
    assert paired.src_donor.tolist() == ["d1"]
    assert paired.src_condition.tolist() == ["g1"]
    assert paired.difference.tolist() == [0.5]


def test_hidden_protein_comparison_reports_common_sources_and_condition_blocks() -> None:
    rows = []
    for method, hidden, values in (
        ("dogma_posterior", [True, True, False], [0.8, 0.6, 0.2]),
        ("mnn", [True, False, True], [0.3, 0.4, 0.1]),
    ):
        for src, donor, condition, is_hidden, value in zip(
            [1, 2, 3],
            ["d1", "d2", "d3"],
            ["g1", "g1", "g2"],
            hidden,
            values,
        ):
            rows.append(
                {
                    "method": method,
                    "src": src,
                    "src_donor": donor,
                    "src_condition": condition,
                    "both_ontology_hidden": is_hidden,
                    "protein_cosine_clr": value,
                    "protein_cosine_log": value,
                    "same_cell_type": value,
                }
            )
    donor, condition = _protein_paired_comparisons(
        pd.DataFrame(rows), bootstrap_replicates=200, seed=42
    )
    hidden_donor = donor[
        (donor.scope == "both_ontology_hidden")
        & (donor.left == "dogma_posterior")
        & (donor.right == "mnn")
        & (donor.metric == "protein_cosine_clr")
    ].iloc[0]
    hidden_condition = condition[
        (condition.scope == "both_ontology_hidden")
        & (condition.left == "dogma_posterior")
        & (condition.right == "mnn")
        & (condition.metric == "protein_cosine_clr")
    ].iloc[0]
    assert hidden_donor.n_common_sources == 1
    assert hidden_donor.n_donors == 1
    assert hidden_donor.paired_delta == 0.5
    assert hidden_condition.n_common_sources == 1
    assert hidden_condition.n_conditions == 1


def test_support_selection_hash_excludes_outcomes_and_is_order_sensitive() -> None:
    frame = pd.DataFrame(
        {
            "method": ["mnn", "mnn"],
            "src": [1, 2],
            "dst": [10, 20],
            "protein_cosine_clr": [0.1, 0.9],
        }
    )
    columns = ["method", "src", "dst"]
    original = _frame_sha256(frame, columns)
    changed_outcome = frame.assign(protein_cosine_clr=[0.9, 0.1])
    assert _frame_sha256(changed_outcome, columns) == original
    assert _frame_sha256(frame.iloc[::-1], columns) != original
