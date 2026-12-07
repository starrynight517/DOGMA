from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from dogma.config import PipelineConfig
from dogma.data.registry import BenchmarkData
from dogma.data.schema import CapabilityReport
from dogma.evidence.base import CandidateEdge, EvidenceRecord
from dogma.transport.posterior import PosteriorResult, infer_transport_posterior
from dogma.transport.support import SupportResult
from run_dogma_comprehensive_ablation_prior_robustness import (
    ACTIVE_CHANNELS,
    ACTIVE_PRIORS,
    BENCHMARKS,
    ROBUSTNESS_TARGETS,
    BaseContext,
    _config_from_manifest,
    _expected_active_evidence_types,
    _fixed_top_k,
    _mechanism_candidates,
    _paired_summary,
    _canonical_path,
    _supervised_task_policy,
    _support_structure_hash,
    derive_prior_stress,
    experiment_matrix,
    infer_transport_edges_only,
    pair_uniform,
    transform_features,
)


def test_canonical_path_accepts_direct_pca100_layout(tmp_path: Path) -> None:
    direct = tmp_path / "graph1" / "frozen_transport_graph"
    direct.mkdir(parents=True)
    (direct / "manifest.json").write_text("{}\n", encoding="utf-8")

    assert _canonical_path(tmp_path, "graph1") == direct


def test_supervised_task_policy_matches_locked_endpoint_policy() -> None:
    assert _supervised_task_policy("graph1", "cell_type", 0.02) == (
        "cross_entropy",
        "accuracy",
        0.02,
    )
    assert _supervised_task_policy("graph2", "tissue", 0.02) == (
        "cross_entropy",
        "accuracy",
        0.005,
    )
    assert _supervised_task_policy("graph3", "sex", 0.02) == (
        "balanced_cross_entropy",
        "macro_f1",
        0.005,
    )


def test_config_from_manifest_can_inherit_canonical_posterior_samples(
    tmp_path: Path,
) -> None:
    canonical = PipelineConfig(
        data_root=tmp_path,
        ontology_path=tmp_path / "ontology.owl",
        output_root=tmp_path,
        posterior_samples=48,
    )
    manifest = {"config": canonical.to_dict()}

    inherited = _config_from_manifest(manifest, tmp_path / "out", 0)
    overridden = _config_from_manifest(manifest, tmp_path / "out", 96)

    assert inherited.posterior_samples == 48
    assert overridden.posterior_samples == 96


def test_frozen_support_validates_against_canonical_evidence_channels() -> None:
    canonical = SimpleNamespace(
        evidence=pd.DataFrame(
            {
                "evidence_type": [
                    "expression_mnn",
                    "ontology_soft_compatibility",
                    "expression_mnn",
                ]
            }
        )
    )

    assert _expected_active_evidence_types(
        "graph2", canonical, "frozen_retained"
    ) == ["expression_mnn", "ontology_soft_compatibility"]
    assert "ontology_compatibility" in _expected_active_evidence_types(
        "graph2", canonical, "rebuild"
    )


def _record(evidence_type: str, score: float, source_asset: str) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_type=evidence_type,
        raw_score=score,
        normalized_score=score,
        reliability_alpha=8.0,
        reliability_beta=2.0,
        outlier_prior=0.08,
        time_scale="static",
        source_asset=source_asset,
        metadata={"synthetic": True},
    )


def _synthetic_data(n_nodes: int = 4) -> BenchmarkData:
    nodes = pd.DataFrame(
        {
            "node_index": np.arange(n_nodes),
            "domain": ["domain_a"] * n_nodes,
            "condition": ["observed"] * n_nodes,
            "species": ["Homo_sapiens"] * n_nodes,
        }
    )
    return BenchmarkData(
        benchmark="graph1",
        nodes=nodes,
        features=np.arange(n_nodes * 2, dtype=np.float32).reshape(n_nodes, 2),
        expression_groups=(),
        capability_report=CapabilityReport(assets=()),
        data_hash="synthetic-data",
        feature_metadata={"feature_slices": {"pca": [0, 2], "go": [2, 2]}},
    )


def _synthetic_context(tmp_path: Path) -> BaseContext:
    data = _synthetic_data()
    candidates: dict[tuple[int, int, str], CandidateEdge] = {}
    pairs_and_scores = (
        (0, 1, 0.20),
        (1, 0, 0.80),
        (2, 3, 0.30),
        (3, 2, 0.70),
    )
    for offset, (src, dst, ontology_score) in enumerate(pairs_and_scores):
        edge = CandidateEdge(
            src=src,
            dst=dst,
            relation_type="static_similarity",
            condition="observed",
        )
        edge.add(_record("expression_mnn", 0.60 + 0.01 * offset, "expression"))
        edge.add(_record("ontology_compatibility", ontology_score, "ontology.owl"))
        candidates[(src, dst, "observed")] = edge
    support = SupportResult(
        candidates=candidates,
        mnn_edges=pd.DataFrame(columns=["src", "dst", "transition_prob"]),
        diagnostics={},
    )
    config = PipelineConfig(
        data_root=tmp_path,
        ontology_path=tmp_path / "ontology.owl",
        output_root=tmp_path,
        pca_feature_dim=2,
        go_feature_dim=0,
    )
    return BaseContext(
        benchmark="graph1",
        canonical=SimpleNamespace(),
        data=data,
        config=config,
        visibility=np.ones(data.n_nodes, dtype=bool),
        support=support,
        support_hash="synthetic-support",
        support_structure_hash=_support_structure_hash(candidates),
        canonical_edge_hash="synthetic-edges",
    )


def _evidence_scores(
    candidates: dict[tuple[int, int, str], CandidateEdge], evidence_type: str
) -> dict[tuple[int, int, str], tuple[float, float]]:
    return {
        key: (record.raw_score, record.normalized_score)
        for key, edge in candidates.items()
        for record in edge.evidence
        if record.evidence_type == evidence_type
    }


def test_experiment_matrix_has_expected_conditions_and_applicability() -> None:
    matrix = experiment_matrix()
    keys = [(row["benchmark"], row["condition_id"]) for row in matrix]

    assert len(matrix) == 269
    assert len(keys) == len(set(keys))
    assert Counter(row["benchmark"] for row in matrix) == {
        "graph1": 89,
        "graph2": 74,
        "graph3": 106,
    }

    for benchmark in BENCHMARKS:
        rows = [row for row in matrix if row["benchmark"] == benchmark]
        assert sum(row["condition_id"] == "full" for row in rows) == 1
        removed_channels = {
            row["target"]
            for row in rows
            if row["track"] == "evidence" and row["mode"] == "remove"
        }
        assert removed_channels == set(ACTIVE_CHANNELS[benchmark])
        robust_priors = {
            row["target"] for row in rows if row["track"] == "prior_robustness"
        }
        assert robust_priors == set(ACTIVE_PRIORS[benchmark])
        robust_evidence = {
            row["target"]
            for row in rows
            if row["track"] == "evidence_robustness"
        }
        assert robust_evidence == set(ROBUSTNESS_TARGETS[benchmark]) - set(
            ACTIVE_PRIORS[benchmark]
        )
        removed_adapters = {
            row["target"] for row in rows if row["track"] == "system_adapter"
        }
        expected_adapters = {"within_expression", "cross_expression", "ontology"}
        if benchmark in {"graph1", "graph3"}:
            expected_adapters.add("evolution")
        if benchmark == "graph3":
            expected_adapters.add("pseudotime")
        assert removed_adapters == expected_adapters

    graph2_ids = {
        row["condition_id"] for row in matrix if row["benchmark"] == "graph2"
    }
    assert not any("evolution" in condition_id for condition_id in graph2_ids)
    assert not any("pseudotime" in condition_id for condition_id in graph2_ids)

    family_max_graphs = {
        row["benchmark"]
        for row in matrix
        if row["condition_id"] == "mechanism__family_max"
    }
    reverse_graphs = {
        row["benchmark"]
        for row in matrix
        if row["condition_id"] == "prior__pseudotime__reverse__1"
    }
    assert family_max_graphs == {"graph3"}
    assert reverse_graphs == {"graph3"}


def test_pair_uniform_is_symmetric_deterministic_and_nested() -> None:
    assert pair_uniform("ontology", 2401, 3, 17) == pair_uniform(
        "ontology", 2401, 17, 3
    )
    assert pair_uniform("ontology", 2401, 3, 17) == pair_uniform(
        "ontology", 2401, 3, 17
    )

    pairs = [(left, right) for left in range(20) for right in range(left + 1, 20)]
    masks = {
        level: {
            pair
            for pair in pairs
            if pair_uniform("ontology", 2401, *pair) < level
        }
        for level in (0.2, 0.4, 0.8)
    }
    assert masks[0.2].issubset(masks[0.4])
    assert masks[0.4].issubset(masks[0.8])
    assert all(
        0.0 <= pair_uniform("ontology", 2401, *pair) < 1.0 for pair in pairs
    )


def test_every_mechanism_condition_resolves_to_an_executor(tmp_path: Path) -> None:
    context = _synthetic_context(tmp_path)
    mechanism_ids = {
        row["condition_id"]
        for row in experiment_matrix(("graph3",))
        if row["track"] == "mechanism"
    }

    for condition_id in sorted(mechanism_ids):
        mechanism = condition_id.removeprefix("mechanism__")
        _mechanism_candidates(context, mechanism)


@pytest.mark.parametrize(
    ("mode", "level"),
    (("missing", 1.0), ("permutation", 1.0), ("scale", 2.0)),
)
def test_derive_prior_stress_preserves_support_and_is_deterministic(
    tmp_path: Path, mode: str, level: float
) -> None:
    context = _synthetic_context(tmp_path)
    original_target = _evidence_scores(
        context.support.candidates, "ontology_compatibility"
    )
    original_non_target = _evidence_scores(
        context.support.candidates, "expression_mnn"
    )

    first, first_audit = derive_prior_stress(
        context, "ontology", mode, level, seed=2401
    )
    second, second_audit = derive_prior_stress(
        context, "ontology", mode, level, seed=2401
    )

    assert set(first) == set(context.support.candidates)
    assert set(second) == set(context.support.candidates)
    assert first_audit == second_audit
    assert first_audit["candidate_support_unchanged"] is True
    assert first_audit["affected_records"] == len(original_target)
    assert first_audit["changed_records"] == len(original_target)
    assert _evidence_scores(first, "ontology_compatibility") == _evidence_scores(
        second, "ontology_compatibility"
    )
    assert _evidence_scores(first, "ontology_compatibility") != original_target
    assert _evidence_scores(first, "expression_mnn") == original_non_target
    assert _evidence_scores(context.support.candidates, "ontology_compatibility") == (
        original_target
    )

    if mode == "missing":
        assert all(score == 0.5 for _, score in _evidence_scores(
            first, "ontology_compatibility"
        ).values())


def test_permutation_preserves_paired_directional_relationship(tmp_path: Path) -> None:
    context = _synthetic_context(tmp_path)

    permuted, _audit = derive_prior_stress(
        context, "ontology", "permutation", 1.0, seed=2401
    )

    scores = _evidence_scores(permuted, "ontology_compatibility")
    assert np.isclose(scores[(0, 1, "observed")][1] + scores[(1, 0, "observed")][1], 1.0)
    assert np.isclose(scores[(2, 3, "observed")][1] + scores[(3, 2, "observed")][1], 1.0)


def test_go_scale_is_applied_after_standardization() -> None:
    nodes = pd.DataFrame(
        {
            "domain": ["graphx/a.h5ad", "graphx/a.h5ad", "graphx/b.h5ad", "graphx/b.h5ad"],
            "species": ["species_a", "species_a", "species_b", "species_b"],
            "latent_mean": [
                [0.0, 1.0, 4.0],
                [1.0, 2.0, 3.0],
                [2.0, 3.0, 2.0],
                [3.0, 4.0, 1.0],
            ],
        }
    )
    canonical = SimpleNamespace(
        nodes=nodes,
        manifest={
            "node_features": {
                "feature_slices": {"pca": [0, 1], "go": [1, 3]},
                "groups": {
                    "graphx_a": {
                        "cells": 2,
                        "species": "species_a",
                        "selected_go_terms": ["GO:1", "GO:2"],
                    },
                    "graphx_b": {
                        "cells": 2,
                        "species": "species_b",
                        "selected_go_terms": ["GO:3", "GO:4"],
                    },
                },
            }
        },
    )
    baseline_spec = {
        "feature_view": "full",
        "track": "baseline",
        "target": "none",
        "mode": "baseline",
        "level": 0.0,
    }
    scale_spec = {
        "feature_view": "full",
        "track": "prior_robustness",
        "target": "go",
        "mode": "scale",
        "level": 2.0,
    }

    baseline, _ = transform_features(canonical, baseline_spec, 2401)
    scaled, audit = transform_features(canonical, scale_spec, 2401)

    assert np.array_equal(scaled[:, :1], baseline[:, :1])
    assert np.array_equal(scaled[:, 1:], baseline[:, 1:] * 2.0)
    assert audit["affected_group_terms"] == 4


def test_fixed_top_k_caps_each_source_and_renormalizes_rows() -> None:
    edge_ids = [f"edge_{index}" for index in range(6)]
    edges = pd.DataFrame(
        {
            "edge_id": edge_ids,
            "src": [0, 0, 0, 1, 1, 1],
            "dst": [1, 2, 3, 0, 2, 3],
            "condition": ["observed"] * 6,
            "relation_type": ["static_similarity"] * 6,
            "transition_prob_mean": [0.50, 0.30, 0.20, 0.60, 0.25, 0.15],
            "transition_prob_q05": [0.40, 0.20, 0.10, 0.50, 0.15, 0.05],
            "transition_prob_q95": [0.60, 0.40, 0.30, 0.70, 0.35, 0.25],
            "mass_flux_mean": [0.0] * 6,
            "mass_flux_q05": [0.0] * 6,
            "mass_flux_q95": [0.0] * 6,
        }
    )
    posterior = PosteriorResult(
        edges=edges,
        evidence=pd.DataFrame({"edge_id": edge_ids, "evidence_type": ["x"] * 6}),
        posterior_parameters=pd.DataFrame(
            {"edge_id": edge_ids, "evidence_type": ["x"] * 6}
        ),
        diagnostics={"posterior_edges": 6},
    )
    data = _synthetic_data(n_nodes=4)

    result = _fixed_top_k(posterior, data, k=2)

    assert result.edges.groupby("src").size().le(2).all()
    assert np.allclose(
        result.edges.groupby("src")["transition_prob_mean"].sum().to_numpy(),
        1.0,
    )
    assert set(result.edges["edge_id"]) == {"edge_0", "edge_1", "edge_3", "edge_4"}
    assert set(result.evidence["edge_id"]) == set(result.edges["edge_id"])
    assert set(result.posterior_parameters["edge_id"]) == set(result.edges["edge_id"])
    assert result.diagnostics["fixed_per_source_k"] == 2
    assert result.diagnostics["posterior_edges_before_fixed_top_k"] == 6
    assert result.diagnostics["posterior_edges"] == 4
    assert result.diagnostics["maximum_transition_row_sum_error"] < 1e-12


def test_edges_only_posterior_matches_canonical_edge_calculation(
    tmp_path: Path,
) -> None:
    context = _synthetic_context(tmp_path)
    config = replace(context.config, posterior_samples=8)

    canonical = infer_transport_posterior(
        context.data, context.support.candidates, config
    )
    edges_only = infer_transport_edges_only(
        context.data, context.support.candidates, config
    )

    pd.testing.assert_frame_equal(
        edges_only.edges,
        canonical.edges,
        check_dtype=True,
        check_exact=True,
    )
    assert edges_only.diagnostics["posterior_edges"] == canonical.diagnostics[
        "posterior_edges"
    ]
    assert edges_only.diagnostics["maximum_transition_row_sum_error"] == (
        canonical.diagnostics["maximum_transition_row_sum_error"]
    )


def test_paired_summary_uses_seed_paired_delta_and_retention() -> None:
    common = {
        "benchmark": "graph1",
        "feature_view": "full",
        "edge_mode": "directed_relation",
    }
    raw = pd.DataFrame(
        [
            {
                **common,
                "condition_id": "full",
                "track": "baseline",
                "target": "none",
                "mode": "baseline",
                "level": 0.0,
                "seed": 42,
                "ari": 0.50,
                "ami": 0.40,
            },
            {
                **common,
                "condition_id": "full",
                "track": "baseline",
                "target": "none",
                "mode": "baseline",
                "level": 0.0,
                "seed": 43,
                "ari": 0.40,
                "ami": 0.30,
            },
            {
                **common,
                "condition_id": "evidence__without_ontology",
                "track": "evidence",
                "target": "ontology",
                "mode": "remove",
                "level": 1.0,
                "seed": 42,
                "ari": 0.25,
                "ami": 0.20,
            },
            {
                **common,
                "condition_id": "evidence__without_ontology",
                "track": "evidence",
                "target": "ontology",
                "mode": "remove",
                "level": 1.0,
                "seed": 43,
                "ari": 0.60,
                "ami": 0.45,
            },
        ]
    )

    summary = _paired_summary(raw)
    variant = summary.loc[
        summary["condition_id"].eq("evidence__without_ontology")
    ].iloc[0]

    assert variant["seeds"] == 2
    assert np.isclose(variant["ari_mean"], 0.425)
    assert np.isclose(variant["delta_ari_mean"], -0.025)
    assert np.isclose(variant["delta_ami_mean"], -0.025)
    assert np.isclose(variant["ari_retention_mean"], 1.0)
    assert variant["wins_vs_full"] == 1
    assert variant["losses_vs_full"] == 1
