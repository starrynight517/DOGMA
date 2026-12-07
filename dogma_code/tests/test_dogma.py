from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dogma.config import PipelineConfig
from dogma.data.registry import BenchmarkData
from dogma.data.schema import CapabilityReport, SplitDefinition
from dogma.data.splits import (
    nested_stratified_subset,
    paper_stratified_split,
    reference_visibility,
)
from dogma.downstream.evaluation import (
    SupervisedBasisTransport,
    SupervisedTransport,
    SupervisedGATv2,
    SupervisedRelationGATv2,
    _inverse_sqrt_class_weights,
)
from dogma.downstream.multiview import (
    SupervisedMultiViewRelation,
    ZeroShotMultiViewRelation,
)
from dogma.evidence.base import CandidateEdge, EvidenceRecord
from dogma.evidence.weak_pseudotime import infer_weak_pseudotime_reliability
from dogma.freeze.validator import validate_artifact
from dogma.freeze.writer import write_frozen_artifact
from dogma.transport.posterior import infer_transport_posterior
from dogma.reliability.calibration import evidence_fusion_contribution
from dogma.transport.support import (
    SupportResult,
    _add_candidate,
    _apply_cross_domain_capacity_control,
    _retain_ontology_pair,
    _within_domain_support,
)
from fixed_optuna_protocol import FixedOptunaProtocol
from run_foundation_fixed_protocol import zero_shot_training_cells
from run_multiview_architecture_screen import summarize as summarize_multiview_screen


def test_pipeline_defaults_are_full_reference_and_signed_posterior() -> None:
    config = PipelineConfig(
        data_root=Path("data"),
        ontology_path=Path("cl.owl"),
        output_root=Path("runs"),
    )
    assert config.pca_feature_dim == 100
    assert config.reference_cell_ratio == 1.0
    assert config.posterior_fusion_mode == "signed_logit"


def _record(score: float, evidence_type: str = "expression_mnn") -> EvidenceRecord:
    return EvidenceRecord(
        evidence_type=evidence_type,
        raw_score=score,
        normalized_score=score,
        reliability_alpha=8.0,
        reliability_beta=2.0,
        outlier_prior=0.08,
        time_scale="static",
        source_asset="synthetic",
    )


def _nodes() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "node_index": np.arange(4),
            "node_id": [f"node_{index}" for index in range(4)],
            "source_cell_id": [f"cell_{index}" for index in range(4)],
            "dataset": "synthetic",
            "benchmark": "graph1",
            "domain": ["a", "a", "b", "b"],
            "species": ["Homo_sapiens"] * 4,
            "donor": ["d1", "d2", "d1", "d2"],
            "batch": ["b1", "b2", "b1", "b2"],
            "condition": ["control", "control", "treated", "treated"],
            "cell_type": ["type_a", "type_a", "type_b", "type_b"],
            "cell_type_ontology_term_id": ["CL:0000000"] * 4,
            "development_stage": ["adult"] * 4,
            "sex": ["female"] * 4,
            "tissue": ["blood"] * 4,
            "leiden": ["0", "0", "1", "1"],
            "sample_weeks": [np.nan] * 4,
            "mean_pseudotime": [np.nan] * 4,
            "Pseudotime_bin": [np.nan] * 4,
            "curve1": [np.nan] * 4,
            "curve2": [np.nan] * 4,
            "Lineage_by_genotype": [np.nan] * 4,
            "Lineage_by_genotypeSlingshot": [np.nan] * 4,
        }
    )


def _data() -> BenchmarkData:
    return BenchmarkData(
        benchmark="graph1",
        nodes=_nodes(),
        features=np.asarray(
            [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]], dtype=np.float32
        ),
        expression_groups=(),
        capability_report=CapabilityReport(assets=()),
        data_hash="synthetic_data_hash",
    )


def _candidates() -> dict[tuple[int, int, str], CandidateEdge]:
    result: dict[tuple[int, int, str], CandidateEdge] = {}
    conditions = ["control", "control", "treated", "treated"]
    for src in range(4):
        for dst in ((src + 1) % 4, (src + 2) % 4):
            edge = CandidateEdge(
                src=src,
                dst=dst,
                relation_type="static_similarity",
                condition=conditions[src],
            )
            edge.add(_record(0.9 if dst == (src + 1) % 4 else 0.4))
            result[(src, dst, conditions[src])] = edge
    return result


def test_transition_rows_normalize_but_mass_flux_uses_source_mass(tmp_path: Path) -> None:
    config = PipelineConfig(
        data_root=tmp_path,
        ontology_path=tmp_path / "cl.owl",
        output_root=tmp_path,
        posterior_samples=64,
    )
    posterior = infer_transport_posterior(_data(), _candidates(), config)
    transition = posterior.edges.groupby("src")["transition_prob_mean"].sum()
    flux = posterior.edges.groupby("src")["mass_flux_mean"].sum()
    assert np.allclose(transition, 1.0)
    assert np.allclose(flux, 0.5)


def test_signed_evidence_fusion_has_neutral_half_probability() -> None:
    neutral = _record(0.5)
    positive = _record(0.9)
    negative = _record(0.1)
    assert abs(evidence_fusion_contribution(neutral, 0.8, "signed_logit")) < 1e-12
    assert evidence_fusion_contribution(positive, 0.8, "signed_logit") > 0
    assert evidence_fusion_contribution(negative, 0.8, "signed_logit") < 0


def test_signed_posterior_exposes_edge_and_row_existence(tmp_path: Path) -> None:
    config = PipelineConfig(
        data_root=tmp_path,
        ontology_path=tmp_path / "cl.owl",
        output_root=tmp_path,
        posterior_samples=64,
        posterior_temperature=1.0,
        posterior_fusion_mode="signed_logit",
        posterior_null_logit=0.0,
    )
    posterior = infer_transport_posterior(_data(), _candidates(), config)
    assert "source_no_edge_prob" in posterior.edges
    assert posterior.edges["existence_prob"].between(0.0, 1.0).all()
    assert posterior.edges["source_no_edge_prob"].between(0.0, 1.0).all()
    for _, frame in posterior.edges.groupby("src"):
        preferred = frame.loc[frame["transition_prob_mean"].idxmax()]
        assert preferred["support_logit"] > frame["support_logit"].min()


def test_cross_capacity_control_enforces_reciprocal_cluster_gate_and_degree_cap(
    tmp_path: Path,
) -> None:
    data = _data()
    data.nodes["leiden"] = ["0", "1", "0", "1"]
    candidates: dict[tuple[int, int, str], CandidateEdge] = {}
    for left in (0, 1):
        for right in (2, 3):
            score = 0.95 if data.nodes.at[left, "leiden"] == data.nodes.at[right, "leiden"] else 0.60
            for src, dst in ((left, right), (right, left)):
                edge = _add_candidate(
                    candidates,
                    src=src,
                    dst=dst,
                    relation_type="static_similarity",
                    condition=str(data.nodes.at[src, "condition"]),
                )
                edge.add(_record(score, "cross_tissue_expression"))
    config = PipelineConfig(
        data_root=tmp_path,
        ontology_path=tmp_path / "cl.owl",
        output_root=tmp_path,
        cross_control_mode="cluster_budget",
        cross_budget_rho=1.0,
        cross_max_degree=1,
        cross_cluster_top_k=1,
    )
    diagnostics = _apply_cross_domain_capacity_control(data, config, candidates)
    assert diagnostics["selected_undirected"] == 2
    assert diagnostics["maximum_realized_degree"] == 1
    for edge in candidates.values():
        assert data.nodes.at[edge.src, "leiden"] == data.nodes.at[edge.dst, "leiden"]


def test_cross_capacity_annotation_retains_core_and_bridge_edges(tmp_path: Path) -> None:
    data = _data()
    candidates: dict[tuple[int, int, str], CandidateEdge] = {}
    for left in (0, 1):
        for right in (2, 3):
            for src, dst in ((left, right), (right, left)):
                edge = _add_candidate(
                    candidates,
                    src=src,
                    dst=dst,
                    relation_type="cross_domain_similarity",
                    condition=str(data.nodes.at[src, "condition"]),
                )
                edge.add(_record(0.9 - 0.1 * abs(left - (right - 2)), "cross_tissue_expression"))
    before = len(candidates)
    config = PipelineConfig(
        data_root=tmp_path,
        ontology_path=tmp_path / "cl.owl",
        output_root=tmp_path,
        cross_control_mode="annotate_budget",
        cross_budget_rho=1.0,
        cross_max_degree=1,
    )
    diagnostics = _apply_cross_domain_capacity_control(data, config, candidates)
    assert len(candidates) == before
    assert diagnostics["noncore_action"] == "annotated_bridge"
    tiers = {edge.relation_type.rsplit("_", 1)[-1] for edge in candidates.values()}
    assert tiers == {"core", "bridge"}


def test_condition_specific_edges_are_not_coalesced() -> None:
    candidates: dict[tuple[int, int, str], CandidateEdge] = {}
    _add_candidate(
        candidates,
        src=0,
        dst=1,
        relation_type="perturbation_response",
        condition="control",
    )
    _add_candidate(
        candidates,
        src=0,
        dst=1,
        relation_type="perturbation_response",
        condition="treated",
    )
    assert len(candidates) == 2


def test_unseen_classes_have_zero_ontology_visibility() -> None:
    labels = np.asarray(["seen", "seen", "unseen", "unseen"])
    visibility = reference_visibility(
        labels,
        seed=42,
        seen_classes=("seen",),
        reference_ratio=1.0,
    )
    assert visibility.tolist() == [True, True, False, False]


def test_reference_ratio_subsets_are_stratified_and_nested() -> None:
    labels = np.asarray(["a"] * 10 + ["b"] * 5 + ["c"])
    indices = np.arange(len(labels), dtype=np.int64)
    ten = nested_stratified_subset(indices, labels, ratio=0.10, seed=42)
    twenty_five = nested_stratified_subset(indices, labels, ratio=0.25, seed=42)
    full = nested_stratified_subset(indices, labels, ratio=1.0, seed=42)
    assert set(ten).issubset(set(twenty_five))
    assert set(twenty_five).issubset(set(full))
    assert set(labels[ten]) == {"a", "b", "c"}
    assert np.array_equal(full, indices)


def test_ontology_dropout_mask_is_deterministic_symmetric_and_nested(tmp_path: Path) -> None:
    common = dict(
        data_root=tmp_path,
        ontology_path=tmp_path / "cl.owl",
        output_root=tmp_path,
        ontology_dropout_seed=91,
    )
    masks = {}
    for dropout in (0.2, 0.4, 0.6, 0.8):
        config = PipelineConfig(**common, ontology_edge_dropout=dropout)
        kept = {
            pair
            for pair in ((left, right) for left in range(20) for right in range(left + 1, 20))
            if _retain_ontology_pair(*pair, config)
        }
        masks[dropout] = kept
        assert all(
            _retain_ontology_pair(right, left, config)
            == _retain_ontology_pair(left, right, config)
            for left, right in kept
        )
    assert masks[0.8].issubset(masks[0.6])
    assert masks[0.6].issubset(masks[0.4])
    assert masks[0.4].issubset(masks[0.2])


def test_topology_uses_pca_slice_not_appended_go_features(tmp_path: Path) -> None:
    base = _data()
    base.feature_metadata = {"feature_slices": {"pca": [0, 2], "go": [2, 2]}}
    augmented = _data()
    augmented.features = np.concatenate(
        [
            augmented.features,
            np.asarray([[100.0], [-100.0], [100.0], [-100.0]], dtype=np.float32),
        ],
        axis=1,
    )
    augmented.feature_metadata = {
        "feature_slices": {"pca": [0, 2], "go": [2, 3]}
    }
    config = PipelineConfig(
        data_root=tmp_path,
        ontology_path=tmp_path / "cl.owl",
        output_root=tmp_path,
        mnn_k=1,
        support_k=1,
    )
    base_candidates: dict[tuple[int, int, str], CandidateEdge] = {}
    augmented_candidates: dict[tuple[int, int, str], CandidateEdge] = {}
    _within_domain_support(base, config, base_candidates)
    _within_domain_support(augmented, config, augmented_candidates)
    assert set(base_candidates) == set(augmented_candidates)


def test_fixed_zero_shot_split_uses_only_requested_evaluation_cells(tmp_path: Path) -> None:
    protocol = FixedOptunaProtocol(
        artifact_dir=tmp_path,
        benchmark="graph1",
        train_indices=np.asarray([0, 1]),
        validation_indices=np.asarray([2, 3]),
        test_indices=np.asarray([4, 5]),
        ontology_reference_indices=np.asarray([0, 1]),
        zero_shot_seen_indices=np.asarray([0, 1]),
        zero_shot_unseen_indices=np.asarray([2, 3, 4, 5]),
        seen_class_names=("seen",),
        unseen_class_names=("u1", "u2"),
        audit={},
    )
    labels = ["CL:seen", "CL:seen", "CL:u1", "CL:u2", "CL:u1", "CL:u2"]

    validation = protocol.make_zero_shot_split(labels, evaluation_split="validation")
    test = protocol.make_zero_shot_split(labels, evaluation_split="test")

    assert validation["seen_indices"] == [0, 1]
    assert validation["unseen_indices"] == [2, 3]
    assert test["unseen_indices"] == [4, 5]
    assert validation["evaluation_split"] == "validation"


def test_paper_split_keeps_singleton_class_in_training() -> None:
    labels = np.asarray(["rare"] + ["common"] * 20)
    split = paper_stratified_split(labels, seed=42)
    assert 0 in split.train_indices
    assert 0 not in split.validation_indices
    assert 0 not in split.test_indices
    combined = np.concatenate(
        [split.train_indices, split.validation_indices, split.test_indices]
    )
    assert sorted(combined.tolist()) == list(range(len(labels)))


def test_shuffled_pseudotime_gets_lower_reliability() -> None:
    times = np.linspace(0.0, 1.0, 200)
    pairs = np.asarray([(index, index + 1) for index in range(199)], dtype=np.int64)
    ordered = infer_weak_pseudotime_reliability(times, pairs, seed=42)
    shuffled_times = np.random.default_rng(7).permutation(times)
    corrupted = infer_weak_pseudotime_reliability(shuffled_times, pairs, seed=42)
    assert ordered["mean"] > corrupted["mean"]
    assert ordered["mean"] <= 0.45


def test_inverse_sqrt_class_weights_upweight_rare_classes() -> None:
    labels = np.asarray([0, 0, 0, 0, 1], dtype=np.int64)
    weights = _inverse_sqrt_class_weights(
        labels, np.arange(len(labels)), n_classes=2, device=torch.device("cpu")
    )
    assert weights.shape == (2,)
    assert weights[1] > weights[0]
    assert torch.isclose(weights.mean(), torch.tensor(1.0))


def test_supervised_gatv2_accepts_scalar_edge_weights() -> None:
    model = SupervisedGATv2(input_dim=3, output_dim=2, hidden_dim=8, heads=2)
    features = torch.asarray(
        [[1.0, 0.0, 0.5], [0.8, 0.2, 0.4], [0.0, 1.0, 0.3]],
        dtype=torch.float32,
    )
    edge_index = torch.asarray([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
    edge_weight = torch.asarray([0.8, 0.8, 0.4, 0.4], dtype=torch.float32)
    output = model(features, edge_index, edge_weight)
    assert output.shape == (3, 2)
    assert torch.isfinite(output).all()


def test_relation_gatv2_accepts_typed_edge_weights() -> None:
    model = SupervisedRelationGATv2(
        input_dim=3,
        output_dim=2,
        num_relations=2,
        hidden_dim=8,
        heads=2,
    )
    features = torch.asarray(
        [[1.0, 0.0, 0.5], [0.8, 0.2, 0.4], [0.0, 1.0, 0.3]],
        dtype=torch.float32,
    )
    edge_index = torch.asarray([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
    edge_weight = torch.asarray([0.8, 0.8, 0.4, 0.4], dtype=torch.float32)
    edge_type = torch.asarray([0, 0, 1, 1], dtype=torch.long)
    output = model(features, edge_index, edge_weight, edge_type)
    assert output.shape == (3, 2)
    assert torch.isfinite(output).all()


def test_supervised_transport_accepts_directed_relation_edges() -> None:
    model = SupervisedTransport(
        input_dim=3,
        output_dim=2,
        num_relations=2,
        hidden_dim=8,
    )
    features = torch.asarray(
        [[1.0, 0.0, 0.5], [0.8, 0.2, 0.4], [0.0, 1.0, 0.3]],
        dtype=torch.float32,
    )
    edge_index = torch.asarray([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
    edge_weight = torch.asarray([0.8, 0.8, 0.4, 0.4], dtype=torch.float32)
    edge_type = torch.asarray([0, 0, 1, 1], dtype=torch.long)
    output = model(features, edge_index, edge_weight, edge_type)
    assert output.shape == (3, 2)
    assert torch.isfinite(output).all()
    output.sum().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_basis_transport_accepts_directed_relation_edges() -> None:
    model = SupervisedBasisTransport(
        input_dim=3,
        output_dim=2,
        num_relations=2,
        hidden_dim=8,
    )
    features = torch.asarray(
        [[1.0, 0.0, 0.5], [0.8, 0.2, 0.4], [0.0, 1.0, 0.3]],
        dtype=torch.float32,
    )
    edge_index = torch.asarray([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
    edge_weight = torch.asarray([0.8, 0.8, 0.4, 0.4], dtype=torch.float32)
    edge_type = torch.asarray([0, 0, 1, 1], dtype=torch.long)
    output = model(features, edge_index, edge_weight, edge_type)
    assert output.shape == (3, 2)
    assert torch.isfinite(output).all()
    output.sum().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_multiview_relation_model_preserves_shapes_and_exposes_gates() -> None:
    model = SupervisedMultiViewRelation(
        view_dims=(2, 3),
        output_dim=2,
        num_relations=2,
        hidden_dim=8,
        dropout=0.0,
        view_dropout=0.0,
        initial_relation_strength=(0.15, 0.03),
    )
    features = torch.asarray(
        [
            [1.0, 0.0, 0.5, 0.2, 0.1],
            [0.8, 0.2, 0.4, 0.3, 0.2],
            [0.0, 1.0, 0.1, 0.2, 0.5],
        ],
        dtype=torch.float32,
    )
    edge_index = torch.asarray([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
    edge_weight = torch.asarray([0.8, 0.8, 0.4, 0.4], dtype=torch.float32)
    edge_type = torch.asarray([0, 0, 1, 1], dtype=torch.long)
    output = model(features, edge_index, edge_weight, edge_type)
    assert output.shape == (3, 2)
    assert torch.isfinite(output).all()
    output.sum().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())
    summary = model.gate_summary()
    assert len(summary["view_gates"]) == 2
    assert len(summary["forward_relation_gates"]) == 2
    assert summary["forward_relation_gates"][0] > summary["forward_relation_gates"][1]


def test_zero_shot_multiview_relation_returns_embedding_and_logits() -> None:
    model = ZeroShotMultiViewRelation(
        view_dims=(2, 3),
        n_seen=3,
        num_relations=1,
        hidden_dim=8,
        dropout=0.0,
        view_dropout=0.0,
    )
    features = torch.randn(4, 5)
    edge_index = torch.asarray([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
    edge_weight = torch.ones(4)
    embedding, logits = model(features, edge_index, edge_weight)
    assert embedding.shape == (4, 8)
    assert logits.shape == (4, 3)


def test_multiview_relation_legacy_gate_mode_is_supported() -> None:
    model = SupervisedMultiViewRelation(
        view_dims=(2, 3),
        output_dim=2,
        num_relations=1,
        hidden_dim=8,
        dropout=0.0,
        view_dropout=0.0,
        gate_mode="legacy",
    )
    features = torch.randn(4, 5)
    edge_index = torch.asarray([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
    edge_weight = torch.ones(4)
    output = model(features, edge_index, edge_weight)
    assert output.shape == (4, 2)
    assert torch.isfinite(output).all()
    assert model.view_encoder.gate_mode == "legacy"


def test_multiview_summary_supports_metadata_only_screens() -> None:
    frame = pd.DataFrame(
        {
            "candidate": ["model"] * 6,
            "seed": [42, 42, 42, 43, 43, 43],
            "task": ["development_stage", "sex", "tissue"] * 2,
            "accuracy": [0.8, 0.9, 1.0, 0.7, 0.8, 0.9],
        }
    )
    summary = summarize_multiview_screen(frame, ["model"])
    assert np.isclose(summary["model"]["metadata_average_accuracy"]["mean"], 0.85)
    assert "zero_shot_ari" not in summary["model"]


def test_zero_shot_training_scope_excludes_held_out_seen_cells() -> None:
    labels = np.asarray(["seen_a", "seen_a", "seen_b", "seen_b", "unseen"])
    selected = zero_shot_training_cells(
        labels,
        ("seen_a", "seen_b"),
        np.asarray([0, 2, 4], dtype=np.int64),
    )
    assert selected.tolist() == [0, 2]


def test_frozen_artifact_round_trip(tmp_path: Path) -> None:
    ontology = tmp_path / "cl.owl"
    ontology.write_text(
        """<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
 xmlns:owl="http://www.w3.org/2002/07/owl#"
 xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
 <owl:Class rdf:about="http://purl.obolibrary.org/obo/CL_0000000" />
</rdf:RDF>
""",
        encoding="utf-8",
    )
    config = PipelineConfig(
        data_root=tmp_path,
        ontology_path=ontology,
        output_root=tmp_path,
        posterior_samples=32,
    )
    data = _data()
    posterior = infer_transport_posterior(data, _candidates(), config)
    support = SupportResult(
        candidates=_candidates(),
        mnn_edges=pd.DataFrame(
            {"src": [0, 1, 2, 3], "dst": [1, 0, 3, 2], "transition_prob": [1.0] * 4}
        ),
        diagnostics={"synthetic": True},
    )
    output = tmp_path / "artifact"
    write_frozen_artifact(
        output,
        data=data,
        config=config,
        visibility=np.asarray([True, True, False, False]),
        paper_split=SplitDefinition(
            seed=42,
            train_indices=np.asarray([0, 1]),
            validation_indices=np.asarray([2]),
            test_indices=np.asarray([3]),
        ),
        donor_split=SplitDefinition(
            seed=42,
            train_indices=np.asarray([0, 1]),
            validation_indices=np.asarray([2]),
            test_indices=np.asarray([3]),
            protocol="donor_test",
        ),
        split_hash="synthetic_split",
        seen_classes=("type_a",),
        unseen_classes=("type_b",),
        support=support,
        posterior=posterior,
    )
    validation = validate_artifact(output, verify_hashes=False)
    assert validation["valid"] is True
    assert validation["nodes"] == 4
    assert validation["maximum_transition_row_sum_error"] < 1e-6
