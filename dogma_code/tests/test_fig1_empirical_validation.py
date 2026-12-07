from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import pytest


DOGMA_CODE = Path(__file__).resolve().parents[1]
if str(DOGMA_CODE) not in sys.path:
    sys.path.insert(0, str(DOGMA_CODE))

import run_fig1_empirical_validation as fig1


def test_four_proxy_models_forward_and_parameter_count() -> None:
    cells = torch.randn(6, 5)
    adjacency = fig1.cosine_knn_adjacency(cells, k=2)

    cell_gnn = fig1.CellTokenGNN(5, 3, hidden_dim=8, layers=2, ffn_ratio=2)
    cell_transformer = fig1.CellTokenTransformer(
        5, 3, max_tokens=6, hidden_dim=8, layers=1, heads=2, ffn_ratio=2
    )
    gene_gnn = fig1.GeneTokenGNN(3, hidden_dim=8, layers=2, ffn_ratio=1)
    gene_transformer = fig1.GeneTokenTransformer(
        7, 3, hidden_dim=8, layers=1, heads=2, ffn_ratio=2
    )

    assert cell_gnn(cells, adjacency).shape == (6, 3)
    assert cell_transformer(cells).shape == (6, 3)
    expression = torch.randn(4, 7)
    gene_adjacency = fig1.correlation_gene_adjacency(expression.numpy(), k=2)
    assert gene_gnn(expression, gene_adjacency).shape == (4, 3)
    assert gene_transformer(expression).shape == (4, 3)
    for model in (cell_gnn, cell_transformer, gene_gnn, gene_transformer):
        assert fig1.count_parameters(model) == sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )


def test_topology_stats_are_derived_from_concrete_inputs() -> None:
    directed = fig1.directed_graph_topology_stats(
        np.array([0, 0, 2]),
        np.array([1, 2, 0]),
        4,
        name="fixture",
        provenance="unit-test",
    )
    assert directed["directed_edge_count"] == 3
    assert directed["out_degree_max"] == 2
    assert directed["isolated_node_count"] == 1

    matrix = sp.csr_matrix([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]])
    bipartite = fig1.feature_bipartite_topology_stats(
        matrix,
        name="fixture_bipartite",
        provenance="unit-test",
    )
    assert bipartite["nonzero_cell_feature_incidences"] == 3
    assert bipartite["directed_edge_count"] == 6
    assert bipartite["cell_node_count"] == 2
    assert bipartite["feature_node_count"] == 3
    assert bipartite["native_upstream_runtime_trace"] is False


def test_stratified_caps_preserve_input_membership_and_are_deterministic() -> None:
    indices = np.arange(12)
    labels = np.array(["a"] * 4 + ["b"] * 4 + ["c"] * 4)
    first = fig1._stratified_cap(indices, labels, 6, seed=42)
    second = fig1._stratified_cap(indices, labels, 6, seed=42)
    assert np.array_equal(first, second)
    assert len(first) == 6
    assert set(first).issubset(set(indices))
    assert set(labels[first]) == {"a", "b", "c"}

    label_free_first = fig1._label_free_cap(indices, 5, seed=43)
    label_free_second = fig1._label_free_cap(indices, 5, seed=43)
    assert np.array_equal(label_free_first, label_free_second)
    assert set(label_free_first).issubset(set(indices))


def test_fig1_artifact_contract_requires_graph3_ratio1_pca50_go200() -> None:
    nodes = pd.DataFrame(
        {
            "paper_split": ["train"] * 5001
            + ["validation"] * 2000
            + ["test"] * 2999
        }
    )
    manifest = {
        "benchmark": "graph3",
        "node_features": {
            "feature_space": "pca50_go200",
            "feature_slices": {"pca": [0, 50], "go": [50, 250]},
        },
        "config": {
            "pca_feature_dim": 50,
            "go_hvg": 200,
            "go_feature_dim": 200,
            "ontology_visibility_protocol": "paper_supervised",
            "ontology_edge_dropout": 0.0,
            "reference_cell_ratio": 1.0,
        },
    }
    contract = fig1._validate_fig1_artifact_contract(manifest, nodes)
    assert contract["validated"] is True
    manifest["config"]["pca_feature_dim"] = 100
    with pytest.raises(ValueError, match="pca_feature_dim"):
        fig1._validate_fig1_artifact_contract(manifest, nodes)


def test_prepared_forward_cpu_reports_timing_and_null_cuda_memory() -> None:
    model = torch.nn.Linear(4, 2).eval()
    prepared = torch.ones(3, 4)
    measured = fig1.measure_prepared_forward(
        model,
        lambda: model(prepared),
        device=torch.device("cpu"),
        warmup=1,
        repeats=2,
        cells_per_forward=3,
    )
    assert measured["scope"] == "prepared_forward_only"
    assert measured["warmup_iterations_excluded"] == 1
    assert measured["timed_iterations"] == 2
    assert len(measured["samples_ms"]) == 2
    assert measured["mean_ms"] >= 0
    assert measured["cuda_synchronized"] is False
    assert measured["cuda_peak_allocated_bytes"] is None
    assert measured["cuda_peak_reserved_bytes"] is None


def test_prepared_forward_checks_isolation_around_every_repeat() -> None:
    model = torch.nn.Linear(4, 2).eval()
    prepared = torch.ones(3, 4)
    phases: list[str] = []
    fig1.measure_prepared_forward(
        model,
        lambda: model(prepared),
        device=torch.device("cpu"),
        warmup=0,
        repeats=2,
        cells_per_forward=3,
        isolation_check=lambda phase: phases.append(phase) or {"busy": False},
    )
    assert phases == [
        "repeat_0:before",
        "repeat_0:after",
        "repeat_1:before",
        "repeat_1:after",
    ]


def test_cpu_preflight_has_no_gpu_identity_or_busy_warning() -> None:
    snapshot = fig1.cuda_preflight_snapshot(
        torch.device("cpu"), utilization_threshold=20.0, memory_fraction_threshold=0.1
    )
    metadata = fig1._device_metadata(torch.device("cpu"), snapshot)
    assert snapshot["performed"] is False
    assert snapshot["busy"] is False
    assert snapshot["warning"] is None
    assert metadata["cuda_device_uuid"] is None
    assert metadata["preflight"] == snapshot


def test_busy_gpu_formal_guard_requires_explicit_override() -> None:
    snapshot = {"busy": True, "warning": "selected GPU is busy"}
    with pytest.raises(fig1.GPUContaminationError, match="busy"):
        fig1.enforce_gpu_isolation(snapshot, allow_busy_gpu=False)
    fig1.enforce_gpu_isolation(snapshot, allow_busy_gpu=True)


def test_gpu_query_failure_is_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    properties = SimpleNamespace(
        uuid="GPU-example",
        name="fixture",
        total_memory=1024,
        pci_domain_id=0,
        pci_bus_id=1,
        pci_device_id=2,
    )
    monkeypatch.setattr(fig1.torch.cuda, "get_device_properties", lambda _: properties)

    def unavailable(*args: object, **kwargs: object) -> object:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(fig1.subprocess, "run", unavailable)
    snapshot = fig1.cuda_preflight_snapshot(
        torch.device("cuda:0"),
        utilization_threshold=20.0,
        memory_fraction_threshold=0.1,
    )
    assert snapshot["busy"] is True
    assert "could not be verified" in snapshot["warning"]
    with pytest.raises(fig1.GPUContaminationError, match="verified"):
        fig1.enforce_gpu_isolation(snapshot, allow_busy_gpu=False)


def test_paper_parameter_conflict_is_explicit() -> None:
    conflict = fig1.PAPER_REFERENCE["parameter_annotation_conflict"]
    assert conflict["figure_1c_visual_annotation"]["gene_token_gnn"] == "0.5M"
    assert conflict["appendix_g_text"]["gene_token_gnn"] == "approximately 3.2M"


def test_output_keeps_paper_reference_separate_from_local_measurement(tmp_path: Path) -> None:
    fit = {
        "best_epoch": 1,
        "best_validation_accuracy": 0.5,
        "test_accuracy": 0.4,
        "test_cross_entropy": 1.2,
        "training_seconds": 0.1,
        "epochs_completed": 1,
        "history": [],
    }
    timing = {
        "mean_ms": 1.0,
        "median_ms": 0.9,
        "p95_ms": 1.1,
        "mean_ms_per_cell": 0.1,
        "cells_per_forward": 10,
        "cuda_peak_allocated_bytes": None,
        "cuda_peak_reserved_bytes": None,
        "cuda_peak_incremental_allocated_bytes": None,
        "cuda_peak_incremental_reserved_bytes": None,
    }
    topology = fig1.directed_graph_topology_stats(
        np.array([0]), np.array([1]), 2, name="dogma_fixture", provenance="unit-test"
    )
    summary = {
        "claim_boundary": "proxy, not frozen DOGMA",
        "paper_reference": fig1.PAPER_REFERENCE,
        "protocol": {
            "mode": "smoke_protocol_validation",
            "output_dir": str(tmp_path),
            "device": {"resolved_device": "cpu"},
            "seed": 42,
            "task": "fixture",
            "split": "fixture fixed split",
        },
        "data_audit": {
            "artifact": {"feature_space": "fixture_features"},
            "selected_genes": {},
            "input_footprint": {
                "cell_feature_shape": [10, 4],
                "cell_feature_bytes": 160,
                "gene_expression_shape": [0, 0],
                "gene_expression_bytes": 0,
            },
        },
        "local_measurements": {
            "models": [
                {
                    "model": "cell_token_gnn",
                    "tokenization": "cell",
                    "architecture": "fixture",
                    "token_count": 10,
                    "hidden_dim": 8,
                    "trainable_parameters": 100,
                    "trainable_parameter_bytes": 400,
                    "prepared_forward_input_bytes": 160,
                    "protocol_mode": "smoke_protocol_validation",
                    "fit": fit,
                    "timing": timing,
                    "device": "cpu",
                    "seed": 42,
                }
            ]
        },
        "topology_audit": [topology],
    }
    fig1.write_outputs(summary, tmp_path, plot=False)

    payload = json.loads((tmp_path / "summary.json").read_text())
    assert payload["paper_reference"]["reference_only_not_local_measurement"] is True
    assert payload["local_measurements"]["models"][0]["fit"]["test_accuracy"] == 0.4
    report = (tmp_path / "REPORT.md").read_text()
    assert "not frozen DOGMA" in report
    assert "paper references" in report
    assert (tmp_path / "model_metrics.csv").is_file()
    assert (tmp_path / "topology_stats.csv").is_file()
