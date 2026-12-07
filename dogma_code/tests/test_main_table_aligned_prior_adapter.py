from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import pytest

from dogma.freeze.artifact import FrozenTransportGraph
from main_table_aligned_prior_adapter import (
    ALL_GRAPH_NAMES,
    PriorViews,
    apply_prior_residual,
    build_prior_views,
    stage_graph_names,
)


def _artifact(tmp_path: Path) -> FrozenTransportGraph:
    ontology_path = tmp_path / "ontology.owl"
    ontology_path.write_text(
        """<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
 xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
 xmlns:owl="http://www.w3.org/2002/07/owl#">
 <owl:Class rdf:about="http://example.org/CL_0000000" />
 <owl:Class rdf:about="http://example.org/CL_0000001">
  <rdfs:subClassOf rdf:resource="http://example.org/CL_0000000" />
 </owl:Class>
 <owl:Class rdf:about="http://example.org/CL_0000002">
  <rdfs:subClassOf rdf:resource="http://example.org/CL_0000000" />
 </owl:Class>
</rdf:RDF>
""",
        encoding="utf-8",
    )
    nodes = pd.DataFrame(
        {
            "domain": np.repeat(["d0", "d1", "d2"], 3),
            "species": np.repeat(
                ["Homo_sapiens", "Macaca_mulatta", "Mus_musculus"], 3
            ),
            "source_cell_id": [f"cell-{index}" for index in range(9)],
            "paper_split": ["train"] * 3 + ["validation"] * 3 + ["test"] * 3,
            "cell_type": [f"type-{index}" for index in range(9)],
            "cell_type_ontology_term_id": [f"CANARY:{index}" for index in range(9)],
            "ontology_posterior": [
                '{"CL:0000001":1.0}',
                '{"CL:0000001":0.8,"CL:0000002":0.2}',
                '{"CL:0000002":1.0}',
                '{"CL:0000001":1.0}',
                '{"CL:0000002":1.0}',
                '{"CL:0000001":0.5,"CL:0000002":0.5}',
                '{"CL:0000001":1.0}',
                '{"CL:0000002":1.0}',
                '{"unknown":1.0}',
            ],
            "mean_pseudotime": [0.0, 1.0, 2.0] + [np.nan] * 6,
            "time": [np.nan] * 3 + [3.0, 4.0, 5.0] + [np.nan] * 3,
        }
    )
    # Deliberately unrelated endpoints: the new builder must never read them.
    edges = pd.DataFrame(
        {
            "edge_id": ["edge-a", "edge-b", "edge-c"],
            "src": [8, 7, 6],
            "dst": [0, 1, 2],
            "transition_prob_mean": [0.99, 0.50, 0.01],
            "is_message_passing_edge": [True, False, True],
        }
    )
    evidence = pd.DataFrame(
        {
            "edge_id": ["not-used-1", "not-used-2", "not-used-3"],
            "evidence_type": ["evolutionary_distance"] * 3,
            "raw_score": [29.0, 90.0, 91.0],
            "normalized_score": [0.80, 0.20, 0.40],
        }
    )
    return FrozenTransportGraph(
        path=tmp_path,
        manifest={
            "benchmark": "synthetic",
            "artifact_hash": "posterior-artifact-does-not-enter-packet-hash",
            "config": {
                "ontology_path": str(ontology_path),
                "ontology_max_distance": 2,
            },
        },
        nodes=nodes,
        edges=edges,
        evidence=evidence,
        conditions=pd.DataFrame(),
    )


def _features() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(19)
    pca = rng.normal(size=(9, 100)).astype(np.float32)
    go = rng.normal(size=(9, 200)).astype(np.float32)
    return pca, go


def _empty_graph(n: int) -> sp.csr_matrix:
    return sp.csr_matrix((n, n), dtype=np.float32)


def test_stage_ladder_and_parameter_free_residual_are_node_local() -> None:
    assert stage_graph_names("base") == ()
    assert stage_graph_names("permuted_go") == ("permuted_go",)
    assert stage_graph_names("go") == ("go",)
    assert stage_graph_names("go_ontology") == ("go", "ontology")
    assert stage_graph_names("all") == ALL_GRAPH_NAMES
    with pytest.raises(ValueError, match="Unsupported"):
        stage_graph_names("unknown")

    features = np.asarray([[1.0], [2.0], [4.0]], dtype=np.float32)
    go = sp.csr_matrix(
        np.asarray([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    )
    ontology = sp.csr_matrix(
        np.asarray([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    )
    graphs = {name: _empty_graph(3) for name in (*ALL_GRAPH_NAMES, "permuted_go")}
    graphs["go"] = go
    graphs["ontology"] = ontology
    views = PriorViews(graphs=graphs, packet_hash="test", audit={})

    np.testing.assert_array_equal(
        apply_prior_residual(features, views, "base", alpha=1.0), features
    )
    observed = apply_prior_residual(features, views, "all", alpha=0.25)
    np.testing.assert_allclose(observed[:, 0], [1.5, 1.75, 4.0])


def test_residual_rejects_self_loops_and_non_normalized_views() -> None:
    features = np.eye(2, dtype=np.float32)
    self_loop = sp.eye(2, format="csr", dtype=np.float32)
    with pytest.raises(ValueError, match="self-loops"):
        apply_prior_residual(features, {"go": self_loop}, "go", alpha=0.5)
    non_normalized = sp.csr_matrix(np.asarray([[0.0, 2.0], [0.0, 0.0]]))
    with pytest.raises(ValueError, match="row-normalized"):
        apply_prior_residual(features, {"go": non_normalized}, "go", alpha=0.5)


def test_builder_rebuilds_all_support_without_dogma_endpoints(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    pca, go = _features()
    first = build_prior_views(
        artifact, pca, go, device="cpu", neighbors=1, block_size=4
    )

    assert set(first.graphs) == set((*ALL_GRAPH_NAMES, "permuted_go"))
    domains = artifact.nodes["domain"].astype(str).to_numpy()
    species = artifact.nodes["species"].astype(str).to_numpy()
    for name, graph in first.graphs.items():
        assert not np.count_nonzero(graph.diagonal()), name
        degree = np.diff(graph.indptr)
        totals = np.asarray(graph.sum(axis=1)).ravel()
        np.testing.assert_allclose(totals[degree > 0], 1.0, atol=1e-6)
    assert np.diff(first.graphs["ontology"].indptr).max(initial=0) <= 1

    within = first.graphs["within_expression"].tocoo()
    go_graph = first.graphs["go"].tocoo()
    cross = first.graphs["cross_expression"].tocoo()
    evolution = first.graphs["evolution"].tocoo()
    assert np.all(domains[within.row] == domains[within.col])
    assert np.all(domains[go_graph.row] == domains[go_graph.col])
    assert np.all(domains[cross.row] != domains[cross.col])
    assert np.all(species[evolution.row] != species[evolution.col])
    assert evolution.nnz == cross.nnz

    times = np.asarray([0.0, 1.0, 2.0, 3.0, 4.0, 5.0] + [np.nan] * 3)
    pseudotime = first.graphs["pseudotime"].tocoo()
    assert pseudotime.nnz > 0
    assert np.all(domains[pseudotime.row] == domains[pseudotime.col])
    assert np.all(times[pseudotime.col] > times[pseudotime.row])

    changed_nodes = artifact.nodes.copy(deep=True)
    changed_nodes["cell_type"] = changed_nodes["cell_type"].iloc[::-1].to_numpy()
    changed_nodes["cell_type_ontology_term_id"] = "TEST-ENDPOINT-CANARY"
    changed = FrozenTransportGraph(
        path=artifact.path,
        manifest=artifact.manifest,
        nodes=changed_nodes,
        edges=pd.DataFrame(
            {
                "edge_id": ["replacement"],
                "src": [0],
                "dst": [8],
                "transition_prob_mean": [1.0],
                "is_message_passing_edge": [True],
            }
        ),
        evidence=artifact.evidence,
        conditions=artifact.conditions,
    )
    second = build_prior_views(
        changed, pca, go, device="cpu", neighbors=1, block_size=4
    )
    assert first.packet_hash == second.packet_hash
    assert first.audit["evolution"]["dogma_endpoints_read"] is False
    assert first.audit["pseudotime"]["dogma_endpoints_read"] is False
    assert "artifact.edges" in first.audit["prohibited_inputs"]


def test_evolution_rebuild_is_invariant_to_artifact_evidence(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    pca, go = _features()
    first = build_prior_views(
        artifact, pca, go, device="cpu", neighbors=1, block_size=4
    )
    changed_evidence = artifact.evidence.copy(deep=True)
    changed_evidence.loc[changed_evidence["raw_score"].eq(29.0), "normalized_score"] = 0.05
    changed = FrozenTransportGraph(
        path=artifact.path,
        manifest=artifact.manifest,
        nodes=artifact.nodes,
        edges=artifact.edges,
        evidence=changed_evidence,
        conditions=artifact.conditions,
    )
    second = build_prior_views(
        changed, pca, go, device="cpu", neighbors=1, block_size=4
    )

    assert first.audit["graphs"]["cross_expression"]["hash"] == second.audit["graphs"][
        "cross_expression"
    ]["hash"]
    assert first.audit["graphs"]["evolution"]["hash"] == second.audit["graphs"][
        "evolution"
    ]["hash"]
    assert first.audit["evolution"]["artifact_evidence_read"] is False
    assert first.audit["evolution"]["species_pair_constants"][
        "Homo_sapiens|Macaca_mulatta"
    ] == pytest.approx(np.exp(-29.0 / 45.0))


def test_builder_requires_the_declared_pca100_go200_contract(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    with pytest.raises(ValueError, match="PCA100 and GO200"):
        build_prior_views(
            artifact,
            np.ones((9, 99), dtype=np.float32),
            np.ones((9, 200), dtype=np.float32),
            device="cpu",
            neighbors=1,
            block_size=4,
        )
