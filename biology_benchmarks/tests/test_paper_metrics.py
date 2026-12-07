from __future__ import annotations

import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_paper_metrics_match_frozen_source_summaries():
    paper = {metric["id"]: metric for metric in _json(ROOT / "paper_metrics.json")["metrics"]}
    topology = _json(ROOT / "runs/pta_tree_uniform_strict_v2/aggregate/summary.json")
    semantic = _json(ROOT / "runs/semantic_external_graph3_v1/summary.json")
    edge = _json(ROOT / "runs/cross_edge_semantics_external_graph3_v2/summary.json")

    topology_source = topology["metrics"]["wrong_minus_true_nb_nll|exhaustive_wrong_mean"]
    assert paper["evolutionary_topology_penalty"]["mean"] == pytest.approx(topology_source["mean"])
    assert paper["evolutionary_topology_penalty"]["ci95"] == pytest.approx(
        [topology_source["ci95_low"], topology_source["ci95_high"]]
    )

    semantic_source = semantic["metrics"]["dogma"]["macro_f1"]
    assert paper["external_label_strict_semantic_transfer"]["mean"] == pytest.approx(
        semantic_source["mean"]
    )
    assert paper["external_label_strict_semantic_transfer"]["ci95"] == pytest.approx(
        [semantic_source["ci95_low"], semantic_source["ci95_high"]]
    )

    assert paper["external_cross_edge_semantic_precision"]["mean"] == pytest.approx(
        edge["exact_ontology_term_precision"]
    )
    assert paper["external_cross_edge_semantic_precision"]["ci95"] == pytest.approx(
        [edge["ci95_low"], edge["ci95_high"]]
    )
