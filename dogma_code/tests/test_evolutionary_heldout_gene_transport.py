from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_evolutionary_heldout_gene_transport import (
    _add_exhaustive_wrong_means,
    _evolutionary_candidate_scores,
    build_fixed_support,
    negative_binomial_nll,
)


@dataclass(frozen=True)
class Branch:
    length: float


class ThreeLeafTree:
    def lca(self, first: str, second: str) -> str:
        if {first, second} == {"A", "B"}:
            return "AB"
        return "ROOT"

    def path_from_ancestor(self, ancestor: str, descendant: str):
        if ancestor == "AB":
            return (Branch(2.0),)
        if descendant == "C":
            return (Branch(5.0),)
        return (Branch(3.0), Branch(2.0))


def _fake_fit(eval_offset: float = 0.0):
    rng = np.random.default_rng(42)
    leaves = {}
    for species in ("A", "B", "C"):
        counts = rng.poisson(3.0, size=(8, 6)).astype(np.float32)
        counts[:, 4:] += eval_offset
        leaves[species] = SimpleNamespace(counts=sparse.csr_matrix(counts))
    return SimpleNamespace(
        data=SimpleNamespace(leaves=leaves),
        tree=ThreeLeafTree(),
    )


def test_evaluation_gene_values_do_not_change_candidate_support() -> None:
    train = np.array([0, 1, 2, 3])
    evaluation = np.array([4, 5])
    first = build_fixed_support(
        _fake_fit(0.0),
        "A",
        train,
        evaluation,
        candidate_k=3,
        svd_components=2,
        seed=7,
    )
    perturbed = build_fixed_support(
        _fake_fit(1000.0),
        "A",
        train,
        evaluation,
        candidate_k=3,
        svd_components=2,
        seed=7,
    )
    assert first.candidate_hash == perturbed.candidate_hash
    np.testing.assert_array_equal(first.candidate_indices, perturbed.candidate_indices)
    np.testing.assert_allclose(first.expression_score, perturbed.expression_score)


def test_tree_evidence_uses_patristic_distance_not_gene_values() -> None:
    support = build_fixed_support(
        _fake_fit(0.0),
        "A",
        np.array([0, 1, 2, 3]),
        np.array([4, 5]),
        candidate_k=3,
        svd_components=2,
        seed=7,
    )
    distance, score = _evolutionary_candidate_scores(_fake_fit(999.0), "A", support)
    expected = np.where(
        support.reference_cell_species[support.candidate_indices] == "B", 4.0, 10.0
    )
    np.testing.assert_allclose(distance, expected)
    np.testing.assert_allclose(score, np.exp(-expected / 45.0), rtol=1e-6)


def test_exhaustive_wrong_means_are_computed_per_paired_donor() -> None:
    rows = []
    for method, value in (
        ("dogma_wrong_chimp_mouse", 2.0),
        ("dogma_wrong_marmoset_mouse", 4.0),
        ("cached_pta_wrong_chimp_mouse", 1.0),
        ("cached_pta_wrong_marmoset_mouse", 5.0),
    ):
        rows.append(
            {
                "seed": 42,
                "species": "A",
                "donor": "D1",
                "method": method,
                "nb_nll": value,
                "cells": 8,
            }
        )
    result = _add_exhaustive_wrong_means(pd.DataFrame(rows)).set_index("method")
    assert result.at["dogma_exhaustive_wrong_mean", "nb_nll"] == 3.0
    assert result.at["cached_pta_exhaustive_wrong_mean", "nb_nll"] == 3.0


def test_negative_binomial_nll_is_finite_and_prefers_matching_mean() -> None:
    counts = np.array([[0.0, 2.0, 8.0]])
    matching = negative_binomial_nll(counts, np.array([[0.1, 2.0, 8.0]]), dispersion=20.0)
    distant = negative_binomial_nll(counts, np.array([[8.0, 8.0, 0.1]]), dispersion=20.0)
    assert np.isfinite(matching).all()
    assert matching.mean() < distant.mean()


def test_neutral_evolutionary_placeholder_has_zero_signed_logit() -> None:
    from dogma.evidence.base import EvidenceRecord
    from dogma.reliability.calibration import evidence_fusion_contribution

    record = EvidenceRecord(
        evidence_type="evolutionary_distance",
        raw_score=0.0,
        normalized_score=0.5,
        reliability_alpha=10.0,
        reliability_beta=10.0,
        outlier_prior=0.08,
        time_scale="evolutionary",
        source_asset="neutral_common_draw_control",
    )
    for reliability in (0.01, 0.5, 0.99):
        assert evidence_fusion_contribution(record, reliability, "signed_logit") == 0.0
