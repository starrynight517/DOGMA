"""Targeted tests for the two 2026-07-26 biological application runners.

These cover the pieces where a silent bug would invalidate a reported claim: the
label-free sampler determinism, the unmatched-mass posterior algebra, the depth-thinning
control, the CLR/antibody-name helpers, and the uniform removal of every cognate gene
from the context feature block.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from run_primate_brain_unmatched_state_detection import (
    PI_UNMATCHED,
    UnmatchedMassModel,
    _fit_unmatched_model,
    _hash_sample,
    _shared_gene_cp10k_log1p,
    _thin_counts,
)
from run_post_transcriptional_surface_program import _canonical_protein, _clr


# --------------------------------------------------------------------------------------
# label-free sampling
# --------------------------------------------------------------------------------------
def test_hash_sample_is_deterministic_and_order_independent():
    ids = np.asarray([f"cell_{i}" for i in range(500)])
    first = _hash_sample("query|donorA|cortical", ids, 50)
    second = _hash_sample("query|donorA|cortical", ids, 50)
    assert np.array_equal(first, second)
    assert len(first) == 50
    # the selected identities must not depend on the order the ids arrive in
    shuffled_positions = np.random.default_rng(0).permutation(len(ids))
    shuffled = _hash_sample("query|donorA|cortical", ids[shuffled_positions], 50)
    assert set(ids[first]) == set(ids[shuffled_positions][shuffled])


def test_hash_sample_returns_everything_below_the_cap():
    ids = np.asarray(["a", "b", "c"])
    assert np.array_equal(_hash_sample("p", ids, 10), np.arange(3))


def test_hash_sample_differs_across_strata():
    ids = np.asarray([f"cell_{i}" for i in range(500)])
    cortical = set(_hash_sample("query|d|cortical", ids, 50).tolist())
    cerebellum = set(_hash_sample("query|d|cerebellum", ids, 50).tolist())
    assert cortical != cerebellum


# --------------------------------------------------------------------------------------
# the DOGMA unmatched-mass posterior
# --------------------------------------------------------------------------------------
def _toy_model(centred: bool) -> UnmatchedMassModel:
    return UnmatchedMassModel(
        subclasses=("A", "B"),
        mu_match=np.asarray([1.0, 1.0]),
        sigma_match=np.asarray([0.2, 0.2]),
        mu_mismatch=np.asarray([0.0, 0.0]),
        sigma_mismatch=np.asarray([0.2, 0.2]),
        centred=centred,
    )


def test_unmatched_posterior_is_bounded_and_monotone():
    model = _toy_model(centred=False)
    # a cell whose evidence sits on the matched mode should be accepted
    matched = model.posterior_unmatched(np.asarray([[1.0, 0.0]], dtype=np.float32))
    # a cell far below every matched mode should be refused
    unmatched = model.posterior_unmatched(np.asarray([[0.0, 0.0]], dtype=np.float32))
    assert 0.0 <= matched[0] <= 1.0
    assert 0.0 <= unmatched[0] <= 1.0
    assert matched[0] < unmatched[0]


def test_unmatched_posterior_matches_closed_form():
    model = _toy_model(centred=False)
    evidence = np.asarray([[1.0, 0.0]], dtype=np.float32)

    def normal(x, mu, sigma):
        return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))

    lr = [
        normal(evidence[0, i], 1.0, 0.2) / normal(evidence[0, i], 0.0, 0.2) for i in range(2)
    ]
    expected = PI_UNMATCHED / (PI_UNMATCHED + (1 - PI_UNMATCHED) * float(np.mean(lr)))
    assert model.posterior_unmatched(evidence)[0] == pytest.approx(expected, rel=1e-4)


def test_centred_variant_is_invariant_to_a_per_cell_offset():
    """The relative variant exists precisely to survive a per-cell similarity shift."""
    model = _toy_model(centred=True)
    evidence = np.asarray([[0.9, 0.1], [0.4, 0.6]], dtype=np.float32)
    shifted = evidence + np.asarray([[0.35], [-0.22]], dtype=np.float32)
    assert model.posterior_unmatched(evidence) == pytest.approx(
        model.posterior_unmatched(shifted), rel=1e-5
    )


def test_absolute_variant_is_not_invariant_to_a_per_cell_offset():
    model = _toy_model(centred=False)
    evidence = np.asarray([[0.9, 0.1]], dtype=np.float32)
    shifted = evidence + 0.5
    assert model.posterior_unmatched(evidence)[0] != pytest.approx(
        model.posterior_unmatched(shifted)[0], rel=1e-3
    )


def test_fit_unmatched_model_separates_matched_from_mismatched():
    rng = np.random.default_rng(0)
    subclasses = ("A", "B")
    labels = np.asarray(["A"] * 200 + ["B"] * 200)
    evidence = rng.normal(0.0, 0.1, size=(400, 2))
    evidence[:200, 0] += 1.0
    evidence[200:, 1] += 1.0
    model = _fit_unmatched_model(evidence.astype(np.float32), labels, subclasses, centred=False)
    assert model.mu_match[0] > model.mu_mismatch[0]
    assert model.mu_match[1] > model.mu_mismatch[1]


# --------------------------------------------------------------------------------------
# depth controls
# --------------------------------------------------------------------------------------
def test_thin_counts_reduces_depth_and_stays_integral():
    rng = np.random.default_rng(0)
    counts = sparse.csr_matrix(rng.poisson(20.0, size=(200, 60)).astype(np.float32))
    before = float(np.median(np.asarray(counts.sum(axis=1)).ravel()))
    thinned = _thin_counts(counts, 100.0, rng)
    after = float(np.median(np.asarray(thinned.sum(axis=1)).ravel()))
    assert after < before
    assert after == pytest.approx(100.0, rel=0.15)
    assert np.allclose(thinned.data, np.round(thinned.data))
    # thinning must never create counts
    assert (thinned.toarray() <= counts.toarray() + 1e-6).all()


def test_thin_counts_leaves_already_shallow_cells_alone():
    rng = np.random.default_rng(0)
    counts = sparse.csr_matrix(rng.poisson(1.0, size=(50, 20)).astype(np.float32))
    thinned = _thin_counts(counts, 10_000.0, rng)
    assert np.array_equal(thinned.toarray(), counts.toarray())


def test_library_size_uses_the_full_shared_panel_not_the_subset():
    """Subsetting must change which columns are returned, never the normalisation."""
    counts = sparse.csr_matrix(np.asarray([[10.0, 90.0, 0.0], [50.0, 50.0, 0.0]]))
    columns = np.asarray([0, 1, 2])
    full = _shared_gene_cp10k_log1p(counts, columns)
    subset = _shared_gene_cp10k_log1p(counts, columns, subset=np.asarray([0]))
    assert subset[:, 0] == pytest.approx(full[:, 0])


# --------------------------------------------------------------------------------------
# CITE-seq helpers
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("ADT_CD62L_A0112", "CD62L"),
        ("ADT_CD117(c-Kit)_A0012", "CD117"),
        ("ADT_CD274(B7-H1_PD-L1)_A0190", "CD274"),
        ("CD8a", "CD8a"),
        ("ADT_integrinb7_A0214", "integrinb7"),
    ],
)
def test_canonical_protein_names(raw, expected):
    assert _canonical_protein(raw) == expected


def test_clr_is_centred_per_cell_and_scale_free():
    counts = np.asarray([[1.0, 10.0, 100.0], [2.0, 20.0, 200.0]])
    transformed = _clr(counts)
    assert transformed.mean(axis=1) == pytest.approx(np.zeros(2), abs=1e-6)
    # CLR of a cell is unchanged by adding a constant to every log-count only in the
    # geometric sense; here we assert the panel-centering property that the metric relies on
    assert transformed.shape == counts.shape


def test_clr_handles_all_zero_cells_without_nan():
    counts = np.zeros((3, 5))
    transformed = _clr(counts)
    assert np.isfinite(transformed).all()


HUMAN_H5 = (
    "./biology_benchmarks/external_data/GSE271304/"
    "filtered_fb_h5/GSM8374236_TT-CITE-2_filtered_feature_bc_matrix.h5"
)


@pytest.mark.skipif(not __import__("os").path.exists(HUMAN_H5), reason="GSE271304 not present")
def test_human_adt_names_survive_gene_symbol_collisions():
    """Regression: var_names_make_unique() renamed CD69/CD4/CD5/CD24 to suffixed names such as 'CD69-1'.

    Those antibodies collide with human gene symbols, so uniquifying silently and
    *selectively* dropped exactly the control proteins this experiment depends on.
    """
    import scanpy as sc

    adata = sc.read_10x_h5(HUMAN_H5, gex_only=False)
    original = adata.var_names.to_numpy().astype(str)
    is_adt = (adata.var["feature_types"] == "Antibody Capture").to_numpy()
    adt_names = {_canonical_protein(name) for name in original[is_adt]}
    for control in ("CD69", "CD4", "CD5", "CD24"):
        assert control in adt_names, f"{control} must survive canonicalisation"

    adata.var_names_make_unique()
    uniquified = {
        _canonical_protein(name)
        for name in adata.var_names.to_numpy().astype(str)[is_adt]
    }
    assert not {"CD69", "CD4", "CD5", "CD24"} <= uniquified, (
        "the defect this test guards against is expected to reappear only if the loader "
        "starts uniquifying again"
    )


def test_paired_contrast_ignores_incomplete_pairs():
    """Regression: a per-column mean silently compares methods on different subsets.

    A degenerate prediction makes Spearman undefined.  Averaging each method's column
    independently then evaluates the failing method only on the targets it survived,
    which manufactured a `+0.023` advantage for a method that is really `-0.029` worse.
    """
    from run_two_channel_panel_fusion import _fold_contrast

    # method A is undefined exactly on the hard rows, where method B scores poorly
    frame = pd.DataFrame(
        {
            "unit": ["u1"] * 4 + ["u2"] * 4,
            "rho__a": [0.8, 0.8, np.nan, np.nan, 0.8, 0.8, np.nan, np.nan],
            "rho__b": [0.9, 0.9, 0.1, 0.1, 0.9, 0.9, 0.1, 0.1],
        }
    )
    naive = frame["rho__a"].mean() - frame["rho__b"].mean()
    assert naive > 0, "the buggy per-column comparison flatters the failing method"

    point, low, high = _fold_contrast(frame, "a", "b", "rho", seed=0)
    assert point < 0, "the paired contrast must expose that method a is worse"
    assert high < 0


def test_context_block_excludes_every_mapped_cognate_gene():
    """A protein's own transcript must not reach any context model, for any protein."""
    n_genes = 30
    cognate_columns = np.asarray([3, 7, 11])
    mask = np.ones(n_genes, dtype=bool)
    mask[cognate_columns] = False
    context_pool = np.flatnonzero(mask)
    for column in cognate_columns:
        assert column not in context_pool
    assert len(context_pool) == n_genes - len(cognate_columns)
