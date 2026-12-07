from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_opc_temporal_gene_holdout_transport import (
    EXCLUDED_MARKERS,
    _sparse_sinkhorn,
    assign_gene_roles,
    gene_bucket,
    weighted_energy_distance,
)


def _toy_var() -> pd.DataFrame:
    rows = []
    index = []
    for number in range(600):
        index.append(f"ENSMUSG{number:011d}")
        rows.append({
            "gene_short_name": f"Gene{number}",
            "chromosome_name": str(number % 19 + 1),
            "feature_biotype": "protein_coding",
        })
    rows[0]["gene_short_name"] = next(iter(EXCLUDED_MARKERS))
    rows[1]["gene_short_name"] = "Rpl10"
    rows[2]["chromosome_name"] = "X"
    return pd.DataFrame(rows, index=index)


def test_gene_partition_is_deterministic_disjoint_and_marker_free() -> None:
    first = assign_gene_roles(_toy_var())
    second = assign_gene_roles(_toy_var())
    pd.testing.assert_frame_equal(first, second)
    assert set(first.role) == {"construction", "calibration", "outcome"}
    assert not set(first.symbol) & EXCLUDED_MARKERS
    assert "Rpl10" not in set(first.symbol)
    assert set(first.loc[first.role.eq("construction"), "construction_block"]) == {0, 1, 2}


def test_gene_bucket_ignores_ensembl_version_suffix() -> None:
    assert gene_bucket("ENSMUSG00000000001") == gene_bucket("ENSMUSG00000000001.17")


def test_sparse_sinkhorn_preserves_support_and_row_masses() -> None:
    support = np.asarray([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=bool)
    kernel = np.asarray([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 2.0]])
    row_mass = np.asarray([0.2, 0.3, 0.5])
    col_mass = np.asarray([0.4, 0.2, 0.4])
    coupling = _sparse_sinkhorn(kernel, support, row_mass, col_mass)
    assert np.all(coupling[~support] == 0)
    np.testing.assert_allclose(coupling.sum(axis=1), row_mass, atol=1e-6)
    np.testing.assert_allclose(coupling.sum(axis=0), col_mass, atol=1e-4)


def test_weighted_energy_is_zero_for_identical_distributions() -> None:
    values = np.asarray([[0.0, 0.0], [1.0, 2.0], [4.0, 1.0]])
    mass = np.asarray([1.0, 2.0, 1.0])
    assert weighted_energy_distance(values, values, mass, mass) == 0.0


def test_weighted_energy_increases_for_shifted_distribution() -> None:
    values = np.asarray([[0.0], [1.0], [2.0]])
    mass = np.ones(3)
    assert weighted_energy_distance(values + 5.0, values, mass, mass) > 0.0
