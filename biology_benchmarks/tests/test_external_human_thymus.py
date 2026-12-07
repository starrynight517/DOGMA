from __future__ import annotations

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from dogma_bio_bench.external_human_thymus import (
    _lineage_proportions,
    _marker_state_probabilities,
    _normalize_rna,
    _read_10x_h5,
    _select_cross_residual_panel,
    _select_variable_genes,
    _state_pseudobulk_residuals,
    load_external_thymus,
)


def _write_10x_h5(path) -> None:
    feature_by_cell = sparse.csc_matrix(
        np.asarray(
            [
                [4, 0, 2],
                [0, 3, 1],
                [5, 7, 0],
                [1, 0, 2],
            ],
            dtype=np.int32,
        )
    )
    with h5py.File(path, "w") as handle:
        matrix = handle.create_group("matrix")
        matrix.create_dataset("data", data=feature_by_cell.data)
        matrix.create_dataset("indices", data=feature_by_cell.indices)
        matrix.create_dataset("indptr", data=feature_by_cell.indptr)
        matrix.create_dataset("shape", data=feature_by_cell.shape)
        matrix.create_dataset("barcodes", data=np.asarray([b"A-1", b"B-1", b"C-1"]))
        features = matrix.create_group("features")
        features.create_dataset("name", data=np.asarray([b"GENE1", b"MT-GENE", b"CD4", b"Isotype-X"]))
        features.create_dataset(
            "feature_type",
            data=np.asarray(
                [b"Gene Expression", b"Gene Expression", b"Antibody Capture", b"Antibody Capture"]
            ),
        )


def test_read_and_load_paired_10x_h5(tmp_path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    path = data_dir / "sample.h5"
    _write_10x_h5(path)
    counts, proteins, genes, protein_names, barcodes = _read_10x_h5(path)
    assert counts.shape == (3, 2)
    assert proteins.shape == (3, 2)
    assert genes.tolist() == ["GENE1", "MT-GENE"]
    assert protein_names.tolist() == ["CD4", "Isotype-X"]
    assert barcodes.tolist() == ["A-1", "B-1", "C-1"]

    manifest = pd.DataFrame(
        [
            {
                "sample": "S1",
                "geo_accession": "GSM1",
                "donor": "D1",
                "sort": "CD3_positive",
                "filename": path.name,
                "expected_bytes": path.stat().st_size,
            }
        ]
    )
    manifest_path = tmp_path / "manifest.tsv"
    manifest.to_csv(manifest_path, sep="\t", index=False)
    loaded = load_external_thymus(
        data_dir,
        manifest_path,
        min_genes=0,
        min_rna_counts=0,
        max_mito_fraction=1.0,
        min_adt_counts=0,
        max_cells_per_sample=0,
        seed=42,
    )
    assert loaded.counts.shape == (3, 2)
    assert loaded.proteins.shape == (3, 1)
    assert np.allclose(loaded.panel_inputs[:, 0], np.log1p([5, 7, 0]))
    assert loaded.isotype_names.tolist() == ["Isotype-X"]
    assert np.allclose(loaded.isotype_inputs[:, 0], np.log1p([1, 0, 2]))
    assert loaded.protein_names.tolist() == ["CD4"]
    assert loaded.obs.cell_id.tolist() == ["S1-A", "S1-B", "S1-C"]


def test_normalization_and_train_only_variable_genes() -> None:
    counts = sparse.csr_matrix(
        np.asarray(
            [
                [5, 0, 1, 9, 0],
                [0, 4, 1, 8, 0],
                [3, 1, 1, 7, 0],
                [0, 6, 1, 6, 0],
            ],
            dtype=np.int32,
        )
    )
    normalized = _normalize_rna(counts)
    assert normalized.shape == counts.shape
    assert np.all(np.isfinite(normalized.data))
    selected = _select_variable_genes(
        normalized,
        np.asarray([True, True, True, False]),
        np.asarray(["GENE1", "GENE2", "MT-NOISE", "RPL1", "GENE3"]),
        2,
    )
    assert set(selected.tolist()) == {0, 1}


def test_lineage_proportions_sum_to_one() -> None:
    proportions = _lineage_proportions(
        np.asarray([False, True, False, True]),
        np.asarray([False, False, True, True]),
    )
    assert proportions == {
        "double_negative": 0.25,
        "CD4_single_positive": 0.25,
        "CD8_single_positive": 0.25,
        "double_positive": 0.25,
    }
    assert np.isclose(sum(proportions.values()), 1.0)


def test_cross_residual_panel_uses_deployable_observations() -> None:
    rng = np.random.default_rng(7)
    observed = rng.normal(size=(500, 5))
    targets = rng.normal(scale=0.2, size=(500, 5))
    targets[:, 0] += 2.0 * observed[:, 3]
    targets[:, 1] -= 1.5 * observed[:, 3]
    targets[:, 2] += observed[:, 3]
    selected = _select_cross_residual_panel(observed, targets, panel_size=1)
    assert selected.tolist() == [3]


def test_marker_probabilities_form_joint_state_distribution() -> None:
    rng = np.random.default_rng(11)
    train_features = rng.normal(size=(300, 4))
    train_high = np.column_stack(
        [train_features[:, 0] > 0.0, train_features[:, 1] > 0.0]
    )
    probabilities = _marker_state_probabilities(
        train_features,
        train_high,
        train_features[:20],
        seed=11,
    )
    assert probabilities.shape == (20, 4)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))


def test_state_pseudobulk_aggregates_matching_groups() -> None:
    observed = np.arange(144, dtype=float).reshape(36, 4)
    targets = observed + 100.0
    isotypes = np.arange(72, dtype=float).reshape(36, 2)
    samples = np.repeat(["S1", "S2", "S3"], 12)
    clusters = np.tile(np.repeat([0, 1, 2, 3], 3), 3)
    observed_mean, target_mean, isotype_mean = _state_pseudobulk_residuals(
        observed,
        targets,
        isotypes,
        samples,
        clusters,
        min_cells=3,
    )
    assert observed_mean.shape == (12, 4)
    assert target_mean.shape == (12, 4)
    assert isotype_mean.shape == (12, 2)
    assert np.allclose(target_mean - observed_mean, 100.0)
