from __future__ import annotations

import numpy as np
import pandas as pd

from dogma_bio_bench.external_eccite_function import (
    _eligible_rna_features,
    _group_design,
)


def test_group_design_preserves_replicate_target_groups() -> None:
    metadata = pd.DataFrame(
        {
            "replicate": ["rep1", "rep1", "rep1", "rep2", "rep2", "rep2"],
            "gene": ["NT", "JAK2", "JAK2", "NT", "JAK2", "STAT1"],
        }
    )
    codes, groups = _group_design(metadata)
    assert len(codes) == len(metadata)
    assert groups.n_cells.sum() == len(metadata)
    assert set(groups[["replicate", "gene"]].itertuples(index=False, name=None)) == {
        ("rep1", "NT"),
        ("rep1", "JAK2"),
        ("rep2", "NT"),
        ("rep2", "JAK2"),
        ("rep2", "STAT1"),
    }


def test_rna_feature_filter_removes_targets_endpoints_and_technical_genes() -> None:
    names = np.asarray(
        ["JAK2", "CD274", "MT-CO1", "RPL3", "RPS4X", "ISG15", "MX1"]
    )
    eligible = _eligible_rna_features(
        names,
        np.full(len(names), 2.0),
        {"JAK2", "STAT1"},
    )
    assert names[eligible].tolist() == ["ISG15", "MX1"]
