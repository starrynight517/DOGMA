from __future__ import annotations

from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd

from dogma_bio_bench.pta_replicates import _donors_by_species, _hierarchical_bootstrap


def test_donors_by_species_accepts_categorical_missing_values(tmp_path):
    path = tmp_path / "species.h5ad"
    obs = pd.DataFrame(
        {"donor": pd.Categorical(["donor_a", None, "donor_b"])},
        index=["a", "b", "c"],
    )
    ad.AnnData(X=np.zeros((3, 1), dtype=np.float32), obs=obs).write_h5ad(path)
    config = SimpleNamespace(
        data=SimpleNamespace(leaves={"species": path}, donor_key="donor")
    )

    result = _donors_by_species(config)

    assert result["species"].tolist() == ["donor_a", "unknown", "donor_b"]


def test_hierarchical_bootstrap_equal_weights_species():
    rows = []
    for seed in (1, 2):
        rows.extend(
            [
                {"seed": seed, "species": "a", "donor": "a1", "value": 1.0},
                {"seed": seed, "species": "a", "donor": "a2", "value": 1.0},
                {"seed": seed, "species": "b", "donor": "b1", "value": 3.0},
            ]
        )

    result = _hierarchical_bootstrap(pd.DataFrame(rows), replicates=1000, seed=42)

    assert result["mean"] == 2.0
    assert result["ci95_low"] == 1.0
    assert result["ci95_high"] == 3.0
