"""Construct Gene Ontology features from normalized expression matrices."""

from __future__ import annotations

from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

from graph1.go_feature_utils import (
    GOFeatureResources,
    compute_go_features_for_species,
    load_go_feature_resources,
)


def load_resources(go_obo_path, gene_info_path, gene2go_path) -> GOFeatureResources:
    """Load ontology and gene annotation resources used by GO featurization."""

    return load_go_feature_resources(go_obo_path, gene_info_path, gene2go_path)


def compute_group_go_features(
    raw_expression,
    gene_symbols: np.ndarray,
    species: str,
    *,
    go_hvg: int,
    go_feature_dim: int,
    resources: GOFeatureResources,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute fixed-width GO features for one species-specific cell group."""

    if int(go_feature_dim) == 0:
        return np.zeros((raw_expression.shape[0], 0), dtype=np.float32), {
            "enabled": False,
            "feature_dim": 0,
            "selected_terms": [],
        }

    var = pd.DataFrame(
        {"feature_name": np.asarray(gene_symbols).astype(str)},
        index=pd.Index([f"gene_{index}" for index in range(raw_expression.shape[1])]),
    )
    adata = ad.AnnData(X=raw_expression.copy(), var=var)
    # Match the normalized log-expression scale expected by the GO utility.
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    features, metadata = compute_go_features_for_species(
        adata=adata,
        sampled_adata=adata,
        species_label=str(species),
        go_hvg=int(go_hvg),
        go_feature_dim=int(go_feature_dim),
        resources=resources,
    )
    if features.shape != (raw_expression.shape[0], int(go_feature_dim)):
        raise ValueError(
            f"Unexpected GO feature shape for {species}: {features.shape}; "
            f"expected {(raw_expression.shape[0], int(go_feature_dim))}"
        )
    if not np.isfinite(features).all():
        raise ValueError(f"Non-finite GO features for species {species}")
    return features.astype(np.float32, copy=False), metadata
