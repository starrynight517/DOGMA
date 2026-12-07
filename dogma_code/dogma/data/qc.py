"""Inspect source assets and report which evidence adapters are supportable."""

from __future__ import annotations

from pathlib import Path

import anndata as ad

from .schema import AssetCapability, CapabilityReport


RELEVANT_OBS = (
    "mean_pseudotime",
    "Pseudotime_bin",
    "curve1",
    "curve2",
    "Lineage_by_genotype",
    "Lineage_by_genotypeSlingshot",
    "genotype",
    "sample_weeks",
)


def scan_capabilities(data_root: Path) -> CapabilityReport:
    """Summarize available modalities and guard unsupported scientific claims."""

    assets: list[AssetCapability] = []
    for path in sorted(data_root.glob("graph*/*.h5ad")):
        adata = ad.read_h5ad(path, backed="r")
        layers = tuple(sorted(str(key) for key in adata.layers.keys()))
        obs_fields = tuple(field for field in RELEVANT_OBS if field in adata.obs.columns)
        enabled = ["static_expression", "bootstrap_stability"]
        disabled: dict[str, str] = {}
        claim_guards = [
            "physical_time",
            "true_velocity",
            "causal_transport",
            "absolute_growth_or_death",
        ]

        # Velocity is enabled only when both required count layers are present.
        if {"spliced", "unspliced"}.issubset(layers):
            enabled.append("rna_velocity")
        else:
            disabled["rna_velocity"] = "missing_splicing_layers"

        if "mean_pseudotime" in adata.obs.columns:
            enabled.append("weak_pseudotime")
            data_level = "D0+_weak_pseudotime"
        else:
            disabled["weak_pseudotime"] = "missing_mean_pseudotime"
            data_level = "D0_static"

        if "Lineage_by_genotype" in adata.obs.columns:
            disabled["categorical_lineage_compatibility"] = "provenance_review_required"
            disabled["ancestor_descendant_likelihood"] = "no_raw_lineage_asset"
            claim_guards.append("ancestor_descendant_identity")
        else:
            disabled["lineage"] = "missing_lineage_asset"

        if not any("atac" in key.lower() for key in layers):
            disabled["atac_priming"] = "missing_atac_modality"

        assets.append(
            AssetCapability(
                asset=str(path.relative_to(data_root)),
                n_cells=int(adata.n_obs),
                n_genes=int(adata.n_vars),
                data_level=data_level,
                adapters_enabled=tuple(enabled),
                adapters_disabled=disabled,
                claim_guards=tuple(sorted(set(claim_guards))),
                layers=layers,
                relevant_obs=obs_fields,
            )
        )
        adata.file.close()
    return CapabilityReport(assets=tuple(assets))
