SCHEMA_VERSION = "0.1.0"

REQUIRED_ARTIFACT_FILES = {
    "manifest.json",
    "nodes.parquet",
    "edges.parquet",
    "evidence.parquet",
    "conditions.parquet",
    "posterior_params.zarr",
    "graph.pt",
    "audit_report.json",
    "model_card.md",
    "baselines/mnn_edges.parquet",
}

REQUIRED_EDGE_COLUMNS = {
    "edge_id",
    "src",
    "dst",
    "condition",
    "relation_type",
    "transition_prob_mean",
    "transition_prob_q05",
    "transition_prob_q95",
    "mass_flux_mean",
    "mass_flux_q05",
    "mass_flux_q95",
    "existence_prob",
    "conflict_score",
}

REQUIRED_EVIDENCE_COLUMNS = {
    "edge_id",
    "evidence_type",
    "raw_score",
    "normalized_score",
    "reliability_mean",
    "reliability_q05",
    "reliability_q95",
    "log_likelihood_contribution",
    "outlier_probability",
    "posterior_delta_without_evidence",
    "source_asset",
    "visibility_reason",
}
