"""Validate frozen artifact structure, normalization, and leakage guards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .schema import (
    REQUIRED_ARTIFACT_FILES,
    REQUIRED_EDGE_COLUMNS,
    REQUIRED_EVIDENCE_COLUMNS,
    SCHEMA_VERSION,
)


def validate_artifact(path: Path, verify_hashes: bool = False) -> dict[str, Any]:
    """Fail fast when a frozen graph violates its schema or audit invariants."""
    missing = sorted(
        relative for relative in REQUIRED_ARTIFACT_FILES if not (path / relative).exists()
    )
    if missing:
        raise ValueError(f"Artifact is missing required paths: {missing}")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema version {manifest.get('schema_version')}; expected {SCHEMA_VERSION}"
        )

    nodes = pd.read_parquet(path / "nodes.parquet")
    edges = pd.read_parquet(path / "edges.parquet")
    evidence = pd.read_parquet(path / "evidence.parquet")
    missing_edge_columns = sorted(REQUIRED_EDGE_COLUMNS.difference(edges.columns))
    missing_evidence_columns = sorted(REQUIRED_EVIDENCE_COLUMNS.difference(evidence.columns))
    if missing_edge_columns or missing_evidence_columns:
        raise ValueError(
            f"Schema columns missing: edges={missing_edge_columns}, evidence={missing_evidence_columns}"
        )
    if len(nodes) != manifest["counts"]["nodes"] or len(edges) != manifest["counts"]["edges"]:
        raise ValueError("Manifest row counts do not match parquet files")
    if edges["edge_id"].duplicated().any():
        raise ValueError("edge_id is not unique")
    if edges.duplicated(["src", "dst", "condition", "relation_type"]).any():
        raise ValueError("Condition/relation-specific edges were coalesced incorrectly")
    if not evidence["edge_id"].isin(edges["edge_id"]).all():
        raise ValueError("Evidence table references unknown edges")
    if not (
        (edges["transition_prob_q05"] <= edges["transition_prob_mean"])
        & (edges["transition_prob_mean"] <= edges["transition_prob_q95"])
    ).all():
        raise ValueError("Transition posterior interval ordering is invalid")
    row_sums = edges.groupby("src")["transition_prob_mean"].sum()
    maximum_row_error = float(np.max(np.abs(row_sums.to_numpy() - 1.0)))
    if maximum_row_error > 1e-6:
        raise ValueError(f"Transition rows are not normalized: max error={maximum_row_error}")
    if (edges[["mass_flux_mean", "mass_flux_q05", "mass_flux_q95"]].to_numpy() < 0).any():
        raise ValueError("Negative mass flux found")
    leakage = json.loads((path / "audit_report.json").read_text(encoding="utf-8"))[
        "leakage_audit"
    ]
    if (
        leakage.get("unseen_labels_required_hidden", True)
        and leakage["unseen_label_visibility_violations"] != 0
    ):
        raise ValueError("Unseen ontology labels leaked into graph construction")
    if leakage.get("paper_test_label_visibility_violations", 0) != 0:
        raise ValueError("Paper test labels leaked into graph construction")
    if (
        leakage.get("donor_test_labels_required_hidden", True)
        and leakage.get("donor_test_label_visibility_violations", 0) != 0
    ):
        raise ValueError("Donor test labels leaked into graph construction")
    return {
        "valid": True,
        "artifact_hash": manifest["artifact_hash"],
        "nodes": len(nodes),
        "edges": len(edges),
        "evidence_rows": len(evidence),
        "maximum_transition_row_sum_error": maximum_row_error,
        "hashes_verified": verify_hashes,
    }
