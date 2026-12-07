from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import zarr

from dogma import __version__
from dogma.config import PipelineConfig
from dogma.data.registry import BenchmarkData
from dogma.data.schema import SplitDefinition
from dogma.downstream.pyg_export import build_heterodata
from dogma.transport.posterior import PosteriorResult
from dogma.transport.support import SupportResult
from dogma.utils import (
    canonical_json,
    file_sha256,
    semantic_hash,
    artifact_build_code_hash,
)

from .schema import SCHEMA_VERSION


def _frame_semantic_hash(frame: pd.DataFrame, columns: list[str]) -> str:
    selected = frame.loc[:, columns].copy()
    text = selected.to_csv(index=False, float_format="%.10g", lineterminator="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _split_labels(n_nodes: int, split: SplitDefinition) -> np.ndarray:
    labels = np.full(n_nodes, "unassigned", dtype=object)
    labels[split.train_indices] = "train"
    labels[split.validation_indices] = "validation"
    labels[split.test_indices] = "test"
    if np.any(labels == "unassigned"):
        raise ValueError("Split does not cover every node")
    return labels


def _prepare_nodes(
    data: BenchmarkData,
    visibility: np.ndarray,
    paper_split: SplitDefinition,
    donor_split: SplitDefinition,
) -> pd.DataFrame:
    nodes = data.nodes.copy()
    nodes["time"] = pd.to_numeric(nodes["sample_weeks"], errors="coerce")
    nodes["paper_split"] = _split_labels(len(nodes), paper_split)
    nodes["donor_split"] = _split_labels(len(nodes), donor_split)
    nodes["latent_mean"] = [row.astype(float).tolist() for row in data.features]
    nodes["latent_scale"] = [[0.10] * data.features.shape[1] for _ in range(len(nodes))]
    nodes["program_mean"] = [[] for _ in range(len(nodes))]
    nodes["program_scale"] = [[] for _ in range(len(nodes))]
    if "soft_ontology_posterior" in nodes:
        soft_posteriors = nodes.pop("soft_ontology_posterior").tolist()
        nodes["ontology_posterior"] = [
            canonical_json(value if value else {"unknown": 1.0})
            for value in soft_posteriors
        ]
    else:
        nodes["ontology_posterior"] = [
            canonical_json(
                {str(term): 1.0}
                if bool(is_visible) and str(term).startswith("CL:")
                else {"unknown": 1.0}
            )
            for term, is_visible in zip(nodes["cell_type_ontology_term_id"], visibility)
        ]
    nodes["growth_mean"] = np.nan
    nodes["growth_scale"] = np.nan
    nodes["sampling_offset_mean"] = np.nan
    nodes["sampling_offset_scale"] = np.nan
    nodes["visibility_flags"] = [
        canonical_json(
            {
                "ontology_reference_label": bool(is_visible),
                "weak_pseudotime": bool(np.isfinite(value)),
                "rna_velocity": False,
                "lineage_ancestor_descendant": False,
                "atac": False,
                "perturbation": False,
            }
        )
        for is_visible, value in zip(
            visibility,
            pd.to_numeric(nodes["mean_pseudotime"], errors="coerce").to_numpy(),
        )
    ]
    nodes["is_dustbin"] = False
    return nodes


def _write_zarr(path: Path, parameters: pd.DataFrame, edges: pd.DataFrame) -> None:
    group = zarr.open_group(str(path), mode="w")
    group.create_dataset(
        "reliability_alpha",
        data=parameters["reliability_alpha"].to_numpy(dtype=np.float32),
        chunks=(min(65536, max(1, len(parameters))),),
        overwrite=True,
    )
    group.create_dataset(
        "reliability_beta",
        data=parameters["reliability_beta"].to_numpy(dtype=np.float32),
        chunks=(min(65536, max(1, len(parameters))),),
        overwrite=True,
    )
    group.create_dataset(
        "transition_prob_mean",
        data=edges["transition_prob_mean"].to_numpy(dtype=np.float32),
        chunks=(min(65536, max(1, len(edges))),),
        overwrite=True,
    )
    group.attrs["edge_order_semantic_hash"] = semantic_hash(edges["edge_id"].tolist())
    group.attrs["parameter_order_semantic_hash"] = semantic_hash(
        list(zip(parameters["edge_id"], parameters["evidence_type"]))
    )
    group.attrs["edge_count"] = len(edges)
    group.attrs["parameter_count"] = len(parameters)


def _model_card(data: BenchmarkData, manifest: dict[str, Any]) -> str:
    return f"""# DOGMA artifact: {data.benchmark}

## Intended use

This artifact is a frozen, directed and typed D0 transport-like topology for
comparing DOGMA graph construction with the matched MNN baseline.
It is suitable for static annotation, strict label-visibility experiments,
clustering, graph audits and the Mouse-thymus weak-pseudotime diagnostic.

## Claim boundary

The local sampled DOGMA files do not contain spliced/unspliced layers, raw
lineage trees, paired ATAC or controlled perturbation evidence. Consequently,
the artifact does not identify physical-time dynamics, RNA velocity, causal
transport, absolute growth/death or true ancestor-descendant relationships.
Mouse-thymus `mean_pseudotime` is expression-derived and receives a low,
data-calibrated reliability prior.

## Frozen contract

- Schema: `{manifest['schema_version']}`
- Artifact hash: `{manifest['artifact_hash']}`
- Data hash: `{manifest['data_hash']}`
- Split hash: `{manifest['split_hash']}`
- Evidence visibility hash: `{manifest['evidence_visibility_hash']}`
- Benchmark: `{data.benchmark}`
- Nodes: `{len(data.nodes)}`
- Node features: `{data.feature_metadata.get('feature_space', 'unspecified')}`
- Directed posterior edges: `{manifest['counts']['edges']}`

The graph was frozen before downstream evaluation. Downstream tasks may select
an edge policy but must not tune or rewrite posterior edges using test labels.
"""


def write_frozen_artifact(
    output_dir: Path,
    *,
    data: BenchmarkData,
    config: PipelineConfig,
    visibility: np.ndarray,
    paper_split: SplitDefinition,
    donor_split: SplitDefinition,
    split_hash: str,
    seen_classes: tuple[str, ...],
    unseen_classes: tuple[str, ...],
    support: SupportResult,
    posterior: PosteriorResult,
) -> dict[str, Any]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty artifact directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "baselines").mkdir(exist_ok=True)

    nodes = _prepare_nodes(data, visibility, paper_split, donor_split)
    edges = posterior.edges.copy()
    evidence = posterior.evidence.copy()
    conditions = (
        nodes[["condition"]]
        .drop_duplicates()
        .sort_values("condition")
        .reset_index(drop=True)
    )
    conditions.insert(0, "condition_id", np.arange(len(conditions), dtype=np.int64))
    conditions["description"] = "observed source condition; D0 does not identify a causal response field"

    nodes.to_parquet(output_dir / "nodes.parquet", index=False)
    edges.to_parquet(output_dir / "edges.parquet", index=False)
    evidence.to_parquet(output_dir / "evidence.parquet", index=False)
    conditions.to_parquet(output_dir / "conditions.parquet", index=False)
    support.mnn_edges.to_parquet(
        output_dir / "baselines" / "mnn_edges.parquet", index=False
    )
    _write_zarr(output_dir / "posterior_params.zarr", posterior.posterior_parameters, edges)
    graph = build_heterodata(data.features, edges, conditions)
    torch.save(graph, output_dir / "graph.pt")

    visibility_hash = semantic_hash(
        {
            "node_ids": nodes["node_id"].tolist(),
            "ontology_visible": visibility.astype(int).tolist(),
            "seen_classes": list(seen_classes),
            "unseen_classes": list(unseen_classes),
        }
    )
    artifact_hash = semantic_hash(
        {
            "schema": SCHEMA_VERSION,
            "data_hash": data.data_hash,
            "split_hash": split_hash,
            "visibility_hash": visibility_hash,
            "nodes": semantic_hash(nodes["node_id"].tolist()),
            "edges": _frame_semantic_hash(
                edges,
                [
                    "edge_id",
                    "src",
                    "dst",
                    "condition",
                    "relation_type",
                    "transition_prob_mean",
                    "transition_prob_q05",
                    "transition_prob_q95",
                ],
            ),
            "evidence": _frame_semantic_hash(
                evidence,
                [
                    "edge_id",
                    "evidence_type",
                    "normalized_score",
                    "reliability_mean",
                    "outlier_probability",
                ],
            ),
        }
    )
    package_root = Path(__file__).resolve().parents[1]
    audit_report = {
        "artifact_hash": artifact_hash,
        "benchmark": data.benchmark,
        "capability_report": data.capability_report.to_dict(),
        "support_diagnostics": support.diagnostics,
        "posterior_diagnostics": posterior.diagnostics,
        "leakage_audit": {
            "ontology_visibility_protocol": config.ontology_visibility_protocol,
            "unseen_labels_required_hidden": (
                config.ontology_visibility_protocol != "paper_supervised"
            ),
            "donor_test_labels_required_hidden": (
                config.ontology_visibility_protocol == "shared_strict"
            ),
            "ontology_visible_cells": int(visibility.sum()),
            "ontology_hidden_cells": int((~visibility).sum()),
            "unseen_classes_hidden": sorted(unseen_classes),
            "unseen_label_visibility_violations": int(
                np.sum(visibility & nodes["cell_type"].isin(unseen_classes).to_numpy())
            ),
            "paper_test_label_visibility_violations": int(
                np.sum(visibility & nodes["paper_split"].eq("test").to_numpy())
            ),
            "donor_test_label_visibility_violations": int(
                np.sum(visibility & nodes["donor_split"].eq("test").to_numpy())
            ),
            "test_outcomes_used_for_graph_selection": False,
            "task_specific_graph_search": False,
        },
        "identifiability": {
            "data_level": "D0_static_with_one_weak_pseudotime_adapter",
            "enabled_claims": [
                "static_candidate_support",
                "edge_stability",
                "ontology_compatibility",
                "cross_species_homology_candidates",
                "weak_pseudotime_order_consistency",
            ],
            "forbidden_claims": list(data.capability_report.global_claim_guards),
        },
    }
    (output_dir / "audit_report.json").write_text(
        json.dumps(audit_report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "package_version": __version__,
        "artifact_hash": artifact_hash,
        "data_hash": data.data_hash,
        "code_hash": artifact_build_code_hash(package_root),
        "code_hash_scope": "artifact_construction_v1",
        "split_hash": split_hash,
        "evidence_visibility_hash": visibility_hash,
        "benchmark": data.benchmark,
        "seed": config.seed,
        "precision": "float32_storage_float64_posterior_normalization",
        "transductive_inductive_declaration": (
            "supervised transductive graph; labels visible only for the declared "
            "paper-training reference subset"
            if config.ontology_visibility_protocol == "paper_supervised"
            else "label-strict transductive graph; unseen labels hidden from declared reference cells"
        ),
        "ontology": {
            "path": str(config.ontology_path.resolve()),
            "sha256": file_sha256(config.ontology_path),
            "is_a_used_as_direction": False,
        },
        "node_features": data.feature_metadata,
        "orthology": {
            "mode": "shared_gene_symbol_bridge_D0",
            "gene_tree_available": False,
            "one_to_many_program_map_available": False,
        },
        "config": config.to_dict(),
        "counts": {
            "nodes": len(nodes),
            "edges": len(edges),
            "evidence_rows": len(evidence),
            "conditions": len(conditions),
            "mnn_edges": len(support.mnn_edges),
        },
        "seen_classes": list(seen_classes),
        "unseen_classes": list(unseen_classes),
        "split_protocols": {
            "paper": paper_split.protocol,
            "donor": donor_split.protocol,
            "fixed_across_training_seeds": True,
        },
        "non_identifiable": list(data.capability_report.global_claim_guards),
        "files": {},
    }
    (output_dir / "model_card.md").write_text(
        _model_card(data, manifest), encoding="utf-8"
    )
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            manifest["files"][str(path.relative_to(output_dir))] = {
                "sha256": file_sha256(path),
                "bytes": path.stat().st_size,
            }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest
