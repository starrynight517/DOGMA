#!/usr/bin/env python3
"""Run hash-audited DOGMA ablations and active-prior robustness experiments.

The experiment has deliberately separate tracks:

* ``evidence`` removes one active evidence contribution while holding the
  complete candidate support fixed;
* ``system_adapter`` rebuilds support with one candidate/evidence adapter
  disabled;
* ``mechanism`` changes reliability, posterior, fusion, or sparsification;
* ``feature`` and ``edge_policy`` change only the downstream readout;
* ``prior_robustness`` applies nested missingness, permutation, and strength
  stress to the active ontology, evolutionary, weak-pseudotime, and GO priors.

Derived graphs contain posterior edges plus a provenance manifest. They are
not presented as canonical frozen artifacts. Canonical artifacts remain
immutable. A frozen-retained-support mode reconstructs evidence and Beta
parameters directly from a frozen artifact, allowing strict robustness tests
when later candidate-construction code no longer matches the canonical hash.
"""

from __future__ import annotations

import argparse
import dataclasses
import fnmatch
import hashlib
import json
import math
import os
import shutil
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import zarr
from sklearn.preprocessing import StandardScaler

from dogma.config import PipelineConfig
from dogma.data.registry import BenchmarkData, load_benchmark
from dogma.data.schema import SplitDefinition
from dogma.downstream.evaluation import (
    METADATA_TASKS,
    _cluster,
    _fit_supervised,
    _graph_inputs,
    biological_graph_metrics,
)
from dogma.evidence.base import CandidateEdge, EvidenceRecord
from dogma.evidence.ontology import OntologyIndex
from dogma.evidence.weak_pseudotime import forward_score
from dogma.freeze.artifact import FrozenTransportGraph
from dogma.reliability.conflict import evidence_conflicts
from dogma.transport.posterior import (
    PosteriorResult,
    _keep_posterior_mass,
    _sample_row,
)
from dogma.transport.support import (
    SupportResult,
    _add_cross_domain_joint_pca_support,
    _add_cross_group_support,
    _add_ontology_support_and_evidence,
    _add_soft_ontology_evidence,
    _add_weak_pseudotime,
    _apply_cross_domain_capacity_control,
    _within_domain_support,
    build_support,
)
from dogma.utils import (
    artifact_build_code_hash,
    canonical_json,
    file_sha256,
    semantic_hash,
)
from run_fig4_robustness_data_efficiency import (
    _fit_fixed_zero_shot,
    fixed_paper_indices,
)


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_CANONICAL_ROOT = PROJECT_ROOT / "runs" / "fig4_paper_protocol_pca50_v3"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs" / "dogma_comprehensive_ablation_prior_robustness_v1"

BENCHMARKS = ("graph1", "graph2", "graph3")
SEEDS = tuple(range(42, 52))
STRESS_SEED = 2401
MISSING_LEVELS = (0.2, 0.4, 0.6, 0.8, 1.0)
PERMUTATION_LEVELS = (0.25, 0.5, 0.75, 1.0)
SCALE_LEVELS = (0.25, 0.5, 2.0, 4.0)

CHANNEL_TYPES: dict[str, tuple[str, ...]] = {
    "within_expression": ("expression_mnn",),
    "cross_expression": ("cross_species_expression", "cross_tissue_expression"),
    "ontology": ("ontology_compatibility", "ontology_soft_compatibility"),
    "evolution": ("evolutionary_distance",),
    "pseudotime": ("weak_pseudotime",),
}
ACTIVE_CHANNELS: dict[str, tuple[str, ...]] = {
    "graph1": ("within_expression", "cross_expression", "ontology", "evolution"),
    "graph2": ("within_expression", "cross_expression", "ontology"),
    "graph3": (
        "within_expression",
        "cross_expression",
        "ontology",
        "evolution",
        "pseudotime",
    ),
}
ACTIVE_EVIDENCE_TYPES: dict[str, tuple[str, ...]] = {
    "graph1": (
        "expression_mnn",
        "cross_species_expression",
        "ontology_compatibility",
        "evolutionary_distance",
    ),
    "graph2": (
        "expression_mnn",
        "cross_tissue_expression",
        "ontology_compatibility",
    ),
    "graph3": (
        "expression_mnn",
        "cross_species_expression",
        "ontology_compatibility",
        "evolutionary_distance",
        "weak_pseudotime",
    ),
}
ACTIVE_PRIORS: dict[str, tuple[str, ...]] = {
    "graph1": ("ontology", "evolution", "go"),
    "graph2": ("ontology", "go"),
    "graph3": ("ontology", "evolution", "pseudotime", "go"),
}
ROBUSTNESS_TARGETS: dict[str, tuple[str, ...]] = {
    benchmark: (
        "within_expression",
        "cross_expression",
        *ACTIVE_PRIORS[benchmark],
    )
    for benchmark in BENCHMARKS
}
PATH_CONFIG_FIELDS = {
    "data_root",
    "ontology_path",
    "output_root",
    "go_obo_path",
    "gene_info_path",
    "gene2go_path",
}
EDGE_HASH_COLUMNS = (
    "edge_id",
    "src",
    "dst",
    "condition",
    "relation_type",
    "transition_prob_mean",
    "transition_prob_q05",
    "transition_prob_q95",
)
DEFAULT_EDGE_MODE = "directed_relation"


@dataclass(frozen=True)
class BaseContext:
    benchmark: str
    canonical: FrozenTransportGraph
    data: BenchmarkData
    config: PipelineConfig
    visibility: np.ndarray
    support: SupportResult
    support_hash: str
    support_structure_hash: str
    canonical_edge_hash: str
    support_source: str = "rebuild"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "matrix",
            "build",
            "evaluate-clustering",
            "evaluate-zero-shot",
            "evaluate-supervised",
            "report",
            "all",
        ),
    )
    parser.add_argument("--canonical-root", type=Path, default=DEFAULT_CANONICAL_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--benchmarks", nargs="+", choices=BENCHMARKS, default=list(BENCHMARKS))
    parser.add_argument("--tracks", nargs="+", default=[])
    parser.add_argument(
        "--variant-patterns",
        nargs="+",
        default=[],
        help="Optional fnmatch patterns over condition_id.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument(
        "--posterior-samples",
        type=int,
        default=96,
        help=(
            "Posterior Monte Carlo samples. Use 0 to inherit each benchmark's "
            "frozen canonical value."
        ),
    )
    parser.add_argument("--stress-seed", type=int, default=STRESS_SEED)
    parser.add_argument(
        "--support-source",
        choices=("rebuild", "frozen_retained"),
        default="rebuild",
        help=(
            "Use reconstructed candidate support, or reconstruct the exact retained "
            "edge/evidence support stored in the canonical frozen artifact."
        ),
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument(
        "--model-type",
        choices=("gcn", "gatv2", "gatv2_relation", "transport", "transport_basis"),
        default="transport",
    )
    parser.add_argument("--device", default="cuda:7")
    parser.add_argument("--cpu-threads", type=int, default=12)
    parser.add_argument("--clustering-seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument(
        "--supervised-tasks",
        nargs="+",
        choices=("cell_type", "development_stage", "sex", "tissue"),
        default=["cell_type", "development_stage", "sex", "tissue"],
    )
    parser.add_argument("--verify-canonical", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--allow-base-mismatch", action="store_true")
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.posterior_samples < 0 or args.epochs < 1 or args.patience < 1:
        parser.error(
            "posterior-samples must be non-negative; epochs and patience must be positive"
        )
    if args.cpu_threads < 1:
        parser.error("cpu-threads must be positive")
    if args.smoke:
        args.benchmarks = args.benchmarks[:1]
        args.seeds = args.seeds[:1]
        args.clustering_seeds = args.clustering_seeds[:1]
        if args.posterior_samples > 0:
            args.posterior_samples = min(args.posterior_samples, 8)
        args.epochs = min(args.epochs, 2)
        args.patience = min(args.patience, 2)
        if not args.variant_patterns:
            args.variant_patterns = [
                "full",
                "evidence__without_ontology",
                "mechanism__no_outlier_mixture",
                "prior__ontology__missing__0p8",
                "prior__ontology__permutation__1",
                "feature__pca_only",
            ]
    return args


def _fraction_token(value: float) -> str:
    return f"{float(value):.4f}".rstrip("0").rstrip(".").replace(".", "p")


def _atomic_json(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(dict(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _runner_sha256() -> str:
    return file_sha256(Path(__file__).resolve())


def _file_record(path: Path) -> dict[str, Any]:
    path = path.resolve()
    return {
        "path": str(path),
        "sha256": file_sha256(path),
        "bytes": int(path.stat().st_size),
    }


def _condition(
    benchmark: str,
    condition_id: str,
    track: str,
    *,
    target: str = "none",
    mode: str = "baseline",
    level: float = 0.0,
    feature_view: str = "full",
    edge_mode: str = DEFAULT_EDGE_MODE,
    affects_graph: bool = True,
    intervention_stage: str = "none",
) -> dict[str, Any]:
    return {
        "benchmark": benchmark,
        "condition_id": condition_id,
        "track": track,
        "target": target,
        "mode": mode,
        "level": float(level),
        "feature_view": feature_view,
        "edge_mode": edge_mode,
        "affects_graph": bool(affects_graph),
        "intervention_stage": intervention_stage,
    }


def experiment_matrix(benchmarks: Sequence[str] = BENCHMARKS) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for benchmark in benchmarks:
        rows.append(_condition(benchmark, "full", "baseline"))
        for channel in ACTIVE_CHANNELS[benchmark]:
            rows.append(
                _condition(
                    benchmark,
                    f"evidence__without_{channel}",
                    "evidence",
                    target=channel,
                    mode="remove",
                    level=1.0,
                    intervention_stage="fixed_full_candidate_support",
                )
            )
        rows.append(
            _condition(
                benchmark,
                "evidence__expression_only",
                "evidence",
                target="ontology_and_evolution",
                mode="keep_expression_derived",
                level=1.0,
                intervention_stage="fixed_full_candidate_support",
            )
        )
        adapters = ["within_expression", "cross_expression", "ontology"]
        if benchmark in {"graph1", "graph3"}:
            adapters.append("evolution")
        for adapter in adapters:
            rows.append(
                _condition(
                    benchmark,
                    f"system__without_{adapter}_adapter",
                    "system_adapter",
                    target=adapter,
                    mode="disable_adapter",
                    level=1.0,
                    intervention_stage="candidate_support_construction",
                )
            )
        if benchmark == "graph3":
            rows.append(
                _condition(
                    benchmark,
                    "system__without_pseudotime_adapter",
                    "system_adapter",
                    target="pseudotime",
                    mode="disable_adapter",
                    level=1.0,
                    intervention_stage="candidate_support_construction",
                )
            )

        mechanisms = (
            "reliability_all_one",
            "reliability_global_mean",
            "no_outlier_mixture",
            "point_reliability_mean",
            "uniform_outgoing_support",
            "legacy_fusion",
            "no_mass_pruning",
            "posterior_one_sample",
            "fixed_per_source_top20",
        )
        for mechanism in mechanisms:
            rows.append(
                _condition(
                    benchmark,
                    f"mechanism__{mechanism}",
                    "mechanism",
                    target=mechanism,
                    mode="ablate",
                    level=1.0,
                    intervention_stage=(
                        "posterior_postprocess"
                        if mechanism == "fixed_per_source_top20"
                        else "posterior_inference"
                    ),
                )
            )
        if benchmark == "graph3":
            rows.append(
                _condition(
                    benchmark,
                    "mechanism__family_max",
                    "mechanism",
                    target="evidence_family_mode",
                    mode="family_max",
                    level=1.0,
                    intervention_stage="posterior_fusion",
                )
            )

        for view in ("pca_only", "go_only"):
            rows.append(
                _condition(
                    benchmark,
                    f"feature__{view}",
                    "feature",
                    target=view,
                    mode="readout_view",
                    feature_view=view,
                    affects_graph=False,
                    intervention_stage="downstream_node_features",
                )
            )
        for edge_mode in ("symmetric", "directed_scalar", "directed_uncertainty"):
            rows.append(
                _condition(
                    benchmark,
                    f"edge_policy__{edge_mode}",
                    "edge_policy",
                    target=edge_mode,
                    mode="readout_policy",
                    edge_mode=edge_mode,
                    affects_graph=False,
                    intervention_stage="downstream_message_passing",
                )
            )

        for prior in ROBUSTNESS_TARGETS[benchmark]:
            robustness_track = (
                "evidence_robustness"
                if prior in {"within_expression", "cross_expression"}
                else "prior_robustness"
            )
            for level in MISSING_LEVELS:
                rows.append(
                    _condition(
                        benchmark,
                        f"prior__{prior}__missing__{_fraction_token(level)}",
                        robustness_track,
                        target=prior,
                        mode="missing",
                        level=level,
                        affects_graph=prior != "go",
                        intervention_stage=(
                            "downstream_node_features"
                            if prior == "go"
                            else "fixed_full_candidate_support"
                        ),
                    )
                )
            for level in PERMUTATION_LEVELS:
                rows.append(
                    _condition(
                        benchmark,
                        f"prior__{prior}__permutation__{_fraction_token(level)}",
                        robustness_track,
                        target=prior,
                        mode="permutation",
                        level=level,
                        affects_graph=prior != "go",
                        intervention_stage=(
                            "downstream_node_features"
                            if prior == "go"
                            else "fixed_full_candidate_support"
                        ),
                    )
                )
            for level in SCALE_LEVELS:
                rows.append(
                    _condition(
                        benchmark,
                        f"prior__{prior}__scale__{_fraction_token(level)}",
                        robustness_track,
                        target=prior,
                        mode="scale",
                        level=level,
                        affects_graph=prior != "go",
                        intervention_stage=(
                            "downstream_node_features"
                            if prior == "go"
                            else "fixed_full_candidate_support"
                        ),
                    )
                )
        if benchmark == "graph3":
            rows.append(
                _condition(
                    benchmark,
                    "prior__pseudotime__reverse__1",
                    "prior_robustness",
                    target="pseudotime",
                    mode="reverse",
                    level=1.0,
                    intervention_stage="fixed_full_candidate_support",
                )
            )
    keys = [(row["benchmark"], row["condition_id"]) for row in rows]
    if len(keys) != len(set(keys)):
        raise AssertionError("Experiment matrix contains duplicate condition IDs")
    return rows


def _select_conditions(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = experiment_matrix(tuple(args.benchmarks))
    if args.tracks:
        rows = [row for row in rows if row["track"] in set(args.tracks)]
    if args.variant_patterns:
        rows = [
            row
            for row in rows
            if any(fnmatch.fnmatch(row["condition_id"], pattern) for pattern in args.variant_patterns)
        ]
    return rows


def _build_protocol(args: argparse.Namespace) -> dict[str, Any]:
    matrix = experiment_matrix(BENCHMARKS)
    canonical_artifacts: dict[str, Any] = {}
    for benchmark in BENCHMARKS:
        manifest_path = _canonical_path(args.canonical_root, benchmark) / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        canonical_artifacts[benchmark] = {
            "manifest_sha256": file_sha256(manifest_path),
            "artifact_hash": manifest["artifact_hash"],
            "data_hash": manifest["data_hash"],
            "split_hash": manifest["split_hash"],
            "construction_code_hash": manifest["code_hash"],
            "posterior_samples": int(manifest["config"]["posterior_samples"]),
        }
    return {
        "experiment": "dogma_comprehensive_ablation_prior_robustness_v1",
        "runner": _file_record(Path(__file__)),
        "construction_code_hash": artifact_build_code_hash(SCRIPT_DIR / "dogma"),
        "canonical_root": str(args.canonical_root.resolve()),
        "canonical_artifacts": canonical_artifacts,
        "matrix_hash": semantic_hash(matrix),
        "matrix_conditions": len(matrix),
        "posterior_samples": (
            "canonical_per_benchmark"
            if int(args.posterior_samples) == 0
            else int(args.posterior_samples)
        ),
        "build_seed": 42,
        "stress_seed": int(args.stress_seed),
        "support_source": str(args.support_source),
        "pair_mask_version": "dogma-prior-stress-v1",
        "fixed_support_missing_semantics": "selected evidence contribution set to neutral signed-logit score 0.5",
        "construction_tracks_are_separate": True,
        "historical_measurements_used_as_current": False,
    }


def _write_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    protocol = _build_protocol(args)
    protocol_hash = semantic_hash(protocol)
    payload = {
        "protocol": protocol,
        "protocol_hash": protocol_hash,
        "matrix": experiment_matrix(BENCHMARKS),
    }
    _atomic_json(payload, args.output_root / "build_protocol.json")
    return protocol, protocol_hash


def _canonical_path(root: Path, benchmark: str) -> Path:
    candidates = (
        root / "artifacts" / "robustness" / benchmark / "dropout_0" / "frozen_transport_graph",
        root / benchmark / "frozen_transport_graph",
    )
    for path in candidates:
        if (path / "manifest.json").is_file():
            return path
    return candidates[0]


def _config_from_manifest(manifest: Mapping[str, Any], output_root: Path, posterior_samples: int) -> PipelineConfig:
    values = dict(manifest["config"])
    for key in PATH_CONFIG_FIELDS:
        values[key] = Path(values[key])
    values["output_root"] = output_root
    if int(posterior_samples) > 0:
        values["posterior_samples"] = int(posterior_samples)
    values["ontology_edge_dropout"] = 0.0
    return PipelineConfig(**values)


def _visibility_from_nodes(nodes: pd.DataFrame) -> np.ndarray:
    flags = nodes["visibility_flags"].astype(str).map(json.loads)
    return np.asarray(
        [bool(item.get("ontology_reference_label", False)) for item in flags],
        dtype=bool,
    )


def _frame_hash(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    selected = frame.loc[:, list(columns)].copy()
    text = selected.to_csv(index=False, float_format="%.10g", lineterminator="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _edge_hash(edges: pd.DataFrame) -> str:
    ordered = edges.sort_values(["src", "dst", "relation_type", "condition"]).reset_index(drop=True)
    return _frame_hash(ordered, EDGE_HASH_COLUMNS)


def _support_hash(candidates: Mapping[tuple[int, int, str], CandidateEdge]) -> str:
    digest = hashlib.sha256()
    for key, edge in sorted(candidates.items()):
        payload = {
            "key": key,
            "relation_type": edge.relation_type,
            "source_time": edge.source_time,
            "target_time": edge.target_time,
            "evidence": [
                {
                    "type": record.evidence_type,
                    "raw": record.raw_score,
                    "score": record.normalized_score,
                    "alpha": record.reliability_alpha,
                    "beta": record.reliability_beta,
                    "outlier": record.outlier_prior,
                    "asset": record.source_asset,
                    "visibility": record.visibility_reason,
                }
                for record in sorted(edge.evidence, key=lambda item: item.evidence_type)
            ],
        }
        digest.update(canonical_json(payload).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _support_structure_hash(
    candidates: Mapping[tuple[int, int, str], CandidateEdge]
) -> str:
    return semantic_hash(
        [
            (
                key,
                edge.relation_type,
                edge.source_time,
                edge.target_time,
            )
            for key, edge in sorted(candidates.items())
        ]
    )


def _support_from_frozen_artifact(
    canonical: FrozenTransportGraph, config: PipelineConfig
) -> SupportResult:
    """Reconstruct retained candidate support from frozen evidence and Beta arrays."""

    edge_lookup = canonical.edges.set_index("edge_id", drop=False)
    if edge_lookup.index.has_duplicates:
        raise ValueError("Canonical edge IDs are not unique")
    candidates: dict[tuple[int, int, str], CandidateEdge] = {}
    edge_id_to_key: dict[str, tuple[int, int, str]] = {}
    for row in canonical.edges.itertuples(index=False):
        key = (int(row.src), int(row.dst), str(row.condition))
        if key in candidates:
            raise ValueError(f"Frozen retained support has duplicate candidate key: {key}")
        source_time = None if pd.isna(row.source_time) else float(row.source_time)
        target_time = None if pd.isna(row.target_time) else float(row.target_time)
        candidates[key] = CandidateEdge(
            src=int(row.src),
            dst=int(row.dst),
            relation_type=str(row.relation_type),
            condition=str(row.condition),
            source_time=source_time,
            target_time=target_time,
        )
        edge_id_to_key[str(row.edge_id)] = key

    parameters = zarr.open_group(
        str(canonical.path / "posterior_params.zarr"), mode="r"
    )
    evidence = canonical.evidence.reset_index(drop=True)
    alpha = np.asarray(parameters["reliability_alpha"][:], dtype=float)
    beta = np.asarray(parameters["reliability_beta"][:], dtype=float)
    if len(evidence) != len(alpha) or len(evidence) != len(beta):
        raise ValueError("Frozen evidence and Beta parameter arrays have different lengths")
    expected_parameter_hash = semantic_hash(
        list(zip(evidence["edge_id"], evidence["evidence_type"]))
    )
    stored_parameter_hash = str(
        parameters.attrs.get("parameter_order_semantic_hash", "")
    )
    if stored_parameter_hash and stored_parameter_hash != expected_parameter_hash:
        raise ValueError("Frozen evidence order does not match posterior Beta arrays")

    for position, row in enumerate(evidence.itertuples(index=False)):
        edge_id = str(row.edge_id)
        if edge_id not in edge_id_to_key:
            raise ValueError(f"Evidence references an unknown frozen edge: {edge_id}")
        metadata_text = row.metadata_json
        metadata = (
            json.loads(str(metadata_text))
            if pd.notna(metadata_text) and str(metadata_text).strip()
            else {}
        )
        evidence_type = str(row.evidence_type)
        outlier_prior = (
            max(float(config.outlier_prior), 0.15)
            if evidence_type == "weak_pseudotime"
            else float(config.outlier_prior)
        )
        record = EvidenceRecord(
            evidence_type=evidence_type,
            raw_score=float(row.raw_score),
            normalized_score=float(row.normalized_score),
            reliability_alpha=float(alpha[position]),
            reliability_beta=float(beta[position]),
            outlier_prior=outlier_prior,
            time_scale=str(row.time_scale),
            source_asset=str(row.source_asset),
            visibility_reason=str(row.visibility_reason),
            was_used_for_training=bool(row.was_used_for_training),
            metadata=metadata,
        )
        candidates[edge_id_to_key[edge_id]].evidence.append(record)

    empty = [key for key, edge in candidates.items() if not edge.evidence]
    if empty:
        raise ValueError(f"Frozen retained support has {len(empty)} edges without evidence")
    mnn_path = canonical.path / "baselines" / "mnn_edges.parquet"
    mnn_edges = (
        pd.read_parquet(mnn_path)
        if mnn_path.is_file()
        else pd.DataFrame(columns=["src", "dst", "transition_prob"])
    )
    return SupportResult(
        candidates=candidates,
        mnn_edges=mnn_edges,
        diagnostics={
            "support_source": "frozen_retained",
            "retained_candidate_edges": int(len(candidates)),
            "evidence_rows": int(len(evidence)),
            "parameter_order_semantic_hash": expected_parameter_hash,
            "candidate_generator_removal_identifiable": False,
        },
    )


def _expected_active_evidence_types(
    benchmark: str,
    canonical: FrozenTransportGraph,
    support_source: str,
) -> list[str]:
    if support_source == "frozen_retained":
        return sorted(
            canonical.evidence["evidence_type"].dropna().astype(str).unique()
        )
    return sorted(ACTIVE_EVIDENCE_TYPES[benchmark])


def _load_base_context(args: argparse.Namespace, benchmark: str) -> BaseContext:
    path = _canonical_path(args.canonical_root, benchmark)
    canonical = FrozenTransportGraph.load(path, verify_hashes=args.verify_canonical)
    current_code_hash = artifact_build_code_hash(SCRIPT_DIR / "dogma")
    if (
        args.support_source == "rebuild"
        and canonical.manifest["code_hash"] != current_code_hash
        and not args.allow_base_mismatch
    ):
        raise ValueError(
            f"Canonical construction hash is stale for {benchmark}: "
            f"{canonical.manifest['code_hash']} != {current_code_hash}"
        )
    config = _config_from_manifest(canonical.manifest, args.output_root, args.posterior_samples)
    data = load_benchmark(
        config.data_root,
        benchmark,
        pca_feature_dim=config.pca_feature_dim,
        go_hvg=config.go_hvg,
        go_feature_dim=config.go_feature_dim,
        go_obo_path=config.go_obo_path,
        gene_info_path=config.gene_info_path,
        gene2go_path=config.gene2go_path,
    )
    if (
        args.support_source == "rebuild"
        and data.data_hash != canonical.manifest["data_hash"]
    ):
        raise ValueError(f"Canonical data hash mismatch for {benchmark}")
    data_identity = list(zip(data.nodes["domain"].astype(str), data.nodes["source_cell_id"].astype(str)))
    node_identity = list(
        zip(canonical.nodes["domain"].astype(str), canonical.nodes["source_cell_id"].astype(str))
    )
    if data_identity != node_identity:
        raise ValueError(f"Canonical node identity mismatch for {benchmark}")
    visibility = _visibility_from_nodes(canonical.nodes)
    support = (
        _support_from_frozen_artifact(canonical, config)
        if args.support_source == "frozen_retained"
        else build_support(data, config, visibility)
    )
    active = sorted(
        {
            record.evidence_type
            for edge in support.candidates.values()
            for record in edge.evidence
        }
    )
    expected_types = _expected_active_evidence_types(
        benchmark,
        canonical,
        str(args.support_source),
    )
    if active != expected_types and not args.allow_base_mismatch:
        raise ValueError(f"Unexpected active evidence for {benchmark}: {active} != {expected_types}")
    return BaseContext(
        benchmark=benchmark,
        canonical=canonical,
        data=data,
        config=config,
        visibility=visibility,
        support=support,
        support_hash=_support_hash(support.candidates),
        support_structure_hash=_support_structure_hash(support.candidates),
        canonical_edge_hash=_edge_hash(canonical.edges),
        support_source=str(args.support_source),
    )


def pair_uniform(channel: str, seed: int, src: int, dst: int) -> float:
    left, right = sorted((int(src), int(dst)))
    payload = f"dogma-prior-stress-v1|{channel}|{int(seed)}|{left}|{right}".encode("ascii")
    value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)
    return value / float(2**64)


def _clone_edge(edge: CandidateEdge, evidence: Sequence[EvidenceRecord]) -> CandidateEdge:
    return CandidateEdge(
        src=edge.src,
        dst=edge.dst,
        relation_type=edge.relation_type,
        condition=edge.condition,
        source_time=edge.source_time,
        target_time=edge.target_time,
        evidence=list(evidence),
    )


def _candidate_counts(candidates: Mapping[tuple[int, int, str], CandidateEdge], n_nodes: int) -> dict[str, Any]:
    evidence_counts: dict[str, int] = defaultdict(int)
    sources: set[int] = set()
    empty = 0
    for edge in candidates.values():
        sources.add(int(edge.src))
        empty += int(not edge.evidence)
        for record in edge.evidence:
            evidence_counts[record.evidence_type] += 1
    return {
        "candidate_edges": int(len(candidates)),
        "evidence_records": int(sum(evidence_counts.values())),
        "evidence_by_type": dict(sorted(evidence_counts.items())),
        "candidate_edges_without_evidence": int(empty),
        "source_nodes_with_candidates": int(len(sources)),
        "source_nodes_without_candidates": int(n_nodes - len(sources)),
    }


def _record_transform(
    candidates: Mapping[tuple[int, int, str], CandidateEdge],
    transform: Callable[[tuple[int, int, str], CandidateEdge, EvidenceRecord], EvidenceRecord | None],
) -> dict[tuple[int, int, str], CandidateEdge]:
    output: dict[tuple[int, int, str], CandidateEdge] = {}
    for key, edge in candidates.items():
        records: list[EvidenceRecord] = []
        for record in edge.evidence:
            transformed = transform(key, edge, record)
            if transformed is not None:
                records.append(transformed)
        output[key] = _clone_edge(edge, records)
    return output


def _permutation_scores(
    context: BaseContext,
    channel: str,
    seed: int,
) -> dict[tuple[tuple[int, int, str], str], tuple[float, float]]:
    target_types = set(CHANNEL_TYPES[channel])
    domains = context.data.nodes["domain"].astype(str).to_numpy()
    species = context.data.nodes["species"].astype(str).to_numpy()
    if channel == "pseudotime":
        times = pd.to_numeric(
            context.data.nodes["mean_pseudotime"], errors="coerce"
        ).to_numpy(dtype=float)
        permuted = times.copy()
        for domain in sorted(np.unique(domains).tolist()):
            indices = np.flatnonzero((domains == domain) & np.isfinite(times))
            if not len(indices):
                continue
            rng = np.random.default_rng(
                int(
                    semantic_hash(
                        ["dogma-pseudotime-node-permutation-v1", int(seed), domain]
                    )[:16],
                    16,
                )
            )
            permuted[indices] = times[rng.permutation(indices)]
        output: dict[
            tuple[tuple[int, int, str], str], tuple[float, float]
        ] = {}
        for key, edge in context.support.candidates.items():
            for record in edge.evidence:
                if record.evidence_type not in target_types:
                    continue
                if not (np.isfinite(permuted[edge.src]) and np.isfinite(permuted[edge.dst])):
                    continue
                scale = float(record.metadata["scale"])
                output[(key, record.evidence_type)] = (
                    float(permuted[edge.dst] - permuted[edge.src]),
                    float(
                        np.clip(
                            forward_score(
                                permuted[edge.src], permuted[edge.dst], scale
                            ),
                            0.01,
                            0.999,
                        )
                    ),
                )
        return output
    if channel == "evolution":
        by_species_pair: dict[
            tuple[str, str],
            list[tuple[tuple[int, int, str], EvidenceRecord]],
        ] = defaultdict(list)
        for key, edge in context.support.candidates.items():
            for record in edge.evidence:
                if record.evidence_type in target_types:
                    species_pair = tuple(sorted((species[edge.src], species[edge.dst])))
                    by_species_pair[species_pair].append((key, record))
        ordered_pairs = sorted(
            by_species_pair,
            key=lambda pair: semantic_hash(
                ["dogma-evolution-tip-permutation-v1", int(seed), pair]
            ),
        )
        if len(ordered_pairs) <= 1:
            donor_pairs = ordered_pairs
        else:
            shift = max(1, len(ordered_pairs) // 2)
            donor_pairs = ordered_pairs[shift:] + ordered_pairs[:shift]
        output: dict[
            tuple[tuple[int, int, str], str], tuple[float, float]
        ] = {}
        for recipient_pair, donor_pair in zip(ordered_pairs, donor_pairs):
            donor = by_species_pair[donor_pair][0][1]
            for key, record in by_species_pair[recipient_pair]:
                output[(key, record.evidence_type)] = (
                    float(donor.raw_score),
                    float(donor.normalized_score),
                )
        return output
    strata: dict[
        tuple[str, ...],
        dict[tuple[int, int], list[tuple[tuple[int, int, str], CandidateEdge, EvidenceRecord]]],
    ] = defaultdict(lambda: defaultdict(list))
    for key, edge in context.support.candidates.items():
        for record in edge.evidence:
            if record.evidence_type not in target_types:
                continue
            stratum = (
                record.evidence_type,
                *sorted((domains[edge.src], domains[edge.dst])),
                record.source_asset,
            )
            pair = tuple(sorted((int(edge.src), int(edge.dst))))
            strata[stratum][pair].append((key, edge, record))
    output: dict[tuple[tuple[int, int, str], str], tuple[float, float]] = {}
    for stratum, pair_items in sorted(strata.items()):
        ordered_pairs = sorted(
            pair_items,
            key=lambda pair: semantic_hash(
                {
                    "version": "dogma-prior-permutation-v1",
                    "channel": channel,
                    "seed": int(seed),
                    "stratum": stratum,
                    "pair": pair,
                }
            ),
        )
        if len(ordered_pairs) <= 1:
            donor_pairs = ordered_pairs
        else:
            shift = max(1, len(ordered_pairs) // 2)
            donor_pairs = ordered_pairs[shift:] + ordered_pairs[:shift]
        for recipient_pair, donor_pair in zip(ordered_pairs, donor_pairs):
            donor_by_orientation = {
                (edge.src == donor_pair[0], edge.dst == donor_pair[1]): record
                for _key, edge, record in pair_items[donor_pair]
            }
            donor_fallback = pair_items[donor_pair][0][2]
            for key, edge, record in pair_items[recipient_pair]:
                orientation = (
                    edge.src == recipient_pair[0], edge.dst == recipient_pair[1]
                )
                donor = donor_by_orientation.get(orientation, donor_fallback)
                output[(key, record.evidence_type)] = (
                    float(donor.raw_score),
                    float(donor.normalized_score),
                )
    return output


def derive_prior_stress(
    context: BaseContext,
    channel: str,
    mode: str,
    level: float,
    seed: int,
) -> tuple[dict[tuple[int, int, str], CandidateEdge], dict[str, Any]]:
    if channel not in CHANNEL_TYPES:
        raise ValueError(f"Unsupported edge prior: {channel}")
    if mode not in {"missing", "permutation", "scale", "reverse"}:
        raise ValueError(f"Unsupported stress mode: {mode}")
    target_types = set(CHANNEL_TYPES[channel])
    donors = _permutation_scores(context, channel, seed) if mode == "permutation" else {}
    eligible_pairs: set[tuple[int, int]] = set()
    affected_pairs: set[tuple[int, int]] = set()
    eligible_records = 0
    affected_records = 0
    changed_records = 0

    def transform(
        key: tuple[int, int, str], edge: CandidateEdge, record: EvidenceRecord
    ) -> EvidenceRecord:
        nonlocal eligible_records, affected_records, changed_records
        if record.evidence_type not in target_types:
            return record
        eligible_records += 1
        pair = tuple(sorted((int(edge.src), int(edge.dst))))
        eligible_pairs.add(pair)
        selected = mode in {"scale", "reverse"} or pair_uniform(channel, seed, *pair) < level
        if not selected:
            return record
        affected_records += 1
        affected_pairs.add(pair)
        raw_score = float(record.raw_score)
        score = float(record.normalized_score)
        if mode == "missing":
            score = 0.5
        elif mode == "permutation":
            raw_score, score = donors[(key, record.evidence_type)]
        elif mode == "scale":
            clipped = float(np.clip(score, 0.01, 0.999))
            logit = math.log(clipped / (1.0 - clipped))
            score = float(1.0 / (1.0 + math.exp(-float(level) * logit)))
        elif mode == "reverse":
            raw_score = -raw_score
            score = float(np.clip(1.0 - score, 0.001, 0.99))
        changed_records += int(
            not math.isclose(score, record.normalized_score, rel_tol=0.0, abs_tol=1e-15)
            or not math.isclose(raw_score, record.raw_score, rel_tol=0.0, abs_tol=1e-15)
        )
        metadata = dict(record.metadata)
        metadata["derived_prior_stress"] = {
            "channel": channel,
            "mode": mode,
            "level": float(level),
            "seed": int(seed),
            "fixed_candidate_support": True,
        }
        return replace(record, raw_score=raw_score, normalized_score=score, metadata=metadata)

    candidates = _record_transform(context.support.candidates, transform)
    decisions = [
        (left, right, pair_uniform(channel, seed, left, right), int((left, right) in affected_pairs))
        for left, right in sorted(eligible_pairs)
    ]
    decision_payload = "\n".join(
        f"{left},{right},{value:.17g},{selected}" for left, right, value, selected in decisions
    ).encode("ascii")
    structure_hash = _support_structure_hash(candidates)
    permutation_map_hash = (
        semantic_hash(
            [
                (key, evidence_type, raw_score, score)
                for (key, evidence_type), (raw_score, score) in sorted(donors.items())
            ]
        )
        if donors
        else None
    )
    audit = {
        "scope": "fixed_full_candidate_support_evidence_v1",
        "channel": channel,
        "mode": mode,
        "level": float(level),
        "seed": int(seed),
        "mask_unit": "unique_undirected_node_pair",
        "eligible_unique_pairs": int(len(eligible_pairs)),
        "affected_unique_pairs": int(len(affected_pairs)),
        "realized_affected_fraction": float(len(affected_pairs) / max(len(eligible_pairs), 1)),
        "eligible_records": int(eligible_records),
        "affected_records": int(affected_records),
        "changed_records": int(changed_records),
        "eligible_pair_sha256": semantic_hash(sorted(eligible_pairs)),
        "affected_pair_sha256": semantic_hash(sorted(affected_pairs)),
        "mask_sha256": hashlib.sha256(decision_payload).hexdigest(),
        "permutation_map_sha256": permutation_map_hash,
        "nested_mask_rule": "pair_uniform(channel, seed, pair) < level",
        "nested_violations_by_construction": 0,
        "candidate_support_unchanged": (
            structure_hash == context.support_structure_hash
        ),
        "candidate_structure_sha256": structure_hash,
        "canonical_reliability_parameters_held_fixed": True,
    }
    return candidates, audit


def _derive_evidence_ablation(
    context: BaseContext, target: str, mode: str
) -> tuple[dict[tuple[int, int, str], CandidateEdge], dict[str, Any]]:
    expression_derived = {
        "expression_mnn",
        "cross_species_expression",
        "cross_tissue_expression",
        "weak_pseudotime",
    }
    if mode == "remove":
        removed_types = set(CHANNEL_TYPES[target])
        keep = lambda record: record.evidence_type not in removed_types
    elif mode == "keep_expression_derived":
        removed_types = set()
        keep = lambda record: record.evidence_type in expression_derived
    else:
        raise ValueError(mode)
    neutralized = 0
    neutralized_types: set[str] = set()

    def transform(
        _key: tuple[int, int, str], _edge: CandidateEdge, record: EvidenceRecord
    ) -> EvidenceRecord:
        nonlocal neutralized
        if keep(record):
            return record
        neutralized += 1
        neutralized_types.add(record.evidence_type)
        metadata = dict(record.metadata)
        metadata["derived_evidence_ablation"] = {
            "mode": mode,
            "target": target,
            "neutral_score": 0.5,
            "beta_draw_slot_preserved": True,
        }
        return replace(record, normalized_score=0.5, metadata=metadata)

    candidates = _record_transform(context.support.candidates, transform)
    structure_hash = _support_structure_hash(candidates)
    return candidates, {
        "scope": "fixed_full_candidate_support_evidence_v1",
        "mode": mode,
        "target": target,
        "neutralized_records": int(neutralized),
        "beta_rng_consumption_preserved": True,
        "candidate_support_unchanged": (
            structure_hash == context.support_structure_hash
        ),
        "candidate_structure_sha256": structure_hash,
        "neutralized_evidence_types": sorted(neutralized_types),
    }


def _mechanism_candidates(
    context: BaseContext, mechanism: str
) -> tuple[Mapping[tuple[int, int, str], CandidateEdge], PipelineConfig, dict[str, Any]]:
    config = context.config
    if mechanism in {
        "legacy_fusion",
        "no_mass_pruning",
        "posterior_one_sample",
        "family_max",
        "fixed_per_source_top20",
    }:
        overrides: dict[str, Any] = {}
        if mechanism == "legacy_fusion":
            overrides["posterior_fusion_mode"] = "legacy"
        elif mechanism in {"no_mass_pruning", "fixed_per_source_top20"}:
            overrides["posterior_mass_keep"] = 1.0
        elif mechanism == "posterior_one_sample":
            overrides["posterior_samples"] = 1
        elif mechanism == "family_max":
            overrides["posterior_evidence_family_mode"] = "family_max"
        return context.support.candidates, replace(config, **overrides), {
            "scope": "posterior_config",
            "mechanism": mechanism,
            "config_overrides": overrides,
        }

    all_records = [record for edge in context.support.candidates.values() for record in edge.evidence]
    global_mean = float(np.mean([record.reliability_mean for record in all_records]))
    global_concentration = float(np.median([record.reliability_alpha + record.reliability_beta for record in all_records]))

    def transform(
        _key: tuple[int, int, str], _edge: CandidateEdge, record: EvidenceRecord
    ) -> EvidenceRecord:
        if mechanism == "reliability_all_one":
            return replace(record, reliability_alpha=1_000_000.0, reliability_beta=1.0)
        if mechanism == "reliability_global_mean":
            return replace(
                record,
                reliability_alpha=global_mean * global_concentration,
                reliability_beta=(1.0 - global_mean) * global_concentration,
            )
        if mechanism == "no_outlier_mixture":
            return replace(record, outlier_prior=0.0)
        if mechanism == "point_reliability_mean":
            concentration = 1_000_000.0
            return replace(
                record,
                reliability_alpha=record.reliability_mean * concentration,
                reliability_beta=(1.0 - record.reliability_mean) * concentration,
            )
        if mechanism == "uniform_outgoing_support":
            return replace(record, raw_score=0.5, normalized_score=0.5)
        raise ValueError(f"Unsupported mechanism: {mechanism}")

    if mechanism == "uniform_outgoing_support":
        config = replace(config, posterior_mass_keep=1.0)
    return _record_transform(context.support.candidates, transform), config, {
        "scope": "evidence_parameter_transform",
        "mechanism": mechanism,
        "global_reliability_mean": global_mean,
        "global_reliability_concentration": global_concentration,
        "config_overrides": (
            {"posterior_mass_keep": 1.0}
            if mechanism == "uniform_outgoing_support"
            else {}
        ),
    }


def _mnn_frame(mnn_pairs: Sequence[tuple[int, int]]) -> pd.DataFrame:
    frame = pd.DataFrame(mnn_pairs, columns=["src", "dst"])
    if frame.empty:
        frame["transition_prob"] = pd.Series(dtype=float)
        return frame
    degree = frame.groupby("src").size().to_dict()
    frame["transition_prob"] = [1.0 / degree[int(src)] for src in frame["src"]]
    return frame


def _build_support_without_adapter(
    context: BaseContext, disabled: str
) -> tuple[SupportResult, dict[str, Any]]:
    data = context.data
    config = context.config
    visible = context.visibility
    candidates: dict[tuple[int, int, str], CandidateEdge] = {}
    if disabled == "within_expression":
        mnn_pairs: list[tuple[int, int]] = []
        all_within_pairs = sorted(
            {
                tuple(sorted((edge.src, edge.dst)))
                for edge in context.support.candidates.values()
                if any(
                    record.evidence_type == "expression_mnn"
                    for record in edge.evidence
                )
            }
        )
        within_diagnostics: dict[str, Any] = {"enabled": False, "disabled_by_ablation": True}
    else:
        mnn_pairs, all_within_pairs, within_diagnostics = _within_domain_support(
            data, config, candidates
        )
    if disabled == "cross_expression":
        cross_species_diagnostics: dict[str, Any] = {"enabled": False, "disabled_by_ablation": True}
        cross_domain_diagnostics: dict[str, Any] = {"enabled": False, "disabled_by_ablation": True}
    else:
        cross_species_diagnostics = _add_cross_group_support(data, config, candidates)
        cross_domain_diagnostics = _add_cross_domain_joint_pca_support(data, config, candidates)
    ontology = OntologyIndex.from_owl(config.ontology_path)
    if disabled == "ontology":
        soft_ontology_diagnostics: dict[str, Any] = {"enabled": False, "disabled_by_ablation": True}
        ontology_diagnostics: dict[str, Any] = {"enabled": False, "disabled_by_ablation": True}
    else:
        soft_ontology_diagnostics = _add_soft_ontology_evidence(
            data, config, candidates, visible, ontology
        )
        ontology_diagnostics = _add_ontology_support_and_evidence(
            data, config, candidates, visible, ontology
        )
    cross_capacity_diagnostics = _apply_cross_domain_capacity_control(data, config, candidates)
    pseudotime_pair_source = (
        "canonical_within_proposals_calibration_only"
        if disabled == "within_expression"
        else "within_expression_support"
    )
    if disabled == "pseudotime":
        pseudotime_diagnostics: dict[str, Any] = {"enabled": False, "disabled_by_ablation": True}
    else:
        if not all_within_pairs:
            all_within_pairs = sorted(
                {tuple(sorted((edge.src, edge.dst))) for edge in candidates.values()}
            )
            pseudotime_pair_source = "remaining_candidate_support_after_within_ablation"
        pseudotime_diagnostics = _add_weak_pseudotime(
            data, config, candidates, all_within_pairs
        )
    removed_evolution_records = 0
    removed_evolution_only_edges = 0
    if disabled == "evolution":
        filtered_candidates: dict[tuple[int, int, str], CandidateEdge] = {}
        for key, edge in candidates.items():
            retained = [
                record
                for record in edge.evidence
                if record.evidence_type != "evolutionary_distance"
            ]
            removed_evolution_records += len(edge.evidence) - len(retained)
            if retained:
                filtered_candidates[key] = _clone_edge(edge, retained)
            else:
                removed_evolution_only_edges += 1
        candidates = filtered_candidates
    support = SupportResult(
        candidates=candidates,
        mnn_edges=_mnn_frame(mnn_pairs),
        diagnostics={
            "within_domain": within_diagnostics,
            "cross_species": cross_species_diagnostics,
            "cross_domain": cross_domain_diagnostics,
            "cross_capacity_control": cross_capacity_diagnostics,
            "ontology": ontology_diagnostics,
            "soft_ontology": soft_ontology_diagnostics,
            "weak_pseudotime": pseudotime_diagnostics,
            "evolution": {
                "enabled": disabled != "evolution",
                "disabled_by_ablation": disabled == "evolution",
                "removed_records": int(removed_evolution_records),
                "removed_evolution_only_edges": int(removed_evolution_only_edges),
            },
            "candidate_edges": len(candidates),
            "mnn_directed_edges": len(mnn_pairs),
            "disabled_adapter": disabled,
            "pseudotime_reliability_pair_source": pseudotime_pair_source,
        },
    )
    return support, {
        "scope": "candidate_support_rebuild_v1",
        "disabled_adapter": disabled,
        "pseudotime_reliability_pair_source": pseudotime_pair_source,
        "support_hash": _support_hash(candidates),
    }


def _fixed_top_k(posterior: PosteriorResult, data: BenchmarkData, k: int = 20) -> PosteriorResult:
    selected_indices: list[int] = []
    for _, group in posterior.edges.groupby("src", sort=True):
        selected_indices.extend(
            group.sort_values("transition_prob_mean", ascending=False, kind="stable").head(k).index.tolist()
        )
    edges = posterior.edges.loc[sorted(selected_indices)].copy().reset_index(drop=True)
    row_total = edges.groupby("src")["transition_prob_mean"].transform("sum").to_numpy(dtype=float)
    for column in ("transition_prob_mean", "transition_prob_q05", "transition_prob_q95"):
        edges[column] = edges[column].to_numpy(dtype=float) / np.maximum(row_total, 1e-12)
    condition_counts = data.nodes["condition"].value_counts().to_dict()
    source_mass = edges["condition"].map(lambda value: 1.0 / float(condition_counts[value])).to_numpy()
    for suffix in ("mean", "q05", "q95"):
        edges[f"mass_flux_{suffix}"] = edges[f"transition_prob_{suffix}"].to_numpy(dtype=float) * source_mass
    keep_ids = set(edges["edge_id"].astype(str))
    evidence = posterior.evidence.loc[posterior.evidence["edge_id"].astype(str).isin(keep_ids)].copy()
    parameters = posterior.posterior_parameters.loc[
        posterior.posterior_parameters["edge_id"].astype(str).isin(keep_ids)
    ].copy()
    diagnostics = dict(posterior.diagnostics)
    diagnostics.update(
        {
            "postprocess": "fixed_per_source_top_k",
            "fixed_per_source_k": int(k),
            "posterior_edges_before_fixed_top_k": int(len(posterior.edges)),
            "posterior_edges": int(len(edges)),
            "maximum_transition_row_sum_error": float(
                np.max(np.abs(edges.groupby("src")["transition_prob_mean"].sum().to_numpy() - 1.0))
            ),
        }
    )
    return PosteriorResult(edges, evidence, parameters, diagnostics)


def infer_transport_edges_only(
    data: BenchmarkData,
    candidates: Mapping[tuple[int, int, str], CandidateEdge],
    config: PipelineConfig,
    *,
    fixed_top_k: int | None = None,
) -> PosteriorResult:
    """Run the canonical posterior sampler while omitting unused evidence tables.

    The edge calculations mirror ``infer_transport_posterior``. The expensive
    per-evidence Beta quantiles and leave-one-evidence diagnostics are excluded
    because a derived experiment graph stores only posterior edges.
    """

    by_source: dict[int, list[CandidateEdge]] = defaultdict(list)
    for edge in candidates.values():
        by_source[edge.src].append(edge)
    missing_sources = sorted(set(range(data.n_nodes)).difference(by_source))
    if missing_sources:
        raise ValueError(
            f"Candidate support has {len(missing_sources)} source nodes without edges"
        )
    condition_counts = data.nodes["condition"].value_counts().to_dict()
    rng = np.random.default_rng(config.seed)
    edge_rows: list[dict[str, Any]] = []
    lost_masses: list[float] = []
    source_no_edge_probabilities: list[float] = []
    for src in sorted(by_source):
        row_edges = sorted(
            by_source[src], key=lambda edge: (edge.dst, edge.relation_type, edge.condition)
        )
        (
            samples,
            _deterministic,
            edge_existence_samples,
            null_probability_samples,
            deterministic_logits,
        ) = _sample_row(row_edges, config, rng)
        if fixed_top_k is None:
            keep, retained_samples, lost_mass = _keep_posterior_mass(samples, config)
        else:
            means_before_selection = samples.mean(axis=0)
            order = np.argsort(-means_before_selection, kind="stable")
            keep = np.sort(order[: min(int(fixed_top_k), len(order))])
            lost_mass = max(
                0.0, float(1.0 - means_before_selection[keep].sum())
            )
            retained_samples = samples[:, keep]
            retained_samples /= np.maximum(
                retained_samples.sum(axis=1, keepdims=True), 1e-12
            )
        lost_masses.append(lost_mass)
        source_no_edge_probability = float(null_probability_samples.mean())
        source_no_edge_probabilities.append(source_no_edge_probability)
        retained_edges = [row_edges[index] for index in keep]
        retained_existence_samples = edge_existence_samples[:, keep]
        retained_logits = deterministic_logits[keep]
        means = retained_samples.mean(axis=0)
        q05 = np.quantile(retained_samples, 0.05, axis=0)
        q95 = np.quantile(retained_samples, 0.95, axis=0)
        q05 = np.minimum(q05, means)
        q95 = np.maximum(q95, means)
        for local_index, edge in enumerate(retained_edges):
            edge_id = "edge_" + semantic_hash(
                {
                    "benchmark": data.benchmark,
                    "src": edge.src,
                    "dst": edge.dst,
                    "condition": edge.condition,
                    "relation_type": edge.relation_type,
                }
            )[:20]
            conflict_score, _conflicts = evidence_conflicts(edge.evidence)
            if config.posterior_fusion_mode == "signed_logit":
                existence_probability = float(
                    retained_existence_samples[:, local_index].mean()
                )
            else:
                outliers: list[float] = []
                for record in edge.evidence:
                    trusted = float(np.clip(record.normalized_score, 0.01, 0.999))
                    numerator = record.outlier_prior * 0.5
                    denominator = (1.0 - record.outlier_prior) * trusted + numerator
                    outliers.append(numerator / max(denominator, 1e-12))
                existence_probability = (
                    1.0 - float(np.prod(outliers)) if outliers else 0.0
                )
            source_mass = 1.0 / float(condition_counts[edge.condition])
            ontology_score = next(
                (
                    record.normalized_score
                    for record in edge.evidence
                    if record.evidence_type == "ontology_compatibility"
                ),
                np.nan,
            )
            evolution_score = next(
                (
                    record.normalized_score
                    for record in edge.evidence
                    if record.evidence_type == "evolutionary_distance"
                ),
                np.nan,
            )
            velocity_alignment = next(
                (
                    record.normalized_score
                    for record in edge.evidence
                    if record.evidence_type == "weak_pseudotime"
                ),
                np.nan,
            )
            edge_rows.append(
                {
                    "edge_id": edge_id,
                    "src": edge.src,
                    "dst": edge.dst,
                    "condition": edge.condition,
                    "source_time": edge.source_time,
                    "target_time": edge.target_time,
                    "relation_type": edge.relation_type,
                    "transition_prob_mean": float(means[local_index]),
                    "transition_prob_q05": float(q05[local_index]),
                    "transition_prob_q95": float(q95[local_index]),
                    "mass_flux_mean": float(means[local_index] * source_mass),
                    "mass_flux_q05": float(q05[local_index] * source_mass),
                    "mass_flux_q95": float(q95[local_index] * source_mass),
                    "existence_prob": existence_probability,
                    "source_no_edge_prob": source_no_edge_probability,
                    "support_logit": float(retained_logits[local_index]),
                    "velocity_alignment": velocity_alignment,
                    "ontology_compatibility": ontology_score,
                    "evolutionary_compatibility": evolution_score,
                    "conflict_score": conflict_score,
                    "support_version": 1,
                    "is_message_passing_edge": True,
                }
            )
    edges = pd.DataFrame(edge_rows).sort_values(["src", "dst"]).reset_index(drop=True)
    row_sums = edges.groupby("src")["transition_prob_mean"].sum()
    maximum_error = float(np.max(np.abs(row_sums.to_numpy() - 1.0)))
    return PosteriorResult(
        edges=edges,
        evidence=pd.DataFrame(columns=["edge_id", "evidence_type"]),
        posterior_parameters=pd.DataFrame(
            columns=["edge_id", "evidence_type", "reliability_alpha", "reliability_beta"]
        ),
        diagnostics={
            "candidate_edges_before_sparsification": int(len(candidates)),
            "posterior_edges": int(len(edges)),
            "mean_pruned_mass_before_renormalization": float(np.mean(lost_masses)),
            "max_pruned_mass_before_renormalization": float(np.max(lost_masses)),
            "maximum_transition_row_sum_error": maximum_error,
            "posterior_samples": int(config.posterior_samples),
            "fusion_mode": config.posterior_fusion_mode,
            "evidence_family_mode": config.posterior_evidence_family_mode,
            "posterior_null_logit": float(config.posterior_null_logit),
            "mean_source_no_edge_probability": float(
                np.mean(source_no_edge_probabilities)
            ),
            "growth_identifiability": "disabled_D0_relative_source_mass_only",
            "derived_storage_backend": "canonical_sampler_edges_only_v1",
            "postprocess": (
                "fixed_per_source_top_k" if fixed_top_k is not None else None
            ),
            "fixed_per_source_k": (
                int(fixed_top_k) if fixed_top_k is not None else None
            ),
        },
    )


def _variant_dir(root: Path, benchmark: str, condition_id: str) -> Path:
    return root / "derived_graphs" / benchmark / condition_id


def _variant_complete(
    path: Path, protocol_hash: str, *, allow_base_mismatch: bool = False
) -> bool:
    manifest_path = path / "variant_manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("complete") or manifest.get("protocol_hash") != protocol_hash:
        return False
    if manifest.get("condition", {}).get("condition_id") == "full":
        equivalence = manifest.get("baseline_equivalence", {})
        if (
            equivalence.get("comparable")
            and not equivalence.get("semantic_edge_hash_match")
            and not allow_base_mismatch
        ):
            return False
    for record in manifest.get("files", {}).values():
        file_path = path / record["relative_path"]
        if not file_path.is_file():
            return False
    return True


def _write_variant(
    args: argparse.Namespace,
    context: BaseContext,
    spec: Mapping[str, Any],
    protocol_hash: str,
    posterior: PosteriorResult | None,
    audit: Mapping[str, Any],
    *,
    edge_source_condition: str | None = None,
) -> dict[str, Any]:
    target = _variant_dir(args.output_root, context.benchmark, str(spec["condition_id"]))
    if target.exists():
        if _variant_complete(
            target,
            protocol_hash,
            allow_base_mismatch=args.allow_base_mismatch,
        ) and not args.rerun:
            return json.loads((target / "variant_manifest.json").read_text(encoding="utf-8"))
        if not args.rerun:
            raise ValueError(f"Invalid or stale variant directory; use --rerun: {target}")
        shutil.rmtree(target)
    partial = target.with_name(f".{target.name}.{os.getpid()}.partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    files: dict[str, Any] = {}
    if posterior is not None:
        edges = posterior.edges.sort_values(["src", "dst", "relation_type"]).reset_index(drop=True)
        edges_path = partial / "edges.parquet"
        edges.to_parquet(edges_path, index=False)
        derived_graph_hash = _edge_hash(edges)
        files["edges"] = {
            "relative_path": "edges.parquet",
            "sha256": file_sha256(edges_path),
            "bytes": int(edges_path.stat().st_size),
        }
        posterior_diagnostics = posterior.diagnostics
    else:
        if edge_source_condition is None:
            raise ValueError("A readout-only variant must declare its edge source")
        source_manifest = json.loads(
            (_variant_dir(args.output_root, context.benchmark, edge_source_condition) / "variant_manifest.json").read_text(
                encoding="utf-8"
            )
        )
        derived_graph_hash = source_manifest["derived_graph_hash"]
        posterior_diagnostics = source_manifest["posterior_diagnostics"]
    manifest = {
        "schema_version": "dogma-derived-experiment-graph-v1",
        "complete": True,
        "protocol_hash": protocol_hash,
        "condition": dict(spec),
        "benchmark": context.benchmark,
        "canonical_artifact": str(context.canonical.path.resolve()),
        "canonical_artifact_hash": context.canonical.manifest["artifact_hash"],
        "canonical_construction_code_hash": context.canonical.manifest["code_hash"],
        "canonical_data_hash": context.canonical.manifest["data_hash"],
        "canonical_split_hash": context.canonical.manifest["split_hash"],
        "runner_sha256": _runner_sha256(),
        "base_support_sha256": context.support_hash,
        "canonical_edge_semantic_hash": context.canonical_edge_hash,
        "derived_graph_hash": derived_graph_hash,
        "edge_source_condition": edge_source_condition,
        "posterior_diagnostics": posterior_diagnostics,
        "intervention_audit": dict(audit),
        "visibility_audit": {
            "visible_reference_cells": int(context.visibility.sum()),
            "paper_test_visibility_violations": int(
                np.sum(
                    context.visibility
                    & context.canonical.nodes["paper_split"].astype(str).eq("test").to_numpy()
                )
            ),
            "unseen_class_visibility_violations": int(
                np.sum(
                    context.visibility
                    & context.canonical.nodes["cell_type"].astype(str).isin(
                        context.canonical.manifest["unseen_classes"]
                    ).to_numpy()
                )
            ),
        },
        "files": files,
    }
    (partial / "variant_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(partial, target)
    return manifest


def _derive_and_infer(
    context: BaseContext, spec: Mapping[str, Any], stress_seed: int
) -> tuple[PosteriorResult | None, dict[str, Any], str | None]:
    track = str(spec["track"])
    condition_id = str(spec["condition_id"])
    if track in {"feature", "edge_policy"} or (
        track in {"prior_robustness", "evidence_robustness"}
        and spec["target"] == "go"
    ):
        return None, {
            "scope": "downstream_readout_only",
            "feature_view": spec["feature_view"],
            "edge_mode": spec["edge_mode"],
            "target": spec["target"],
            "mode": spec["mode"],
            "level": spec["level"],
        }, "full"

    config = context.config
    support = context.support
    audit: dict[str, Any]
    postprocess_top_k = False
    if condition_id == "full":
        if context.support_source == "frozen_retained":
            return (
                PosteriorResult(
                    edges=context.canonical.edges.copy(),
                    evidence=pd.DataFrame(columns=["edge_id", "evidence_type"]),
                    posterior_parameters=pd.DataFrame(
                        columns=[
                            "edge_id",
                            "evidence_type",
                            "reliability_alpha",
                            "reliability_beta",
                        ]
                    ),
                    diagnostics={
                        "support_source": "canonical_frozen_edges",
                        "posterior_edges": int(len(context.canonical.edges)),
                        "posterior_samples": int(config.posterior_samples),
                        "baseline_passthrough": True,
                    },
                ),
                {
                    "scope": "exact_canonical_frozen_baseline",
                    "support_source": "frozen_retained",
                },
                None,
            )
        candidates = support.candidates
        audit = {"scope": "canonical_rebuild_baseline"}
    elif track == "evidence":
        candidates, audit = _derive_evidence_ablation(
            context, str(spec["target"]), str(spec["mode"])
        )
    elif track == "system_adapter":
        if context.support_source == "frozen_retained":
            raise ValueError(
                "system_adapter conditions require --support-source rebuild"
            )
        support, audit = _build_support_without_adapter(context, str(spec["target"]))
        candidates = support.candidates
    elif track == "mechanism":
        mechanism = condition_id.removeprefix("mechanism__")
        candidates, config, audit = _mechanism_candidates(context, mechanism)
        postprocess_top_k = spec["target"] == "fixed_per_source_top20"
    elif track in {"prior_robustness", "evidence_robustness"}:
        candidates, audit = derive_prior_stress(
            context,
            str(spec["target"]),
            str(spec["mode"]),
            float(spec["level"]),
            int(stress_seed),
        )
    else:
        raise ValueError(f"Unsupported condition track: {track}")
    counts = _candidate_counts(candidates, context.data.n_nodes)
    if counts["source_nodes_without_candidates"]:
        raise ValueError(
            f"{context.benchmark}/{condition_id} leaves "
            f"{counts['source_nodes_without_candidates']} sources without candidates"
        )
    started = time.perf_counter()
    posterior = infer_transport_edges_only(
        context.data,
        candidates,
        config,
        fixed_top_k=20 if postprocess_top_k else None,
    )
    audit = {
        **audit,
        "candidate_audit": counts,
        "posterior_config": {
            "posterior_samples": int(config.posterior_samples),
            "posterior_fusion_mode": config.posterior_fusion_mode,
            "posterior_evidence_family_mode": config.posterior_evidence_family_mode,
            "posterior_mass_keep": float(config.posterior_mass_keep),
            "outlier_prior_config": float(config.outlier_prior),
        },
        "inference_elapsed_seconds_non_evidentiary": float(time.perf_counter() - started),
    }
    return posterior, audit, None


def build_variants(args: argparse.Namespace) -> dict[str, Any]:
    protocol, protocol_hash = _write_protocol(args)
    conditions = _select_conditions(args)
    if not conditions:
        raise ValueError("No conditions selected")
    rows: list[dict[str, Any]] = []
    for benchmark in args.benchmarks:
        benchmark_specs = [row for row in conditions if row["benchmark"] == benchmark]
        if not benchmark_specs:
            continue
        if not any(row["condition_id"] == "full" for row in benchmark_specs):
            full_path = _variant_dir(args.output_root, benchmark, "full")
            if not _variant_complete(
                full_path,
                protocol_hash,
                allow_base_mismatch=args.allow_base_mismatch,
            ):
                benchmark_specs = [
                    row for row in experiment_matrix((benchmark,)) if row["condition_id"] == "full"
                ] + benchmark_specs
        print(f"[base] loading {benchmark}", flush=True)
        context = _load_base_context(args, benchmark)
        for spec in benchmark_specs:
            path = _variant_dir(args.output_root, benchmark, str(spec["condition_id"]))
            if _variant_complete(
                path,
                protocol_hash,
                allow_base_mismatch=args.allow_base_mismatch,
            ) and not args.rerun:
                manifest = json.loads((path / "variant_manifest.json").read_text(encoding="utf-8"))
                rows.append(manifest)
                print(f"[build] {benchmark}/{spec['condition_id']}: complete", flush=True)
                continue
            if args.dry_run:
                print(f"[build] {benchmark}/{spec['condition_id']}: planned", flush=True)
                continue
            posterior, audit, edge_source = _derive_and_infer(
                context, spec, args.stress_seed
            )
            if spec["condition_id"] == "full":
                comparable = context.config.posterior_samples == int(
                    context.canonical.manifest["config"]["posterior_samples"]
                )
                proposed_hash = (
                    _edge_hash(posterior.edges) if posterior is not None else None
                )
                if (
                    comparable
                    and proposed_hash != context.canonical_edge_hash
                    and not args.allow_base_mismatch
                ):
                    raise ValueError(
                        f"Rebuilt full baseline does not match canonical edges for {benchmark}"
                    )
            manifest = _write_variant(
                args,
                context,
                spec,
                protocol_hash,
                posterior,
                audit,
                edge_source_condition=edge_source,
            )
            if spec["track"] == "feature" or spec["target"] == "go":
                _features, feature_audit = transform_features(
                    context.canonical, spec, args.stress_seed
                )
                del _features
                manifest["feature_audit"] = feature_audit
                _atomic_json(manifest, path / "variant_manifest.json")
            if spec["condition_id"] == "full":
                comparable = context.config.posterior_samples == int(
                    context.canonical.manifest["config"]["posterior_samples"]
                )
                match = manifest["derived_graph_hash"] == context.canonical_edge_hash
                manifest["baseline_equivalence"] = {
                    "comparable": comparable,
                    "semantic_edge_hash_match": bool(match) if comparable else None,
                }
                _atomic_json(manifest, path / "variant_manifest.json")
                if comparable and not match and not args.allow_base_mismatch:
                    raise AssertionError("Baseline mismatch passed the pre-promotion gate")
            rows.append(manifest)
            print(
                f"[build] {benchmark}/{spec['condition_id']}: "
                f"graph={manifest['derived_graph_hash'][:12]}",
                flush=True,
            )
        del context
    return {
        "protocol": protocol,
        "protocol_hash": protocol_hash,
        "selected_conditions": len(conditions),
        "materialized": len(rows),
    }


def _load_variant_manifest(root: Path, benchmark: str, condition_id: str) -> dict[str, Any]:
    path = _variant_dir(root, benchmark, condition_id) / "variant_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing built variant: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _validated_build_payload(args: argparse.Namespace) -> dict[str, Any]:
    path = args.output_root / "build_protocol.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing build protocol: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected_protocol = _build_protocol(args)
    expected_hash = semantic_hash(expected_protocol)
    if payload.get("protocol_hash") != expected_hash:
        raise ValueError(
            "Build protocol does not match the current runner, canonical root, "
            "posterior sample count, or stress seed"
        )
    if payload.get("protocol") != expected_protocol:
        raise ValueError("Stored build protocol payload is internally inconsistent")
    return payload


def _artifact_for_variant(
    args: argparse.Namespace,
    canonical: FrozenTransportGraph,
    spec: Mapping[str, Any],
    build_protocol_hash: str,
) -> tuple[FrozenTransportGraph, dict[str, Any]]:
    variant_dir = _variant_dir(
        args.output_root, str(spec["benchmark"]), str(spec["condition_id"])
    )
    if not _variant_complete(
        variant_dir,
        build_protocol_hash,
        allow_base_mismatch=args.allow_base_mismatch,
    ):
        raise ValueError(f"Variant failed protocol/checksum validation: {variant_dir}")
    manifest = _load_variant_manifest(
        args.output_root, str(spec["benchmark"]), str(spec["condition_id"])
    )
    if manifest["canonical_artifact_hash"] != canonical.manifest["artifact_hash"]:
        raise ValueError(f"Variant canonical artifact mismatch: {variant_dir}")
    if manifest["canonical_data_hash"] != canonical.manifest["data_hash"]:
        raise ValueError(f"Variant canonical data mismatch: {variant_dir}")
    if manifest["canonical_split_hash"] != canonical.manifest["split_hash"]:
        raise ValueError(f"Variant canonical split mismatch: {variant_dir}")
    if manifest["canonical_construction_code_hash"] != canonical.manifest["code_hash"]:
        raise ValueError(f"Variant canonical construction-code mismatch: {variant_dir}")
    source_condition = manifest.get("edge_source_condition") or spec["condition_id"]
    source_dir = _variant_dir(args.output_root, str(spec["benchmark"]), str(source_condition))
    if not _variant_complete(
        source_dir,
        build_protocol_hash,
        allow_base_mismatch=args.allow_base_mismatch,
    ):
        raise ValueError(f"Edge-source variant failed validation: {source_dir}")
    edges = pd.read_parquet(source_dir / "edges.parquet")
    if _edge_hash(edges) != manifest["derived_graph_hash"]:
        raise ValueError(f"Derived edge semantic hash mismatch: {source_dir}")
    derived = FrozenTransportGraph(
        path=canonical.path,
        manifest={**canonical.manifest, "artifact_hash": manifest["derived_graph_hash"]},
        nodes=canonical.nodes,
        edges=edges,
        evidence=pd.DataFrame(),
        conditions=canonical.conditions,
    )
    return derived, manifest


def _group_rows(nodes: pd.DataFrame, group_id: str, group_meta: Mapping[str, Any]) -> np.ndarray:
    suffix = group_id.split("_", 1)[1] if "_" in group_id else group_id
    normalize = lambda value: "".join(character for character in str(value).lower() if character.isalnum())
    suffix_token = normalize(suffix)
    domains = nodes["domain"].astype(str)
    matches = np.flatnonzero(
        domains.map(lambda value: suffix_token in normalize(Path(value).stem)).to_numpy()
    )
    if len(matches) == int(group_meta["cells"]):
        return matches.astype(np.int64)
    species_matches = np.flatnonzero(
        nodes["species"].astype(str).eq(str(group_meta["species"])).to_numpy()
    )
    if len(species_matches) == int(group_meta["cells"]):
        return species_matches.astype(np.int64)
    raise ValueError(f"Cannot map GO group {group_id} to canonical nodes")


def _go_group_partition(canonical: FrozenTransportGraph) -> dict[str, np.ndarray]:
    groups = canonical.manifest["node_features"]["groups"]
    result = {
        group_id: _group_rows(canonical.nodes, group_id, metadata)
        for group_id, metadata in sorted(groups.items())
    }
    membership = np.zeros(len(canonical.nodes), dtype=np.int64)
    for rows in result.values():
        membership[rows] += 1
    if not np.all(membership == 1):
        overlap = int(np.sum(membership > 1))
        missing = int(np.sum(membership == 0))
        raise ValueError(
            f"GO group mapping is not a node partition: overlap={overlap}, missing={missing}"
        )
    return result


def transform_features(
    canonical: FrozenTransportGraph,
    spec: Mapping[str, Any],
    stress_seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    features = np.stack(canonical.nodes["latent_mean"].map(np.asarray)).astype(np.float32)
    slices = canonical.manifest["node_features"]["feature_slices"]
    pca_start, pca_stop = map(int, slices["pca"])
    go_start, go_stop = map(int, slices["go"])
    view = str(spec["feature_view"])
    audit: dict[str, Any] = {"feature_view": view, "base_feature_shape": list(features.shape)}
    post_standard_go_scale: float | None = None
    if view == "pca_only":
        features = features[:, pca_start:pca_stop]
    elif view == "go_only":
        features = features[:, go_start:go_stop]
    elif spec["track"] == "prior_robustness" and spec["target"] == "go":
        mode = str(spec["mode"])
        level = float(spec["level"])
        features = features.copy()
        groups = canonical.manifest["node_features"]["groups"]
        group_partition = _go_group_partition(canonical)
        eligible_terms = 0
        affected_terms = 0
        decisions: list[tuple[str, int, str, int]] = []
        for group_id, metadata in sorted(groups.items()):
            rows = group_partition[group_id]
            terms = list(metadata["selected_go_terms"])
            if len(terms) != go_stop - go_start:
                raise ValueError(f"GO term dimension mismatch for {group_id}")
            permutation = np.random.default_rng(
                int(semantic_hash(["dogma-go-row-permutation-v1", stress_seed, group_id])[:16], 16)
            ).permutation(rows)
            for offset, term in enumerate(terms):
                eligible_terms += 1
                uniform = pair_uniform(f"go:{group_id}:{term}", stress_seed, offset, offset)
                selected = mode == "scale" or uniform < level
                decisions.append((group_id, offset, str(term), int(selected)))
                if not selected:
                    continue
                affected_terms += 1
                column = go_start + offset
                if mode == "missing":
                    features[rows, column] = 0.0
                elif mode == "permutation":
                    features[rows, column] = features[permutation, column]
                elif mode == "scale":
                    post_standard_go_scale = level
                else:
                    raise ValueError(f"Unsupported GO stress mode: {mode}")
        payload = "\n".join(
            f"{group},{offset},{term},{selected}" for group, offset, term, selected in decisions
        ).encode("utf-8")
        audit.update(
            {
                "go_stress_mode": mode,
                "go_stress_level": level,
                "go_stress_seed": int(stress_seed),
                "eligible_group_terms": int(eligible_terms),
                "affected_group_terms": int(affected_terms),
                "realized_affected_fraction": float(affected_terms / max(eligible_terms, 1)),
                "mask_sha256": hashlib.sha256(payload).hexdigest(),
                "nested_mask_rule": "term_uniform(group, term, seed) < level",
                "nested_violations_by_construction": 0,
            }
        )
    elif view != "full":
        raise ValueError(f"Unsupported feature view: {view}")
    standardized = StandardScaler().fit_transform(features).astype(np.float32)
    if post_standard_go_scale is not None:
        standardized[:, go_start:go_stop] *= float(post_standard_go_scale)
    audit.update(
        {
            "output_feature_shape": list(standardized.shape),
            "feature_sha256": hashlib.sha256(standardized.tobytes(order="C")).hexdigest(),
        }
    )
    return standardized, audit


def _evaluation_protocol(args: argparse.Namespace, task: str, build_protocol_hash: str) -> tuple[dict[str, Any], str]:
    seeded_task = task in {"zero_shot", "supervised"}
    protocol = {
        "experiment": "dogma_comprehensive_ablation_prior_robustness_v1",
        "task": task,
        "runner_sha256": _runner_sha256(),
        "build_protocol_hash": build_protocol_hash,
        "evaluation_helper": _file_record(SCRIPT_DIR / "dogma" / "downstream" / "evaluation.py"),
        "fixed_zero_shot_helper": _file_record(
            SCRIPT_DIR / "run_fig4_robustness_data_efficiency.py"
        ),
        "benchmarks": list(args.benchmarks),
        "condition_keys": [
            (row["benchmark"], row["condition_id"]) for row in _select_conditions(args)
        ],
        "seeds": list(args.clustering_seeds if task == "clustering" else args.seeds),
        "epochs": int(args.epochs) if seeded_task else None,
        "patience": int(args.patience) if seeded_task else None,
        "learning_rate": float(args.learning_rate) if seeded_task else None,
        "model_type": args.model_type if seeded_task else "leiden_RB_resolution_1",
        "supervised_tasks": list(args.supervised_tasks) if task == "supervised" else None,
        "supervised_loss_policy": (
            {
                "cell_type": "cross_entropy/accuracy/lr_cli",
                "graph1_metadata": "balanced_cross_entropy/macro_f1/lr_0.005",
                "graph2_metadata": "cross_entropy/accuracy/lr_0.005",
                "graph3_metadata": "balanced_cross_entropy/macro_f1/lr_0.005",
            }
            if task == "supervised"
            else None
        ),
        "strict_training": (
            "paper_train_seen_only"
            if task == "zero_shot"
            else "paper_train_all_declared_classes"
            if task == "supervised"
            else None
        ),
        "strict_validation": (
            "paper_validation_seen_only"
            if task == "zero_shot"
            else "paper_validation_all_declared_classes"
            if task == "supervised"
            else None
        ),
        "strict_test": (
            "paper_test_unseen_only"
            if task == "zero_shot"
            else "paper_test_all_declared_classes"
            if task == "supervised"
            else "all_cells_labels_evaluation_only"
        ),
        "timing_is_formal": False,
    }
    return protocol, semantic_hash(protocol)


def _resume_results(path: Path, protocol_hash: str, rerun: bool) -> pd.DataFrame:
    frame = pd.read_csv(path) if path.is_file() else pd.DataFrame()
    if rerun and not frame.empty and "protocol_hash" in frame:
        frame = frame.loc[frame["protocol_hash"].astype(str) != protocol_hash].copy()
        _atomic_csv(frame, path)
    return frame


def evaluate_clustering(args: argparse.Namespace) -> dict[str, Any]:
    build_payload = _validated_build_payload(args)
    conditions = [
        row
        for row in _select_conditions(args)
        if bool(row["affects_graph"]) and row["feature_view"] == "full" and row["edge_mode"] == DEFAULT_EDGE_MODE
    ]
    protocol, protocol_hash = _evaluation_protocol(
        args, "clustering", build_payload["protocol_hash"]
    )
    result_dir = args.output_root / "results" / "clustering"
    raw_path = result_dir / "raw_metrics.csv"
    raw = _resume_results(raw_path, protocol_hash, args.rerun)
    current = raw.loc[raw.get("protocol_hash", pd.Series(dtype=str)).astype(str).eq(protocol_hash)] if not raw.empty else raw
    completed = set(
        zip(current.get("benchmark", []), current.get("condition_id", []), current.get("seed", []), current.get("derived_graph_hash", []))
    )
    expected_keys: set[tuple[str, str, int, str]] = set()
    audit_rows: list[dict[str, Any]] = []
    for benchmark in args.benchmarks:
        canonical = FrozenTransportGraph.load(
            _canonical_path(args.canonical_root, benchmark),
            verify_hashes=args.verify_canonical,
        )
        for spec in [row for row in conditions if row["benchmark"] == benchmark]:
            artifact, manifest = _artifact_for_variant(
                args, canonical, spec, build_payload["protocol_hash"]
            )
            expected_keys.update(
                (
                    benchmark,
                    str(spec["condition_id"]),
                    int(seed),
                    str(manifest["derived_graph_hash"]),
                )
                for seed in args.clustering_seeds
            )
            missing = [
                seed
                for seed in args.clustering_seeds
                if (benchmark, spec["condition_id"], seed, manifest["derived_graph_hash"]) not in completed
            ]
            if args.dry_run:
                print(f"[clustering] {benchmark}/{spec['condition_id']}: planned", flush=True)
                continue
            values = []
            for seed in missing:
                metrics = _cluster(artifact, "dogma", int(seed))
                row = {
                    "protocol_hash": protocol_hash,
                    "benchmark": benchmark,
                    "condition_id": spec["condition_id"],
                    "track": spec["track"],
                    "target": spec["target"],
                    "mode": spec["mode"],
                    "level": spec["level"],
                    "seed": int(seed),
                    "derived_graph_hash": manifest["derived_graph_hash"],
                    **metrics,
                }
                raw = pd.concat((raw, pd.DataFrame([row])), ignore_index=True)
                _atomic_csv(raw, raw_path)
                completed.add((benchmark, spec["condition_id"], seed, manifest["derived_graph_hash"]))
                values.append(metrics["ari"])
            try:
                biological = biological_graph_metrics(artifact, "dogma")
                audit_rows.append(
                    {
                        "protocol_hash": protocol_hash,
                        "benchmark": benchmark,
                        "condition_id": spec["condition_id"],
                        "derived_graph_hash": manifest["derived_graph_hash"],
                        **biological,
                    }
                )
            except Exception as error:
                audit_rows.append(
                    {
                        "protocol_hash": protocol_hash,
                        "benchmark": benchmark,
                        "condition_id": spec["condition_id"],
                        "derived_graph_hash": manifest["derived_graph_hash"],
                        "audit_error": repr(error),
                    }
                )
            print(
                f"[clustering] {benchmark}/{spec['condition_id']}: "
                f"new={len(missing)} mean_ARI={np.mean(values) if values else float('nan'):.4f}",
                flush=True,
            )
    if audit_rows:
        audit = pd.DataFrame(audit_rows)
        existing_path = result_dir / "biological_graph_metrics.csv"
        existing = pd.read_csv(existing_path) if existing_path.is_file() else pd.DataFrame()
        if not existing.empty:
            existing = existing.loc[existing["protocol_hash"].astype(str).ne(protocol_hash)]
        _atomic_csv(pd.concat((existing, audit), ignore_index=True), existing_path)
    current = raw.loc[raw["protocol_hash"].astype(str).eq(protocol_hash)] if not raw.empty else raw
    key_columns = ["benchmark", "condition_id", "seed", "derived_graph_hash"]
    duplicate_keys = int(current.duplicated(subset=key_columns).sum()) if not current.empty else 0
    observed_keys = {
        (str(row.benchmark), str(row.condition_id), int(row.seed), str(row.derived_graph_hash))
        for row in current.itertuples(index=False)
    }
    finite_metrics = bool(
        not current.empty
        and np.isfinite(current[["ari", "ami"]].to_numpy(dtype=float)).all()
    )
    expected = len(expected_keys)
    complete = (
        duplicate_keys == 0
        and observed_keys == expected_keys
        and len(current) == expected
        and finite_metrics
    )
    summary = {
        "protocol": protocol,
        "protocol_hash": protocol_hash,
        "expected_rows": expected,
        "completed_rows": int(len(current)),
        "duplicate_keys": duplicate_keys,
        "missing_keys": int(len(expected_keys - observed_keys)),
        "unexpected_keys": int(len(observed_keys - expected_keys)),
        "finite_metrics": finite_metrics,
        "complete": complete,
    }
    _atomic_json(summary, result_dir / "summary.json")
    return summary


def evaluate_zero_shot(args: argparse.Namespace) -> dict[str, Any]:
    build_payload = _validated_build_payload(args)
    build_stress_seed = int(build_payload["protocol"]["stress_seed"])
    conditions = _select_conditions(args)
    protocol, protocol_hash = _evaluation_protocol(
        args, "zero_shot", build_payload["protocol_hash"]
    )
    result_dir = args.output_root / "results" / "zero_shot"
    raw_path = result_dir / "raw_metrics.csv"
    raw = _resume_results(raw_path, protocol_hash, args.rerun)
    current = raw.loc[raw.get("protocol_hash", pd.Series(dtype=str)).astype(str).eq(protocol_hash)] if not raw.empty else raw
    completed = set(
        zip(
            current.get("benchmark", []),
            current.get("condition_id", []),
            current.get("seed", []),
            current.get("derived_graph_hash", []),
            current.get("feature_sha256", []),
            current.get("edge_mode", []),
        )
    )
    expected_keys: set[tuple[str, str, int, str, str, str]] = set()
    feature_audit_rows: list[dict[str, Any]] = []
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    for benchmark in args.benchmarks:
        canonical = FrozenTransportGraph.load(
            _canonical_path(args.canonical_root, benchmark),
            verify_hashes=args.verify_canonical,
        )
        train, validation, test = fixed_paper_indices(canonical.nodes)
        seen_classes = tuple(map(str, canonical.manifest["seen_classes"]))
        unseen_classes = tuple(map(str, canonical.manifest["unseen_classes"]))
        labels = canonical.nodes["cell_type"].astype(str).to_numpy()
        for spec in [row for row in conditions if row["benchmark"] == benchmark]:
            artifact, manifest = _artifact_for_variant(
                args, canonical, spec, build_payload["protocol_hash"]
            )
            feature_array, feature_audit = transform_features(
                canonical, spec, build_stress_seed
            )
            stored_feature_audit = manifest.get("feature_audit")
            if stored_feature_audit is not None and stored_feature_audit != feature_audit:
                raise ValueError(
                    f"Feature audit mismatch for {benchmark}/{spec['condition_id']}"
                )
            feature_hash = str(feature_audit["feature_sha256"])
            edge_mode = str(spec["edge_mode"])
            expected_keys.update(
                (
                    benchmark,
                    str(spec["condition_id"]),
                    int(seed),
                    str(manifest["derived_graph_hash"]),
                    feature_hash,
                    edge_mode,
                )
                for seed in args.seeds
            )
            feature_audit_rows.append(
                {
                    "protocol_hash": protocol_hash,
                    "benchmark": benchmark,
                    "condition_id": spec["condition_id"],
                    "derived_graph_hash": manifest["derived_graph_hash"],
                    **feature_audit,
                }
            )
            missing = [
                seed
                for seed in args.seeds
                if (
                    benchmark,
                    spec["condition_id"],
                    seed,
                    manifest["derived_graph_hash"],
                    feature_hash,
                    edge_mode,
                )
                not in completed
            ]
            if args.dry_run:
                print(f"[zero-shot] {benchmark}/{spec['condition_id']}: planned", flush=True)
                continue
            if not missing:
                print(f"[zero-shot] {benchmark}/{spec['condition_id']}: complete", flush=True)
                del feature_array
                continue
            features = torch.as_tensor(feature_array, dtype=torch.float32, device=device)
            graph = _graph_inputs(
                artifact,
                "dogma",
                device,
                edge_mode=edge_mode,
            )
            values: list[float] = []
            for seed in missing:
                metrics = _fit_fixed_zero_shot(
                    features,
                    graph,
                    labels,
                    seen_classes,
                    unseen_classes,
                    train,
                    validation,
                    test,
                    seed=int(seed),
                    epochs=args.epochs,
                    patience=args.patience,
                    learning_rate=args.learning_rate,
                    model_type=args.model_type,
                )
                row = {
                    "protocol_hash": protocol_hash,
                    "benchmark": benchmark,
                    "condition_id": spec["condition_id"],
                    "track": spec["track"],
                    "target": spec["target"],
                    "mode": spec["mode"],
                    "level": spec["level"],
                    "feature_view": spec["feature_view"],
                    "edge_mode": spec["edge_mode"],
                    "seed": int(seed),
                    "derived_graph_hash": manifest["derived_graph_hash"],
                    "feature_sha256": feature_hash,
                    "measurement_source": "current_run",
                    "timing_formal": False,
                    **metrics,
                }
                raw = pd.concat((raw, pd.DataFrame([row])), ignore_index=True)
                _atomic_csv(raw, raw_path)
                completed.add(
                    (
                        benchmark,
                        spec["condition_id"],
                        seed,
                        manifest["derived_graph_hash"],
                        feature_hash,
                        edge_mode,
                    )
                )
                values.append(metrics["ari"])
            print(
                f"[zero-shot] {benchmark}/{spec['condition_id']}: "
                f"new={len(missing)} mean_ARI={np.mean(values):.4f}",
                flush=True,
            )
            del features, graph
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if feature_audit_rows:
        feature_audit_path = result_dir / "feature_audit.csv"
        existing = (
            pd.read_csv(feature_audit_path)
            if feature_audit_path.is_file()
            else pd.DataFrame()
        )
        if not existing.empty:
            existing = existing.loc[
                existing["protocol_hash"].astype(str).ne(protocol_hash)
            ]
        feature_audit_frame = pd.DataFrame(feature_audit_rows).drop_duplicates(
            subset=["protocol_hash", "benchmark", "condition_id"], keep="last"
        )
        _atomic_csv(
            pd.concat((existing, feature_audit_frame), ignore_index=True),
            feature_audit_path,
        )
    current = raw.loc[raw["protocol_hash"].astype(str).eq(protocol_hash)] if not raw.empty else raw
    key_columns = [
        "benchmark",
        "condition_id",
        "seed",
        "derived_graph_hash",
        "feature_sha256",
        "edge_mode",
    ]
    duplicate_keys = int(current.duplicated(subset=key_columns).sum()) if not current.empty else 0
    observed_keys = {
        (
            str(row.benchmark),
            str(row.condition_id),
            int(row.seed),
            str(row.derived_graph_hash),
            str(row.feature_sha256),
            str(row.edge_mode),
        )
        for row in current.itertuples(index=False)
    }
    finite_metrics = bool(
        not current.empty
        and np.isfinite(current[["ari", "ami"]].to_numpy(dtype=float)).all()
    )
    positive_test_coverage = bool(
        not current.empty
        and (current["unseen_test_cells"].to_numpy(dtype=int) > 0).all()
    )
    expected = len(expected_keys)
    complete = (
        duplicate_keys == 0
        and observed_keys == expected_keys
        and len(current) == expected
        and finite_metrics
        and positive_test_coverage
    )
    summary = {
        "protocol": protocol,
        "protocol_hash": protocol_hash,
        "expected_rows": expected,
        "completed_rows": int(len(current)),
        "duplicate_keys": duplicate_keys,
        "missing_keys": int(len(expected_keys - observed_keys)),
        "unexpected_keys": int(len(observed_keys - expected_keys)),
        "finite_metrics": finite_metrics,
        "positive_test_coverage": positive_test_coverage,
        "complete": complete,
        "device": str(device),
        "timing_formal": False,
    }
    _atomic_json(summary, result_dir / "summary.json")
    return summary


def _supervised_task_policy(
    benchmark: str, task: str, learning_rate: float
) -> tuple[str, str, float]:
    if task == "cell_type":
        return "cross_entropy", "accuracy", float(learning_rate)
    if benchmark == "graph2":
        return "cross_entropy", "accuracy", 0.005
    return "balanced_cross_entropy", "macro_f1", 0.005


def evaluate_supervised(args: argparse.Namespace) -> dict[str, Any]:
    build_payload = _validated_build_payload(args)
    build_stress_seed = int(build_payload["protocol"]["stress_seed"])
    conditions = _select_conditions(args)
    protocol, protocol_hash = _evaluation_protocol(
        args, "supervised", build_payload["protocol_hash"]
    )
    result_dir = args.output_root / "results" / "supervised"
    raw_path = result_dir / "raw_metrics.csv"
    raw = _resume_results(raw_path, protocol_hash, args.rerun)
    current = (
        raw.loc[
            raw.get("protocol_hash", pd.Series(dtype=str))
            .astype(str)
            .eq(protocol_hash)
        ]
        if not raw.empty
        else raw
    )
    completed = set(
        zip(
            current.get("benchmark", []),
            current.get("condition_id", []),
            current.get("task", []),
            current.get("seed", []),
            current.get("derived_graph_hash", []),
            current.get("feature_sha256", []),
            current.get("edge_mode", []),
        )
    )
    expected_keys: set[tuple[str, str, str, int, str, str, str]] = set()
    feature_audit_rows: list[dict[str, Any]] = []
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    for benchmark in args.benchmarks:
        canonical = FrozenTransportGraph.load(
            _canonical_path(args.canonical_root, benchmark),
            verify_hashes=args.verify_canonical,
        )
        train, validation, test = fixed_paper_indices(canonical.nodes)
        for spec in [row for row in conditions if row["benchmark"] == benchmark]:
            artifact, manifest = _artifact_for_variant(
                args, canonical, spec, build_payload["protocol_hash"]
            )
            feature_array, feature_audit = transform_features(
                canonical, spec, build_stress_seed
            )
            stored_feature_audit = manifest.get("feature_audit")
            if stored_feature_audit is not None and stored_feature_audit != feature_audit:
                raise ValueError(
                    f"Feature audit mismatch for {benchmark}/{spec['condition_id']}"
                )
            feature_hash = str(feature_audit["feature_sha256"])
            edge_mode = str(spec["edge_mode"])
            for task in args.supervised_tasks:
                expected_keys.update(
                    (
                        benchmark,
                        str(spec["condition_id"]),
                        str(task),
                        int(seed),
                        str(manifest["derived_graph_hash"]),
                        feature_hash,
                        edge_mode,
                    )
                    for seed in args.seeds
                )
            feature_audit_rows.append(
                {
                    "protocol_hash": protocol_hash,
                    "benchmark": benchmark,
                    "condition_id": spec["condition_id"],
                    "derived_graph_hash": manifest["derived_graph_hash"],
                    **feature_audit,
                }
            )
            missing = [
                (str(task), int(seed))
                for task in args.supervised_tasks
                for seed in args.seeds
                if (
                    benchmark,
                    spec["condition_id"],
                    task,
                    seed,
                    manifest["derived_graph_hash"],
                    feature_hash,
                    edge_mode,
                )
                not in completed
            ]
            if args.dry_run:
                print(
                    f"[supervised] {benchmark}/{spec['condition_id']}: "
                    f"planned={len(missing)}",
                    flush=True,
                )
                continue
            if not missing:
                print(
                    f"[supervised] {benchmark}/{spec['condition_id']}: complete",
                    flush=True,
                )
                del feature_array
                continue
            features = torch.as_tensor(
                feature_array, dtype=torch.float32, device=device
            )
            graph = _graph_inputs(
                artifact,
                "dogma",
                device,
                edge_mode=edge_mode,
            )
            values: list[float] = []
            for task, seed in missing:
                labels = canonical.nodes[task].astype(str).to_numpy()
                split = SplitDefinition(
                    seed=int(seed),
                    train_indices=train,
                    validation_indices=validation,
                    test_indices=test,
                    protocol="paper_stratified_50_20_30_fixed_across_model_seeds",
                )
                loss_name, selection_metric, task_lr = _supervised_task_policy(
                    benchmark, task, args.learning_rate
                )
                metrics = _fit_supervised(
                    features,
                    graph,
                    labels,
                    split,
                    int(seed),
                    int(args.epochs),
                    model_type=args.model_type,
                    loss_name=loss_name,
                    selection_metric=selection_metric,
                    learning_rate=task_lr,
                    patience=int(args.patience),
                )
                row = {
                    "protocol_hash": protocol_hash,
                    "benchmark": benchmark,
                    "condition_id": spec["condition_id"],
                    "track": spec["track"],
                    "target": spec["target"],
                    "mode": spec["mode"],
                    "level": spec["level"],
                    "feature_view": spec["feature_view"],
                    "edge_mode": spec["edge_mode"],
                    "task": task,
                    "seed": int(seed),
                    "derived_graph_hash": manifest["derived_graph_hash"],
                    "feature_sha256": feature_hash,
                    "loss_name": loss_name,
                    "selection_metric": selection_metric,
                    "learning_rate": task_lr,
                    "measurement_source": "current_run",
                    "timing_formal": False,
                    **metrics,
                }
                raw = pd.concat((raw, pd.DataFrame([row])), ignore_index=True)
                _atomic_csv(raw, raw_path)
                completed.add(
                    (
                        benchmark,
                        spec["condition_id"],
                        task,
                        seed,
                        manifest["derived_graph_hash"],
                        feature_hash,
                        edge_mode,
                    )
                )
                values.append(float(metrics["accuracy"]))
            print(
                f"[supervised] {benchmark}/{spec['condition_id']}: "
                f"new={len(missing)} mean_accuracy={np.mean(values):.4f}",
                flush=True,
            )
            del features, graph
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if feature_audit_rows:
        feature_audit_path = result_dir / "feature_audit.csv"
        existing = (
            pd.read_csv(feature_audit_path)
            if feature_audit_path.is_file()
            else pd.DataFrame()
        )
        if not existing.empty:
            existing = existing.loc[
                existing["protocol_hash"].astype(str).ne(protocol_hash)
            ]
        feature_audit_frame = pd.DataFrame(feature_audit_rows).drop_duplicates(
            subset=["protocol_hash", "benchmark", "condition_id"], keep="last"
        )
        _atomic_csv(
            pd.concat((existing, feature_audit_frame), ignore_index=True),
            feature_audit_path,
        )
    current = (
        raw.loc[raw["protocol_hash"].astype(str).eq(protocol_hash)]
        if not raw.empty
        else raw
    )
    key_columns = [
        "benchmark",
        "condition_id",
        "task",
        "seed",
        "derived_graph_hash",
        "feature_sha256",
        "edge_mode",
    ]
    duplicate_keys = (
        int(current.duplicated(subset=key_columns).sum())
        if not current.empty
        else 0
    )
    observed_keys = {
        (
            str(row.benchmark),
            str(row.condition_id),
            str(row.task),
            int(row.seed),
            str(row.derived_graph_hash),
            str(row.feature_sha256),
            str(row.edge_mode),
        )
        for row in current.itertuples(index=False)
    }
    finite_metrics = bool(
        not current.empty
        and np.isfinite(
            current[["accuracy", "macro_f1"]].to_numpy(dtype=float)
        ).all()
    )
    expected = len(expected_keys)
    complete = (
        duplicate_keys == 0
        and observed_keys == expected_keys
        and len(current) == expected
        and finite_metrics
    )
    summary = {
        "protocol": protocol,
        "protocol_hash": protocol_hash,
        "expected_rows": expected,
        "completed_rows": int(len(current)),
        "duplicate_keys": duplicate_keys,
        "missing_keys": int(len(expected_keys - observed_keys)),
        "unexpected_keys": int(len(observed_keys - expected_keys)),
        "finite_metrics": finite_metrics,
        "complete": complete,
        "device": str(device),
    }
    _atomic_json(summary, result_dir / "summary.json")
    return summary


def _bootstrap_ci(values: Iterable[float], seed: int = 42) -> dict[str, float | int]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"n": 0, "mean": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan")}
    rng = np.random.default_rng(seed)
    draws = rng.choice(array, size=(100_000, len(array)), replace=True).mean(axis=1)
    return {
        "n": int(len(array)),
        "mean": float(array.mean()),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
    }


def _paired_summary(raw: pd.DataFrame) -> pd.DataFrame:
    baseline = raw.loc[raw["condition_id"].eq("full"), ["benchmark", "seed", "ari", "ami"]].rename(
        columns={"ari": "baseline_ari", "ami": "baseline_ami"}
    )
    paired = raw.merge(baseline, on=["benchmark", "seed"], how="left", validate="many_to_one")
    paired["delta_ari"] = paired["ari"] - paired["baseline_ari"]
    paired["delta_ami"] = paired["ami"] - paired["baseline_ami"]
    paired["ari_retention"] = np.divide(
        paired["ari"],
        paired["baseline_ari"],
        out=np.full(len(paired), np.nan, dtype=float),
        where=np.abs(paired["baseline_ari"].to_numpy(dtype=float)) > 1e-12,
    )
    rows: list[dict[str, Any]] = []
    keys = ["benchmark", "condition_id", "track", "target", "mode", "level", "feature_view", "edge_mode"]
    for key, group in paired.groupby(keys, sort=True, dropna=False):
        row = dict(zip(keys, key))
        for metric in ("ari", "ami", "delta_ari", "delta_ami", "ari_retention"):
            stats = _bootstrap_ci(group[metric])
            row[f"{metric}_mean"] = stats["mean"]
            row[f"{metric}_ci95_low"] = stats["ci95_low"]
            row[f"{metric}_ci95_high"] = stats["ci95_high"]
        row["seeds"] = int(group["seed"].nunique())
        row["wins_vs_full"] = int((group["delta_ari"] > 0).sum())
        row["losses_vs_full"] = int((group["delta_ari"] < 0).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def _format_ci(row: Mapping[str, Any], prefix: str, digits: int = 4) -> str:
    return (
        f"{float(row[f'{prefix}_mean']):.{digits}f} "
        f"[{float(row[f'{prefix}_ci95_low']):.{digits}f}, "
        f"{float(row[f'{prefix}_ci95_high']):.{digits}f}]"
    )


def _report_table(frame: pd.DataFrame, columns: Sequence[str]) -> list[str]:
    if frame.empty:
        return ["No completed rows."]
    headers = list(columns)
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for record in frame.to_dict(orient="records"):
        values: list[str] = []
        for column in columns:
            if column == "ARI [95% CI]":
                values.append(_format_ci(record, "ari"))
            elif column == "Delta ARI [95% CI]":
                values.append(_format_ci(record, "delta_ari"))
            elif column == "Retention [95% CI]":
                values.append(_format_ci(record, "ari_retention", digits=3))
            else:
                values.append(str(record.get(column, record.get(column.lower().replace(" ", "_"), ""))))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    build_payload = _validated_build_payload(args)
    zero_summary_path = args.output_root / "results" / "zero_shot" / "summary.json"
    clustering_summary_path = args.output_root / "results" / "clustering" / "summary.json"
    supervised_summary_path = args.output_root / "results" / "supervised" / "summary.json"
    zero_meta = json.loads(zero_summary_path.read_text(encoding="utf-8"))
    clustering_meta = json.loads(clustering_summary_path.read_text(encoding="utf-8"))
    supervised_meta = json.loads(
        supervised_summary_path.read_text(encoding="utf-8")
    )
    if (
        not zero_meta.get("complete")
        or not clustering_meta.get("complete")
        or not supervised_meta.get("complete")
    ):
        raise ValueError("Refusing to report an incomplete evaluation matrix")
    if (
        zero_meta["protocol"]["build_protocol_hash"]
        != build_payload["protocol_hash"]
        or clustering_meta["protocol"]["build_protocol_hash"]
        != build_payload["protocol_hash"]
        or supervised_meta["protocol"]["build_protocol_hash"]
        != build_payload["protocol_hash"]
    ):
        raise ValueError("Evaluation summaries do not belong to the active build protocol")
    zero_raw = pd.read_csv(args.output_root / "results" / "zero_shot" / "raw_metrics.csv")
    zero_raw = zero_raw.loc[zero_raw["protocol_hash"].astype(str).eq(zero_meta["protocol_hash"])].copy()
    expected_baselines = {
        (benchmark, int(seed))
        for benchmark in args.benchmarks
        for seed in args.seeds
    }
    observed_baselines = {
        (str(row.benchmark), int(row.seed))
        for row in zero_raw.loc[zero_raw["condition_id"].eq("full")].itertuples(
            index=False
        )
    }
    if observed_baselines != expected_baselines:
        raise ValueError("Zero-shot report lacks an exact full baseline for every graph/seed")
    clustering_raw = pd.read_csv(args.output_root / "results" / "clustering" / "raw_metrics.csv")
    clustering_raw = clustering_raw.loc[
        clustering_raw["protocol_hash"].astype(str).eq(clustering_meta["protocol_hash"])
    ].copy()
    paired = _paired_summary(zero_raw)
    result_dir = args.output_root / "results"
    _atomic_csv(paired, result_dir / "paired_summary.csv")

    clustering_base = clustering_raw.loc[
        clustering_raw["condition_id"].eq("full"), ["benchmark", "seed", "ari"]
    ].rename(columns={"ari": "baseline_ari"})
    clustering_paired = clustering_raw.merge(
        clustering_base, on=["benchmark", "seed"], how="left", validate="many_to_one"
    )
    clustering_paired["delta_ari"] = clustering_paired["ari"] - clustering_paired["baseline_ari"]
    clustering_rows: list[dict[str, Any]] = []
    for key, group in clustering_paired.groupby(["benchmark", "condition_id"], sort=True):
        ari = _bootstrap_ci(group["ari"])
        delta = _bootstrap_ci(group["delta_ari"])
        clustering_rows.append(
            {
                "benchmark": key[0],
                "condition_id": key[1],
                "ari_mean": ari["mean"],
                "ari_ci95_low": ari["ci95_low"],
                "ari_ci95_high": ari["ci95_high"],
                "delta_ari_mean": delta["mean"],
                "delta_ari_ci95_low": delta["ci95_low"],
                "delta_ari_ci95_high": delta["ci95_high"],
            }
        )
    clustering_frame = pd.DataFrame(clustering_rows)
    _atomic_csv(clustering_frame, result_dir / "clustering_paired_summary.csv")

    supervised_raw = pd.read_csv(
        args.output_root / "results" / "supervised" / "raw_metrics.csv"
    )
    supervised_raw = supervised_raw.loc[
        supervised_raw["protocol_hash"]
        .astype(str)
        .eq(supervised_meta["protocol_hash"])
    ].copy()
    supervised_base = supervised_raw.loc[
        supervised_raw["condition_id"].eq("full"),
        ["benchmark", "task", "seed", "accuracy", "macro_f1"],
    ].rename(
        columns={
            "accuracy": "baseline_accuracy",
            "macro_f1": "baseline_macro_f1",
        }
    )
    supervised_paired = supervised_raw.merge(
        supervised_base,
        on=["benchmark", "task", "seed"],
        how="left",
        validate="many_to_one",
    )
    supervised_paired["delta_accuracy"] = (
        supervised_paired["accuracy"]
        - supervised_paired["baseline_accuracy"]
    )
    supervised_paired["delta_macro_f1"] = (
        supervised_paired["macro_f1"]
        - supervised_paired["baseline_macro_f1"]
    )
    supervised_rows: list[dict[str, Any]] = []
    for key, group in supervised_paired.groupby(
        ["benchmark", "condition_id", "task"], sort=True
    ):
        accuracy = _bootstrap_ci(group["accuracy"])
        delta_accuracy = _bootstrap_ci(group["delta_accuracy"])
        macro_f1 = _bootstrap_ci(group["macro_f1"])
        delta_macro_f1 = _bootstrap_ci(group["delta_macro_f1"])
        supervised_rows.append(
            {
                "benchmark": key[0],
                "condition_id": key[1],
                "task": key[2],
                "accuracy_mean": accuracy["mean"],
                "accuracy_ci95_low": accuracy["ci95_low"],
                "accuracy_ci95_high": accuracy["ci95_high"],
                "delta_accuracy_mean": delta_accuracy["mean"],
                "delta_accuracy_ci95_low": delta_accuracy["ci95_low"],
                "delta_accuracy_ci95_high": delta_accuracy["ci95_high"],
                "macro_f1_mean": macro_f1["mean"],
                "macro_f1_ci95_low": macro_f1["ci95_low"],
                "macro_f1_ci95_high": macro_f1["ci95_high"],
                "delta_macro_f1_mean": delta_macro_f1["mean"],
                "delta_macro_f1_ci95_low": delta_macro_f1["ci95_low"],
                "delta_macro_f1_ci95_high": delta_macro_f1["ci95_high"],
            }
        )
    supervised_frame = pd.DataFrame(supervised_rows)
    _atomic_csv(
        supervised_frame, result_dir / "supervised_paired_summary.csv"
    )

    lines = [
        "# DOGMA comprehensive ablation and active-prior robustness",
        "",
        "All zero-shot values are current-run paired results on the fixed paper train/validation/test split. Training uses seen classes only and evaluates paper-test unseen classes. Confidence intervals are paired seed bootstraps. Shared-GPU elapsed time is recorded for operations only and is not a formal efficiency measurement.",
        f"All robustness curves condition on one deterministic perturbation mask (seed {build_payload['protocol']['stress_seed']}); their intervals cover model seeds, not perturbation-mask uncertainty.",
        "",
        f"Zero-shot completion: {zero_meta['completed_rows']}/{zero_meta['expected_rows']}. Clustering completion: {clustering_meta['completed_rows']}/{clustering_meta['expected_rows']}. Supervised completion: {supervised_meta['completed_rows']}/{supervised_meta['expected_rows']}.",
        "",
        "## Component and mechanism ablations",
        "",
    ]
    ablations = paired.loc[paired["track"].isin(["baseline", "evidence", "system_adapter", "mechanism", "feature", "edge_policy"])].copy()
    ablations = ablations.rename(columns={"benchmark": "Benchmark", "condition_id": "Condition", "track": "Track"})
    lines.extend(_report_table(ablations, ["Benchmark", "Track", "Condition", "ARI [95% CI]", "Delta ARI [95% CI]"]))
    robustness_tracks = {"prior_robustness", "evidence_robustness"}
    lines.extend(["", "## Evidence and prior missingness", ""])
    missing = paired.loc[paired["track"].isin(robustness_tracks) & (paired["mode"] == "missing")].copy()
    missing["Severity"] = (100 * missing["level"]).round().astype(int).astype(str) + "%"
    missing = missing.rename(columns={"benchmark": "Benchmark", "target": "Prior"})
    lines.extend(_report_table(missing, ["Benchmark", "Prior", "Severity", "ARI [95% CI]", "Delta ARI [95% CI]", "Retention [95% CI]"]))
    lines.extend(["", "## Evidence and prior permutation/reversal", ""])
    corrupted = paired.loc[
        paired["track"].isin(robustness_tracks)
        & paired["mode"].isin(["permutation", "reverse"])
    ].copy()
    corrupted["Severity"] = (100 * corrupted["level"]).round().astype(int).astype(str) + "%"
    corrupted = corrupted.rename(columns={"benchmark": "Benchmark", "target": "Prior", "mode": "Mode"})
    lines.extend(_report_table(corrupted, ["Benchmark", "Prior", "Mode", "Severity", "ARI [95% CI]", "Delta ARI [95% CI]"]))
    lines.extend(["", "## Evidence/prior-strength sensitivity", ""])
    scaled = paired.loc[paired["track"].isin(robustness_tracks) & (paired["mode"] == "scale")].copy()
    scaled["Scale"] = scaled["level"].map(lambda value: f"{float(value):g}x")
    scaled = scaled.rename(columns={"benchmark": "Benchmark", "target": "Prior"})
    lines.extend(_report_table(scaled, ["Benchmark", "Prior", "Scale", "ARI [95% CI]", "Delta ARI [95% CI]"]))

    historical_path = args.canonical_root / "results" / "robustness" / "summary.json"
    historical: dict[str, Any] | None = None
    if historical_path.is_file():
        historical = json.loads(historical_path.read_text(encoding="utf-8"))
        lines.extend(
            [
                "",
                "## Separate topology-changing ontology reference",
                "",
                "The canonical Figure 4 ontology dropout rebuilds candidate support before posterior inference. It is a separate topology-changing experiment and is not pooled with the fixed-support prior stresses above.",
                "",
                "| Benchmark | Ontology dropout | ARI | Paired retention |",
                "|---|---:|---:|---:|",
            ]
        )
        for row in historical["results"]["rows"]:
            lines.append(
                f"| {row['benchmark']} | {100 * float(row['dropout']):.0f}% | "
                f"{row['ari']['mean']:.4f} | {100 * row['paired_retention']['mean']:.1f}% |"
            )
    lines.extend(
        [
            "",
            "## Supervised endpoint results",
            "",
            "Cell-type, development-stage, sex, and tissue results are stored in supervised_paired_summary.csv. Accuracy and macro-F1 deltas are paired to the exact full baseline by graph, task, and model seed.",
            "",
            "## Interpretation boundaries",
            "",
            "The fixed-support evidence and prior tracks estimate conditional sensitivity given the declared support and fixed relation types; they do not estimate candidate-generator removal. In frozen-retained mode, the support is specifically the canonical retained edge set, so previously pruned candidates cannot enter after a stress. Canonical reliability parameters are held fixed while the posterior is resampled, so permutation stress measures sensitivity to wrong evidence rather than reliability recovery. The system-adapter track requires rebuilt support and is reported separately. Evolution uses a curated global divergence-time table attached to shared-gene cross-species candidates; no orthology or gene tree is available. Weak pseudotime is expression-derived and does not establish physical-time transport. GO200 is a node-feature prior and does not alter DOGMA candidate topology.",
            "",
        ]
    )
    report_path = result_dir / "REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    summary = {
        "complete": bool(
            zero_meta["complete"]
            and clustering_meta["complete"]
            and supervised_meta["complete"]
        ),
        "zero_shot": zero_meta,
        "clustering": clustering_meta,
        "supervised": supervised_meta,
        "conditions_summarized": int(len(paired)),
        "historical_topology_ontology_reference": (
            {
                "path": str(historical_path.resolve()),
                "protocol_hash": historical["protocol_hash"],
                "complete": historical["complete"],
            }
            if historical is not None
            else None
        ),
        "report": str(report_path.resolve()),
    }
    _atomic_json(summary, result_dir / "summary.json")
    return summary


def matrix_summary(args: argparse.Namespace) -> dict[str, Any]:
    rows = _select_conditions(args)
    frame = pd.DataFrame(rows)
    summary = {
        "selected_conditions": int(len(frame)),
        "by_benchmark": frame.groupby("benchmark").size().astype(int).to_dict(),
        "by_track": frame.groupby("track").size().astype(int).to_dict(),
        "zero_shot_fits": int(len(frame) * len(args.seeds)),
        "clustering_conditions": int(frame["affects_graph"].sum()),
        "clustering_fits": int(frame["affects_graph"].sum() * len(args.clustering_seeds)),
        "supervised_tasks": list(args.supervised_tasks),
        "supervised_fits": int(
            len(frame) * len(args.seeds) * len(args.supervised_tasks)
        ),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return summary


def main() -> None:
    args = parse_args()
    args.output_root = args.output_root.resolve()
    args.canonical_root = args.canonical_root.resolve()
    os.environ.setdefault("OMP_NUM_THREADS", str(args.cpu_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(args.cpu_threads))
    if args.command == "matrix":
        matrix_summary(args)
        return
    if args.command in {"build", "all"}:
        build_variants(args)
    if args.command in {"evaluate-clustering", "all"}:
        evaluate_clustering(args)
    if args.command in {"evaluate-zero-shot", "all"}:
        evaluate_zero_shot(args)
    if args.command in {"evaluate-supervised", "all"}:
        evaluate_supervised(args)
    if args.command in {"report", "all"}:
        build_report(args)


if __name__ == "__main__":
    main()
