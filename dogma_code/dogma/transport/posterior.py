from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from dogma.config import PipelineConfig
from dogma.data.registry import BenchmarkData
from dogma.evidence.base import CandidateEdge
from dogma.reliability.calibration import (
    evidence_diagnostics,
    evidence_fusion_contribution,
)
from dogma.reliability.conflict import evidence_conflicts
from dogma.utils import canonical_json, semantic_hash


@dataclass
class PosteriorResult:
    """Tabular posterior outputs and aggregate inference diagnostics."""

    edges: pd.DataFrame
    evidence: pd.DataFrame
    posterior_parameters: pd.DataFrame
    diagnostics: dict[str, object]


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    values = np.exp(shifted)
    return values / np.maximum(values.sum(axis=axis, keepdims=True), 1e-12)


def _evidence_family(evidence_type: str) -> str:
    """Group correlated expression-derived channels into one evidence family."""

    if evidence_type in {
        "expression_mnn",
        "cross_species_expression",
        "cross_tissue_expression",
        "weak_pseudotime",
        "ontology_soft_compatibility",
    }:
        return "expression_derived"
    return evidence_type


def _combine_contributions(
    contributions: list[tuple[str, float | np.ndarray]],
    family_mode: str,
) -> float | np.ndarray:
    """Combine evidence independently or select the strongest family member."""

    if not contributions:
        return 0.0
    if family_mode == "independent":
        return sum((value for _, value in contributions), start=np.zeros_like(contributions[0][1]))
    if family_mode != "family_max":
        raise ValueError(f"Unsupported evidence family mode: {family_mode}")
    by_family: dict[str, list[float | np.ndarray]] = defaultdict(list)
    for family, value in contributions:
        by_family[family].append(value)
    selected: list[float | np.ndarray] = []
    for values in by_family.values():
        stacked = np.stack([np.asarray(value) for value in values], axis=0)
        indices = np.abs(stacked).argmax(axis=0, keepdims=True)
        selected.append(np.take_along_axis(stacked, indices, axis=0).squeeze(axis=0))
    return sum(selected, start=np.zeros_like(selected[0]))


def _deterministic_edge_logit(
    edge: CandidateEdge,
    config: PipelineConfig,
    excluded_evidence_type: str | None = None,
) -> float:
    """Compute an edge logit from posterior-mean reliabilities."""

    contributions: list[tuple[str, float]] = []
    for record in edge.evidence:
        if record.evidence_type == excluded_evidence_type:
            continue
        contributions.append(
            (
                _evidence_family(record.evidence_type),
                float(
                    evidence_fusion_contribution(
                        record,
                        record.reliability_mean,
                        config.posterior_fusion_mode,
                    )
                ),
            )
        )
    return float(
        _combine_contributions(contributions, config.posterior_evidence_family_mode)
    )


def _sample_row(
    edges: list[CandidateEdge],
    config: PipelineConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample reliability uncertainty and normalize one source-node row."""

    raw_logits = np.zeros((config.posterior_samples, len(edges)), dtype=np.float64)
    deterministic_logits = np.zeros(len(edges), dtype=np.float64)
    for edge_index, edge in enumerate(edges):
        sampled_contributions: list[tuple[str, np.ndarray]] = []
        for record in edge.evidence:
            reliability = rng.beta(
                record.reliability_alpha,
                record.reliability_beta,
                size=config.posterior_samples,
            )
            sampled_contributions.append(
                (
                    _evidence_family(record.evidence_type),
                    np.asarray(
                        evidence_fusion_contribution(
                            record,
                            reliability,
                            config.posterior_fusion_mode,
                        ),
                        dtype=np.float64,
                    ),
                )
            )
        raw_logits[:, edge_index] = _combine_contributions(
            sampled_contributions,
            config.posterior_evidence_family_mode,
        )
        deterministic_logits[edge_index] = _deterministic_edge_logit(edge, config)
    # Each Monte Carlo draw becomes a row-stochastic transition distribution.
    samples = _softmax(raw_logits / config.posterior_temperature, axis=1)
    deterministic = _softmax(
        deterministic_logits / config.posterior_temperature, axis=0
    )
    if config.posterior_fusion_mode == "signed_logit":
        # Signed fusion also models absolute edge existence against a null logit.
        scaled_difference = np.clip(
            (raw_logits - config.posterior_null_logit) / config.posterior_temperature,
            -40.0,
            40.0,
        )
        edge_existence = 1.0 / (1.0 + np.exp(-scaled_difference))
        row_null_logit = config.posterior_null_logit + np.log(max(len(edges), 1))
        null_column = np.full(
            (config.posterior_samples, 1),
            row_null_logit / config.posterior_temperature,
            dtype=np.float64,
        )
        joint = _softmax(
            np.concatenate((raw_logits / config.posterior_temperature, null_column), axis=1),
            axis=1,
        )
        null_probability = joint[:, -1]
    else:
        edge_existence = np.full_like(raw_logits, np.nan)
        null_probability = np.zeros(config.posterior_samples, dtype=np.float64)
    return samples, deterministic, edge_existence, null_probability, deterministic_logits


def _keep_posterior_mass(
    samples: np.ndarray,
    config: PipelineConfig,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Keep the smallest high-probability edge set covering the target mass."""

    means = samples.mean(axis=0)
    order = np.argsort(-means, kind="stable")
    cumulative = np.cumsum(means[order])
    required = int(np.searchsorted(cumulative, config.posterior_mass_keep, side="left") + 1)
    required = min(len(order), max(config.min_edges_per_source, required))
    keep = np.sort(order[:required])
    lost_mass = float(1.0 - means[keep].sum())
    retained = samples[:, keep]
    retained /= np.maximum(retained.sum(axis=1, keepdims=True), 1e-12)
    return keep, retained, max(0.0, lost_mass)


def _leave_one_evidence_probabilities(
    edges: list[CandidateEdge],
    config: PipelineConfig,
) -> dict[str, np.ndarray]:
    """Recompute deterministic probabilities with each evidence type omitted."""

    evidence_types = sorted(
        {record.evidence_type for edge in edges for record in edge.evidence}
    )
    result: dict[str, np.ndarray] = {}
    for evidence_type in evidence_types:
        logits = np.zeros(len(edges), dtype=np.float64)
        for edge_index, edge in enumerate(edges):
            logits[edge_index] = _deterministic_edge_logit(
                edge,
                config,
                excluded_evidence_type=evidence_type,
            )
        result[evidence_type] = _softmax(
            logits / config.posterior_temperature, axis=0
        )
    return result


def infer_transport_posterior(
    data: BenchmarkData,
    candidates: dict[tuple[int, int, str], CandidateEdge],
    config: PipelineConfig,
) -> PosteriorResult:
    """Infer sparse transition posteriors and per-evidence diagnostics."""

    # Posterior rows are independent distributions keyed by source node.
    by_source: dict[int, list[CandidateEdge]] = defaultdict(list)
    for edge in candidates.values():
        by_source[edge.src].append(edge)
    missing_sources = sorted(set(range(data.n_nodes)).difference(by_source))
    if missing_sources:
        # A complete transport operator requires at least one candidate per row.
        raise ValueError(f"Candidate support has {len(missing_sources)} source nodes without edges")

    condition_counts = data.nodes["condition"].value_counts().to_dict()
    rng = np.random.default_rng(config.seed)
    edge_rows: list[dict[str, object]] = []
    evidence_rows: list[dict[str, object]] = []
    parameter_rows: list[dict[str, object]] = []
    lost_masses: list[float] = []
    source_no_edge_probabilities: list[float] = []
    pre_edge_count = len(candidates)

    for src in sorted(by_source):
        row_edges = sorted(
            by_source[src], key=lambda edge: (edge.dst, edge.relation_type, edge.condition)
        )
        (
            samples,
            deterministic,
            edge_existence_samples,
            null_probability_samples,
            deterministic_logits,
        ) = _sample_row(row_edges, config, rng)
        # Sparsify by posterior mass, then renormalize the retained transitions.
        keep, retained_samples, lost_mass = _keep_posterior_mass(samples, config)
        lost_masses.append(lost_mass)
        source_no_edge_probability = float(null_probability_samples.mean())
        source_no_edge_probabilities.append(source_no_edge_probability)
        retained_edges = [row_edges[index] for index in keep]
        retained_existence_samples = edge_existence_samples[:, keep]
        retained_logits = deterministic_logits[keep]
        leave_one = _leave_one_evidence_probabilities(retained_edges, config)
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
            diagnostics = [
                evidence_diagnostics(record, config.posterior_fusion_mode)
                for record in edge.evidence
            ]
            conflict_score, conflicts = evidence_conflicts(edge.evidence)
            outliers = [item["outlier_probability"] for item in diagnostics]
            if config.posterior_fusion_mode == "signed_logit":
                existence_probability = float(
                    retained_existence_samples[:, local_index].mean()
                )
            else:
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
            for record, record_diagnostics in zip(edge.evidence, diagnostics):
                loo = leave_one[record.evidence_type]
                evidence_rows.append(
                    {
                        "edge_id": edge_id,
                        "evidence_type": record.evidence_type,
                        "evidence_family": _evidence_family(record.evidence_type),
                        "fusion_mode": config.posterior_fusion_mode,
                        "raw_score": record.raw_score,
                        "normalized_score": record.normalized_score,
                        **record_diagnostics,
                        "time_scale": record.time_scale,
                        "source_asset": record.source_asset,
                        "source_asset_version": "local_snapshot_2026-07-24",
                        "visibility_reason": record.visibility_reason,
                        "conflicts_with": ",".join(conflicts[record.evidence_type]),
                        "was_used_for_training": record.was_used_for_training,
                        "posterior_delta_without_evidence": float(
                            means[local_index] - loo[local_index]
                        ),
                        "metadata_json": canonical_json(record.metadata),
                    }
                )
                parameter_rows.append(
                    {
                        "edge_id": edge_id,
                        "evidence_type": record.evidence_type,
                        "reliability_alpha": record.reliability_alpha,
                        "reliability_beta": record.reliability_beta,
                    }
                )

    # Stable ordering makes frozen tables reproducible across runs.
    edges = pd.DataFrame(edge_rows).sort_values(["src", "dst"]).reset_index(drop=True)
    evidence = pd.DataFrame(evidence_rows).sort_values(
        ["edge_id", "evidence_type"]
    ).reset_index(drop=True)
    parameters = pd.DataFrame(parameter_rows).sort_values(
        ["edge_id", "evidence_type"]
    ).reset_index(drop=True)
    row_sums = edges.groupby("src")["transition_prob_mean"].sum()
    maximum_error = float(np.max(np.abs(row_sums.to_numpy() - 1.0)))
    return PosteriorResult(
        edges=edges,
        evidence=evidence,
        posterior_parameters=parameters,
        diagnostics={
            "candidate_edges_before_sparsification": pre_edge_count,
            "posterior_edges": len(edges),
            "mean_pruned_mass_before_renormalization": float(np.mean(lost_masses)),
            "max_pruned_mass_before_renormalization": float(np.max(lost_masses)),
            "maximum_transition_row_sum_error": maximum_error,
            "posterior_samples": config.posterior_samples,
            "fusion_mode": config.posterior_fusion_mode,
            "evidence_family_mode": config.posterior_evidence_family_mode,
            "posterior_null_logit": config.posterior_null_logit,
            "mean_source_no_edge_probability": float(
                np.mean(source_no_edge_probabilities)
            ),
            "growth_identifiability": "disabled_D0_relative_source_mass_only",
        },
    )
