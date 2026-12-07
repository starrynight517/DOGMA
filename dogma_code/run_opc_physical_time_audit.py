#!/usr/bin/env python3
"""Audit cross-sectional physical-age transport in the murine OPC dataset.

The experiment is deliberately independent of the DOGMA core.  Edge construction
uses only physical age, donor identity, and the source study's ``X_PCA``.  The
``final_identity`` annotation and a predeclared RNA marker panel are loaded only
after every edge set has been frozen and hashed; they are evaluation endpoints,
never graph inputs.

This is a cross-sectional population audit.  It cannot identify ancestor-
descendant relationships, longitudinal single-cell trajectories, growth, birth,
or death.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, normalize


SCRIPT_PATH = Path(__file__).resolve()
IDEA_ROOT = SCRIPT_PATH.parents[1]
WORKSPACE_ROOT = SCRIPT_PATH.parents[2]
DEFAULT_INPUT = WORKSPACE_ROOT / "data" / "datasets" / "graph1" / "Mus musculus.h5ad"
DEFAULT_OUTPUT = IDEA_ROOT / "runs" / "opc_physical_time_audit_20260726"

AGE_LABELS = ("P30", "P180", "P360", "P720")
NEW_AGE_TO_LABEL = {
    "1_P30": "P30",
    "2_P180": "P180",
    "3_P360": "P360",
    "4_P720": "P720",
}
DEVELOPMENT_TO_LABEL = {
    "4-week-old stage": "P30",
    "6-month-old stage": "P180",
    "12-month-old stage": "P360",
    "24-month-old stage": "P720",
}

# These markers are fixed biological readouts, not graph-construction features.
MARKER_PROGRAMS: dict[str, tuple[str, ...]] = {
    "opc_identity": ("Pdgfra", "Cspg4", "Olig1", "Olig2", "Sox10"),
    "cell_cycle": ("Mki67", "Top2a", "Ccnb1", "Cdk1"),
    "differentiation": ("Gpr17", "Tcf7l2", "Enpp6", "Bcas1", "Mbp", "Plp1"),
    "quiescence_response": ("Hes5", "Bmp4"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-h5ad", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--neighbors", type=int, default=10)
    parser.add_argument("--edges-per-source", type=int, default=5)
    parser.add_argument("--pc-block-size", type=int, default=10)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument(
        "--max-cells-per-donor",
        type=int,
        default=0,
        help="Label-free per-donor cap for smoke tests; 0 uses all cells.",
    )
    return parser.parse_args()


def json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def age_labels(obs: pd.DataFrame) -> np.ndarray:
    if "new_age" in obs:
        mapped = obs["new_age"].astype(str).map(NEW_AGE_TO_LABEL)
    else:
        mapped = obs["development_stage"].astype(str).map(DEVELOPMENT_TO_LABEL)
    if mapped.isna().any():
        missing = sorted(obs.loc[mapped.isna(), "development_stage"].astype(str).unique())
        raise ValueError(f"Unmapped physical-age metadata: {missing}")
    return mapped.to_numpy(dtype=object)


def label_free_subsample(
    donor: np.ndarray,
    max_cells_per_donor: int,
    seed: int,
) -> np.ndarray:
    indices = np.arange(len(donor), dtype=np.int64)
    if max_cells_per_donor <= 0:
        return indices
    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    for value in sorted(np.unique(donor).tolist()):
        local = indices[donor == value]
        if len(local) > max_cells_per_donor:
            local = np.sort(rng.choice(local, size=max_cells_per_donor, replace=False))
        selected.append(local)
    return np.sort(np.concatenate(selected)).astype(np.int64)


def pc_blocks(n_components: int, block_size: int) -> list[np.ndarray]:
    if block_size <= 0:
        raise ValueError("pc-block-size must be positive")
    blocks = [
        np.arange(start, min(start + block_size, n_components), dtype=np.int64)
        for start in range(0, n_components, block_size)
    ]
    if len(blocks) < 2:
        raise ValueError("At least two PC blocks are required for robust evidence scoring")
    return blocks


def _block_neighbors(
    features: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    block: np.ndarray,
    neighbors: int,
    n_jobs: int,
) -> pd.DataFrame:
    source_x = features[source][:, block]
    target_x = features[target][:, block]
    k_forward = min(neighbors, len(target))
    k_reverse = min(neighbors, len(source))
    if k_forward < 1 or k_reverse < 1:
        raise ValueError("An age group is empty")

    forward_model = NearestNeighbors(
        n_neighbors=k_forward,
        metric="euclidean",
        algorithm="auto",
        n_jobs=n_jobs,
    ).fit(target_x)
    distance, destination_local = forward_model.kneighbors(source_x)

    reverse_model = NearestNeighbors(
        n_neighbors=k_reverse,
        metric="euclidean",
        algorithm="auto",
        n_jobs=n_jobs,
    ).fit(source_x)
    _, source_local_from_target = reverse_model.kneighbors(target_x)

    source_local = np.repeat(np.arange(len(source), dtype=np.int64), k_forward)
    destination_local_flat = destination_local.reshape(-1).astype(np.int64)
    pair_keys = destination_local_flat * len(source) + source_local
    reverse_keys = (
        np.repeat(np.arange(len(target), dtype=np.int64), k_reverse) * len(source)
        + source_local_from_target.reshape(-1).astype(np.int64)
    )
    mutual = np.isin(pair_keys, reverse_keys, assume_unique=False)

    flat_distance = distance.reshape(-1)
    positive = flat_distance[flat_distance > 0]
    distance_scale = float(np.median(positive)) if positive.size else 1.0
    distance_evidence = np.exp(-flat_distance / max(distance_scale, 1e-8))
    ranks = np.tile(np.arange(k_forward, dtype=float), len(source))
    rank_evidence = 1.0 - ranks / max(float(k_forward), 1.0)
    return pd.DataFrame(
        {
            "src": source[source_local],
            "dst": target[destination_local_flat],
            "distance_evidence": distance_evidence.astype(np.float32),
            "rank_evidence": rank_evidence.astype(np.float32),
            "mutual": mutual.astype(np.int8),
        }
    )


def robust_edges_for_pair(
    features: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    blocks: list[np.ndarray],
    *,
    neighbors: int,
    edges_per_source: int,
    n_jobs: int,
    age_pair: str,
    scenario: str,
) -> pd.DataFrame:
    evidence = [
        _block_neighbors(features, source, target, block, neighbors, n_jobs)
        for block in blocks
    ]
    combined = pd.concat(evidence, ignore_index=True)
    aggregated = (
        combined.groupby(["src", "dst"], sort=False, observed=True)
        .agg(
            block_support=("distance_evidence", "size"),
            distance_evidence=("distance_evidence", "sum"),
            rank_evidence=("rank_evidence", "sum"),
            mutual_support=("mutual", "sum"),
        )
        .reset_index()
    )
    n_blocks = float(len(blocks))
    aggregated["block_fraction"] = aggregated["block_support"] / n_blocks
    aggregated["mutual_fraction"] = aggregated["mutual_support"] / n_blocks
    aggregated["distance_evidence"] /= n_blocks
    aggregated["rank_evidence"] /= n_blocks
    aggregated["confidence"] = (
        0.35 * aggregated["distance_evidence"]
        + 0.25 * aggregated["rank_evidence"]
        + 0.25 * aggregated["block_fraction"]
        + 0.15 * aggregated["mutual_fraction"]
    ).clip(0.0, 1.0)
    aggregated = aggregated.sort_values(
        ["src", "confidence", "block_support", "mutual_support", "dst"],
        ascending=[True, False, False, False, True],
    )
    selected = aggregated.groupby("src", sort=False, observed=True).head(edges_per_source)
    selected = selected.copy()
    selected["scenario"] = scenario
    selected["age_pair"] = age_pair
    return selected.reset_index(drop=True)


def single_space_knn_edges_for_pair(
    features: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    dimensions: np.ndarray,
    *,
    edges_per_source: int,
    n_jobs: int,
    age_pair: str,
    scenario: str,
) -> pd.DataFrame:
    """Forward KNN baseline with no PC-block or mutual-neighbor consensus."""

    resolved_k = min(edges_per_source, len(target))
    model = NearestNeighbors(
        n_neighbors=resolved_k,
        metric="euclidean",
        algorithm="auto",
        n_jobs=n_jobs,
    ).fit(features[target][:, dimensions])
    distance, destination_local = model.kneighbors(features[source][:, dimensions])
    flat_distance = distance.reshape(-1)
    positive = flat_distance[flat_distance > 0]
    distance_scale = float(np.median(positive)) if positive.size else 1.0
    distance_evidence = np.exp(-flat_distance / max(distance_scale, 1e-8))
    ranks = np.tile(np.arange(resolved_k, dtype=float), len(source))
    rank_evidence = 1.0 - ranks / max(float(resolved_k), 1.0)
    source_local = np.repeat(np.arange(len(source), dtype=np.int64), resolved_k)
    frame = pd.DataFrame(
        {
            "src": source[source_local],
            "dst": target[destination_local.reshape(-1).astype(np.int64)],
            "block_support": 1,
            "distance_evidence": distance_evidence.astype(np.float32),
            "rank_evidence": rank_evidence.astype(np.float32),
            "mutual_support": 0,
            "block_fraction": 1.0,
            "mutual_fraction": 0.0,
        }
    )
    frame["confidence"] = (
        0.70 * frame["distance_evidence"] + 0.30 * frame["rank_evidence"]
    ).clip(0.0, 1.0)
    frame["scenario"] = scenario
    frame["age_pair"] = age_pair
    return frame


def build_single_space_knn_edges(
    features: np.ndarray,
    grouping_age: np.ndarray,
    dimensions: np.ndarray,
    *,
    scenario: str,
    edges_per_source: int,
    n_jobs: int,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for early, late in zip(AGE_LABELS[:-1], AGE_LABELS[1:], strict=True):
        source = np.flatnonzero(grouping_age == early)
        target = np.flatnonzero(grouping_age == late)
        print(
            f"[{scenario}] {early}->{late}: source={len(source)} target={len(target)}",
            flush=True,
        )
        frames.append(
            single_space_knn_edges_for_pair(
                features,
                source,
                target,
                dimensions,
                edges_per_source=edges_per_source,
                n_jobs=n_jobs,
                age_pair=f"{early}->{late}",
                scenario=scenario,
            )
        )
    return pd.concat(frames, ignore_index=True)


def build_temporal_edges(
    features: np.ndarray,
    grouping_age: np.ndarray,
    blocks: list[np.ndarray],
    *,
    reverse: bool,
    scenario: str,
    neighbors: int,
    edges_per_source: int,
    n_jobs: int,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for early, late in zip(AGE_LABELS[:-1], AGE_LABELS[1:], strict=True):
        source_label, target_label = (late, early) if reverse else (early, late)
        source = np.flatnonzero(grouping_age == source_label)
        target = np.flatnonzero(grouping_age == target_label)
        print(
            f"[{scenario}] {source_label}->{target_label}: "
            f"source={len(source)} target={len(target)}",
            flush=True,
        )
        frames.append(
            robust_edges_for_pair(
                features,
                source,
                target,
                blocks,
                neighbors=neighbors,
                edges_per_source=edges_per_source,
                n_jobs=n_jobs,
                age_pair=f"{source_label}->{target_label}",
                scenario=scenario,
            )
        )
    return pd.concat(frames, ignore_index=True)


def donor_age_permutation(
    donor: np.ndarray,
    age: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    mapping = (
        pd.DataFrame({"donor": donor, "true_age": age})
        .drop_duplicates()
        .sort_values("donor")
        .reset_index(drop=True)
    )
    if mapping.groupby("donor")["true_age"].nunique().max() != 1:
        raise ValueError("A donor occurs at multiple physical ages")
    rng = np.random.default_rng(seed)
    original = mapping["true_age"].to_numpy(dtype=object)
    permuted = original.copy()
    for _ in range(10000):
        candidate = rng.permutation(original)
        if float(np.mean(candidate == original)) <= 0.10:
            permuted = candidate
            break
    if np.array_equal(permuted, original):
        raise RuntimeError("Could not construct a useful donor-level age permutation")
    mapping["permuted_age"] = permuted
    lookup = dict(zip(mapping["donor"], mapping["permuted_age"], strict=True))
    cell_age = np.asarray([lookup[value] for value in donor], dtype=object)
    return cell_age, mapping


def matched_random_edges(
    correct: pd.DataFrame,
    true_age: np.ndarray,
    *,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[pd.DataFrame] = []
    for age_pair, frame in correct.groupby("age_pair", sort=False, observed=True):
        target_label = str(age_pair).split("->", maxsplit=1)[1]
        target = np.flatnonzero(true_age == target_label)
        local = frame.copy().sort_values(["src", "dst"]).reset_index(drop=True)
        random_dst = np.empty(len(local), dtype=np.int64)
        for _, positions in local.groupby("src", sort=False).groups.items():
            positions_array = np.asarray(list(positions), dtype=np.int64)
            replace = len(positions_array) > len(target)
            random_dst[positions_array] = rng.choice(
                target, size=len(positions_array), replace=replace
            )
        local["dst"] = random_dst
        local["confidence"] = rng.permutation(local["confidence"].to_numpy())
        local["distance_evidence"] = 0.0
        local["rank_evidence"] = 0.0
        local["block_support"] = 0
        local["mutual_support"] = 0
        local["block_fraction"] = 0.0
        local["mutual_fraction"] = 0.0
        local["scenario"] = "random_matched"
        rows.append(local)
    return pd.concat(rows, ignore_index=True)


def edge_hash(edges: pd.DataFrame) -> str:
    columns = ["scenario", "age_pair", "src", "dst", "confidence"]
    ordered = edges[columns].sort_values(columns[:-1]).reset_index(drop=True)
    values = pd.util.hash_pandas_object(ordered, index=False).to_numpy(dtype=np.uint64)
    return hashlib.sha256(values.tobytes()).hexdigest()


def load_marker_endpoints(
    backed: ad.AnnData,
    selected: np.ndarray,
) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    if backed.raw is None:
        raise ValueError("Expected raw count matrix for marker endpoint evaluation")
    if "gene_short_name" not in backed.raw.var:
        raise ValueError("raw.var is missing gene_short_name")
    symbols = backed.raw.var["gene_short_name"].astype(str).to_numpy()
    requested = [gene for genes in MARKER_PROGRAMS.values() for gene in genes]
    positions: list[int] = []
    retained: list[str] = []
    missing: list[str] = []
    for gene in requested:
        matches = np.flatnonzero(symbols == gene)
        if len(matches) == 1:
            positions.append(int(matches[0]))
            retained.append(gene)
        else:
            missing.append(gene)
    if missing:
        raise ValueError(f"Missing or ambiguous marker genes: {missing}")

    matrix = backed.raw.X[selected][:, positions]
    if sparse.issparse(matrix):
        counts = matrix.toarray().astype(np.float32)
    else:
        counts = np.asarray(matrix, dtype=np.float32)
    totals = pd.to_numeric(backed.obs.iloc[selected]["Total_UMIs"], errors="coerce").to_numpy()
    if not np.isfinite(totals).all() or np.any(totals <= 0):
        raise ValueError("Invalid Total_UMIs for marker normalization")
    log_cpm = np.log1p(counts * (1e4 / totals[:, None])).astype(np.float32)
    standardized = StandardScaler().fit_transform(log_cpm).astype(np.float32)
    marker_unit = normalize(standardized, norm="l2").astype(np.float32)

    program_rows: list[dict[str, Any]] = []
    gene_to_column = {gene: index for index, gene in enumerate(retained)}
    for program, genes in MARKER_PROGRAMS.items():
        columns = [gene_to_column[gene] for gene in genes]
        for cell_index, value in enumerate(log_cpm[:, columns].mean(axis=1)):
            program_rows.append(
                {"cell_index": cell_index, "program": program, "score": float(value)}
            )
    return marker_unit, retained, pd.DataFrame(program_rows)


def bootstrap_mean(
    values: Iterable[float],
    *,
    replicates: int,
    seed: int,
) -> dict[str, float | int]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"mean": math.nan, "ci95_low": math.nan, "ci95_high": math.nan, "n": 0}
    rng = np.random.default_rng(seed)
    draws = rng.choice(array, size=(replicates, len(array)), replace=True).mean(axis=1)
    return {
        "mean": float(array.mean()),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
        "n": int(len(array)),
    }


def paired_bootstrap_difference(
    left: pd.Series,
    right: pd.Series,
    *,
    replicates: int,
    seed: int,
) -> dict[str, float | int]:
    common = left.index.intersection(right.index)
    delta = left.loc[common].to_numpy(dtype=float) - right.loc[common].to_numpy(dtype=float)
    return bootstrap_mean(delta, replicates=replicates, seed=seed)


def safe_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return math.nan
    return float(roc_auc_score(labels, scores))


def finite_spearman(x: np.ndarray, y: np.ndarray) -> float:
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3 or len(np.unique(x[valid])) < 2 or len(np.unique(y[valid])) < 2:
        return math.nan
    return float(spearmanr(x[valid], y[valid]).statistic)


def evaluate_edge_scenarios(
    edges: pd.DataFrame,
    *,
    donor: np.ndarray,
    true_age: np.ndarray,
    state: np.ndarray,
    marker_unit: np.ndarray,
    bootstrap_replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    evaluated = edges.copy()
    src = evaluated["src"].to_numpy(dtype=np.int64)
    dst = evaluated["dst"].to_numpy(dtype=np.int64)
    evaluated["source_donor"] = donor[src]
    evaluated["target_donor"] = donor[dst]
    evaluated["source_true_age"] = true_age[src]
    evaluated["target_true_age"] = true_age[dst]
    evaluated["source_state"] = state[src]
    evaluated["target_state"] = state[dst]
    evaluated["state_coherent"] = (state[src] == state[dst]).astype(np.int8)
    marker_cosine = np.sum(marker_unit[src] * marker_unit[dst], axis=1)
    evaluated["marker_coherence"] = np.clip((marker_cosine + 1.0) / 2.0, 0.0, 1.0)

    calibration_rows: list[dict[str, Any]] = []
    scenario_rows: list[dict[str, Any]] = []
    donor_rows: list[dict[str, Any]] = []
    for scenario, frame in evaluated.groupby("scenario", sort=False, observed=True):
        confidence = frame["confidence"].to_numpy(dtype=float)
        coherent = frame["state_coherent"].to_numpy(dtype=int)
        marker = frame["marker_coherence"].to_numpy(dtype=float)
        quantile = pd.qcut(confidence, q=10, labels=False, duplicates="drop")
        frame = frame.copy()
        frame["confidence_bin"] = np.asarray(quantile, dtype=int)
        ece = 0.0
        for bin_index, bin_frame in frame.groupby("confidence_bin", sort=True):
            weight = len(bin_frame) / len(frame)
            mean_confidence = float(bin_frame["confidence"].mean())
            state_rate = float(bin_frame["state_coherent"].mean())
            ece += weight * abs(mean_confidence - state_rate)
            calibration_rows.append(
                {
                    "scenario": scenario,
                    "confidence_bin": int(bin_index),
                    "n_edges": int(len(bin_frame)),
                    "mean_confidence": mean_confidence,
                    "state_coherence_rate": state_rate,
                    "marker_coherence_mean": float(bin_frame["marker_coherence"].mean()),
                }
            )
        lower = frame[frame["confidence_bin"] == frame["confidence_bin"].min()]
        upper = frame[frame["confidence_bin"] == frame["confidence_bin"].max()]
        scenario_rows.append(
            {
                "scenario": scenario,
                "n_edges": int(len(frame)),
                "n_source_cells": int(frame["src"].nunique()),
                "n_target_donors": int(frame["target_donor"].nunique()),
                "state_coherence_rate": float(coherent.mean()),
                "marker_coherence_mean": float(marker.mean()),
                "confidence_state_auc": safe_auc(coherent, confidence),
                "confidence_marker_spearman": finite_spearman(confidence, marker),
                "state_proxy_brier": float(brier_score_loss(coherent, confidence)),
                "state_proxy_ece": float(ece),
                "high_minus_low_state_coherence": float(
                    upper["state_coherent"].mean() - lower["state_coherent"].mean()
                ),
                "high_minus_low_marker_coherence": float(
                    upper["marker_coherence"].mean() - lower["marker_coherence"].mean()
                ),
            }
        )
        for target_donor, donor_frame in frame.groupby("target_donor", sort=True):
            donor_confidence = donor_frame["confidence"].to_numpy(dtype=float)
            donor_coherent = donor_frame["state_coherent"].to_numpy(dtype=int)
            donor_marker = donor_frame["marker_coherence"].to_numpy(dtype=float)
            donor_rows.append(
                {
                    "scenario": scenario,
                    "target_donor": target_donor,
                    "target_true_age": str(donor_frame["target_true_age"].iloc[0]),
                    "n_edges": int(len(donor_frame)),
                    "state_coherence_rate": float(donor_coherent.mean()),
                    "marker_coherence_mean": float(donor_marker.mean()),
                    "confidence_state_auc": safe_auc(donor_coherent, donor_confidence),
                    "confidence_marker_spearman": finite_spearman(
                        donor_confidence, donor_marker
                    ),
                }
            )

    scenario_metrics = pd.DataFrame(scenario_rows)
    donor_metrics = pd.DataFrame(donor_rows)
    summary: dict[str, Any] = {
        "donor_macro": {},
        "paired_deltas_correct_minus_null": {},
        "paired_deltas_robust_minus_knn_baseline": {},
    }
    metric_names = (
        "state_coherence_rate",
        "marker_coherence_mean",
        "confidence_state_auc",
        "confidence_marker_spearman",
    )
    for scenario, frame in donor_metrics.groupby("scenario", sort=False):
        summary["donor_macro"][scenario] = {
            metric: bootstrap_mean(
                frame[metric],
                replicates=bootstrap_replicates,
                seed=seed,
            )
            for metric in metric_names
        }
    correct = donor_metrics[donor_metrics["scenario"] == "correct_time"].set_index(
        "target_donor"
    )
    for null_name in ("age_permuted", "reverse_time", "random_matched"):
        null = donor_metrics[donor_metrics["scenario"] == null_name].set_index(
            "target_donor"
        )
        summary["paired_deltas_correct_minus_null"][null_name] = {
            metric: paired_bootstrap_difference(
                correct[metric],
                null[metric],
                replicates=bootstrap_replicates,
                seed=seed,
            )
            for metric in metric_names
        }
    for baseline_name in ("full_pca_knn", "first_block_knn"):
        baseline = donor_metrics[
            donor_metrics["scenario"] == baseline_name
        ].set_index("target_donor")
        summary["paired_deltas_robust_minus_knn_baseline"][baseline_name] = {
            metric: paired_bootstrap_difference(
                correct[metric],
                baseline[metric],
                replicates=bootstrap_replicates,
                seed=seed,
            )
            for metric in metric_names
        }
    full_pca_delta = summary["paired_deltas_robust_minus_knn_baseline"][
        "full_pca_knn"
    ]
    summary["method_attribution"] = {
        "predeclared_gate": (
            "correct robust consensus minus full-PC KNN has CI95 lower bound > 0 "
            "for state and marker coherence and at least one confidence-ranking metric"
        ),
        "passed": bool(
            full_pca_delta["state_coherence_rate"]["ci95_low"] > 0.0
            and full_pca_delta["marker_coherence_mean"]["ci95_low"] > 0.0
            and (
                full_pca_delta["confidence_state_auc"]["ci95_low"] > 0.0
                or full_pca_delta["confidence_marker_spearman"]["ci95_low"] > 0.0
            )
        ),
    }
    summary["global"] = scenario_metrics.to_dict(orient="records")
    return evaluated, scenario_metrics, donor_metrics, summary


def linear_slope(age_order: np.ndarray, values: np.ndarray) -> float:
    centered = age_order - float(np.mean(age_order))
    denominator = float(np.sum(centered**2))
    if denominator <= 0:
        return math.nan
    return float(np.sum(centered * (values - float(np.mean(values)))) / denominator)


def bh_adjust(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values, dtype=float)
    running = 1.0
    for reverse_rank in range(len(order) - 1, -1, -1):
        index = order[reverse_rank]
        rank = reverse_rank + 1
        running = min(running, float(p_values[index]) * len(order) / rank)
        adjusted[index] = running
    return adjusted


def trend_audit(
    donor_frame: pd.DataFrame,
    value_columns: list[str],
    *,
    permutations: int,
    bootstrap_replicates: int,
    seed: int,
) -> pd.DataFrame:
    age_order = donor_frame["age_order"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    permutation_matrix = np.vstack(
        [rng.permutation(age_order) for _ in range(permutations)]
    )
    bootstrap_rng = np.random.default_rng(seed + 1)
    age_groups = {
        age: np.flatnonzero(donor_frame["age_label"].to_numpy(dtype=object) == age)
        for age in AGE_LABELS
    }
    rows: list[dict[str, Any]] = []
    for column in value_columns:
        values = donor_frame[column].to_numpy(dtype=float)
        observed = linear_slope(age_order, values)
        null = np.asarray(
            [linear_slope(permuted, values) for permuted in permutation_matrix],
            dtype=float,
        )
        bootstrap_slopes = np.empty(bootstrap_replicates, dtype=float)
        for replicate in range(bootstrap_replicates):
            sampled = np.concatenate(
                [
                    bootstrap_rng.choice(indices, size=len(indices), replace=True)
                    for indices in age_groups.values()
                ]
            )
            bootstrap_slopes[replicate] = linear_slope(
                age_order[sampled], values[sampled]
            )
        early = values[donor_frame["age_label"].to_numpy() == "P30"]
        late = values[donor_frame["age_label"].to_numpy() == "P720"]
        rows.append(
            {
                "endpoint": column,
                "slope_per_age_step": observed,
                "ci95_low": float(np.quantile(bootstrap_slopes, 0.025)),
                "ci95_high": float(np.quantile(bootstrap_slopes, 0.975)),
                "spearman_age": finite_spearman(age_order, values),
                "permutation_p_two_sided": float(
                    (1 + np.sum(np.abs(null) >= abs(observed))) / (permutations + 1)
                ),
                "P720_minus_P30": float(late.mean() - early.mean()),
                "n_donors": int(len(values)),
            }
        )
    result = pd.DataFrame(rows)
    result["permutation_q_bh"] = bh_adjust(
        result["permutation_p_two_sided"].to_numpy(dtype=float)
    )
    return result


def adjusted_age_coefficient(
    age_order: np.ndarray,
    values: np.ndarray,
    nuisance: np.ndarray,
) -> float:
    design = np.column_stack([nuisance, age_order.astype(float)])
    coefficient, *_ = np.linalg.lstsq(design, values.astype(float), rcond=None)
    return float(coefficient[-1])


def adjusted_trend_audit(
    donor_frame: pd.DataFrame,
    value_columns: list[str],
    *,
    permutations: int,
    bootstrap_replicates: int,
    seed: int,
) -> pd.DataFrame:
    """Age coefficient adjusted for batch and sex with within-batch permutations."""

    required = {"age_order", "age_label", "batch", "sex"}
    if not required.issubset(donor_frame.columns):
        raise ValueError(f"Adjusted trend audit is missing {sorted(required - set(donor_frame))}")
    age_order = donor_frame["age_order"].to_numpy(dtype=float)
    nuisance_categories = pd.get_dummies(
        donor_frame[["batch", "sex"]].astype(str),
        drop_first=True,
        dtype=float,
    )
    nuisance = np.column_stack(
        [np.ones(len(donor_frame), dtype=float), nuisance_categories.to_numpy(dtype=float)]
    )
    full_design = np.column_stack([nuisance, age_order])
    if np.linalg.matrix_rank(full_design) < full_design.shape[1]:
        raise ValueError("Age, batch, and sex design is rank deficient")

    batch_values = donor_frame["batch"].astype(str).to_numpy(dtype=object)
    batch_groups = [
        np.flatnonzero(batch_values == batch)
        for batch in sorted(np.unique(batch_values).tolist())
    ]
    rng = np.random.default_rng(seed)
    permuted_ages = np.empty((permutations, len(age_order)), dtype=float)
    for replicate in range(permutations):
        permuted = age_order.copy()
        for indices in batch_groups:
            permuted[indices] = rng.permutation(age_order[indices])
        permuted_ages[replicate] = permuted

    bootstrap_rng = np.random.default_rng(seed + 1)
    age_groups = {
        age: np.flatnonzero(donor_frame["age_label"].to_numpy(dtype=object) == age)
        for age in AGE_LABELS
    }
    rows: list[dict[str, Any]] = []
    for column in value_columns:
        values = donor_frame[column].to_numpy(dtype=float)
        observed = adjusted_age_coefficient(age_order, values, nuisance)
        null = np.asarray(
            [
                adjusted_age_coefficient(permuted_age, values, nuisance)
                for permuted_age in permuted_ages
            ],
            dtype=float,
        )
        bootstrap_values = np.empty(bootstrap_replicates, dtype=float)
        for replicate in range(bootstrap_replicates):
            sampled = np.concatenate(
                [
                    bootstrap_rng.choice(indices, size=len(indices), replace=True)
                    for indices in age_groups.values()
                ]
            )
            bootstrap_values[replicate] = adjusted_age_coefficient(
                age_order[sampled], values[sampled], nuisance[sampled]
            )
        rows.append(
            {
                "endpoint": column,
                "adjusted_age_coefficient": observed,
                "ci95_low": float(np.quantile(bootstrap_values, 0.025)),
                "ci95_high": float(np.quantile(bootstrap_values, 0.975)),
                "within_batch_permutation_p_two_sided": float(
                    (1 + np.sum(np.abs(null) >= abs(observed))) / (permutations + 1)
                ),
                "n_donors": int(len(values)),
                "n_batches": int(len(batch_groups)),
                "design_rank": int(np.linalg.matrix_rank(full_design)),
                "design_columns": int(full_design.shape[1]),
            }
        )
    result = pd.DataFrame(rows)
    result["within_batch_permutation_q_bh"] = bh_adjust(
        result["within_batch_permutation_p_two_sided"].to_numpy(dtype=float)
    )
    return result


def donor_endpoint_tables(
    *,
    donor: np.ndarray,
    true_age: np.ndarray,
    batch: np.ndarray,
    sex: np.ndarray,
    state: np.ndarray,
    program_scores: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = pd.DataFrame(
        {
            "cell_index": np.arange(len(donor), dtype=np.int64),
            "donor": donor,
            "age_label": true_age,
            "batch": batch,
            "sex": sex,
            "state": state,
        }
    )
    donor_metadata = base[["donor", "age_label", "batch", "sex"]].drop_duplicates()
    if donor_metadata["donor"].nunique() != len(donor_metadata):
        raise ValueError("A donor maps to multiple age, batch, or sex values")
    counts = (
        base.groupby(["donor", "age_label", "state"], observed=True)
        .size()
        .rename("n_cells")
        .reset_index()
    )
    counts["fraction"] = counts["n_cells"] / counts.groupby(
        ["donor", "age_label"], observed=True
    )["n_cells"].transform("sum")
    composition = counts.pivot_table(
        index=["donor", "age_label"],
        columns="state",
        values="fraction",
        fill_value=0.0,
    ).reset_index()
    composition.columns.name = None
    composition = composition.merge(donor_metadata, on=["donor", "age_label"], how="left")
    composition["age_order"] = composition["age_label"].map(
        {age: index for index, age in enumerate(AGE_LABELS)}
    )

    programs = program_scores.merge(
        base[["cell_index", "donor", "age_label", "batch", "sex"]],
        on="cell_index",
        how="left",
    )
    donor_program = (
        programs.groupby(
            ["donor", "age_label", "batch", "sex", "program"], observed=True
        )["score"]
        .mean()
        .unstack("program")
        .reset_index()
    )
    donor_program.columns.name = None
    donor_program["age_order"] = donor_program["age_label"].map(
        {age: index for index, age in enumerate(AGE_LABELS)}
    )
    return counts, composition, donor_program


def main() -> None:
    args = parse_args()
    if args.neighbors <= 0 or args.edges_per_source <= 0:
        raise ValueError("neighbors and edges-per-source must be positive")
    if args.permutations <= 0 or args.bootstrap_replicates <= 0:
        raise ValueError("permutations and bootstrap-replicates must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    backed = ad.read_h5ad(args.input_h5ad, backed="r")
    donor_all = backed.obs["donor_id"].astype(str).to_numpy(dtype=object)
    age_all = age_labels(backed.obs)
    batch_all = backed.obs["batch"].astype(str).to_numpy(dtype=object)
    sex_all = backed.obs["sex"].astype(str).to_numpy(dtype=object)
    selected = label_free_subsample(donor_all, args.max_cells_per_donor, args.seed)
    donor = donor_all[selected]
    true_age = age_all[selected]
    batch = batch_all[selected]
    sex = sex_all[selected]
    features_raw = np.asarray(backed.obsm["X_PCA"][selected], dtype=np.float32)
    features = StandardScaler().fit_transform(features_raw).astype(np.float32)
    blocks = pc_blocks(features.shape[1], args.pc_block_size)

    # Freeze and hash all edges before either evaluation endpoint is loaded.
    correct = build_temporal_edges(
        features,
        true_age,
        blocks,
        reverse=False,
        scenario="correct_time",
        neighbors=args.neighbors,
        edges_per_source=args.edges_per_source,
        n_jobs=args.n_jobs,
    )
    full_pca_knn = build_single_space_knn_edges(
        features,
        true_age,
        np.arange(features.shape[1], dtype=np.int64),
        scenario="full_pca_knn",
        edges_per_source=args.edges_per_source,
        n_jobs=args.n_jobs,
    )
    first_block_knn = build_single_space_knn_edges(
        features,
        true_age,
        blocks[0],
        scenario="first_block_knn",
        edges_per_source=args.edges_per_source,
        n_jobs=args.n_jobs,
    )
    reverse = build_temporal_edges(
        features,
        true_age,
        blocks,
        reverse=True,
        scenario="reverse_time",
        neighbors=args.neighbors,
        edges_per_source=args.edges_per_source,
        n_jobs=args.n_jobs,
    )
    permuted_age, donor_permutation = donor_age_permutation(donor, true_age, args.seed)
    age_permuted = build_temporal_edges(
        features,
        permuted_age,
        blocks,
        reverse=False,
        scenario="age_permuted",
        neighbors=args.neighbors,
        edges_per_source=args.edges_per_source,
        n_jobs=args.n_jobs,
    )
    random_matched = matched_random_edges(correct, true_age, seed=args.seed)
    edges = pd.concat(
        [
            correct,
            full_pca_knn,
            first_block_knn,
            reverse,
            age_permuted,
            random_matched,
        ],
        ignore_index=True,
    )
    frozen_hash = edge_hash(edges)
    print(f"frozen edge hash: {frozen_hash}", flush=True)

    state = backed.obs.iloc[selected]["final_identity"].astype(str).to_numpy(dtype=object)
    marker_unit, marker_genes, program_scores = load_marker_endpoints(backed, selected)
    backed.file.close()

    evaluated, scenario_metrics, donor_edge_metrics, edge_summary = evaluate_edge_scenarios(
        edges,
        donor=donor,
        true_age=true_age,
        state=state,
        marker_unit=marker_unit,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    calibration = []
    for scenario, frame in evaluated.groupby("scenario", sort=False):
        bins = pd.qcut(frame["confidence"], q=10, labels=False, duplicates="drop")
        temporary = frame.assign(confidence_bin=np.asarray(bins, dtype=int))
        calibration.append(
            temporary.groupby("confidence_bin", observed=True)
            .agg(
                n_edges=("src", "size"),
                mean_confidence=("confidence", "mean"),
                state_coherence_rate=("state_coherent", "mean"),
                marker_coherence_mean=("marker_coherence", "mean"),
            )
            .reset_index()
            .assign(scenario=scenario)
        )
    calibration_frame = pd.concat(calibration, ignore_index=True)

    state_counts, composition, donor_program = donor_endpoint_tables(
        donor=donor,
        true_age=true_age,
        batch=batch,
        sex=sex,
        state=state,
        program_scores=program_scores,
    )
    metadata_columns = {"donor", "age_label", "age_order", "batch", "sex"}
    state_columns = [
        column for column in composition.columns if column not in metadata_columns
    ]
    composition_trends = trend_audit(
        composition,
        state_columns,
        permutations=args.permutations,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    composition_trends_adjusted = adjusted_trend_audit(
        composition,
        state_columns,
        permutations=args.permutations,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed + 20,
    )
    program_columns = [
        column for column in donor_program.columns if column not in metadata_columns
    ]
    marker_trends = trend_audit(
        donor_program,
        program_columns,
        permutations=args.permutations,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed + 10,
    )
    marker_trends_adjusted = adjusted_trend_audit(
        donor_program,
        program_columns,
        permutations=args.permutations,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed + 30,
    )

    dataset_audit = {
        "input_h5ad": str(args.input_h5ad.resolve()),
        "input_bytes": int(args.input_h5ad.stat().st_size),
        "n_input_cells": int(len(donor_all)),
        "n_analyzed_cells": int(len(selected)),
        "n_donors": int(len(np.unique(donor))),
        "age_cell_counts": {
            age: int(np.sum(true_age == age)) for age in AGE_LABELS
        },
        "age_donor_counts": {
            age: int(len(np.unique(donor[true_age == age]))) for age in AGE_LABELS
        },
        "n_pc_components": int(features.shape[1]),
        "pc_blocks": [block.tolist() for block in blocks],
        "marker_genes": marker_genes,
        "states": sorted(np.unique(state).tolist()),
        "edge_freeze_hash_before_endpoint_access": frozen_hash,
    }
    summary = {
        "protocol": {
            "design": "cross-sectional physical-age population audit",
            "age_order": list(AGE_LABELS),
            "edge_inputs": ["X_PCA", "donor_id", "physical age"],
            "edge_score": "three non-overlapping PC-block kNN/MNN evidence consensus",
            "endpoint_only_fields": ["final_identity", "predeclared raw-count RNA marker panel"],
            "endpoint_labels_used_for_edge_construction": False,
            "endpoint_independence": (
                "held out from edge construction but derived from the same RNA assay; "
                "not an independent modality or lineage truth"
            ),
            "confidence_recalibrated_with_endpoint_labels": False,
            "nulls": ["donor-level age permutation", "reverse time", "degree/confidence-matched random edges"],
            "method_attribution_baselines": [
                "same-direction full-30-PC forward KNN with identical edge budget",
                "same-direction first-10-PC forward KNN with identical edge budget",
            ],
            "statistical_unit": "target donor",
            "confounder_sensitivity": (
                "age coefficient adjusted for categorical batch and sex; "
                "age labels permuted within batch"
            ),
            "claims_forbidden": [
                "single-cell lineage",
                "ancestor-descendant recovery",
                "longitudinal trajectory",
                "growth, birth, or death",
                "causal aging mechanism",
            ],
        },
        "parameters": vars(args),
        "dataset": dataset_audit,
        "edge_evaluation": edge_summary,
        "composition_significant_q05": composition_trends.loc[
            composition_trends["permutation_q_bh"] <= 0.05
        ].to_dict(orient="records"),
        "marker_program_significant_q05": marker_trends.loc[
            marker_trends["permutation_q_bh"] <= 0.05
        ].to_dict(orient="records"),
        "composition_adjusted_significant_q05": composition_trends_adjusted.loc[
            composition_trends_adjusted["within_batch_permutation_q_bh"] <= 0.05
        ].to_dict(orient="records"),
        "marker_program_adjusted_significant_q05": marker_trends_adjusted.loc[
            marker_trends_adjusted["within_batch_permutation_q_bh"] <= 0.05
        ].to_dict(orient="records"),
    }

    donor_permutation.to_csv(args.output_dir / "donor_age_permutation.csv", index=False)
    state_counts.to_csv(args.output_dir / "donor_state_composition_long.csv", index=False)
    composition.to_csv(args.output_dir / "donor_state_composition.csv", index=False)
    donor_program.to_csv(args.output_dir / "donor_marker_programs.csv", index=False)
    composition_trends.to_csv(args.output_dir / "composition_trends.csv", index=False)
    composition_trends_adjusted.to_csv(
        args.output_dir / "composition_trends_batch_sex_adjusted.csv", index=False
    )
    marker_trends.to_csv(args.output_dir / "marker_program_trends.csv", index=False)
    marker_trends_adjusted.to_csv(
        args.output_dir / "marker_program_trends_batch_sex_adjusted.csv", index=False
    )
    scenario_metrics.to_csv(args.output_dir / "edge_scenario_metrics.csv", index=False)
    donor_edge_metrics.to_csv(args.output_dir / "donor_edge_metrics.csv", index=False)
    calibration_frame.to_csv(args.output_dir / "edge_confidence_calibration.csv", index=False)
    evaluated.to_parquet(args.output_dir / "evaluated_edges.parquet", index=False)
    (args.output_dir / "dataset_audit.json").write_text(
        json.dumps(json_ready(dataset_audit), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(json_ready(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    metric_lookup = scenario_metrics.set_index("scenario")
    report = [
        "# OPC physical-time audit",
        "",
        "This is a cross-sectional population audit, not lineage tracing and not a growth/death analysis.",
        "`final_identity` and marker counts were accessed only after edge sets were frozen and hashed.",
        "",
        "## Dataset",
        "",
        f"- Cells: {dataset_audit['n_analyzed_cells']:,} from {dataset_audit['n_donors']} donors",
        f"- Ages: {dataset_audit['age_cell_counts']}",
        f"- Frozen edge hash: `{frozen_hash}`",
        "",
        "## Edge endpoint audit",
        "",
        "| Scenario | Edges | State coherence | Marker coherence | Confidence/state AUROC | Confidence/marker rho |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for scenario in (
        "correct_time",
        "full_pca_knn",
        "first_block_knn",
        "age_permuted",
        "reverse_time",
        "random_matched",
    ):
        row = metric_lookup.loc[scenario]
        report.append(
            f"| {scenario} | {int(row.n_edges):,} | {row.state_coherence_rate:.4f} | "
            f"{row.marker_coherence_mean:.4f} | {row.confidence_state_auc:.4f} | "
            f"{row.confidence_marker_spearman:.4f} |"
        )
    report.extend(
        [
            "",
            "## Donor-macro edge audit",
            "",
            "| Scenario | State coherence [95% CI] | Marker coherence [95% CI] | Confidence/state AUROC [95% CI] | Confidence/marker rho [95% CI] |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for scenario in (
        "correct_time",
        "full_pca_knn",
        "first_block_knn",
        "age_permuted",
        "reverse_time",
        "random_matched",
    ):
        metrics = edge_summary["donor_macro"][scenario]
        state_metric = metrics["state_coherence_rate"]
        marker_metric = metrics["marker_coherence_mean"]
        auc_metric = metrics["confidence_state_auc"]
        rho_metric = metrics["confidence_marker_spearman"]
        report.append(
            f"| {scenario} | {state_metric['mean']:.4f} "
            f"[{state_metric['ci95_low']:.4f}, {state_metric['ci95_high']:.4f}] | "
            f"{marker_metric['mean']:.4f} [{marker_metric['ci95_low']:.4f}, {marker_metric['ci95_high']:.4f}] | "
            f"{auc_metric['mean']:.4f} [{auc_metric['ci95_low']:.4f}, {auc_metric['ci95_high']:.4f}] | "
            f"{rho_metric['mean']:.4f} [{rho_metric['ci95_low']:.4f}, {rho_metric['ci95_high']:.4f}] |"
        )
    report.extend(
        [
            "",
            "| Correct minus null | State coherence [95% CI] | Marker coherence [95% CI] | Confidence/state AUROC [95% CI] | Confidence/marker rho [95% CI] |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for null_name in ("age_permuted", "reverse_time", "random_matched"):
        metrics = edge_summary["paired_deltas_correct_minus_null"][null_name]
        state_metric = metrics["state_coherence_rate"]
        marker_metric = metrics["marker_coherence_mean"]
        auc_metric = metrics["confidence_state_auc"]
        rho_metric = metrics["confidence_marker_spearman"]
        report.append(
            f"| {null_name} | {state_metric['mean']:.4f} "
            f"[{state_metric['ci95_low']:.4f}, {state_metric['ci95_high']:.4f}] | "
            f"{marker_metric['mean']:.4f} [{marker_metric['ci95_low']:.4f}, {marker_metric['ci95_high']:.4f}] | "
            f"{auc_metric['mean']:.4f} [{auc_metric['ci95_low']:.4f}, {auc_metric['ci95_high']:.4f}] | "
            f"{rho_metric['mean']:.4f} [{rho_metric['ci95_low']:.4f}, {rho_metric['ci95_high']:.4f}] |"
        )
    report.extend(
        [
            "",
            "## Method attribution against matched KNN",
            "",
            f"All methods use the same chronological source/target groups and exactly {args.edges_per_source} edges per source. KNN baselines use one distance space and no block/MNN consensus.",
            "",
            "| Robust consensus minus baseline | State coherence [95% CI] | Marker coherence [95% CI] | Confidence/state AUROC [95% CI] | Confidence/marker rho [95% CI] |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for baseline_name in ("full_pca_knn", "first_block_knn"):
        metrics = edge_summary["paired_deltas_robust_minus_knn_baseline"][baseline_name]
        state_metric = metrics["state_coherence_rate"]
        marker_metric = metrics["marker_coherence_mean"]
        auc_metric = metrics["confidence_state_auc"]
        rho_metric = metrics["confidence_marker_spearman"]
        report.append(
            f"| {baseline_name} | {state_metric['mean']:.4f} "
            f"[{state_metric['ci95_low']:.4f}, {state_metric['ci95_high']:.4f}] | "
            f"{marker_metric['mean']:.4f} [{marker_metric['ci95_low']:.4f}, {marker_metric['ci95_high']:.4f}] | "
            f"{auc_metric['mean']:.4f} [{auc_metric['ci95_low']:.4f}, {auc_metric['ci95_high']:.4f}] | "
            f"{rho_metric['mean']:.4f} [{rho_metric['ci95_low']:.4f}, {rho_metric['ci95_high']:.4f}] |"
        )
    attribution = edge_summary["method_attribution"]
    report.extend(
        [
            "",
            f"Predeclared method-attribution gate passed: **{attribution['passed']}**.",
            "A failed gate means the biological coherence is attributable to expression KNN, not specifically to multi-block evidence consensus.",
        ]
    )
    report.extend(
        [
            "",
            "## Donor-level age trends",
            "",
            "| State | Slope/age step | 95% donor bootstrap CI | P720-P30 | permutation p | BH q |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in composition_trends.itertuples(index=False):
        report.append(
            f"| {row.endpoint} | {row.slope_per_age_step:.4f} | "
            f"[{row.ci95_low:.4f}, {row.ci95_high:.4f}] | {row.P720_minus_P30:.4f} | "
            f"{row.permutation_p_two_sided:.4g} | {row.permutation_q_bh:.4g} |"
        )
    report.extend(
        [
            "",
            "## Batch/sex-adjusted state trends",
            "",
            "The age coefficient comes from `state_fraction ~ age + categorical_batch + sex`; the null permutes age labels within batch.",
            "",
            "| State | Adjusted age coefficient | 95% donor bootstrap CI | within-batch permutation p | BH q |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in composition_trends_adjusted.itertuples(index=False):
        report.append(
            f"| {row.endpoint} | {row.adjusted_age_coefficient:.4f} | "
            f"[{row.ci95_low:.4f}, {row.ci95_high:.4f}] | "
            f"{row.within_batch_permutation_p_two_sided:.4g} | "
            f"{row.within_batch_permutation_q_bh:.4g} |"
        )
    report.extend(
        [
            "",
            "## Predeclared marker-program trends",
            "",
            "| Program | Slope/age step | 95% donor bootstrap CI | P720-P30 | permutation p | BH q |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in marker_trends.itertuples(index=False):
        report.append(
            f"| {row.endpoint} | {row.slope_per_age_step:.4f} | "
            f"[{row.ci95_low:.4f}, {row.ci95_high:.4f}] | {row.P720_minus_P30:.4f} | "
            f"{row.permutation_p_two_sided:.4g} | {row.permutation_q_bh:.4g} |"
        )
    report.extend(
        [
            "",
            "## Batch/sex-adjusted marker-program trends",
            "",
            "| Program | Adjusted age coefficient | 95% donor bootstrap CI | within-batch permutation p | BH q |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in marker_trends_adjusted.itertuples(index=False):
        report.append(
            f"| {row.endpoint} | {row.adjusted_age_coefficient:.4f} | "
            f"[{row.ci95_low:.4f}, {row.ci95_high:.4f}] | "
            f"{row.within_batch_permutation_p_two_sided:.4g} | "
            f"{row.within_batch_permutation_q_bh:.4g} |"
        )
    report.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "Edges connect expression-near cells from different animals at adjacent ages. They are population analogies, not observed cell descendants. Cell recovery and sampling offsets prevent interpreting edge mass as proliferation, birth, or death.",
            "",
            "Correct-time performance must be judged against both reverse-time and donor-age-permuted edges. Beating the matched-random null alone establishes expression/state coherence, not recovery of chronological direction.",
            "",
            "The state labels and marker programs are held out from construction but come from the same RNA assay as X_PCA. They provide an internal biological-coherence endpoint, not independent lineage or multimodal validation.",
            "",
            "The adjusted sensitivity addresses recorded batch and sex only. Residual donor, recovery, and unmeasured technical confounding remain possible.",
        ]
    )
    (args.output_dir / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report), flush=True)


if __name__ == "__main__":
    main()
