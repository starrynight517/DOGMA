from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import normalize

import run_graph3_rhesus_dlpfc_gse229169_independent_target as source
from run_graph3_rhesus_dlpfc_fixed_external import (
    ExpressionAsset,
    _log_cp10k_selected,
    _pca_project,
    _shared_columns,
    _target_ranked_features,
    _topk_cosine,
    _weighted_pca_fit,
)


PROTOCOL_ID = "gse229169-reference-calibrated-open-set-v1"
EXPECTED_PROTOCOL_SHA256 = (
    "4603ecafdc664104d6c6fd3104d59fef85cead0a2684a57ea4e665d7aadf54e8"
)
METHODS = (
    "fixed_target_pca_1200",
    "target_zscored_cosine_1200",
    "direct_cosine_4000",
)
SCORE_SPECS = (
    ("primary_composite", "composite_confidence", "accepted"),
    ("distance_percentile", "distance_percentile", "accepted_distance"),
    (
        "family_confidence_percentile",
        "family_confidence_percentile",
        "accepted_family",
    ),
)
METRICS = (
    "auroc",
    "average_precision",
    "unknown_rejection",
    "known_coverage",
    "no_abstention_accuracy",
    "accepted_known_accuracy",
    "open_set_selective_risk",
    "open_set_aurc",
)
QUOTA = 8
INNER_BOOTSTRAPS = 200


@dataclass(frozen=True)
class NeighborBlock:
    source_indices: np.ndarray
    source_donors: np.ndarray
    destination_indices: np.ndarray
    similarities: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen reference-calibrated open-set experiment."
    )
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--target-matrix", type=Path, required=True)
    parser.add_argument("--target-barcodes", type=Path, required=True)
    parser.add_argument("--target-features", type=Path, required=True)
    parser.add_argument("--target-metadata", type=Path, required=True)
    parser.add_argument("--source-protocol", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dataframe_csv_sha256(frame: pd.DataFrame) -> str:
    return hashlib.sha256(frame.to_csv(index=False).encode("utf-8")).hexdigest()


def _validate_protocol(path: Path, args: argparse.Namespace) -> dict[str, object]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != PROTOCOL_ID:
        raise ValueError("Open-set protocol ID differs")
    if tuple(protocol.get("methods", ())) != METHODS:
        raise ValueError("Open-set method inventory differs")
    if int(protocol["inference"]["bootstrap_replicates"]) != int(
        args.bootstrap_replicates
    ):
        raise ValueError("Bootstrap count differs from protocol")
    if float(protocol["reference_only_calibration"]["target_acceptance"]) != 0.9:
        raise ValueError("Reference acceptance differs from runner")
    if args.seed != 42:
        raise ValueError("Seed differs from protocol")
    holdouts = tuple(protocol["controlled_open_set_endpoint"]["holdout_families"])
    sensitivities = tuple(protocol["confidence_contract"]["reported_sensitivities"])
    expected_sensitivities = (
        "distance percentile alone",
        "family-confidence percentile alone",
        "primary composite",
    )
    if sensitivities != expected_sensitivities:
        raise ValueError("Frozen score-sensitivity inventory differs")
    if len(holdouts) != 12 or len(set(holdouts)) != len(holdouts):
        raise ValueError("Controlled holdout inventory differs")
    return protocol


def _validate_source_protocol(path: Path, protocol: dict[str, object]) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _target_family_only(
    metadata_path: Path,
    target: ExpressionAsset,
    source_protocol: dict[str, object],
) -> np.ndarray:
    raw = source._load_target_subclass_only(
        metadata_path, target.original_indices, target.cell_ids
    )
    mapping = {
        str(key): str(value)
        for key, value in source_protocol["canonical_subclass_endpoint"][
            "target_mapping"
        ].items()
    }
    if set(raw.astype(str)) != set(mapping):
        raise ValueError("Target family inventory differs from source protocol")
    return np.asarray([mapping[str(value)] for value in raw], dtype=str)


def _target_standardized(
    expression: sparse.csr_matrix, mean: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    dense = expression.toarray().astype(np.float32, copy=False)
    return normalize((dense - mean) / scale, norm="l2").astype(np.float32)


def _representations(
    query_shared: sparse.csr_matrix,
    target_shared: sparse.csr_matrix,
    symbols: np.ndarray,
    target_donors: np.ndarray,
    retained: np.ndarray,
    seed: int,
) -> tuple[dict[str, tuple[np.ndarray | sparse.csr_matrix, np.ndarray | sparse.csr_matrix]], pd.DataFrame]:
    retained_expression = target_shared[retained]
    retained_donors = target_donors[retained]
    order, variance = _target_ranked_features(
        symbols, retained_expression, retained_donors
    )
    narrow = order[:1200]
    wide = order[:4000]
    mean, scale, components = _weighted_pca_fit(
        retained_expression[:, narrow], retained_donors, components=40, seed=seed
    )
    fixed_query = _pca_project(query_shared[:, narrow], mean, scale, components)
    fixed_target = _pca_project(
        retained_expression[:, narrow], mean, scale, components
    )
    z_query = _target_standardized(query_shared[:, narrow], mean, scale)
    z_target = _target_standardized(retained_expression[:, narrow], mean, scale)
    direct_query = normalize(query_shared[:, wide], norm="l2")
    direct_target = normalize(retained_expression[:, wide], norm="l2")
    features = pd.DataFrame(
        {
            "rank": np.arange(1, 4001, dtype=np.int64),
            "gene_symbol": symbols[wide],
            "retained_target_donor_balanced_variance": variance[wide],
            "used_by_1200_gene_methods": np.arange(4000) < 1200,
        }
    )
    return (
        {
            "fixed_target_pca_1200": (fixed_query, fixed_target),
            "target_zscored_cosine_1200": (z_query, z_target),
            "direct_cosine_4000": (direct_query, direct_target),
        },
        features,
    )


def _validate_source_natural_features(
    features: pd.DataFrame, protocol: dict[str, object]
) -> None:
    source_format = features.rename(
        columns={
            "retained_target_donor_balanced_variance": (
                "target_donor_balanced_variance"
            ),
            "used_by_1200_gene_methods": "used_by_narrow_methods",
        }
    )[
        [
            "rank",
            "gene_symbol",
            "target_donor_balanced_variance",
            "used_by_narrow_methods",
        ]
    ]
    observed = _dataframe_csv_sha256(source_format)
    expected = str(
        protocol["source_experiment"]["target_ranked_features_sha256"]
    )
    if observed != expected:
        raise ValueError(
            "Natural-task target feature ranking differs from the pinned source "
            f"artifact: {observed} != {expected}"
        )


def _query_neighbors(
    query_representation: np.ndarray | sparse.csr_matrix,
    target_representation: np.ndarray | sparse.csr_matrix,
    retained: np.ndarray,
    target: ExpressionAsset,
) -> NeighborBlock:
    destinations: list[np.ndarray] = []
    similarities: list[np.ndarray] = []
    retained_donors = target.donors[retained].astype(str)
    for donor in sorted(np.unique(retained_donors).tolist()):
        gallery_local = np.flatnonzero(retained_donors == donor)
        destination, score = _topk_cosine(
            query_representation,
            target_representation[gallery_local],
            target.cell_ids[retained[gallery_local]],
            quota=QUOTA,
        )
        destinations.append(retained[gallery_local[destination]])
        similarities.append(score)
    return NeighborBlock(
        source_indices=np.arange(query_representation.shape[0], dtype=np.int64),
        source_donors=np.asarray([], dtype=str),
        destination_indices=np.concatenate(destinations, axis=1),
        similarities=np.concatenate(similarities, axis=1),
    )


def _calibration_neighbors(
    target_representation: np.ndarray | sparse.csr_matrix,
    retained: np.ndarray,
    target: ExpressionAsset,
) -> NeighborBlock:
    retained_donors = target.donors[retained].astype(str)
    donor_inventory = sorted(np.unique(retained_donors).tolist())
    source_rows: list[np.ndarray] = []
    source_donors: list[np.ndarray] = []
    destination_rows: list[np.ndarray] = []
    similarity_rows: list[np.ndarray] = []
    for source_donor in donor_inventory:
        source_local = np.flatnonzero(retained_donors == source_donor)
        destinations: list[np.ndarray] = []
        similarities: list[np.ndarray] = []
        for gallery_donor in donor_inventory:
            if gallery_donor == source_donor:
                continue
            gallery_local = np.flatnonzero(retained_donors == gallery_donor)
            destination, score = _topk_cosine(
                target_representation[source_local],
                target_representation[gallery_local],
                target.cell_ids[retained[gallery_local]],
                quota=QUOTA,
            )
            destinations.append(retained[gallery_local[destination]])
            similarities.append(score)
        source_rows.append(retained[source_local])
        source_donors.append(np.repeat(source_donor, len(source_local)))
        destination_rows.append(np.concatenate(destinations, axis=1))
        similarity_rows.append(np.concatenate(similarities, axis=1))
    return NeighborBlock(
        source_indices=np.concatenate(source_rows),
        source_donors=np.concatenate(source_donors),
        destination_indices=np.concatenate(destination_rows, axis=0),
        similarities=np.concatenate(similarity_rows, axis=0),
    )


def _temperature(calibration: NeighborBlock) -> float:
    gallery_count = calibration.similarities.shape[1] // QUOTA
    spread = np.concatenate(
        [
            calibration.similarities[:, gallery * QUOTA]
            - calibration.similarities[:, (gallery + 1) * QUOTA - 1]
            for gallery in range(gallery_count)
        ]
    )
    median = np.median(spread)
    mad = float(np.median(np.abs(spread - median)))
    return max(mad, 1e-6)


def _raw_confidence(
    block: NeighborBlock, target_family: np.ndarray, temperature: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gallery_count = block.similarities.shape[1] // QUOTA
    top1 = np.column_stack(
        [block.similarities[:, gallery * QUOTA] for gallery in range(gallery_count)]
    )
    distance = np.median(top1, axis=1)
    shifted = block.similarities - block.similarities.max(axis=1, keepdims=True)
    weights = np.exp(np.clip(shifted / temperature, -50.0, 0.0))
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    neighbor_family = target_family[block.destination_indices]
    inventory = np.asarray(sorted(np.unique(target_family).tolist()), dtype=str)
    mass = np.column_stack(
        [(weights * (neighbor_family == family)).sum(axis=1) for family in inventory]
    )
    winner = np.argmax(mass, axis=1)
    return distance, mass[np.arange(len(mass)), winner], inventory[winner]


def _donor_weights(donors: np.ndarray) -> np.ndarray:
    donors = donors.astype(str)
    inventory = sorted(np.unique(donors).tolist())
    weights = np.zeros(len(donors), dtype=np.float64)
    for donor in inventory:
        local = np.flatnonzero(donors == donor)
        weights[local] = 1.0 / (len(inventory) * len(local))
    return weights


def _weighted_percentile(
    values: np.ndarray, reference: np.ndarray, reference_donors: np.ndarray
) -> np.ndarray:
    order = np.argsort(reference, kind="stable")
    sorted_values = reference[order]
    cumulative = np.cumsum(_donor_weights(reference_donors)[order])
    positions = np.searchsorted(sorted_values, values, side="right") - 1
    result = np.zeros(len(values), dtype=np.float64)
    valid = positions >= 0
    result[valid] = cumulative[positions[valid]]
    return np.clip(result, 0.0, 1.0)


def _weighted_lower_quantile(
    values: np.ndarray, donors: np.ndarray, quantile: float
) -> float:
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(_donor_weights(donors)[order])
    position = int(np.searchsorted(cumulative, quantile, side="left"))
    return float(values[order[min(position, len(values) - 1)]])


def _calibrated_scores(
    query_block: NeighborBlock,
    calibration_block: NeighborBlock,
    target_family: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    temperature = _temperature(calibration_block)
    cal_distance, cal_family, cal_prediction = _raw_confidence(
        calibration_block, target_family, temperature
    )
    query_distance, query_family, query_prediction = _raw_confidence(
        query_block, target_family, temperature
    )
    cal_distance_p = _weighted_percentile(
        cal_distance, cal_distance, calibration_block.source_donors
    )
    cal_family_p = _weighted_percentile(
        cal_family, cal_family, calibration_block.source_donors
    )
    query_distance_p = _weighted_percentile(
        query_distance, cal_distance, calibration_block.source_donors
    )
    query_family_p = _weighted_percentile(
        query_family, cal_family, calibration_block.source_donors
    )
    cal_composite = np.minimum(cal_distance_p, cal_family_p)
    query_composite = np.minimum(query_distance_p, query_family_p)
    thresholds = {
        "primary_composite": _weighted_lower_quantile(
            cal_composite, calibration_block.source_donors, 0.10
        ),
        "distance_percentile": _weighted_lower_quantile(
            cal_distance_p, calibration_block.source_donors, 0.10
        ),
        "family_confidence_percentile": _weighted_lower_quantile(
            cal_family_p, calibration_block.source_donors, 0.10
        ),
    }
    calibration = pd.DataFrame(
        {
            "target_index": calibration_block.source_indices,
            "source_donor": calibration_block.source_donors,
            "distance_raw": cal_distance,
            "family_confidence_raw": cal_family,
            "distance_percentile": cal_distance_p,
            "family_confidence_percentile": cal_family_p,
            "composite_confidence": cal_composite,
            "predicted_family": cal_prediction,
            "accepted": cal_composite >= thresholds["primary_composite"],
            "accepted_distance": (
                cal_distance_p >= thresholds["distance_percentile"]
            ),
            "accepted_family": (
                cal_family_p >= thresholds["family_confidence_percentile"]
            ),
        }
    )
    query = pd.DataFrame(
        {
            "src_index": query_block.source_indices,
            "distance_raw": query_distance,
            "family_confidence_raw": query_family,
            "distance_percentile": query_distance_p,
            "family_confidence_percentile": query_family_p,
            "composite_confidence": query_composite,
            "predicted_family": query_prediction,
            "accepted": query_composite >= thresholds["primary_composite"],
            "accepted_distance": (
                query_distance_p >= thresholds["distance_percentile"]
            ),
            "accepted_family": (
                query_family_p >= thresholds["family_confidence_percentile"]
            ),
        }
    )
    realized = float(
        np.sum(
            calibration["accepted"].to_numpy(dtype=float)
            * _donor_weights(calibration_block.source_donors)
        )
    )
    return calibration, query, thresholds["primary_composite"], realized


def _tie_averaged_aurc(confidence: np.ndarray, errors: np.ndarray) -> float:
    order = np.argsort(-confidence, kind="stable")
    sorted_confidence = confidence[order]
    sorted_errors = errors[order].astype(np.float64)
    boundaries = np.flatnonzero(
        np.r_[True, sorted_confidence[1:] != sorted_confidence[:-1], True]
    )
    cumulative_count = 0
    cumulative_errors = 0.0
    risk_sum = 0.0
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        size = int(stop - start)
        group_errors = float(sorted_errors[start:stop].sum())
        positions = np.arange(1, size + 1, dtype=np.float64)
        expected_errors = cumulative_errors + positions * group_errors / size
        risk_sum += float(
            np.sum(expected_errors / (cumulative_count + positions))
        )
        cumulative_count += size
        cumulative_errors += group_errors
    return risk_sum / len(confidence)


def _metric_values(
    confidence: np.ndarray,
    accepted: np.ndarray,
    predicted: np.ndarray,
    true_family: np.ndarray,
    unknown: np.ndarray,
) -> dict[str, float]:
    known = ~unknown
    if not unknown.any() or not known.any():
        raise ValueError("Open-set metric requires known and unknown cells")
    unknown_score = -confidence
    correct = predicted == true_family
    accepted_known = accepted & known
    errors = unknown | (known & ~correct)
    accepted_error = errors[accepted]
    return {
        "auroc": float(roc_auc_score(unknown, unknown_score)),
        "average_precision": float(average_precision_score(unknown, unknown_score)),
        "unknown_rejection": float((~accepted[unknown]).mean()),
        "known_coverage": float(accepted[known].mean()),
        "no_abstention_accuracy": float(correct[known].mean()),
        "accepted_known_accuracy": (
            float(correct[accepted_known].mean()) if accepted_known.any() else np.nan
        ),
        "open_set_selective_risk": (
            float(accepted_error.mean()) if len(accepted_error) else np.nan
        ),
        "open_set_aurc": _tie_averaged_aurc(confidence, errors),
    }


def _inner_bootstrap(
    confidence: np.ndarray,
    accepted: np.ndarray,
    predicted: np.ndarray,
    true_family: np.ndarray,
    unknown: np.ndarray,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    known_index = np.flatnonzero(~unknown)
    unknown_index = np.flatnonzero(unknown)
    draws = np.empty((INNER_BOOTSTRAPS, len(METRICS)), dtype=np.float64)
    for replicate in range(INNER_BOOTSTRAPS):
        selected = np.concatenate(
            (
                rng.choice(known_index, len(known_index), replace=True),
                rng.choice(unknown_index, len(unknown_index), replace=True),
            )
        )
        values = _metric_values(
            confidence[selected],
            accepted[selected],
            predicted[selected],
            true_family[selected],
            unknown[selected],
        )
        draws[replicate] = [values[metric] for metric in METRICS]
    return draws


def _natural_inference(
    block_draws: np.ndarray, replicates: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    donor_count = block_draws.shape[0]
    donor_draw = rng.integers(0, donor_count, size=(replicates, donor_count))
    inner_draw = rng.integers(
        0, block_draws.shape[1], size=(replicates, donor_count)
    )
    values = np.zeros((replicates, block_draws.shape[-1]), dtype=np.float64)
    rows = np.arange(replicates)
    for slot in range(donor_count):
        values += block_draws[donor_draw[:, slot], inner_draw[:, slot], :]
    return values / donor_count


def _controlled_inference(
    block_draws: np.ndarray, replicates: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    family_count, donor_count, inner_count, metric_count = block_draws.shape
    family_draw = rng.integers(
        0, family_count, size=(replicates, family_count)
    )
    donor_draw = rng.integers(0, donor_count, size=(replicates, donor_count))
    values = np.zeros((replicates, metric_count), dtype=np.float64)
    rows = np.arange(replicates)
    for family_slot in range(family_count):
        for donor_slot in range(donor_count):
            inner = rng.integers(0, inner_count, size=replicates)
            values += block_draws[
                family_draw[:, family_slot], donor_draw[:, donor_slot], inner, :
            ]
    return values / (family_count * donor_count)


def _summary_row(
    scope_name: str,
    method: str,
    score: str,
    point_rows: pd.DataFrame,
    draws: np.ndarray,
) -> dict[str, object]:
    row: dict[str, object] = {
        "scope": scope_name,
        "method": method,
        "score": score,
        "n_blocks": int(len(point_rows)),
    }
    for metric_index, metric in enumerate(METRICS):
        values = point_rows[metric].to_numpy(dtype=float)
        row[metric] = float(np.nanmean(values))
        row[f"{metric}_ci95_low"] = float(
            np.nanquantile(draws[:, metric_index], 0.025)
        )
        row[f"{metric}_ci95_high"] = float(
            np.nanquantile(draws[:, metric_index], 0.975)
        )
    return row


def _safe_key(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_") or "natural"


def _write_preoutcome(
    output_dir: Path,
    protocol_path: Path,
    source_protocol_path: Path,
    source_asset_hashes: dict[str, str],
    source_sample_hashes: dict[str, str],
    calibration: pd.DataFrame,
    query_scores: pd.DataFrame,
    thresholds: pd.DataFrame,
    features: pd.DataFrame,
    support_arrays: dict[str, np.ndarray],
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "REFERENCE_CALIBRATION_SCORES.csv.gz": output_dir
        / "REFERENCE_CALIBRATION_SCORES.csv.gz",
        "QUERY_CONFIDENCE_PREOUTCOME.csv.gz": output_dir
        / "QUERY_CONFIDENCE_PREOUTCOME.csv.gz",
        "THRESHOLDS.csv": output_dir / "THRESHOLDS.csv",
        "TARGET_TASK_FEATURES.csv.gz": output_dir / "TARGET_TASK_FEATURES.csv.gz",
        "QUERY_SUPPORT_ARRAYS.npz": output_dir / "QUERY_SUPPORT_ARRAYS.npz",
    }
    deterministic_gzip = {"method": "gzip", "mtime": 0}
    calibration.to_csv(
        paths["REFERENCE_CALIBRATION_SCORES.csv.gz"],
        index=False,
        compression=deterministic_gzip,
    )
    query_scores.to_csv(
        paths["QUERY_CONFIDENCE_PREOUTCOME.csv.gz"],
        index=False,
        compression=deterministic_gzip,
    )
    thresholds.to_csv(paths["THRESHOLDS.csv"], index=False)
    features.to_csv(
        paths["TARGET_TASK_FEATURES.csv.gz"],
        index=False,
        compression=deterministic_gzip,
    )
    np.savez_compressed(paths["QUERY_SUPPORT_ARRAYS.npz"], **support_arrays)
    hashes = {name: _sha256(path) for name, path in paths.items()}
    manifest = {
        "protocol_id": PROTOCOL_ID,
        "protocol_sha256": _sha256(protocol_path),
        "source_protocol_sha256": _sha256(source_protocol_path),
        "source_asset_sha256": source_asset_hashes,
        "source_sample_audit_sha256": source_sample_hashes,
        "artifacts": hashes,
        "query_endpoint_labels_loaded_at_manifest_time": False,
        "query_scores_rows": int(len(query_scores)),
        "calibration_rows": int(len(calibration)),
        "threshold_rows": int(len(thresholds)),
        "support_array_keys": sorted(support_arrays),
    }
    manifest_path = output_dir / "PREOUTCOME_OPEN_SET_MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return hashes


def _decision(summary: pd.DataFrame, family_rows: pd.DataFrame) -> dict[str, object]:
    decisions: dict[str, object] = {}
    for method in METHODS:
        natural = summary[
            summary["scope"].eq("natural_unmatched")
            & summary["method"].eq(method)
            & summary["score"].eq("primary_composite")
        ].iloc[0]
        controlled = summary[
            summary["scope"].eq("controlled_family_holdout")
            & summary["method"].eq(method)
            & summary["score"].eq("primary_composite")
        ].iloc[0]
        wins = int(
            (
                family_rows[
                    family_rows["method"].eq(method)
                    & family_rows["score"].eq("primary_composite")
                ]
                .groupby("holdout_family", observed=True)["auroc"]
                .mean()
                > 0.5
            ).sum()
        )
        natural_gate = bool(
            natural["auroc_ci95_low"] > 0.5
            and natural["unknown_rejection"] >= 0.5
            and natural["known_coverage"] >= 0.8
            and natural["accepted_known_accuracy"]
            >= natural["no_abstention_accuracy"]
        )
        controlled_gate = bool(
            controlled["auroc_ci95_low"] > 0.5
            and wins >= 9
            and controlled["unknown_rejection"] >= 0.5
            and controlled["known_coverage"] >= 0.8
            and controlled["accepted_known_accuracy"]
            >= controlled["no_abstention_accuracy"]
        )
        decisions[method] = {
            "natural_unmatched_signal_passed": natural_gate,
            "controlled_open_set_signal_passed": controlled_gate,
            "families_with_auroc_above_0p5": wins,
            "full_abstention_claim_passed": natural_gate and controlled_gate,
        }
    return decisions


def _report(summary: pd.DataFrame, decision: dict[str, object]) -> str:
    lines = [
        "# Reference-calibrated open-set abstention",
        "",
        "The acceptance threshold is the lower 10% reference-only target-LODO "
        "quantile. No query label or query confidence distribution calibrates it.",
        "",
        "## Natural vocabulary-unmatched endpoint",
        "",
        "| Method | AUROC (95% CI) | unmatched rejection | known coverage | accepted / no-abstain accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    primary = summary[summary["score"].eq("primary_composite")]
    for row in primary[primary["scope"].eq("natural_unmatched")].itertuples():
        lines.append(
            f"| {row.method} | {row.auroc:.4f} "
            f"[{row.auroc_ci95_low:.4f}, {row.auroc_ci95_high:.4f}] | "
            f"{row.unknown_rejection:.4f} | {row.known_coverage:.4f} | "
            f"{row.accepted_known_accuracy:.4f} / {row.no_abstention_accuracy:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Exhaustive robust-family gallery holdout",
            "",
            "| Method | AUROC (95% CI) | unknown rejection | known coverage | accepted / no-abstain accuracy |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in primary[
        primary["scope"].eq("controlled_family_holdout")
    ].itertuples():
        lines.append(
            f"| {row.method} | {row.auroc:.4f} "
            f"[{row.auroc_ci95_low:.4f}, {row.auroc_ci95_high:.4f}] | "
            f"{row.unknown_rejection:.4f} | {row.known_coverage:.4f} | "
            f"{row.accepted_known_accuracy:.4f} / {row.no_abstention_accuracy:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Frozen score sensitivities",
            "",
            "| Endpoint | Method | Score | AUROC | rejection | known coverage |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for row in summary.itertuples():
        lines.append(
            f"| {row.scope} | {row.method} | {row.score} | {row.auroc:.4f} | "
            f"{row.unknown_rejection:.4f} | {row.known_coverage:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Frozen gates",
            "",
            "```json",
            json.dumps(decision, indent=2, sort_keys=True),
            "```",
            "",
            "## Claim boundary",
            "",
            "The 528 natural cells are unmatched to the frozen one-to-one endpoint "
            "vocabulary, not necessarily biologically novel. In particular, ADARB2 "
            "KCNG1 may be related to SNCG and PC/SMC may be related to target vascular "
            "states. The controlled analysis tests a deployed-gallery absence after "
            "refitting on retained target cells. Neither analysis proves lineage or "
            "causal novelty.",
        ]
    )
    return "\n".join(lines) + "\n"


def _validate_natural_endpoint_inventory(
    query_raw: np.ndarray,
    query_family: np.ndarray,
    protocol: dict[str, object],
) -> None:
    endpoint = protocol["natural_unmatched_endpoint"]
    known = query_family != ""
    if int(known.sum()) != int(endpoint["known_cells"]):
        raise ValueError("Natural represented-cell count differs from protocol")
    unknown = ~known
    if int(unknown.sum()) != int(endpoint["unmatched_cells"]):
        raise ValueError("Natural unmatched-cell count differs from protocol")
    observed = {
        str(label): int(np.count_nonzero(query_raw[unknown] == label))
        for label in sorted(np.unique(query_raw[unknown]).tolist())
    }
    expected = {
        str(label): int(count)
        for label, count in endpoint["unmatched_query_subclasses"].items()
    }
    if observed != expected:
        raise ValueError(
            "Natural unmatched-subclass counts differ from protocol: "
            f"expected={expected}, observed={observed}"
        )


def main() -> None:
    args = parse_args()
    protocol = _validate_protocol(args.protocol, args)
    source_protocol = _validate_source_protocol(args.source_protocol, protocol)
    frozen_holdouts = tuple(
        protocol["controlled_open_set_endpoint"]["holdout_families"]
    )
    source_robust = tuple(
        source_protocol["canonical_subclass_endpoint"]["robust_families"]
    )
    if frozen_holdouts != source_robust:
        raise ValueError("Open-set holdouts differ from the pinned robust families")
    source_asset_hashes = source._validate_asset_hashes(source_protocol, args)
    target_paths = source.TargetPaths(
        matrix=args.target_matrix,
        barcodes=args.target_barcodes,
        features=args.target_features,
        metadata=args.target_metadata,
    )
    query, query_audit = source._load_sampled_query(args.query, source_protocol)
    target, target_audit = source._load_sampled_target(target_paths, source_protocol)
    source_sample_hashes = {
        "query": _dataframe_csv_sha256(query_audit),
        "target": _dataframe_csv_sha256(target_audit),
    }
    expected_sample_hashes = {
        "query": str(protocol["source_experiment"]["query_sample_sha256"]),
        "target": str(protocol["source_experiment"]["target_sample_sha256"]),
    }
    if source_sample_hashes != expected_sample_hashes:
        raise ValueError(
            "Regenerated source samples differ from frozen CSV artifacts: "
            f"expected={expected_sample_hashes}, observed={source_sample_hashes}"
        )
    target_family = _target_family_only(
        args.target_metadata, target, source_protocol
    )
    symbols, query_columns, target_columns = _shared_columns(query, target)
    source._validate_shared_symbol_inventory(symbols)
    query_shared = _log_cp10k_selected(query.matrix, query_columns)
    target_shared = _log_cp10k_selected(target.matrix, target_columns)

    holdouts = [None, *protocol["controlled_open_set_endpoint"]["holdout_families"]]
    calibration_frames: list[pd.DataFrame] = []
    query_frames: list[pd.DataFrame] = []
    threshold_rows: list[dict[str, object]] = []
    feature_frames: list[pd.DataFrame] = []
    support_arrays: dict[str, np.ndarray] = {}
    for holdout in holdouts:
        task = "natural_unmatched" if holdout is None else f"holdout:{holdout}"
        retained = np.flatnonzero(
            np.ones(len(target_family), dtype=bool)
            if holdout is None
            else target_family != str(holdout)
        )
        representations, features = _representations(
            query_shared,
            target_shared,
            symbols,
            target.donors,
            retained,
            args.seed,
        )
        if holdout is None:
            _validate_source_natural_features(features, protocol)
        features.insert(0, "task", task)
        feature_frames.append(features)
        for method in METHODS:
            query_representation, target_representation = representations[method]
            query_neighbors = _query_neighbors(
                query_representation, target_representation, retained, target
            )
            calibration_neighbors = _calibration_neighbors(
                target_representation, retained, target
            )
            calibration, query_score, threshold, realized = _calibrated_scores(
                query_neighbors, calibration_neighbors, target_family
            )
            calibration.insert(0, "method", method)
            calibration.insert(0, "task", task)
            query_score.insert(0, "method", method)
            query_score.insert(0, "task", task)
            query_score["src_donor"] = query.donors[
                query_score["src_index"].to_numpy(dtype=np.int64)
            ]
            calibration_frames.append(calibration)
            query_frames.append(query_score)
            score_thresholds = {
                "primary_composite": threshold,
                "distance_percentile": _weighted_lower_quantile(
                    calibration["distance_percentile"].to_numpy(float),
                    calibration["source_donor"].astype(str).to_numpy(),
                    0.10,
                ),
                "family_confidence_percentile": _weighted_lower_quantile(
                    calibration["family_confidence_percentile"].to_numpy(float),
                    calibration["source_donor"].astype(str).to_numpy(),
                    0.10,
                ),
            }
            calibration_weights = _donor_weights(
                calibration["source_donor"].astype(str).to_numpy()
            )
            for score_name, _, accepted_column in SCORE_SPECS:
                score_realized = float(
                    np.sum(
                        calibration[accepted_column].to_numpy(float)
                        * calibration_weights
                    )
                )
                if score_name == "primary_composite" and not np.isclose(
                    score_realized, realized
                ):
                    raise AssertionError("Primary realized coverage changed")
                threshold_rows.append(
                    {
                        "task": task,
                        "method": method,
                        "score": score_name,
                        "threshold": score_thresholds[score_name],
                        "target_lodo_realized_coverage": score_realized,
                        "temperature": _temperature(calibration_neighbors),
                        "retained_target_cells": len(retained),
                    }
                )
            key = f"{_safe_key(task)}__{method}"
            support_arrays[f"{key}__destination"] = (
                query_neighbors.destination_indices.astype(np.int32)
            )
            support_arrays[f"{key}__similarity"] = (
                query_neighbors.similarities.astype(np.float32)
            )

    calibration_all = pd.concat(calibration_frames, ignore_index=True)
    query_all = pd.concat(query_frames, ignore_index=True)
    thresholds = pd.DataFrame(threshold_rows)
    features_all = pd.concat(feature_frames, ignore_index=True)
    preoutcome_hashes = _write_preoutcome(
        args.output_dir,
        args.protocol,
        args.source_protocol,
        source_asset_hashes,
        source_sample_hashes,
        calibration_all,
        query_all,
        thresholds,
        features_all,
        support_arrays,
    )

    query_raw = source._load_query_subclass_only(
        args.query, query.original_indices, query.cell_ids
    )
    query_family, endpoint_target_family = source._canonicalize_labels(
        query_raw, source._load_target_subclass_only(
            args.target_metadata, target.original_indices, target.cell_ids
        ), source_protocol
    )
    if not np.array_equal(endpoint_target_family, target_family):
        raise RuntimeError("Target endpoint changed across barrier")
    source._validate_robust_family_inventory(
        query_family,
        target_family,
        query.donors,
        target.donors,
        source_protocol,
    )
    _validate_natural_endpoint_inventory(query_raw, query_family, protocol)

    donor_inventory = sorted(np.unique(query.donors.astype(str)).tolist())
    if len(donor_inventory) != int(protocol["source_experiment"]["query_donors"]):
        raise ValueError("Query donor count differs from open-set protocol")
    natural_rows: list[dict[str, object]] = []
    natural_inner: dict[tuple[str, str], list[np.ndarray]] = {
        (method, score): []
        for method in METHODS
        for score, _, _ in SCORE_SPECS
    }
    family_rows: list[dict[str, object]] = []
    controlled_inner: dict[tuple[str, str], list[list[np.ndarray]]] = {
        (method, score): []
        for method in METHODS
        for score, _, _ in SCORE_SPECS
    }
    subclass_rows: list[dict[str, object]] = []
    natural_unknown = query_family == ""
    for method_index, method in enumerate(METHODS):
        natural_score = query_all[
            query_all["task"].eq("natural_unmatched")
            & query_all["method"].eq(method)
        ].sort_values("src_index")
        predicted = natural_score["predicted_family"].astype(str).to_numpy()
        for score_index, (score, confidence_column, accepted_column) in enumerate(
            SCORE_SPECS
        ):
            confidence = natural_score[confidence_column].to_numpy(float)
            accepted = natural_score[accepted_column].to_numpy(bool)
            for donor_index, donor in enumerate(donor_inventory):
                local = np.flatnonzero(query.donors.astype(str) == donor)
                values = _metric_values(
                    confidence[local],
                    accepted[local],
                    predicted[local],
                    query_family[local],
                    natural_unknown[local],
                )
                natural_rows.append(
                    {
                        "method": method,
                        "score": score,
                        "src_donor": donor,
                        **values,
                    }
                )
                natural_inner[(method, score)].append(
                    _inner_bootstrap(
                        confidence[local],
                        accepted[local],
                        predicted[local],
                        query_family[local],
                        natural_unknown[local],
                        args.seed
                        + 1000000 * score_index
                        + 1000 * method_index
                        + donor_index,
                    )
                )
            for subclass in sorted(
                np.unique(query_raw[natural_unknown]).tolist()
            ):
                local = query_raw == subclass
                for donor in donor_inventory:
                    block = local & (query.donors.astype(str) == donor)
                    if not block.any():
                        continue
                    subclass_rows.append(
                        {
                            "method": method,
                            "score": score,
                            "raw_subclass": subclass,
                            "src_donor": donor,
                            "cells": int(block.sum()),
                            "mean_confidence": float(confidence[block].mean()),
                            "rejection": float((~accepted[block]).mean()),
                        }
                    )

            method_family_inner: list[list[np.ndarray]] = []
            for family_index, holdout in enumerate(frozen_holdouts):
                task_score = query_all[
                    query_all["task"].eq(f"holdout:{holdout}")
                    & query_all["method"].eq(method)
                ].sort_values("src_index")
                confidence_task = task_score[confidence_column].to_numpy(float)
                accepted_task = task_score[accepted_column].to_numpy(bool)
                predicted_task = (
                    task_score["predicted_family"].astype(str).to_numpy()
                )
                covered = query_family != ""
                unknown_task = query_family == holdout
                donor_inner: list[np.ndarray] = []
                for donor_index, donor in enumerate(donor_inventory):
                    local = np.flatnonzero(
                        covered & (query.donors.astype(str) == donor)
                    )
                    values = _metric_values(
                        confidence_task[local],
                        accepted_task[local],
                        predicted_task[local],
                        query_family[local],
                        unknown_task[local],
                    )
                    family_rows.append(
                        {
                            "method": method,
                            "score": score,
                            "holdout_family": holdout,
                            "src_donor": donor,
                            "unknown_cells": int(unknown_task[local].sum()),
                            "known_cells": int((~unknown_task[local]).sum()),
                            **values,
                        }
                    )
                    donor_inner.append(
                        _inner_bootstrap(
                            confidence_task[local],
                            accepted_task[local],
                            predicted_task[local],
                            query_family[local],
                            unknown_task[local],
                            args.seed
                            + 10000000 * score_index
                            + 100000 * method_index
                            + 1000 * family_index
                            + donor_index,
                        )
                    )
                method_family_inner.append(donor_inner)
            controlled_inner[(method, score)] = method_family_inner

    natural_frame = pd.DataFrame(natural_rows)
    family_frame = pd.DataFrame(family_rows)
    summary_rows: list[dict[str, object]] = []
    for method_index, method in enumerate(METHODS):
        for score_index, (score, _, _) in enumerate(SCORE_SPECS):
            selected = natural_frame["method"].eq(method) & natural_frame[
                "score"
            ].eq(score)
            point = natural_frame[selected]
            draws = _natural_inference(
                np.stack(natural_inner[(method, score)]),
                args.bootstrap_replicates,
                args.seed + 10000 + 100 * method_index + score_index,
            )
            summary_rows.append(
                _summary_row("natural_unmatched", method, score, point, draws)
            )
            selected = family_frame["method"].eq(method) & family_frame[
                "score"
            ].eq(score)
            point = family_frame[selected]
            draws = _controlled_inference(
                np.asarray(controlled_inner[(method, score)]),
                args.bootstrap_replicates,
                args.seed + 20000 + 100 * method_index + score_index,
            )
            summary_rows.append(
                _summary_row(
                    "controlled_family_holdout", method, score, point, draws
                )
            )
    summary = pd.DataFrame(summary_rows)
    decision = _decision(summary, family_frame)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    natural_frame.to_csv(args.output_dir / "NATURAL_DONOR_METRICS.csv", index=False)
    family_frame.to_csv(args.output_dir / "CONTROLLED_FAMILY_DONOR_METRICS.csv", index=False)
    pd.DataFrame(subclass_rows).to_csv(
        args.output_dir / "NATURAL_UNMATCHED_SUBCLASS_METRICS.csv", index=False
    )
    summary.to_csv(args.output_dir / "SUMMARY_METRICS.csv", index=False)
    (args.output_dir / "DECISION.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    run_manifest = {
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "source_protocol_sha256": source.EXPECTED_PROTOCOL_SHA256,
        "source_asset_sha256": source_asset_hashes,
        "source_sample_audit_sha256": source_sample_hashes,
        "preoutcome_artifact_sha256": preoutcome_hashes,
        "query_labels_opened_only_after_preoutcome_manifest": True,
        "inner_cell_bootstraps_per_biological_block": INNER_BOOTSTRAPS,
        "outer_cluster_bootstraps": args.bootstrap_replicates,
        "query_labels_used_for_threshold": False,
        "query_confidence_distribution_used_for_threshold": False,
        "target_family_used_for_controlled_gallery_construction": True,
        "reported_score_inventory": [score for score, _, _ in SCORE_SPECS],
        "gates_use_primary_composite_only": True,
        "aurc_ties_are_averaged": True,
    }
    (args.output_dir / "RUN_MANIFEST.json").write_text(
        json.dumps(run_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / "REPORT.md").write_text(
        _report(summary, decision), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
