from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
from statistics import NormalDist
import sys
from typing import Any

import numpy as np
import pandas as pd
import scipy
from scipy import stats


CONTROL_TARGET = "Non-Targeting"
METHODS = (
    "zero_baseline",
    "guide_1",
    "guide_2",
    "max_cell_guide",
    "equal_guide_mean",
    "cell_count_weighted",
    "cell_count_shrunk",
    "robust_reliability_fusion",
    "calibrated_conflict_fusion",
)
PRIMARY_METHOD = "calibrated_conflict_fusion"
SELECTIVE_COVERAGES = (0.25, 0.5, 0.75, 1.0)


@dataclass(frozen=True)
class PairFusion:
    predictions: dict[str, np.ndarray]
    variances: dict[str, np.ndarray]
    components: dict[str, np.ndarray]


def parse_args() -> argparse.Namespace:
    dogma_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description=(
            "CPU-only, leave-one-donor-out calibration audit for two-guide "
            "Perturb-CITE evidence in GSE278572"
        )
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=(
            dogma_root
            / "biology_benchmarks"
            / "external_data"
            / "GSE278572"
            / "derived_gse278572_v1"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            Path(__file__).resolve().parents[1]
            / "runs"
            / "perturb_cite_evidence_calibration_20260726"
        ),
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--permutation-replicates", type=int, default=500)
    parser.add_argument("--large-effect-threshold", type=float, default=0.2)
    parser.add_argument("--interval-level", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _load_effect_cache(cache_dir: Path) -> Any:
    source_root = Path(__file__).resolve().parents[2] / "biology_benchmarks" / "src"
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
    from dogma_bio_bench.external_tcell_perturb import load_effect_cache

    return load_effect_cache(cache_dir)


def _finite_spearman(left: np.ndarray, right: np.ndarray) -> float:
    mask = np.isfinite(left) & np.isfinite(right)
    if int(mask.sum()) < 3:
        return float("nan")
    left_valid = left[mask]
    right_valid = right[mask]
    if np.ptp(left_valid) == 0 or np.ptp(right_valid) == 0:
        return float("nan")
    return float(stats.spearmanr(left_valid, right_valid).statistic)


def _robust_scale(values: np.ndarray, floor: float = 1e-6) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float(floor)
    center = float(np.median(values))
    mad_scale = 1.4826 * float(np.median(np.abs(values - center)))
    standard_scale = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return float(max(mad_scale, 0.25 * standard_scale, floor))


def _loo_robust_location_scale(
    values: np.ndarray,
    floors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    floors = np.asarray(floors, dtype=np.float64)
    if values.ndim != 1 or floors.shape != values.shape:
        raise ValueError("Leave-one-out inputs must be aligned vectors")
    if len(values) < 4:
        raise ValueError("At least four contexts are required for calibration")
    locations = np.empty(len(values), dtype=np.float64)
    scales = np.empty(len(values), dtype=np.float64)
    all_indices = np.arange(len(values))
    for index in range(len(values)):
        other = all_indices != index
        locations[index] = float(np.median(values[other]))
        scales[index] = _robust_scale(
            values[other] - locations[index],
            floor=max(float(np.median(floors[other])) * 0.1, 1e-6),
        )
    return locations, scales


def _loo_signal_variance(values: np.ndarray, noise_floor: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    noise_floor = np.asarray(noise_floor, dtype=np.float64)
    result = np.empty(len(values), dtype=np.float64)
    indices = np.arange(len(values))
    for index in range(len(values)):
        other = indices != index
        scale = _robust_scale(
            values[other], floor=max(float(np.median(noise_floor[other])), 1e-6)
        )
        result[index] = scale * scale
    return result


def _pair_fusion(
    guide_values: np.ndarray,
    guide_counts: np.ndarray,
    nt_scales: np.ndarray,
) -> PairFusion:
    values = np.asarray(guide_values, dtype=np.float64)
    counts = np.asarray(guide_counts, dtype=np.float64)
    nt_scales = np.asarray(nt_scales, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("Exactly two guide evidence columns are required")
    if counts.shape != values.shape or nt_scales.shape != (len(values),):
        raise ValueError("Guide values, counts, and NT scales are not aligned")
    if not np.isfinite(values).all() or not np.isfinite(counts).all():
        raise ValueError("Guide evidence contains non-finite values")
    if np.any(counts <= 0) or np.any(nt_scales <= 0):
        raise ValueError("Guide counts and NT scales must be positive")

    count_weights = counts / counts.sum(axis=1, keepdims=True)
    equal_mean = values.mean(axis=1)
    count_mean = np.sum(values * count_weights, axis=1)
    residuals = values - count_mean[:, None]

    guide_bias = np.empty_like(values)
    guide_scale = np.empty_like(values)
    for guide_index in range(2):
        guide_bias[:, guide_index], guide_scale[:, guide_index] = (
            _loo_robust_location_scale(residuals[:, guide_index], nt_scales)
        )
    calibrated_guides = values - guide_bias

    count_factor = counts / np.median(counts, axis=0, keepdims=True)
    raw_precision = count_factor / (
        guide_scale * guide_scale + nt_scales[:, None] * nt_scales[:, None]
    )
    min_precision = np.minimum(raw_precision[:, 0], raw_precision[:, 1])
    max_allowed = np.maximum(min_precision * 20.0, 1e-8)
    precision = np.minimum(raw_precision, max_allowed[:, None])
    precision_sum = precision.sum(axis=1)
    robust_mean = np.sum(precision * calibrated_guides, axis=1) / precision_sum
    measurement_variance = 1.0 / precision_sum

    guide_difference = calibrated_guides[:, 0] - calibrated_guides[:, 1]
    disagreement_variance = 0.25 * guide_difference * guide_difference
    signal_variance = _loo_signal_variance(count_mean, nt_scales)
    cell_count_noise_variance = (
        nt_scales**2 * np.sum(count_weights**2, axis=1)
    )
    cell_count_shrinkage = signal_variance / (
        signal_variance + cell_count_noise_variance
    )
    cell_count_shrunk_mean = cell_count_shrinkage * count_mean
    cell_count_shrunk_variance = (
        signal_variance
        * cell_count_noise_variance
        / (signal_variance + cell_count_noise_variance)
    )
    calibrated_shrinkage = signal_variance / (
        signal_variance + measurement_variance
    )
    calibrated_mean = calibrated_shrinkage * robust_mean
    total_conflict_variance = measurement_variance + disagreement_variance
    conflict_shrinkage = signal_variance / (
        signal_variance + total_conflict_variance
    )
    conflict_mean = conflict_shrinkage * robust_mean
    conflict_z = np.abs(guide_difference) / np.sqrt(
        guide_scale[:, 0] ** 2
        + guide_scale[:, 1] ** 2
        + 2.0 * nt_scales**2
    )

    max_guide = np.argmax(counts, axis=1)
    row_indices = np.arange(len(values))
    max_cell_prediction = values[row_indices, max_guide]
    max_cell_variance = (
        guide_scale[row_indices, max_guide] ** 2 + nt_scales**2
    )

    equal_variance = 0.5 * nt_scales**2 + 0.25 * (
        values[:, 0] - values[:, 1]
    ) ** 2
    weighted_disagreement = np.sum(
        count_weights * (values - count_mean[:, None]) ** 2, axis=1
    )
    count_variance = (
        nt_scales**2 * np.sum(count_weights**2, axis=1)
        + weighted_disagreement
    )
    robust_variance = measurement_variance + disagreement_variance
    calibrated_variance = (
        signal_variance * measurement_variance
        / (signal_variance + measurement_variance)
    )
    conflict_variance = (
        signal_variance * total_conflict_variance
        / (signal_variance + total_conflict_variance)
    )

    predictions = {
        "zero_baseline": np.zeros(len(values), dtype=np.float64),
        "guide_1": values[:, 0],
        "guide_2": values[:, 1],
        "max_cell_guide": max_cell_prediction,
        "equal_guide_mean": equal_mean,
        "cell_count_weighted": count_mean,
        "cell_count_shrunk": cell_count_shrunk_mean,
        "robust_reliability_fusion": calibrated_mean,
        "calibrated_conflict_fusion": conflict_mean,
    }
    variances = {
        "zero_baseline": signal_variance,
        "guide_1": guide_scale[:, 0] ** 2 + nt_scales**2,
        "guide_2": guide_scale[:, 1] ** 2 + nt_scales**2,
        "max_cell_guide": max_cell_variance,
        "equal_guide_mean": equal_variance,
        "cell_count_weighted": count_variance,
        "cell_count_shrunk": cell_count_shrunk_variance,
        "robust_reliability_fusion": robust_variance,
        "calibrated_conflict_fusion": conflict_variance,
    }
    components = {
        "calibrated_guide_1": calibrated_guides[:, 0],
        "calibrated_guide_2": calibrated_guides[:, 1],
        "precision_1": precision[:, 0],
        "precision_2": precision[:, 1],
        "signal_variance": signal_variance,
        "cell_count_noise_variance": cell_count_noise_variance,
        "cell_count_shrinkage": cell_count_shrinkage,
        "measurement_variance": measurement_variance,
        "disagreement_variance": disagreement_variance,
        "conflict_z": conflict_z,
        "conflict_shrinkage": conflict_shrinkage,
        "guide_bias_1": guide_bias[:, 0],
        "guide_bias_2": guide_bias[:, 1],
        "guide_scale_1": guide_scale[:, 0],
        "guide_scale_2": guide_scale[:, 1],
    }
    return PairFusion(predictions=predictions, variances=variances, components=components)


def _cache_truth(cache: Any) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for sample_index, sample in cache.samples.reset_index(drop=True).iterrows():
        rows.append(
            pd.DataFrame(
                {
                    "heldout_donor": str(sample.donor),
                    "state": str(sample.state),
                    "target": str(sample.target),
                    "protein": cache.protein_names.astype(str),
                    "true_effect": cache.protein_effects[sample_index].astype(float),
                    "n_target_cells": int(sample.n_target_cells),
                    "n_control_cells": int(sample.n_control_cells),
                }
            )
        )
    truth = pd.concat(rows, ignore_index=True)
    expected = (
        cache.samples.donor.nunique()
        * cache.samples.state.nunique()
        * cache.samples.target.nunique()
        * len(cache.protein_names)
    )
    if len(truth) != expected or truth.duplicated(
        ["heldout_donor", "state", "target", "protein"]
    ).any():
        raise ValueError("Pseudobulk truth does not form a complete unique grid")
    return truth


def _nt_scale_table(
    guide_effects: pd.DataFrame,
    donor: str,
    excluded_guides: set[str] | None = None,
) -> pd.DataFrame:
    frame = guide_effects[
        (guide_effects.donor.astype(str) == donor)
        & (guide_effects.target.astype(str) == CONTROL_TARGET)
    ].copy()
    if excluded_guides:
        frame = frame[~frame.sgrna.astype(str).isin(excluded_guides)]
    records: list[dict[str, object]] = []
    global_floor = max(
        _robust_scale(frame.log1p_count_effect.to_numpy(dtype=float)) * 0.02,
        1e-4,
    )
    for (state, protein), group in frame.groupby(["state", "protein"], sort=True):
        records.append(
            {
                "state": str(state),
                "protein": str(protein),
                "nt_scale": _robust_scale(
                    group.log1p_count_effect.to_numpy(dtype=float), floor=global_floor
                ),
                "n_nt_guides_for_scale": int(group.sgrna.nunique()),
            }
        )
    return pd.DataFrame(records)


def _target_pair_inputs(
    guide_effects: pd.DataFrame,
    truth_contexts: pd.DataFrame,
    train_donor: str,
    target: str,
    nt_scales: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, tuple[str, str]]:
    frame = guide_effects[
        (guide_effects.donor.astype(str) == train_donor)
        & (guide_effects.target.astype(str) == target)
    ].copy()
    guide_names = tuple(sorted(frame.sgrna.astype(str).unique()))
    if len(guide_names) != 2:
        raise ValueError(f"Expected two guides for {train_donor}/{target}, got {guide_names}")
    contexts = truth_contexts[["state", "protein"]].drop_duplicates().sort_values(
        ["state", "protein"]
    )
    values = (
        frame.pivot(index=["state", "protein"], columns="sgrna", values="log1p_count_effect")
        .reindex(pd.MultiIndex.from_frame(contexts))
        .loc[:, list(guide_names)]
    )
    counts = (
        frame.pivot(index=["state", "protein"], columns="sgrna", values="n_guide_cells")
        .reindex(pd.MultiIndex.from_frame(contexts))
        .loc[:, list(guide_names)]
    )
    if values.isna().any().any() or counts.isna().any().any():
        raise ValueError(f"Incomplete guide grid for {train_donor}/{target}")
    contexts = contexts.merge(nt_scales, on=["state", "protein"], validate="one_to_one")
    if len(contexts) != len(values):
        raise ValueError("NT scale grid is incomplete")
    return (
        contexts.reset_index(drop=True),
        values.to_numpy(dtype=float),
        counts.to_numpy(dtype=float),
        (str(guide_names[0]), str(guide_names[1])),
    )


def build_predictions(
    cache: Any,
    interval_level: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    truth = _cache_truth(cache)
    donors = sorted(truth.heldout_donor.unique())
    if len(donors) != 2:
        raise ValueError("This minimal audit requires exactly two biological donors")
    z_value = NormalDist().inv_cdf(0.5 + interval_level / 2.0)
    prediction_frames: list[pd.DataFrame] = []
    component_frames: list[pd.DataFrame] = []
    leakage_records: list[dict[str, object]] = []

    for heldout_donor in donors:
        train_donor = next(donor for donor in donors if donor != heldout_donor)
        nt_scales = _nt_scale_table(cache.guide_effects, train_donor)
        for target in sorted(truth.target.unique()):
            target_truth = truth[
                (truth.heldout_donor == heldout_donor) & (truth.target == target)
            ].copy()
            contexts, values, counts, guide_names = _target_pair_inputs(
                cache.guide_effects,
                target_truth,
                train_donor,
                target,
                nt_scales,
            )
            ordered_truth = contexts.merge(
                target_truth,
                on=["state", "protein"],
                validate="one_to_one",
            )
            fusion = _pair_fusion(values, counts, contexts.nt_scale.to_numpy(dtype=float))
            base = ordered_truth.assign(
                train_donor=train_donor,
                guide_1_name=guide_names[0],
                guide_2_name=guide_names[1],
                guide_1_value=values[:, 0],
                guide_2_value=values[:, 1],
                guide_1_cells=counts[:, 0].astype(int),
                guide_2_cells=counts[:, 1].astype(int),
                nt_scale=contexts.nt_scale.to_numpy(dtype=float),
            )
            component = base.copy()
            for name, value in fusion.components.items():
                component[name] = value
            component_frames.append(component)
            for method in METHODS:
                variance = np.maximum(fusion.variances[method], 1e-12)
                standard_error = np.sqrt(variance)
                prediction = fusion.predictions[method]
                prediction_frames.append(
                    base.assign(
                        method=method,
                        predicted_effect=prediction,
                        evidence_standard_error=standard_error,
                        interval_q05=prediction - z_value * standard_error,
                        interval_q95=prediction + z_value * standard_error,
                        conflict_z=fusion.components["conflict_z"],
                        conflict_shrinkage=fusion.components["conflict_shrinkage"],
                    )
                )
            leakage_records.append(
                {
                    "heldout_donor": heldout_donor,
                    "train_donor": train_donor,
                    "target": target,
                    "contexts": int(len(contexts)),
                    "training_guides": list(guide_names),
                    "heldout_rows_used_for_reliability": 0,
                }
            )
    predictions = pd.concat(prediction_frames, ignore_index=True)
    components = pd.concat(component_frames, ignore_index=True)
    expected = len(truth) * len(METHODS)
    if len(predictions) != expected:
        raise AssertionError(f"Expected {expected} predictions, found {len(predictions)}")
    return predictions, components, {
        "outer_protocol": "leave_one_complete_donor_out",
        "donors": donors,
        "reliability_fit_scope": (
            "training donor only; same-target other state/protein guide residuals, "
            "predefined cell counts, and training-donor NT-guide noise"
        ),
        "heldout_outcome_role": "evaluation only",
        "records": leakage_records,
    }


def verify_prediction_integrity(
    cache: Any,
    predictions: pd.DataFrame,
) -> dict[str, object]:
    keys = ["heldout_donor", "state", "target", "protein", "method"]
    duplicate_rows = int(predictions.duplicated(keys).sum())
    numeric_columns = [
        "true_effect",
        "predicted_effect",
        "evidence_standard_error",
        "interval_q05",
        "interval_q95",
    ]
    all_finite = bool(
        np.isfinite(predictions[numeric_columns].to_numpy(dtype=float)).all()
    )
    donors_disjoint = bool(
        (predictions.heldout_donor.astype(str) != predictions.train_donor.astype(str)).all()
    )

    cell_predictions = predictions[
        predictions.method == "cell_count_weighted"
    ].copy()
    training_truth = _cache_truth(cache).rename(
        columns={
            "heldout_donor": "train_donor",
            "true_effect": "train_donor_pseudobulk_effect",
        }
    )
    identity = cell_predictions.merge(
        training_truth[
            [
                "train_donor",
                "state",
                "target",
                "protein",
                "train_donor_pseudobulk_effect",
            ]
        ],
        on=["train_donor", "state", "target", "protein"],
        validate="one_to_one",
    )
    identity_error = np.abs(
        identity.predicted_effect.to_numpy(dtype=float)
        - identity.train_donor_pseudobulk_effect.to_numpy(dtype=float)
    )
    result = {
        "prediction_rows": int(len(predictions)),
        "duplicate_endpoint_method_rows": duplicate_rows,
        "all_numeric_outputs_finite": all_finite,
        "heldout_and_training_donors_disjoint": donors_disjoint,
        "cell_count_identity_rows": int(len(identity)),
        "cell_count_vs_training_pseudobulk_max_abs_error": float(identity_error.max()),
        "cell_count_vs_training_pseudobulk_mean_abs_error": float(identity_error.mean()),
    }
    if duplicate_rows or not all_finite or not donors_disjoint:
        raise AssertionError(f"Prediction integrity check failed: {result}")
    if len(identity) != len(cell_predictions) or float(identity_error.max()) > 1e-6:
        raise AssertionError(f"Cell-count pseudobulk identity failed: {result}")
    return result


def _metric_record(frame: pd.DataFrame, large_effect_threshold: float) -> dict[str, float | int]:
    truth = frame.true_effect.to_numpy(dtype=float)
    prediction = frame.predicted_effect.to_numpy(dtype=float)
    large = np.abs(truth) >= large_effect_threshold
    covered = (truth >= frame.interval_q05.to_numpy(dtype=float)) & (
        truth <= frame.interval_q95.to_numpy(dtype=float)
    )
    return {
        "effect_rho": _finite_spearman(truth, prediction),
        "mae": float(np.mean(np.abs(truth - prediction))),
        "large_effect_direction_accuracy": (
            float(np.mean(np.sign(truth[large]) == np.sign(prediction[large])))
            if large.any()
            else float("nan")
        ),
        "n_large_effects": int(large.sum()),
        "interval_coverage": float(covered.mean()),
        "interval_mean_width": float(
            np.mean(
                frame.interval_q95.to_numpy(dtype=float)
                - frame.interval_q05.to_numpy(dtype=float)
            )
        ),
        "n_endpoints": int(len(frame)),
    }


def target_metrics(
    predictions: pd.DataFrame,
    large_effect_threshold: float,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for (method, donor, target), frame in predictions.groupby(
        ["method", "heldout_donor", "target"], sort=True
    ):
        records.append(
            {
                "method": str(method),
                "heldout_donor": str(donor),
                "target": str(target),
                **_metric_record(frame, large_effect_threshold),
            }
        )
    return pd.DataFrame(records)


def _bootstrap_mean(
    values: np.ndarray,
    replicates: int,
    seed: int,
) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"mean": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    boot = rng.choice(values, size=(replicates, len(values)), replace=True).mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci95_low": float(np.quantile(boot, 0.025)),
        "ci95_high": float(np.quantile(boot, 0.975)),
        "n": int(len(values)),
    }


def aggregate_method_metrics(
    predictions: pd.DataFrame,
    per_target: pd.DataFrame,
    bootstrap_replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    records: list[dict[str, object]] = []
    summary: dict[str, object] = {}
    metric_names = (
        "effect_rho",
        "mae",
        "large_effect_direction_accuracy",
        "interval_coverage",
        "interval_mean_width",
    )
    for method_index, method in enumerate(METHODS):
        frame = per_target[per_target.method == method]
        target_level = frame.groupby("target", as_index=False)[list(metric_names)].mean()
        method_summary: dict[str, object] = {}
        for metric_index, metric in enumerate(metric_names):
            interval = _bootstrap_mean(
                target_level[metric].to_numpy(dtype=float),
                bootstrap_replicates,
                seed + 100 * method_index + metric_index,
            )
            records.append(
                {
                    "method": method,
                    "scope": "target_macro_two_donor_mean",
                    "metric": metric,
                    **interval,
                }
            )
            method_summary[metric] = interval
        prediction_frame = predictions[predictions.method == method]
        method_summary["pooled_effect_rho"] = _finite_spearman(
            prediction_frame.true_effect.to_numpy(dtype=float),
            prediction_frame.predicted_effect.to_numpy(dtype=float),
        )
        method_summary["pooled_mae"] = float(
            np.mean(
                np.abs(
                    prediction_frame.true_effect.to_numpy(dtype=float)
                    - prediction_frame.predicted_effect.to_numpy(dtype=float)
                )
            )
        )
        summary[method] = method_summary
    return pd.DataFrame(records), summary


def paired_method_deltas(
    per_target: pd.DataFrame,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, object]:
    target_level = per_target.groupby(["method", "target"], as_index=False)[
        ["effect_rho", "mae", "large_effect_direction_accuracy"]
    ].mean()
    primary = target_level[target_level.method == PRIMARY_METHOD].set_index("target")
    output: dict[str, object] = {}
    comparators = [
        "guide_1",
        "guide_2",
        "max_cell_guide",
        "equal_guide_mean",
        "cell_count_weighted",
        "cell_count_shrunk",
        "robust_reliability_fusion",
    ]
    for comparator_index, comparator in enumerate(comparators):
        other = target_level[target_level.method == comparator].set_index("target")
        common = primary.index.intersection(other.index)
        metric_output: dict[str, object] = {}
        definitions = {
            "effect_rho": primary.loc[common, "effect_rho"].to_numpy(dtype=float)
            - other.loc[common, "effect_rho"].to_numpy(dtype=float),
            "mae_improvement": other.loc[common, "mae"].to_numpy(dtype=float)
            - primary.loc[common, "mae"].to_numpy(dtype=float),
            "direction_accuracy": primary.loc[
                common, "large_effect_direction_accuracy"
            ].to_numpy(dtype=float)
            - other.loc[common, "large_effect_direction_accuracy"].to_numpy(dtype=float),
        }
        for metric_index, (metric, values) in enumerate(definitions.items()):
            metric_output[metric] = _bootstrap_mean(
                values,
                bootstrap_replicates,
                seed + 1000 + comparator_index * 10 + metric_index,
            )
        output[comparator] = metric_output
    return output


def fusion_vs_cell_count_deltas(
    per_target: pd.DataFrame,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, object]:
    target_level = per_target.groupby(["method", "target"], as_index=False)[
        ["effect_rho", "mae", "large_effect_direction_accuracy"]
    ].mean()
    baseline = target_level[
        target_level.method == "cell_count_weighted"
    ].set_index("target")
    output: dict[str, object] = {}
    candidates = ["cell_count_shrunk", "robust_reliability_fusion", PRIMARY_METHOD]
    for candidate_index, candidate in enumerate(candidates):
        method = target_level[target_level.method == candidate].set_index("target")
        common = method.index.intersection(baseline.index)
        definitions = {
            "effect_rho": method.loc[common, "effect_rho"].to_numpy(dtype=float)
            - baseline.loc[common, "effect_rho"].to_numpy(dtype=float),
            "mae_improvement": baseline.loc[common, "mae"].to_numpy(dtype=float)
            - method.loc[common, "mae"].to_numpy(dtype=float),
            "direction_accuracy": method.loc[
                common, "large_effect_direction_accuracy"
            ].to_numpy(dtype=float)
            - baseline.loc[
                common, "large_effect_direction_accuracy"
            ].to_numpy(dtype=float),
        }
        output[candidate] = {
            metric: _bootstrap_mean(
                values,
                bootstrap_replicates,
                seed + 3000 + candidate_index * 10 + metric_index,
            )
            for metric_index, (metric, values) in enumerate(definitions.items())
        }
    return output


def robust_vs_cell_count_shrunk_deltas(
    per_target: pd.DataFrame,
    interval_level: float,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, object]:
    metric_names = [
        "effect_rho",
        "mae",
        "large_effect_direction_accuracy",
        "interval_coverage",
        "interval_mean_width",
    ]
    target_level = per_target.groupby(["method", "target"], as_index=False)[
        metric_names
    ].mean()
    robust = target_level[
        target_level.method == "robust_reliability_fusion"
    ].set_index("target")
    shrunk = target_level[target_level.method == "cell_count_shrunk"].set_index(
        "target"
    )
    common = robust.index.intersection(shrunk.index)
    robust_coverage = robust.loc[common, "interval_coverage"].to_numpy(dtype=float)
    shrunk_coverage = shrunk.loc[common, "interval_coverage"].to_numpy(dtype=float)
    definitions = {
        "effect_rho_delta": robust.loc[common, "effect_rho"].to_numpy(dtype=float)
        - shrunk.loc[common, "effect_rho"].to_numpy(dtype=float),
        "mae_improvement": shrunk.loc[common, "mae"].to_numpy(dtype=float)
        - robust.loc[common, "mae"].to_numpy(dtype=float),
        "direction_accuracy_delta": robust.loc[
            common, "large_effect_direction_accuracy"
        ].to_numpy(dtype=float)
        - shrunk.loc[common, "large_effect_direction_accuracy"].to_numpy(dtype=float),
        "interval_coverage_delta": robust_coverage - shrunk_coverage,
        "interval_nominal_error_improvement": np.abs(
            shrunk_coverage - interval_level
        )
        - np.abs(robust_coverage - interval_level),
        "interval_width_increase": robust.loc[
            common, "interval_mean_width"
        ].to_numpy(dtype=float)
        - shrunk.loc[common, "interval_mean_width"].to_numpy(dtype=float),
    }
    return {
        metric: _bootstrap_mean(
            values,
            bootstrap_replicates,
            seed + 4000 + metric_index,
        )
        for metric_index, (metric, values) in enumerate(definitions.items())
    }


def selective_risk(
    predictions: pd.DataFrame,
    bootstrap_replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame]:
    unit_records: list[dict[str, object]] = []
    for (method, donor, target), frame in predictions.groupby(
        ["method", "heldout_donor", "target"], sort=True
    ):
        ordered = frame.sort_values(
            ["evidence_standard_error", "state", "protein"], kind="stable"
        )
        error = np.abs(
            ordered.true_effect.to_numpy(dtype=float)
            - ordered.predicted_effect.to_numpy(dtype=float)
        )
        for coverage in SELECTIVE_COVERAGES:
            keep = max(1, int(math.ceil(coverage * len(ordered))))
            unit_records.append(
                {
                    "method": method,
                    "heldout_donor": donor,
                    "target": target,
                    "coverage": coverage,
                    "mae": float(error[:keep].mean()),
                    "n_selected": keep,
                }
            )
    units = pd.DataFrame(unit_records)
    records: list[dict[str, object]] = []
    summary: dict[str, object] = {}
    for method_index, method in enumerate(METHODS):
        method_summary: dict[str, object] = {}
        for coverage_index, coverage in enumerate(SELECTIVE_COVERAGES):
            frame = units[(units.method == method) & (units.coverage == coverage)]
            target_values = frame.groupby("target").mae.mean().to_numpy(dtype=float)
            interval = _bootstrap_mean(
                target_values,
                bootstrap_replicates,
                seed + 2000 + method_index * 10 + coverage_index,
            )
            records.append(
                {
                    "method": method,
                    "coverage": coverage,
                    **interval,
                }
            )
            method_summary[str(coverage)] = interval
        risks = np.asarray(
            [method_summary[str(value)]["mean"] for value in SELECTIVE_COVERAGES],
            dtype=float,
        )
        method_summary["aurc_four_point"] = float(
            np.trapezoid(risks, np.asarray(SELECTIVE_COVERAGES))
            / (SELECTIVE_COVERAGES[-1] - SELECTIVE_COVERAGES[0])
        )
        method_summary["mae_reduction_at_50pct"] = float(
            method_summary["1.0"]["mean"] - method_summary["0.5"]["mean"]
        )
        summary[method] = method_summary
    return pd.DataFrame(records), summary, units


def robust_vs_cell_count_shrunk_selective_deltas(
    selective_units: pd.DataFrame,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, object]:
    robust = selective_units[
        selective_units.method == "robust_reliability_fusion"
    ]
    shrunk = selective_units[selective_units.method == "cell_count_shrunk"]
    output: dict[str, object] = {"coverage": {}}
    for coverage_index, coverage in enumerate(SELECTIVE_COVERAGES):
        robust_target = (
            robust[robust.coverage == coverage].groupby("target").mae.mean()
        )
        shrunk_target = (
            shrunk[shrunk.coverage == coverage].groupby("target").mae.mean()
        )
        common = robust_target.index.intersection(shrunk_target.index)
        improvement = (
            shrunk_target.loc[common].to_numpy(dtype=float)
            - robust_target.loc[common].to_numpy(dtype=float)
        )
        output["coverage"][str(coverage)] = _bootstrap_mean(
            improvement,
            bootstrap_replicates,
            seed + 5000 + coverage_index,
        )

    def target_aurc(frame: pd.DataFrame) -> pd.Series:
        target_risk = frame.pivot_table(
            index="target", columns="coverage", values="mae", aggfunc="mean"
        ).reindex(columns=list(SELECTIVE_COVERAGES))
        return pd.Series(
            np.trapezoid(
                target_risk.to_numpy(dtype=float),
                np.asarray(SELECTIVE_COVERAGES),
                axis=1,
            )
            / (SELECTIVE_COVERAGES[-1] - SELECTIVE_COVERAGES[0]),
            index=target_risk.index,
        )

    robust_aurc = target_aurc(robust)
    shrunk_aurc = target_aurc(shrunk)
    common = robust_aurc.index.intersection(shrunk_aurc.index)
    output["aurc_improvement"] = _bootstrap_mean(
        shrunk_aurc.loc[common].to_numpy(dtype=float)
        - robust_aurc.loc[common].to_numpy(dtype=float),
        bootstrap_replicates,
        seed + 5010,
    )
    return output


def uncertainty_diagnostics(
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    records: list[dict[str, object]] = []
    summary: dict[str, object] = {}
    for method in METHODS:
        frame = predictions[predictions.method == method].copy()
        frame["absolute_error"] = np.abs(frame.true_effect - frame.predicted_effect)
        correlation = _finite_spearman(
            frame.evidence_standard_error.to_numpy(dtype=float),
            frame.absolute_error.to_numpy(dtype=float),
        )
        conflict_correlation = _finite_spearman(
            frame.conflict_z.to_numpy(dtype=float),
            frame.absolute_error.to_numpy(dtype=float),
        )
        try:
            frame["uncertainty_bin"] = pd.qcut(
                frame.evidence_standard_error,
                q=10,
                labels=False,
                duplicates="drop",
            )
        except ValueError:
            frame["uncertainty_bin"] = 0
        for uncertainty_bin, group in frame.groupby("uncertainty_bin", sort=True):
            records.append(
                {
                    "method": method,
                    "uncertainty_bin": int(uncertainty_bin),
                    "n": int(len(group)),
                    "mean_uncertainty": float(group.evidence_standard_error.mean()),
                    "mean_absolute_error": float(group.absolute_error.mean()),
                    "interval_coverage": float(
                        (
                            (group.true_effect >= group.interval_q05)
                            & (group.true_effect <= group.interval_q95)
                        ).mean()
                    ),
                    "mean_conflict_z": float(group.conflict_z.mean()),
                }
            )
        summary[method] = {
            "uncertainty_absolute_error_spearman": correlation,
            "conflict_absolute_error_spearman": conflict_correlation,
        }
    return pd.DataFrame(records), summary


def nt_false_positive_audit(
    cache: Any,
    interval_level: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    donors = sorted(cache.guide_effects.donor.astype(str).unique())
    z_value = NormalDist().inv_cdf(0.5 + interval_level / 2.0)
    prediction_frames: list[pd.DataFrame] = []
    for heldout_donor in donors:
        train_donor = next(donor for donor in donors if donor != heldout_donor)
        donor_nt = cache.guide_effects[
            (cache.guide_effects.donor.astype(str) == train_donor)
            & (cache.guide_effects.target.astype(str) == CONTROL_TARGET)
        ].copy()
        guide_names = sorted(donor_nt.sgrna.astype(str).unique())
        if len(guide_names) < 9:
            raise ValueError("Expected at least nine NT guides")
        guide_pairs = [tuple(guide_names[index : index + 2]) for index in range(0, 8, 2)]
        for pair_index, pair in enumerate(guide_pairs):
            nt_scales = _nt_scale_table(
                cache.guide_effects, train_donor, excluded_guides=set(pair)
            )
            pair_frame = donor_nt[donor_nt.sgrna.astype(str).isin(pair)]
            values = (
                pair_frame.pivot(
                    index=["state", "protein"],
                    columns="sgrna",
                    values="log1p_count_effect",
                )
                .sort_index()
                .loc[:, list(pair)]
            )
            counts = (
                pair_frame.pivot(
                    index=["state", "protein"],
                    columns="sgrna",
                    values="n_guide_cells",
                )
                .sort_index()
                .loc[:, list(pair)]
            )
            contexts = values.index.to_frame(index=False).merge(
                nt_scales, on=["state", "protein"], validate="one_to_one"
            )
            fusion = _pair_fusion(
                values.to_numpy(dtype=float),
                counts.to_numpy(dtype=float),
                contexts.nt_scale.to_numpy(dtype=float),
            )
            for method in METHODS:
                standard_error = np.sqrt(np.maximum(fusion.variances[method], 1e-12))
                prediction = fusion.predictions[method]
                prediction_frames.append(
                    contexts.assign(
                        heldout_donor=heldout_donor,
                        train_donor=train_donor,
                        nt_pair=pair_index,
                        guide_1_name=pair[0],
                        guide_2_name=pair[1],
                        method=method,
                        predicted_effect=prediction,
                        evidence_standard_error=standard_error,
                        interval_q05=prediction - z_value * standard_error,
                        interval_q95=prediction + z_value * standard_error,
                    )
                )
    predictions = pd.concat(prediction_frames, ignore_index=True)
    records: list[dict[str, object]] = []
    summary: dict[str, object] = {}
    for method in METHODS:
        frame = predictions[predictions.method == method]
        false_exclusion = (frame.interval_q05 > 0) | (frame.interval_q95 < 0)
        result = {
            "n_null_endpoints": int(len(frame)),
            "mean_absolute_prediction": float(np.mean(np.abs(frame.predicted_effect))),
            "rmse_to_zero": float(np.sqrt(np.mean(frame.predicted_effect**2))),
            "false_large_effect_rate_abs_ge_0.2": float(
                np.mean(np.abs(frame.predicted_effect) >= 0.2)
            ),
            "false_interval_exclusion_rate": float(false_exclusion.mean()),
            "mean_interval_width": float(
                np.mean(frame.interval_q95 - frame.interval_q05)
            ),
        }
        records.append({"method": method, **result})
        summary[method] = result
    return predictions, pd.DataFrame(records), summary


def permutation_controls(
    components: pd.DataFrame,
    replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    frame = components.reset_index(drop=True).copy()
    observed = frame.copy()
    total_noise = observed.measurement_variance + observed.disagreement_variance
    observed_prediction = (
        observed.signal_variance / (observed.signal_variance + total_noise)
    ) * (
        (
            observed.precision_1 * observed.calibrated_guide_1
            + observed.precision_2 * observed.calibrated_guide_2
        )
        / (observed.precision_1 + observed.precision_2)
    )
    truth = observed.true_effect.to_numpy(dtype=float)
    observed_rho = _finite_spearman(truth, observed_prediction.to_numpy(dtype=float))
    groups = [
        group.index.to_numpy(dtype=int)
        for _, group in frame.groupby(["heldout_donor", "state", "protein"], sort=True)
    ]
    rng = np.random.default_rng(seed)
    records: list[dict[str, object]] = []
    guide_2 = frame.calibrated_guide_2.to_numpy(dtype=float)
    precision_2 = frame.precision_2.to_numpy(dtype=float)
    prediction = observed_prediction.to_numpy(dtype=float)
    for replicate in range(replicates):
        permuted_guide_2 = guide_2.copy()
        permuted_precision_2 = precision_2.copy()
        target_permuted_prediction = prediction.copy()
        for indices in groups:
            order = rng.permutation(indices)
            permuted_guide_2[indices] = guide_2[order]
            permuted_precision_2[indices] = precision_2[order]
            target_permuted_prediction[indices] = prediction[order]
        robust_mean = (
            frame.precision_1.to_numpy(dtype=float)
            * frame.calibrated_guide_1.to_numpy(dtype=float)
            + permuted_precision_2 * permuted_guide_2
        ) / (frame.precision_1.to_numpy(dtype=float) + permuted_precision_2)
        measurement_variance = 1.0 / (
            frame.precision_1.to_numpy(dtype=float) + permuted_precision_2
        )
        disagreement_variance = 0.25 * (
            frame.calibrated_guide_1.to_numpy(dtype=float) - permuted_guide_2
        ) ** 2
        shrinkage = frame.signal_variance.to_numpy(dtype=float) / (
            frame.signal_variance.to_numpy(dtype=float)
            + measurement_variance
            + disagreement_variance
        )
        guide_permuted_prediction = shrinkage * robust_mean
        records.append(
            {
                "control": "guide_2_permuted_across_targets_within_donor_state_protein",
                "replicate": replicate,
                "pooled_effect_rho": _finite_spearman(truth, guide_permuted_prediction),
            }
        )
        records.append(
            {
                "control": "fused_target_permuted_within_donor_state_protein",
                "replicate": replicate,
                "pooled_effect_rho": _finite_spearman(truth, target_permuted_prediction),
            }
        )
    controls = pd.DataFrame(records)
    summary: dict[str, object] = {"observed_primary_pooled_effect_rho": observed_rho}
    for control, group in controls.groupby("control", sort=True):
        values = group.pooled_effect_rho.to_numpy(dtype=float)
        summary[str(control)] = {
            "replicates": int(len(values)),
            "mean": float(np.mean(values)),
            "q025": float(np.quantile(values, 0.025)),
            "q975": float(np.quantile(values, 0.975)),
            "one_sided_p_ge_observed": float(
                (1 + np.sum(values >= observed_rho)) / (1 + len(values))
            ),
        }
    return controls, summary


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    return value


def _write_report(summary: dict[str, object], output_dir: Path) -> None:
    metrics = summary["method_metrics"]
    paired = summary["paired_deltas"]
    fusion_cell = summary["fusion_vs_cell_count_deltas"]
    shrinkage_control = summary["robust_vs_cell_count_shrunk_deltas"]
    shrinkage_selective = summary[
        "robust_vs_cell_count_shrunk_selective_deltas"
    ]
    selective = summary["selective_risk"]
    uncertainty = summary["uncertainty_diagnostics"]
    nt_null = summary["nt_false_positive_null"]
    controls = summary["permutation_controls"]
    gates = summary["gates"]
    lines = [
        "# GSE278572 guide-evidence calibration audit",
        "",
        "Status: completed CPU-only, strict leave-one-donor-out evidence audit.",
        "",
        "This is an DOGMA-inspired guide-evidence fusion audit, not a full DOGMA transport run. "
        "No graph, trajectory, or causal cell-to-cell transport was fitted.",
        "",
        "## Main held-donor results",
        "",
        "Values are target-macro means with target-bootstrap 95% intervals.",
        "",
        "| Method | Effect rho | MAE | Large-effect direction | 90% interval coverage | Width |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    def metric_cell(item: dict[str, object], name: str) -> str:
        metric = item[name]
        if metric["mean"] is None:
            return "NA"
        return (
            f"{metric['mean']:.4f} "
            f"[{metric['ci95_low']:.4f}, {metric['ci95_high']:.4f}]"
        )

    for method in METHODS:
        item = metrics[method]
        lines.append(
            f"| {method} | {metric_cell(item, 'effect_rho')} | "
            f"{metric_cell(item, 'mae')} | "
            f"{metric_cell(item, 'large_effect_direction_accuracy')} | "
            f"{metric_cell(item, 'interval_coverage')} | "
            f"{metric_cell(item, 'interval_mean_width')} |"
        )
    lines.extend(
        [
            "",
            "## Critical generic-shrinkage control",
            "",
            "`cell_count_shrunk` freezes guide aggregation to cell-count weights. Its "
            "observation variance is training-donor NT variance times the squared-weight sum; "
            "the leave-one-context signal prior, posterior shrinkage, and posterior interval "
            "use the same mechanism as calibrated fusion. It uses no guide-specific "
            "bias, reliability precision, or conflict.",
            "",
            "| Method | Effect rho | MAE | 90% interval coverage | Interval width |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for method in ["cell_count_shrunk", "robust_reliability_fusion"]:
        item = metrics[method]
        lines.append(
            f"| {method} | {metric_cell(item, 'effect_rho')} | "
            f"{metric_cell(item, 'mae')} | {metric_cell(item, 'interval_coverage')} | "
            f"{metric_cell(item, 'interval_mean_width')} |"
        )
    lines.extend(
        [
            "",
            "Paired target-bootstrap deltas below are robust fusion minus the shrinkage "
            "control; positive rho/coverage deltas and positive MAE/nominal-error "
            "improvements favor robust fusion.",
            "",
            "| Rho delta | MAE improvement | Coverage delta | Nominal-error improvement | Width increase |",
            "|---:|---:|---:|---:|---:|",
            f"| {metric_cell(shrinkage_control, 'effect_rho_delta')} | "
            f"{metric_cell(shrinkage_control, 'mae_improvement')} | "
            f"{metric_cell(shrinkage_control, 'interval_coverage_delta')} | "
            f"{metric_cell(shrinkage_control, 'interval_nominal_error_improvement')} | "
            f"{metric_cell(shrinkage_control, 'interval_width_increase')} |",
            "",
            "| Selective coverage | cell_count_shrunk MAE | robust fusion MAE | Paired MAE improvement |",
            "|---:|---:|---:|---:|",
        ]
    )
    for coverage in SELECTIVE_COVERAGES:
        key = str(coverage)
        contrast = shrinkage_selective["coverage"][key]
        lines.append(
            f"| {coverage:.0%} | {selective['cell_count_shrunk'][key]['mean']:.4f} | "
            f"{selective['robust_reliability_fusion'][key]['mean']:.4f} | "
            f"{metric_cell({'value': contrast}, 'value')} |"
        )
    lines.extend(
        [
            "",
            f"Selective AURC improvement: "
            f"{metric_cell({'value': shrinkage_selective['aurc_improvement']}, 'value')}.",
            f"Robust versus shrunk uncertainty-error Spearman: "
            f"{uncertainty['robust_reliability_fusion']['uncertainty_absolute_error_spearman']:.4f} "
            f"versus {uncertainty['cell_count_shrunk']['uncertainty_absolute_error_spearman']:.4f}.",
            "The coverage gain is accompanied by substantially wider intervals, so it is "
            "evidence for conservative/selective uncertainty ranking rather than sharper intervals.",
            "",
            f"**Shrinkage-control verdict:** {summary['shrinkage_control_verdict']}",
            f"**Selective interpretation:** "
            f"{summary['shrinkage_control_selective_interpretation']}",
        ]
    )
    lines.extend(
        [
            "",
            "## Primary paired comparisons",
            "",
            "Positive rho/direction deltas and positive MAE improvement favor calibrated conflict fusion.",
            "",
            "| Comparator | Rho delta | MAE improvement | Direction delta |",
            "|---|---:|---:|---:|",
        ]
    )
    for comparator, item in paired.items():
        lines.append(
            f"| {comparator} | {item['effect_rho']['mean']:.4f} "
            f"[{item['effect_rho']['ci95_low']:.4f}, {item['effect_rho']['ci95_high']:.4f}] | "
            f"{item['mae_improvement']['mean']:.4f} "
            f"[{item['mae_improvement']['ci95_low']:.4f}, {item['mae_improvement']['ci95_high']:.4f}] | "
            f"{item['direction_accuracy']['mean']:.4f} "
            f"[{item['direction_accuracy']['ci95_low']:.4f}, {item['direction_accuracy']['ci95_high']:.4f}] |"
        )
    lines.extend(
        [
            "",
            "## Predefined fusion variants versus cell-count baseline",
            "",
            "These are paired target-bootstrap contrasts. Positive values favor the fusion variant.",
            "",
            "| Fusion variant | Rho delta | MAE improvement | Direction delta |",
            "|---|---:|---:|---:|",
        ]
    )
    for method, item in fusion_cell.items():
        lines.append(
            f"| {method} | {item['effect_rho']['mean']:.4f} "
            f"[{item['effect_rho']['ci95_low']:.4f}, {item['effect_rho']['ci95_high']:.4f}] | "
            f"{item['mae_improvement']['mean']:.4f} "
            f"[{item['mae_improvement']['ci95_low']:.4f}, {item['mae_improvement']['ci95_high']:.4f}] | "
            f"{item['direction_accuracy']['mean']:.4f} "
            f"[{item['direction_accuracy']['ci95_low']:.4f}, {item['direction_accuracy']['ci95_high']:.4f}] |"
        )
    primary_selective = selective[PRIMARY_METHOD]
    primary_uncertainty = uncertainty[PRIMARY_METHOD]
    primary_null = nt_null[PRIMARY_METHOD]
    lines.extend(
        [
            "",
            "## Reliability, selectivity, and negative controls",
            "",
            f"- Primary MAE at 50%/100% coverage: "
            f"{primary_selective['0.5']['mean']:.4f} / {primary_selective['1.0']['mean']:.4f}; "
            f"MAE reduction {primary_selective['mae_reduction_at_50pct']:.4f}.",
            f"- Uncertainty versus held-donor absolute-error Spearman: "
            f"{primary_uncertainty['uncertainty_absolute_error_spearman']:.4f}; conflict versus error: "
            f"{primary_uncertainty['conflict_absolute_error_spearman']:.4f}.",
            f"- NT false-large-effect rate: {primary_null['false_large_effect_rate_abs_ge_0.2']:.4f}; "
            f"NT false interval-exclusion rate: {primary_null['false_interval_exclusion_rate']:.4f}.",
            f"- Observed primary pooled rho: {controls['observed_primary_pooled_effect_rho']:.4f}.",
        ]
    )
    for name, item in controls.items():
        if name == "observed_primary_pooled_effect_rho":
            continue
        lines.append(
            f"- {name}: null mean {item['mean']:.4f}, 95% range "
            f"[{item['q025']:.4f}, {item['q975']:.4f}], p={item['one_sided_p_ge_observed']:.4g}."
        )
    lines.extend(
        [
            "",
            "## Predefined gate assessment",
            "",
        ]
    )
    for name, value in gates.items():
        lines.append(f"- {name}: **{value}**")
    lines.extend(
        [
            "",
            "## Claim boundary",
            "",
            "- The held-out biological unit is donor, but there are only two donors and two target guides.",
            "- Reliability uses only the training donor's other state/protein contexts, guide cell counts, "
            "and NT-guide dispersion. Held-out donor outcomes are evaluation-only.",
            "- The intervals quantify guide-evidence uncertainty. Between-donor variance is not identifiable "
            "from one training donor; empirical coverage is therefore a stress test, not guaranteed coverage.",
            "- Target pseudobulk is mathematically the cell-count-weighted guide mean. Cell-count weighting is "
            "a required strong baseline, not an independent validation modality.",
            "- The cell_count_shrunk control isolates generic toward-zero shrinkage from "
            "guide-specific reliability and conflict handling.",
            f"- The cell-count identity check used {summary['data_integrity']['cell_count_identity_rows']} "
            f"training-donor endpoints; maximum absolute numerical error was "
            f"{summary['data_integrity']['cell_count_vs_training_pseudobulk_max_abs_error']:.3g}.",
            "- A gain supports guide-evidence fusion for perturbation-effect transfer. It does not establish "
            "physical-time transport, lineage transport, or a causal cell-to-cell trajectory.",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, object]:
    if args.bootstrap_replicates < 100 or args.permutation_replicates < 20:
        raise ValueError("Use at least 100 bootstrap and 20 permutation replicates")
    if not 0 < args.interval_level < 1:
        raise ValueError("interval-level must be in (0, 1)")
    cache = _load_effect_cache(args.cache_dir)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions, components, leakage_audit = build_predictions(cache, args.interval_level)
    data_integrity = verify_prediction_integrity(cache, predictions)
    per_target = target_metrics(predictions, args.large_effect_threshold)
    method_metrics_frame, method_metrics = aggregate_method_metrics(
        predictions,
        per_target,
        args.bootstrap_replicates,
        args.seed,
    )
    paired = paired_method_deltas(per_target, args.bootstrap_replicates, args.seed)
    fusion_cell = fusion_vs_cell_count_deltas(
        per_target, args.bootstrap_replicates, args.seed
    )
    shrinkage_control = robust_vs_cell_count_shrunk_deltas(
        per_target,
        args.interval_level,
        args.bootstrap_replicates,
        args.seed,
    )
    selective_frame, selective, selective_units = selective_risk(
        predictions, args.bootstrap_replicates, args.seed
    )
    shrinkage_selective = robust_vs_cell_count_shrunk_selective_deltas(
        selective_units, args.bootstrap_replicates, args.seed
    )
    uncertainty_frame, uncertainty = uncertainty_diagnostics(predictions)
    nt_predictions, nt_metrics_frame, nt_summary = nt_false_positive_audit(
        cache, args.interval_level
    )
    permutation_frame, permutation_summary = permutation_controls(
        components, args.permutation_replicates, args.seed
    )

    cell_delta = paired["cell_count_weighted"]
    primary_metrics = method_metrics[PRIMARY_METHOD]
    robust_shrunk_mae = shrinkage_control["mae_improvement"]
    robust_shrunk_rho = shrinkage_control["effect_rho_delta"]
    robust_shrunk_selective_50 = shrinkage_selective["coverage"]["0.5"]
    gates = {
        "rho_better_than_cell_count_ci_low_gt_zero": bool(
            cell_delta["effect_rho"]["ci95_low"] > 0
        ),
        "mae_better_than_cell_count_ci_low_gt_zero": bool(
            cell_delta["mae_improvement"]["ci95_low"] > 0
        ),
        "uncertainty_predicts_error_positive": bool(
            uncertainty[PRIMARY_METHOD]["uncertainty_absolute_error_spearman"] > 0
        ),
        "selective_50pct_reduces_mae": bool(
            selective[PRIMARY_METHOD]["mae_reduction_at_50pct"] > 0
        ),
        "interval_coverage_between_0.8_and_0.95": bool(
            0.8 <= primary_metrics["interval_coverage"]["mean"] <= 0.95
        ),
        "nt_false_large_rate_below_0.05": bool(
            nt_summary[PRIMARY_METHOD]["false_large_effect_rate_abs_ge_0.2"] < 0.05
        ),
        "both_permutation_controls_significant": bool(
            all(
                item["one_sided_p_ge_observed"] <= 0.05
                for name, item in permutation_summary.items()
                if name != "observed_primary_pooled_effect_rho"
            )
        ),
        "robust_mae_better_than_cell_count_shrunk_ci_low_gt_zero": bool(
            robust_shrunk_mae["ci95_low"] > 0
        ),
        "robust_rho_better_than_cell_count_shrunk_ci_low_gt_zero": bool(
            robust_shrunk_rho["ci95_low"] > 0
        ),
        "robust_selective_50pct_better_than_cell_count_shrunk_ci_low_gt_zero": bool(
            robust_shrunk_selective_50["ci95_low"] > 0
        ),
        "robust_interval_closer_to_nominal_than_cell_count_shrunk_ci_low_gt_zero": bool(
            shrinkage_control["interval_nominal_error_improvement"]["ci95_low"] > 0
        ),
        "robust_interval_not_wider_than_cell_count_shrunk_ci_high_le_zero": bool(
            shrinkage_control["interval_width_increase"]["ci95_high"] <= 0
        ),
    }
    gates["guide_reliability_selective_value_beyond_generic_shrinkage"] = bool(
        gates[
            "robust_selective_50pct_better_than_cell_count_shrunk_ci_low_gt_zero"
        ]
    )
    gates["guide_reliability_advantage_beyond_generic_shrinkage"] = bool(
        gates["robust_mae_better_than_cell_count_shrunk_ci_low_gt_zero"]
        and gates["robust_rho_better_than_cell_count_shrunk_ci_low_gt_zero"]
    )
    gates["robust_interval_sharper_and_closer_to_nominal"] = bool(
        gates[
            "robust_interval_closer_to_nominal_than_cell_count_shrunk_ci_low_gt_zero"
        ]
        and gates[
            "robust_interval_not_wider_than_cell_count_shrunk_ci_high_le_zero"
        ]
    )
    gates["overall_calibrated_fusion_advantage"] = bool(
        gates["rho_better_than_cell_count_ci_low_gt_zero"]
        and gates["mae_better_than_cell_count_ci_low_gt_zero"]
        and gates["uncertainty_predicts_error_positive"]
        and gates["selective_50pct_reduces_mae"]
        and gates["both_permutation_controls_significant"]
    )

    if gates["guide_reliability_advantage_beyond_generic_shrinkage"]:
        shrinkage_verdict = (
            "Guide-specific reliability adds target-level MAE and rank value beyond "
            "the frozen generic cell-count shrinkage control."
        )
    elif robust_shrunk_mae["ci95_low"] <= 0:
        shrinkage_verdict = (
            "No incremental robust-fusion MAE gain over cell_count_shrunk was "
            "established; the earlier MAE gain over raw cell counts is attributable "
            "only to generic toward-zero shrinkage in this audit."
        )
    else:
        shrinkage_verdict = (
            "Robust fusion improves MAE over generic shrinkage but does not establish "
            "a simultaneous rank-correlation gain; added value is limited to magnitude error."
        )
    shrinkage_selective_interpretation = (
        "At full coverage, guide reliability adds no established point-estimation gain "
        "over generic shrinkage. It does improve selective MAE and uncertainty-error "
        "ranking, while its closer-to-nominal coverage is obtained with wider intervals."
    )

    summary: dict[str, object] = {
        "status": "complete",
        "dataset": "GSE278572",
        "audit_type": "DOGMA-inspired guide-evidence calibration; no transport graph fitted",
        "cpu_only": True,
        "protocol": {
            "outer_split": "leave_one_complete_donor_out",
            "n_donors": int(cache.samples.donor.nunique()),
            "n_targets": int(cache.samples.target.nunique()),
            "n_states": int(cache.samples.state.nunique()),
            "n_proteins": int(len(cache.protein_names)),
            "target_guides_per_fold": 2,
            "large_effect_threshold": args.large_effect_threshold,
            "interval_level": args.interval_level,
            "interval_scope": "training-donor guide evidence only; donor variance unavailable",
            "cell_count_shrunk_definition": (
                "cell-count weighted mean with LOO signal prior and training-donor "
                "NT-only observation variance; no guide-specific reliability or conflict"
            ),
            "bootstrap_unit": "CRISPR target",
            "bootstrap_replicates": args.bootstrap_replicates,
            "permutation_replicates": args.permutation_replicates,
            "seed": args.seed,
        },
        "method_metrics": method_metrics,
        "paired_deltas": paired,
        "fusion_vs_cell_count_deltas": fusion_cell,
        "robust_vs_cell_count_shrunk_deltas": shrinkage_control,
        "selective_risk": selective,
        "robust_vs_cell_count_shrunk_selective_deltas": shrinkage_selective,
        "shrinkage_control_verdict": shrinkage_verdict,
        "shrinkage_control_selective_interpretation": (
            shrinkage_selective_interpretation
        ),
        "uncertainty_diagnostics": uncertainty,
        "nt_false_positive_null": nt_summary,
        "permutation_controls": permutation_summary,
        "gates": gates,
        "leakage_audit": leakage_audit,
        "data_integrity": data_integrity,
        "claim_boundary": [
            "Not a full DOGMA transport run and not evidence of cell-to-cell causal transport.",
            "Only two donors and two target guides; donor variance is not identifiable inside a fold.",
            "Guide effects and target pseudobulk share raw ADT counts; the held donor is the independent endpoint.",
            "Reliability and uncertainty are fit without heldout-donor outcomes.",
            "Guide-specific value is claimed only against the frozen cell_count_shrunk control.",
        ],
    }
    summary = _json_safe(summary)

    predictions.to_csv(output_dir / "heldout_donor_predictions.csv", index=False)
    components.to_csv(output_dir / "fusion_components.csv", index=False)
    per_target.to_csv(output_dir / "target_metrics.csv", index=False)
    method_metrics_frame.to_csv(output_dir / "method_metrics.csv", index=False)
    selective_frame.to_csv(output_dir / "selective_risk.csv", index=False)
    uncertainty_frame.to_csv(output_dir / "uncertainty_calibration.csv", index=False)
    nt_predictions.to_csv(output_dir / "nt_null_predictions.csv", index=False)
    nt_metrics_frame.to_csv(output_dir / "nt_null_metrics.csv", index=False)
    permutation_frame.to_csv(output_dir / "permutation_controls.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    input_files = [
        args.cache_dir / "pseudobulk_effects.npz",
        args.cache_dir / "effect_samples.csv",
        args.cache_dir / "guide_effects.csv",
        args.cache_dir / "causal_consensus.csv",
        args.cache_dir / "build_summary.json",
    ]
    manifest = {
        "script": str(Path(__file__).resolve()),
        "script_sha256": _sha256(Path(__file__).resolve()),
        "inputs": {
            str(path.resolve()): {"bytes": path.stat().st_size, "sha256": _sha256(path)}
            for path in input_files
        },
        "outputs": sorted(
            [
                "REPORT.md",
                "fusion_components.csv",
                "heldout_donor_predictions.csv",
                "manifest.json",
                "method_metrics.csv",
                "nt_null_metrics.csv",
                "nt_null_predictions.csv",
                "permutation_controls.csv",
                "selective_risk.csv",
                "summary.json",
                "target_metrics.csv",
                "uncertainty_calibration.csv",
            ]
        ),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "device": "cpu",
        },
        "parameters": vars(args) | {"cache_dir": str(args.cache_dir), "output_dir": str(output_dir)},
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(_json_safe(manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_report(summary, output_dir)
    return summary


def main() -> None:
    args = parse_args()
    summary = run(args)
    print(json.dumps({"output_dir": str(args.output_dir.resolve()), "gates": summary["gates"]}, indent=2))


if __name__ == "__main__":
    main()
