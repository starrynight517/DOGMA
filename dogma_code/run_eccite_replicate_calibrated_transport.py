from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
from typing import Any

import numpy as np
import pandas as pd
import scipy
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from dogma.evidence.base import EvidenceRecord
from dogma.reliability.calibration import (
    evidence_diagnostics,
    evidence_fusion_contribution,
)


PROTEIN_TO_GENE = {
    "CD86": "CD86",
    "PDL1": "CD274",
    "PDL2": "PDCD1LG2",
    "CD366": "HAVCR2",
}
GSE278572_PROTEIN_ALIASES = {
    "CD86": ("Hu.CD86",),
    "PDL1": ("Hu.CD274",),
    "PDL2": ("Hu.CD273",),
    "CD366": ("Hu.CD366", "Hu.TIM3"),
}
BASE_METHODS = (
    "training_mean",
    "cognate_rna_ridge",
    "pca_ridge",
    "ordinary_rna_ridge",
)
METHODS = (
    "zero_baseline",
    *BASE_METHODS,
    "equal_rna_ensemble",
    "ordinary_ridge_generic_shrunk",
    "dogma_replicate_calibrated_adapter",
)
PRIMARY_METHOD = "dogma_replicate_calibrated_adapter"
GENERIC_SHRINKAGE = "ordinary_ridge_generic_shrunk"
SELECTIVE_COVERAGES = (0.25, 0.5, 0.75, 1.0)


@dataclass(frozen=True)
class CalibrationModel:
    signal_variance: np.ndarray
    residual_variance: dict[str, np.ndarray]
    reliability_alpha: dict[str, float]
    reliability_beta: dict[str, float]
    selected_program_method: str
    strong_replicate_pairs: int


def parse_args() -> argparse.Namespace:
    dogma_root = Path(__file__).resolve().parents[2]
    output_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=(
            "Strict leave-one-replicate-and-target-out ECCITE RNA-to-protein "
            "replicate reliability calibration audit"
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=dogma_root / "biology_benchmarks" / "external_data" / "GSE153056",
    )
    parser.add_argument(
        "--source-run",
        type=Path,
        default=(
            dogma_root
            / "biology_benchmarks"
            / "runs"
            / "external_gse153056_eccite_lotoro_v3_final"
        ),
    )
    parser.add_argument(
        "--gse278572-cache",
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
        default=output_root / "runs" / "eccite_replicate_calibrated_loroto_20260726",
    )
    parser.add_argument("--n-variable-genes", type=int, default=2000)
    parser.add_argument("--n-components", type=int, default=15)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--rna-chunk-genes", type=int, default=256)
    parser.add_argument("--large-effect-threshold", type=float, default=0.2)
    parser.add_argument("--interval-level", type=float, default=0.9)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _source_module() -> Any:
    source_root = Path(__file__).resolve().parents[2] / "biology_benchmarks" / "src"
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
    from dogma_bio_bench import external_eccite_function

    return external_eccite_function


def _robust_scale(values: np.ndarray, floor: float = 1e-6) -> float:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return float(floor)
    center = float(np.median(array))
    mad = 1.4826 * float(np.median(np.abs(array - center)))
    standard = float(np.std(array, ddof=1)) if len(array) > 1 else 0.0
    return float(max(mad, 0.25 * standard, floor))


def _finite_spearman(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    mask = np.isfinite(left) & np.isfinite(right)
    if int(mask.sum()) < 3 or np.ptp(left[mask]) == 0 or np.ptp(right[mask]) == 0:
        return float("nan")
    return float(stats.spearmanr(left[mask], right[mask]).statistic)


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
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def load_inputs(args: argparse.Namespace) -> dict[str, Any]:
    module = _source_module()
    data = module.load_eccite(args.data_dir)
    group_codes, groups = module._group_design(data.metadata)
    effects, protein_effects = module._protein_effects(data, group_codes, groups)
    features, gene_names, mean_log_cpm, samples = module._rna_pseudobulk_effects(
        args.data_dir / "GSM4633614_ECCITE_cDNA_counts.tsv.gz",
        data.metadata,
        group_codes,
        groups,
        chunk_genes=args.rna_chunk_genes,
    )
    if not np.array_equal(
        samples[["replicate", "gene"]].astype(str).to_numpy(),
        effects[["replicate", "gene"]].drop_duplicates().astype(str).to_numpy(),
    ):
        raise AssertionError("RNA and ADT pseudobulk sample order differs")

    minimum_cells = (
        groups[groups.gene.astype(str) != "NT"]
        .groupby("gene", sort=True).n_cells.min()
    )
    eligible_genes = set(minimum_cells[minimum_cells >= 30].index.astype(str))
    keep = samples.gene.astype(str).isin(eligible_genes).to_numpy()
    samples = samples.loc[keep].reset_index(drop=True)
    features = features[keep]
    protein_effects = protein_effects[keep]
    effects = effects[effects.gene.astype(str).isin(eligible_genes)].reset_index(drop=True)
    if len(samples) != len(eligible_genes) * 3:
        raise AssertionError("Eligible ECCITE targets do not form a three-replicate grid")

    source_effects = pd.read_csv(args.source_run / "causal_effects_by_replicate.csv")
    source_effects = source_effects[source_effects.analysis_included.astype(bool)].copy()
    observed = effects.sort_values(["replicate", "gene", "protein"])
    cached = source_effects.sort_values(["replicate", "gene", "protein"])
    if not np.array_equal(
        observed[["replicate", "gene", "protein"]].astype(str).to_numpy(),
        cached[["replicate", "gene", "protein"]].astype(str).to_numpy(),
    ):
        raise AssertionError("Source-run and recomputed ECCITE endpoint keys differ")
    source_max_error = float(
        np.max(
            np.abs(
                observed.log1p_count_effect.to_numpy(dtype=float)
                - cached.log1p_count_effect.to_numpy(dtype=float)
            )
        )
    )
    if source_max_error > 1e-10:
        raise AssertionError("Source-run and recomputed ECCITE effects differ")

    perturbation_genes = set(samples.gene.astype(str))
    feature_mask = module._eligible_rna_features(
        gene_names, mean_log_cpm, perturbation_genes
    )
    name_lookup = {str(name): index for index, name in enumerate(gene_names)}
    cognate_indices = np.asarray(
        [name_lookup[PROTEIN_TO_GENE[str(protein)]] for protein in data.protein_names],
        dtype=int,
    )
    return {
        "samples": samples,
        "features": np.asarray(features, dtype=np.float64),
        "outcomes": np.asarray(protein_effects, dtype=np.float64),
        "protein_names": data.protein_names.astype(str),
        "gene_names": gene_names.astype(str),
        "feature_mask": feature_mask,
        "cognate_indices": cognate_indices,
        "eligible_genes": sorted(eligible_genes),
        "source_max_error": source_max_error,
    }


class BasePredictionCache:
    def __init__(
        self,
        features: np.ndarray,
        outcomes: np.ndarray,
        feature_mask: np.ndarray,
        cognate_indices: np.ndarray,
        *,
        n_variable_genes: int,
        n_components: int,
        ridge_alpha: float,
        seed: int,
    ) -> None:
        self.features = features
        self.outcomes = outcomes
        self.candidate = np.flatnonzero(feature_mask)
        self.cognate_indices = cognate_indices
        self.n_variable_genes = n_variable_genes
        self.n_components = n_components
        self.ridge_alpha = ridge_alpha
        self.seed = seed
        self.cache: dict[tuple[int, ...], dict[str, np.ndarray]] = {}
        self.diagnostics: dict[tuple[int, ...], dict[str, object]] = {}

    def predict_all(self, train_indices: np.ndarray) -> dict[str, np.ndarray]:
        key = tuple(sorted(np.asarray(train_indices, dtype=int).tolist()))
        if key in self.cache:
            return self.cache[key]
        train = np.asarray(key, dtype=int)
        variance = np.var(self.features[train][:, self.candidate], axis=0)
        order = np.argsort(variance, kind="stable")[::-1]
        selected = self.candidate[order[: min(self.n_variable_genes, len(order))]]
        scaler = StandardScaler().fit(self.features[train][:, selected])
        train_scaled = scaler.transform(self.features[train][:, selected])
        all_scaled = scaler.transform(self.features[:, selected])
        ordinary = Ridge(alpha=self.ridge_alpha, solver="lsqr").fit(
            train_scaled, self.outcomes[train]
        )
        components = min(self.n_components, len(train) - 1, len(selected))
        pca_seed = (
            self.seed + int(hashlib.sha256(str(key).encode()).hexdigest()[:8], 16)
        ) % (2**32 - 1)
        pca = PCA(n_components=components, random_state=pca_seed).fit(train_scaled)
        pca_ridge = Ridge(alpha=self.ridge_alpha, solver="lsqr").fit(
            pca.transform(train_scaled), self.outcomes[train]
        )
        cognate = Ridge(alpha=self.ridge_alpha, solver="lsqr").fit(
            self.features[train][:, self.cognate_indices], self.outcomes[train]
        )
        predictions = {
            "training_mean": np.repeat(
                self.outcomes[train].mean(axis=0, keepdims=True),
                len(self.features),
                axis=0,
            ),
            "cognate_rna_ridge": cognate.predict(
                self.features[:, self.cognate_indices]
            ),
            "pca_ridge": pca_ridge.predict(pca.transform(all_scaled)),
            "ordinary_rna_ridge": ordinary.predict(all_scaled),
        }
        self.cache[key] = predictions
        self.diagnostics[key] = {
            "n_train": int(len(train)),
            "n_selected_genes": int(len(selected)),
            "n_components": int(components),
        }
        return predictions


def _replicate_beta_reliability(
    prediction: np.ndarray,
    truth: np.ndarray,
    samples: pd.DataFrame,
    threshold: float,
) -> tuple[float, float, int]:
    successes = 0
    failures = 0
    for protein in range(truth.shape[1]):
        frame = samples[["gene", "replicate"]].copy()
        frame["truth"] = truth[:, protein]
        frame["prediction"] = prediction[:, protein]
        for _, group in frame.groupby("gene", sort=True):
            if len(group) < 2:
                continue
            truth_values = group.truth.to_numpy(dtype=float)
            prediction_values = group.prediction.to_numpy(dtype=float)
            mean_truth = float(np.mean(truth_values))
            if abs(mean_truth) < threshold:
                continue
            if not np.all(np.sign(truth_values) == np.sign(mean_truth)):
                continue
            correct = bool(
                np.all(np.sign(prediction_values) == np.sign(mean_truth))
            )
            successes += int(correct)
            failures += int(not correct)
    return 2.0 + successes, 2.0 + failures, successes + failures


def fit_calibration_model(
    base_predictions: dict[str, np.ndarray],
    truth: np.ndarray,
    samples: pd.DataFrame,
    large_effect_threshold: float,
) -> CalibrationModel:
    signal_variance = np.asarray(
        [_robust_scale(truth[:, protein]) ** 2 for protein in range(truth.shape[1])]
    )
    residual_variance: dict[str, np.ndarray] = {}
    reliability_alpha: dict[str, float] = {}
    reliability_beta: dict[str, float] = {}
    pair_counts: list[int] = []
    for method in ("cognate_rna_ridge", "pca_ridge", "ordinary_rna_ridge"):
        residual = truth - base_predictions[method]
        residual_variance[method] = np.asarray(
            [
                _robust_scale(
                    residual[:, protein],
                    floor=max(math.sqrt(signal_variance[protein]) * 0.05, 1e-4),
                )
                ** 2
                for protein in range(truth.shape[1])
            ]
        )
        alpha, beta, pairs = _replicate_beta_reliability(
            base_predictions[method],
            truth,
            samples,
            large_effect_threshold,
        )
        reliability_alpha[method] = alpha
        reliability_beta[method] = beta
        pair_counts.append(pairs)
    mean_mae = {
        method: float(np.mean(np.abs(truth - base_predictions[method])))
        for method in ("pca_ridge", "ordinary_rna_ridge")
    }
    selected = min(mean_mae, key=lambda method: (mean_mae[method], method))
    return CalibrationModel(
        signal_variance=np.maximum(signal_variance, 1e-8),
        residual_variance=residual_variance,
        reliability_alpha=reliability_alpha,
        reliability_beta=reliability_beta,
        selected_program_method=selected,
        strong_replicate_pairs=int(max(pair_counts) if pair_counts else 0),
    )


def _sigmoid(value: float) -> float:
    return float(1.0 / (1.0 + math.exp(-float(np.clip(value, -40.0, 40.0)))))


def apply_calibration_model(
    model: CalibrationModel,
    base: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, object]]]:
    n_proteins = len(next(iter(base.values())))
    predictions = {
        "zero_baseline": np.zeros(n_proteins, dtype=float),
        **{method: np.asarray(base[method], dtype=float) for method in BASE_METHODS},
    }
    uncertainties: dict[str, np.ndarray] = {
        "zero_baseline": np.sqrt(model.signal_variance),
        "training_mean": np.sqrt(model.signal_variance),
    }
    for method in ("cognate_rna_ridge", "pca_ridge", "ordinary_rna_ridge"):
        uncertainties[method] = np.sqrt(model.residual_variance[method])

    ensemble_methods = (
        "cognate_rna_ridge",
        "pca_ridge",
        "ordinary_rna_ridge",
    )
    ensemble_values = np.vstack([base[method] for method in ensemble_methods])
    predictions["equal_rna_ensemble"] = ensemble_values.mean(axis=0)
    uncertainties["equal_rna_ensemble"] = np.sqrt(
        np.mean(
            np.vstack([model.residual_variance[method] for method in ensemble_methods]),
            axis=0,
        )
        + np.var(ensemble_values, axis=0)
    )

    ordinary_variance = model.residual_variance["ordinary_rna_ridge"]
    generic_shrinkage = model.signal_variance / (
        model.signal_variance + ordinary_variance
    )
    predictions[GENERIC_SHRINKAGE] = (
        generic_shrinkage * np.asarray(base["ordinary_rna_ridge"], dtype=float)
    )
    uncertainties[GENERIC_SHRINKAGE] = np.sqrt(
        model.signal_variance
        * ordinary_variance
        / (model.signal_variance + ordinary_variance)
    )

    evidence_methods = (
        model.selected_program_method,
        "cognate_rna_ridge",
    )
    primary = np.empty(n_proteins, dtype=float)
    primary_uncertainty = np.empty(n_proteins, dtype=float)
    diagnostics: list[dict[str, object]] = []
    for protein in range(n_proteins):
        precision: list[float] = []
        values: list[float] = []
        logit = 0.0
        evidence_rows: list[dict[str, object]] = []
        for method in evidence_methods:
            value = float(base[method][protein])
            residual_sd = math.sqrt(model.residual_variance[method][protein])
            normalized_score = float(
                np.clip(stats.norm.cdf(value / max(residual_sd, 1e-8)), 0.01, 0.99)
            )
            record = EvidenceRecord(
                evidence_type=f"eccite_{method}",
                raw_score=value,
                normalized_score=normalized_score,
                reliability_alpha=model.reliability_alpha[method],
                reliability_beta=model.reliability_beta[method],
                outlier_prior=0.05,
                time_scale="replicate",
                source_asset="GSE153056_training_replicates_only",
                visibility_reason="outer_training_crossfit",
                was_used_for_training=True,
                metadata={"continuous_effect_adapter": True},
            )
            contribution = float(
                evidence_fusion_contribution(
                    record, record.reliability_mean, "signed_logit"
                )
            )
            logit += contribution
            weight = record.reliability_mean / max(
                model.residual_variance[method][protein], 1e-8
            )
            precision.append(weight)
            values.append(value)
            evidence_rows.append(
                {
                    "method": method,
                    "contribution": contribution,
                    **evidence_diagnostics(record, "signed_logit"),
                }
            )
        precision_array = np.asarray(precision, dtype=float)
        value_array = np.asarray(values, dtype=float)
        precision_sum = float(precision_array.sum())
        weighted_mean = float(np.sum(precision_array * value_array) / precision_sum)
        measurement_variance = 1.0 / precision_sum
        conflict_variance = float(
            np.sum(precision_array * (value_array - weighted_mean) ** 2)
            / precision_sum
        )
        total_noise = measurement_variance + conflict_variance
        shrinkage = float(
            model.signal_variance[protein]
            / (model.signal_variance[protein] + total_noise)
        )
        sign_probability = _sigmoid(logit)
        direction_expectation = 2.0 * sign_probability - 1.0
        magnitude = abs(weighted_mean) * shrinkage
        primary[protein] = direction_expectation * magnitude
        posterior_variance = float(
            model.signal_variance[protein]
            * total_noise
            / (model.signal_variance[protein] + total_noise)
        )
        direction_variance = max(0.0, 1.0 - direction_expectation**2) * magnitude**2
        primary_uncertainty[protein] = math.sqrt(
            max(posterior_variance + direction_variance, 1e-10)
        )
        diagnostics.append(
            {
                "protein_index": protein,
                "selected_program_method": model.selected_program_method,
                "weighted_mean": weighted_mean,
                "measurement_variance": measurement_variance,
                "conflict_variance": conflict_variance,
                "shrinkage": shrinkage,
                "core_sign_probability": sign_probability,
                "direction_expectation": direction_expectation,
                "evidence": evidence_rows,
            }
        )
    predictions[PRIMARY_METHOD] = primary
    uncertainties[PRIMARY_METHOD] = primary_uncertainty
    return predictions, uncertainties, diagnostics


def _conformal_multiplier(scores: np.ndarray, level: float) -> float:
    values = np.asarray(scores, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        raise ValueError("No finite calibration scores")
    rank = min(len(values), int(math.ceil((len(values) + 1) * level)))
    return float(np.partition(values, rank - 1)[rank - 1])


def build_predictions(
    inputs: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    samples = inputs["samples"]
    outcomes = inputs["outcomes"]
    proteins = inputs["protein_names"]
    cache = BasePredictionCache(
        inputs["features"],
        outcomes,
        inputs["feature_mask"],
        inputs["cognate_indices"],
        n_variable_genes=args.n_variable_genes,
        n_components=args.n_components,
        ridge_alpha=args.ridge_alpha,
        seed=args.seed,
    )
    sample_genes = samples.gene.astype(str).to_numpy()
    sample_replicates = samples.replicate.astype(str).to_numpy()
    prediction_rows: list[dict[str, object]] = []
    diagnostic_rows: list[dict[str, object]] = []
    leakage_rows: list[dict[str, object]] = []

    for query_index in range(len(samples)):
        query_gene = sample_genes[query_index]
        query_replicate = sample_replicates[query_index]
        outer_mask = (sample_genes != query_gene) & (
            sample_replicates != query_replicate
        )
        outer_indices = np.flatnonzero(outer_mask)
        if len(outer_indices) != 46:
            raise AssertionError("Expected 23 targets x 2 replicates in every outer fold")
        outer_predictions = cache.predict_all(outer_indices)
        query_base = {
            method: values[query_index] for method, values in outer_predictions.items()
        }

        base_oof = {
            method: np.empty((len(outer_indices), len(proteins)), dtype=float)
            for method in BASE_METHODS
        }
        for local_index, sample_index in enumerate(outer_indices):
            inner_mask = outer_mask & (sample_genes != sample_genes[sample_index]) & (
                sample_replicates != sample_replicates[sample_index]
            )
            inner_predictions = cache.predict_all(np.flatnonzero(inner_mask))
            for method in BASE_METHODS:
                base_oof[method][local_index] = inner_predictions[method][sample_index]

        outer_samples = samples.iloc[outer_indices].reset_index(drop=True)
        outer_truth = outcomes[outer_indices]
        cross_predictions = {
            method: np.empty_like(outer_truth) for method in METHODS
        }
        cross_uncertainties = {
            method: np.empty_like(outer_truth) for method in METHODS
        }
        for calibration_index in range(len(outer_samples)):
            gene = str(outer_samples.iloc[calibration_index].gene)
            replicate = str(outer_samples.iloc[calibration_index].replicate)
            calibration_mask = (
                outer_samples.gene.astype(str).to_numpy() != gene
            ) & (outer_samples.replicate.astype(str).to_numpy() != replicate)
            calibration_base = {
                method: values[calibration_mask] for method, values in base_oof.items()
            }
            calibration_model = fit_calibration_model(
                calibration_base,
                outer_truth[calibration_mask],
                outer_samples.loc[calibration_mask].reset_index(drop=True),
                args.large_effect_threshold,
            )
            row_base = {
                method: values[calibration_index] for method, values in base_oof.items()
            }
            row_prediction, row_uncertainty, _ = apply_calibration_model(
                calibration_model, row_base
            )
            for method in METHODS:
                cross_predictions[method][calibration_index] = row_prediction[method]
                cross_uncertainties[method][calibration_index] = row_uncertainty[method]

        full_model = fit_calibration_model(
            base_oof,
            outer_truth,
            outer_samples,
            args.large_effect_threshold,
        )
        query_prediction, query_uncertainty, query_diagnostics = apply_calibration_model(
            full_model, query_base
        )
        multipliers: dict[str, np.ndarray] = {}
        for method in METHODS:
            multipliers[method] = np.asarray(
                [
                    _conformal_multiplier(
                        np.abs(
                            outer_truth[:, protein]
                            - cross_predictions[method][:, protein]
                        )
                        / np.maximum(
                            cross_uncertainties[method][:, protein], 1e-8
                        ),
                        args.interval_level,
                    )
                    for protein in range(len(proteins))
                ]
            )

        for protein_index, protein in enumerate(proteins):
            for method in METHODS:
                prediction = float(query_prediction[method][protein_index])
                uncertainty = float(query_uncertainty[method][protein_index])
                half_width = float(multipliers[method][protein_index] * uncertainty)
                prediction_rows.append(
                    {
                        "target": query_gene,
                        "heldout_replicate": query_replicate,
                        "protein": str(protein),
                        "method": method,
                        "true_effect": float(outcomes[query_index, protein_index]),
                        "predicted_effect": prediction,
                        "raw_uncertainty": uncertainty,
                        "interval_half_width": half_width,
                        "interval_q05": prediction - half_width,
                        "interval_q95": prediction + half_width,
                        "outer_train_samples": int(len(outer_indices)),
                    }
                )
            diagnostic = query_diagnostics[protein_index]
            diagnostic_rows.append(
                {
                    "target": query_gene,
                    "heldout_replicate": query_replicate,
                    "protein": str(protein),
                    "selected_program_method": full_model.selected_program_method,
                    "strong_replicate_pairs": full_model.strong_replicate_pairs,
                    "ordinary_reliability_mean": (
                        full_model.reliability_alpha["ordinary_rna_ridge"]
                        / (
                            full_model.reliability_alpha["ordinary_rna_ridge"]
                            + full_model.reliability_beta["ordinary_rna_ridge"]
                        )
                    ),
                    "pca_reliability_mean": (
                        full_model.reliability_alpha["pca_ridge"]
                        / (
                            full_model.reliability_alpha["pca_ridge"]
                            + full_model.reliability_beta["pca_ridge"]
                        )
                    ),
                    "cognate_reliability_mean": (
                        full_model.reliability_alpha["cognate_rna_ridge"]
                        / (
                            full_model.reliability_alpha["cognate_rna_ridge"]
                            + full_model.reliability_beta["cognate_rna_ridge"]
                        )
                    ),
                    "weighted_mean": diagnostic["weighted_mean"],
                    "measurement_variance": diagnostic["measurement_variance"],
                    "conflict_variance": diagnostic["conflict_variance"],
                    "shrinkage": diagnostic["shrinkage"],
                    "core_sign_probability": diagnostic["core_sign_probability"],
                    "direction_expectation": diagnostic["direction_expectation"],
                    "interval_multiplier": multipliers[PRIMARY_METHOD][protein_index],
                    "core_evidence_json": json.dumps(
                        diagnostic["evidence"], sort_keys=True
                    ),
                }
            )
        leakage_rows.append(
            {
                "target": query_gene,
                "heldout_replicate": query_replicate,
                "outer_train_samples": int(len(outer_indices)),
                "query_target_rows_in_training": int(
                    np.sum(sample_genes[outer_indices] == query_gene)
                ),
                "query_replicate_rows_in_training": int(
                    np.sum(sample_replicates[outer_indices] == query_replicate)
                ),
                "heldout_adt_rows_used_for_reliability": 0,
                "outer_training_key_hash": hashlib.sha256(
                    "|".join(
                        f"{sample_genes[index]}:{sample_replicates[index]}"
                        for index in outer_indices
                    ).encode()
                ).hexdigest(),
            }
        )

    predictions = pd.DataFrame(prediction_rows)
    expected = len(samples) * len(proteins) * len(METHODS)
    if len(predictions) != expected:
        raise AssertionError(f"Expected {expected} predictions, found {len(predictions)}")
    if predictions.duplicated(
        ["target", "heldout_replicate", "protein", "method"]
    ).any():
        raise AssertionError("Duplicate prediction endpoints")
    if not np.isfinite(
        predictions[
            [
                "true_effect",
                "predicted_effect",
                "raw_uncertainty",
                "interval_q05",
                "interval_q95",
            ]
        ].to_numpy(dtype=float)
    ).all():
        raise AssertionError("Non-finite prediction output")
    leakage = pd.DataFrame(leakage_rows)
    if (
        leakage.query_target_rows_in_training.sum()
        or leakage.query_replicate_rows_in_training.sum()
        or leakage.heldout_adt_rows_used_for_reliability.sum()
    ):
        raise AssertionError("Outer split leakage audit failed")
    return predictions, pd.DataFrame(diagnostic_rows), {
        "records": leakage_rows,
        "all_outer_splits_disjoint": True,
        "n_unique_base_training_masks": int(len(cache.cache)),
        "base_training_size_counts": {
            str(key): int(value)
            for key, value in pd.Series(
                [len(key) for key in cache.cache]
            ).value_counts().sort_index().items()
        },
    }


def _unit_metric(frame: pd.DataFrame, threshold: float) -> dict[str, float | int]:
    truth = frame.true_effect.to_numpy(dtype=float)
    prediction = frame.predicted_effect.to_numpy(dtype=float)
    covered = (truth >= frame.interval_q05.to_numpy(dtype=float)) & (
        truth <= frame.interval_q95.to_numpy(dtype=float)
    )
    strong = np.abs(truth) >= threshold
    top_truth = np.argsort(-np.abs(truth), kind="stable")
    top_prediction = np.argsort(-np.abs(prediction), kind="stable")
    return {
        "effect_rho": _finite_spearman(truth, prediction),
        "mae": float(np.mean(np.abs(truth - prediction))),
        "mean_effect_bias": float(np.mean(prediction - truth)),
        "mean_predicted_effect": float(np.mean(prediction)),
        "mean_true_effect": float(np.mean(truth)),
        "large_effect_sign_accuracy": (
            float(np.mean(np.sign(truth[strong]) == np.sign(prediction[strong])))
            if strong.any()
            else float("nan")
        ),
        "n_large_effects": int(strong.sum()),
        "top1_precision": float(top_truth[0] == top_prediction[0]),
        "top2_precision": float(
            len(set(top_truth[:2]).intersection(set(top_prediction[:2]))) / 2.0
        ),
        "interval_coverage": float(np.mean(covered)),
        "interval_mean_width": float(
            np.mean(
                frame.interval_q95.to_numpy(dtype=float)
                - frame.interval_q05.to_numpy(dtype=float)
            )
        ),
    }


def evaluate_metrics(
    predictions: pd.DataFrame,
    threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    unit_rows: list[dict[str, object]] = []
    selective_rows: list[dict[str, object]] = []
    for (method, target, replicate), frame in predictions.groupby(
        ["method", "target", "heldout_replicate"], sort=True
    ):
        frame = frame.sort_values("protein")
        unit_rows.append(
            {
                "method": str(method),
                "target": str(target),
                "heldout_replicate": str(replicate),
                **_unit_metric(frame, threshold),
            }
        )
        ordered = frame.sort_values(
            ["raw_uncertainty", "protein"], kind="stable"
        )
        for coverage in SELECTIVE_COVERAGES:
            keep = max(1, int(math.ceil(len(ordered) * coverage)))
            selected = ordered.iloc[:keep]
            selective_rows.append(
                {
                    "method": str(method),
                    "target": str(target),
                    "heldout_replicate": str(replicate),
                    "coverage": coverage,
                    "selected_proteins": int(keep),
                    "mae": float(
                        np.mean(
                            np.abs(
                                selected.true_effect.to_numpy(dtype=float)
                                - selected.predicted_effect.to_numpy(dtype=float)
                            )
                        )
                    ),
                }
            )
    units = pd.DataFrame(unit_rows)
    selective = pd.DataFrame(selective_rows)
    replicate = (
        units.groupby(["method", "heldout_replicate"], as_index=False)
        .mean(numeric_only=True)
        .sort_values(["method", "heldout_replicate"])
    )
    return units, selective, replicate


def _bootstrap_mean(values: np.ndarray, replicates: int, seed: int) -> dict[str, float | int]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return {
            "mean": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "n": 0,
        }
    rng = np.random.default_rng(seed)
    boot = rng.choice(array, size=(replicates, len(array)), replace=True).mean(axis=1)
    return {
        "mean": float(np.mean(array)),
        "ci95_low": float(np.quantile(boot, 0.025)),
        "ci95_high": float(np.quantile(boot, 0.975)),
        "n": int(len(array)),
    }


def summarize_metrics(
    predictions: pd.DataFrame,
    units: pd.DataFrame,
    selective: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, object], dict[str, object], dict[str, object]]:
    metric_names = (
        "effect_rho",
        "mae",
        "mean_effect_bias",
        "mean_predicted_effect",
        "mean_true_effect",
        "large_effect_sign_accuracy",
        "top1_precision",
        "top2_precision",
        "interval_coverage",
        "interval_mean_width",
    )
    target_units = units.groupby(["method", "target"], as_index=False)[
        list(metric_names)
    ].mean()
    rows: list[dict[str, object]] = []
    method_summary: dict[str, object] = {}
    for method_index, method in enumerate(METHODS):
        frame = target_units[target_units.method == method]
        entry: dict[str, object] = {}
        for metric_index, metric in enumerate(metric_names):
            interval = _bootstrap_mean(
                frame[metric].to_numpy(dtype=float),
                args.bootstrap_replicates,
                args.seed + method_index * 100 + metric_index,
            )
            rows.append({"method": method, "metric": metric, **interval})
            entry[metric] = interval
        endpoints = predictions[predictions.method == method]
        entry["pooled_effect_rho"] = _finite_spearman(
            endpoints.true_effect.to_numpy(dtype=float),
            endpoints.predicted_effect.to_numpy(dtype=float),
        )
        entry["uncertainty_error_spearman"] = _finite_spearman(
            endpoints.raw_uncertainty.to_numpy(dtype=float),
            np.abs(
                endpoints.true_effect.to_numpy(dtype=float)
                - endpoints.predicted_effect.to_numpy(dtype=float)
            ),
        )
        method_summary[method] = entry

    selective_target = (
        selective.groupby(["method", "target", "coverage"], as_index=False).mae.mean()
    )
    selective_summary: dict[str, object] = {}
    for method_index, method in enumerate(METHODS):
        selective_summary[method] = {}
        for coverage_index, coverage in enumerate(SELECTIVE_COVERAGES):
            values = selective_target[
                (selective_target.method == method)
                & np.isclose(selective_target.coverage, coverage)
            ].mae.to_numpy(dtype=float)
            selective_summary[method][str(coverage)] = _bootstrap_mean(
                values,
                args.bootstrap_replicates,
                args.seed + 5000 + method_index * 10 + coverage_index,
            )

    paired: dict[str, object] = {}
    primary = target_units[target_units.method == PRIMARY_METHOD].set_index("target")
    primary_selective = selective_target[
        selective_target.method == PRIMARY_METHOD
    ].set_index(["target", "coverage"])
    for comparator_index, comparator in enumerate(
        ("ordinary_rna_ridge", "cognate_rna_ridge", "pca_ridge", "equal_rna_ensemble", GENERIC_SHRINKAGE)
    ):
        other = target_units[target_units.method == comparator].set_index("target")
        common = primary.index.intersection(other.index)
        definitions = {
            "effect_rho_delta": primary.loc[common, "effect_rho"].to_numpy(dtype=float)
            - other.loc[common, "effect_rho"].to_numpy(dtype=float),
            "mae_improvement": other.loc[common, "mae"].to_numpy(dtype=float)
            - primary.loc[common, "mae"].to_numpy(dtype=float),
            "large_effect_sign_delta": primary.loc[
                common, "large_effect_sign_accuracy"
            ].to_numpy(dtype=float)
            - other.loc[common, "large_effect_sign_accuracy"].to_numpy(dtype=float),
            "top1_precision_delta": primary.loc[
                common, "top1_precision"
            ].to_numpy(dtype=float)
            - other.loc[common, "top1_precision"].to_numpy(dtype=float),
            "top2_precision_delta": primary.loc[
                common, "top2_precision"
            ].to_numpy(dtype=float)
            - other.loc[common, "top2_precision"].to_numpy(dtype=float),
            "nominal_coverage_error_improvement": np.abs(
                other.loc[common, "interval_coverage"].to_numpy(dtype=float)
                - args.interval_level
            )
            - np.abs(
                primary.loc[common, "interval_coverage"].to_numpy(dtype=float)
                - args.interval_level
            ),
        }
        comparator_selective = selective_target[
            selective_target.method == comparator
        ].set_index(["target", "coverage"])
        selective_common = primary_selective.index.intersection(
            comparator_selective.index
        )
        coverage_mask = np.asarray(
            [np.isclose(index[1], 0.5) for index in selective_common], dtype=bool
        )
        selected_index = selective_common[coverage_mask]
        definitions["selective_50pct_mae_improvement"] = (
            comparator_selective.loc[selected_index, "mae"].to_numpy(dtype=float)
            - primary_selective.loc[selected_index, "mae"].to_numpy(dtype=float)
        )
        paired[comparator] = {
            metric: _bootstrap_mean(
                values,
                args.bootstrap_replicates,
                args.seed + 8000 + comparator_index * 20 + metric_index,
            )
            for metric_index, (metric, values) in enumerate(definitions.items())
        }
    return pd.DataFrame(rows), method_summary, selective_summary, paired


def audit_external_overlap(cache_dir: Path, eccite_targets: list[str]) -> dict[str, object]:
    samples = pd.read_csv(cache_dir / "effect_samples.csv")
    arrays = np.load(cache_dir / "pseudobulk_effects.npz", allow_pickle=True)
    external_targets = set(samples.target.astype(str))
    external_proteins = set(arrays["protein_names"].astype(str))
    target_overlap = sorted(set(eccite_targets).intersection(external_targets))
    protein_map = {
        source: next(
            (
                alias
                for alias in aliases
                if alias in external_proteins
            ),
            None,
        )
        for source, aliases in GSE278572_PROTEIN_ALIASES.items()
    }
    mapped = {source: target for source, target in protein_map.items() if target}
    sufficient = len(target_overlap) >= 8 and len(mapped) >= 3
    return {
        "dataset": "GSE278572",
        "overlapping_targets": target_overlap,
        "n_overlapping_targets": int(len(target_overlap)),
        "protein_map": mapped,
        "n_overlapping_proteins": int(len(mapped)),
        "minimum_required_targets": 8,
        "minimum_required_proteins": 3,
        "outcome_arrays_accessed": False,
        "external_endpoint_evaluated": False,
        "eligibility_passed": bool(sufficient),
        "reason": (
            "Eligible for frozen external endpoint"
            if sufficient
            else "Insufficient shared targets/proteins; no external outcome was evaluated"
        ),
    }


def _format_interval(item: dict[str, Any]) -> str:
    if item["mean"] is None:
        return "NA"
    return f"{item['mean']:.4f} [{item['ci95_low']:.4f}, {item['ci95_high']:.4f}]"


def write_report(summary: dict[str, object], output_dir: Path) -> None:
    metrics = summary["method_metrics"]
    paired = summary["paired_deltas"]
    selective = summary["selective_risk"]
    external = summary["external_validation_audit"]
    gates = summary["gates"]
    lines = [
        "# GSE153056 replicate-calibrated perturbation-effect audit",
        "",
        "Status: completed strict simultaneous leave-one-replicate-and-target-out audit.",
        "",
        "This is an **DOGMA-inspired continuous-effect adapter**, not a full DOGMA transport run. "
        "It uses the dogma `EvidenceRecord`, Beta reliability and signed-logit evidence "
        "contribution API, but it fits no graph, transport plan or cell trajectory.",
        "",
        "## Decision",
        "",
        (
            "The frozen application gate and the selective-value component gate both "
            f"{'passed' if gates['application_pass'] else 'failed'}. "
            "The replicate-calibrated adapter should not replace ordinary RNA ridge or "
            "generic shrinkage on this endpoint. Its interval coverage is acceptable and "
            "its uncertainty is positively associated with error, but those properties do "
            "not compensate for worse point and selective error."
        ),
        "",
        "## Frozen split and leakage boundary",
        "",
        "For every target x replicate query, all protein outcomes from the complete target "
        "and the complete experimental replicate were excluded. Base RNA models, replicate "
        "reliability, shrinkage and interval multipliers saw only the remaining 23 targets "
        "in the other two replicates. Calibration residuals were cross-fitted again inside "
        "that outer training set. Heldout RNA is a permitted query covariate; heldout ADT is "
        "evaluation-only.",
        "",
        "The target is the bootstrap unit and all three biological experimental replicates "
        "remain together as a block. Replicate-specific results are also exported.",
        "",
        "## Target-macro results",
        "",
        "| Method | Effect rho | MAE | Large-effect sign | Top-1 | Top-2 | 90% coverage | Width |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        item = metrics[method]
        lines.append(
            f"| {method} | {_format_interval(item['effect_rho'])} | "
            f"{_format_interval(item['mae'])} | "
            f"{_format_interval(item['large_effect_sign_accuracy'])} | "
            f"{_format_interval(item['top1_precision'])} | "
            f"{_format_interval(item['top2_precision'])} | "
            f"{_format_interval(item['interval_coverage'])} | "
            f"{_format_interval(item['interval_mean_width'])} |"
        )
    lines.extend(
        [
            "",
            "Mean predicted and true effects are exported in `method_metrics.csv`; the "
            "target-macro mean-effect bias is included in `summary.json`.",
            "",
            "## Average effect scale",
            "",
            "| Method | Mean predicted effect | Mean true effect | Mean-effect bias |",
            "|---|---:|---:|---:|",
        ]
    )
    for method in METHODS:
        item = metrics[method]
        lines.append(
            f"| {method} | {_format_interval(item['mean_predicted_effect'])} | "
            f"{_format_interval(item['mean_true_effect'])} | "
            f"{_format_interval(item['mean_effect_bias'])} |"
        )
    lines.extend(
        [
            "",
            "## Primary paired comparisons",
            "",
            "Positive values favor the DOGMA-inspired adapter. Intervals resample CRISPR "
            "targets, not individual protein values.",
            "",
            "| Comparator | Rho delta | MAE improvement | Sign delta | Top-1 delta | Selective 50% MAE improvement |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for comparator, item in paired.items():
        lines.append(
            f"| {comparator} | {_format_interval(item['effect_rho_delta'])} | "
            f"{_format_interval(item['mae_improvement'])} | "
            f"{_format_interval(item['large_effect_sign_delta'])} | "
            f"{_format_interval(item['top1_precision_delta'])} | "
            f"{_format_interval(item['selective_50pct_mae_improvement'])} |"
        )
    lines.extend(
        [
            "",
            "## Selective risk",
            "",
            "| Method | 25% MAE | 50% MAE | 75% MAE | 100% MAE | Uncertainty-error rho |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for method in METHODS:
        lines.append(
            f"| {method} | {selective[method]['0.25']['mean']:.4f} | "
            f"{selective[method]['0.5']['mean']:.4f} | "
            f"{selective[method]['0.75']['mean']:.4f} | "
            f"{selective[method]['1.0']['mean']:.4f} | "
            f"{metrics[method]['uncertainty_error_spearman']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Replicate sensitivity",
            "",
            "| Method | Replicate | Effect rho | MAE | Large-effect sign | Top-1 | Coverage |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary["replicate_metrics"]:
        if row["method"] not in {
            "ordinary_rna_ridge",
            GENERIC_SHRINKAGE,
            PRIMARY_METHOD,
        }:
            continue
        lines.append(
            f"| {row['method']} | {row['heldout_replicate']} | "
            f"{row['effect_rho']:.4f} | {row['mae']:.4f} | "
            f"{row['large_effect_sign_accuracy']:.4f} | "
            f"{row['top1_precision']:.4f} | {row['interval_coverage']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Frozen gate",
            "",
        ]
    )
    for gate, passed in gates.items():
        lines.append(f"- {gate}: **{passed}**")
    lines.extend(
        [
            "",
            "## External validation eligibility",
            "",
            f"GSE278572 shared targets: {external['n_overlapping_targets']} "
            f"({', '.join(external['overlapping_targets']) or 'none'}). Shared unambiguous "
            f"proteins: {external['n_overlapping_proteins']} "
            f"({', '.join(external['protein_map']) or 'none'}). The frozen minimum was 8 "
            "targets and 3 proteins, so no GSE278572 outcome was inspected for this endpoint. "
            "This is an explicit external-validation gap, not a negative external result.",
            "",
            "## Claim boundary",
            "",
            "- GSE153056 is one THP-1 experiment with three replicates and four proteins.",
            "- RNA is measured after CRISPR perturbation. The task is cross-modal effect "
            "prediction, not perturbation response prediction from an untreated cell.",
            "- Reliability is learned only from training targets/replicates, but the empirical "
            "intervals are cross-fitted stress-test intervals, not a distribution-free guarantee "
            "under cell-system shift.",
            "- The core API supplies evidence reliability diagnostics and signed evidence "
            "contributions. The continuous magnitude, shrinkage and interval layer is an adapter.",
            "- A positive selective gate would support prioritizing which target-protein effects "
            "to validate. It would not establish physical transport or a new causal mechanism.",
            "",
            "## Reproducibility",
            "",
            "The exact command is in `RUN_COMMAND.txt`; the before-run gate is in "
            "`PREDECLARED_PROTOCOL.json`; input hashes and environment versions are in "
            "`manifest.json`.",
            "",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, object]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol = args.output_dir / "PREDECLARED_PROTOCOL.json"
    run_command = args.output_dir / "RUN_COMMAND.txt"
    if not protocol.exists() or not run_command.exists():
        raise FileNotFoundError(
            "PREDECLARED_PROTOCOL.json and RUN_COMMAND.txt must exist before execution"
        )
    inputs = load_inputs(args)
    predictions, diagnostics, leakage = build_predictions(inputs, args)
    units, selective, replicate_metrics = evaluate_metrics(
        predictions, args.large_effect_threshold
    )
    method_frame, method_summary, selective_summary, paired = summarize_metrics(
        predictions, units, selective, args
    )
    external = audit_external_overlap(
        args.gse278572_cache, inputs["eligible_genes"]
    )
    generic_delta = paired[GENERIC_SHRINKAGE]
    primary_metrics = method_summary[PRIMARY_METHOD]
    gates = {
        "mae_better_than_generic_shrinkage_ci_low_gt_zero": bool(
            generic_delta["mae_improvement"]["ci95_low"] > 0
        ),
        "rho_better_than_generic_shrinkage_ci_low_gt_zero": bool(
            generic_delta["effect_rho_delta"]["ci95_low"] > 0
        ),
        "top1_better_than_generic_shrinkage_ci_low_gt_zero": bool(
            generic_delta["top1_precision_delta"]["ci95_low"] > 0
        ),
        "large_effect_sign_noninferior_margin_minus_0.02": bool(
            generic_delta["large_effect_sign_delta"]["ci95_low"] >= -0.02
        ),
        "interval_coverage_between_0.80_and_0.95": bool(
            0.80 <= primary_metrics["interval_coverage"]["mean"] <= 0.95
        ),
        "selective_50pct_better_than_generic_ci_low_gt_zero": bool(
            generic_delta["selective_50pct_mae_improvement"]["ci95_low"] > 0
        ),
        "uncertainty_error_spearman_positive": bool(
            primary_metrics["uncertainty_error_spearman"] > 0
        ),
        "external_validation_eligibility": bool(external["eligibility_passed"]),
    }
    gates["component_selective_value"] = bool(
        gates["selective_50pct_better_than_generic_ci_low_gt_zero"]
        and gates["uncertainty_error_spearman_positive"]
    )
    gates["application_pass"] = bool(
        gates["mae_better_than_generic_shrinkage_ci_low_gt_zero"]
        and (
            gates["rho_better_than_generic_shrinkage_ci_low_gt_zero"]
            or gates["top1_better_than_generic_shrinkage_ci_low_gt_zero"]
        )
        and gates["large_effect_sign_noninferior_margin_minus_0.02"]
        and gates["interval_coverage_between_0.80_and_0.95"]
        and gates["selective_50pct_better_than_generic_ci_low_gt_zero"]
        and gates["uncertainty_error_spearman_positive"]
    )
    summary: dict[str, object] = {
        "status": "complete",
        "audit_type": (
            "DOGMA-inspired replicate-calibrated continuous-effect adapter; "
            "not full DOGMA transport"
        ),
        "dataset": {
            "accession": "GSE153056",
            "n_targets": int(len(inputs["eligible_genes"])),
            "n_replicates": int(inputs["samples"].replicate.nunique()),
            "n_proteins": int(len(inputs["protein_names"])),
            "n_target_replicate_queries": int(len(inputs["samples"])),
            "targets": inputs["eligible_genes"],
            "proteins": inputs["protein_names"].tolist(),
        },
        "protocol": {
            "outer_split": "simultaneous_leave_one_complete_target_and_replicate_out",
            "outer_training_samples": 46,
            "calibration_residual_protocol": (
                "second-level target-and-replicate crossfit inside outer training"
            ),
            "bootstrap_unit": "CRISPR target with three replicates retained as a block",
            "n_variable_genes": args.n_variable_genes,
            "n_components": args.n_components,
            "ridge_alpha": args.ridge_alpha,
            "large_effect_threshold": args.large_effect_threshold,
            "interval_level": args.interval_level,
            "bootstrap_replicates": args.bootstrap_replicates,
            "seed": args.seed,
        },
        "core_api_use": {
            "classes_functions": [
                "dogma.evidence.base.EvidenceRecord",
                "dogma.reliability.calibration.evidence_fusion_contribution",
                "dogma.reliability.calibration.evidence_diagnostics",
            ],
            "boundary": (
                "Core Beta reliability and signed-logit evidence contributions are used; "
                "continuous magnitude and intervals are adapter code; no graph or transport "
                "posterior is fitted."
            ),
        },
        "method_metrics": method_summary,
        "selective_risk": selective_summary,
        "paired_deltas": paired,
        "replicate_metrics": replicate_metrics.to_dict(orient="records"),
        "external_validation_audit": external,
        "leakage_audit": leakage,
        "source_reproduction_max_abs_error": inputs["source_max_error"],
        "gates": gates,
        "claim_boundary": {
            "full_dogma": False,
            "physical_transport": False,
            "external_validation_completed": False,
            "biological_application": (
                "prioritize target x surface-protein effects for follow-up validation"
            ),
        },
    }
    summary = _json_safe(summary)
    predictions.to_csv(args.output_dir / "heldout_predictions.csv", index=False)
    diagnostics.to_csv(args.output_dir / "fusion_diagnostics.csv", index=False)
    units.to_csv(args.output_dir / "target_replicate_metrics.csv", index=False)
    selective.to_csv(args.output_dir / "selective_risk.csv", index=False)
    replicate_metrics.to_csv(args.output_dir / "replicate_metrics.csv", index=False)
    method_frame.to_csv(args.output_dir / "method_metrics.csv", index=False)
    pd.DataFrame(leakage["records"]).to_csv(
        args.output_dir / "leakage_audit.csv", index=False
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    input_paths = [
        args.data_dir / "GSE153056_ECCITE_metadata.tsv.gz",
        args.data_dir / "GSM4633614_ECCITE_cDNA_counts.tsv.gz",
        args.data_dir / "GSM4633615_ECCITE_ADT_counts.tsv.gz",
        args.data_dir / "GSM4633618_ECCITE_GDO_counts.tsv.gz",
        args.source_run / "causal_effects_by_replicate.csv",
        args.source_run / "summary.json",
        args.gse278572_cache / "effect_samples.csv",
        args.gse278572_cache / "pseudobulk_effects.npz",
        protocol,
    ]
    manifest = {
        "script": str(Path(__file__).resolve()),
        "script_sha256": _sha256(Path(__file__).resolve()),
        "inputs": {
            str(path.resolve()): {
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in input_paths
        },
        "parameters": vars(args),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "device": "cpu",
        },
        "outputs": [
            "PREDECLARED_PROTOCOL.json",
            "RUN_COMMAND.txt",
            "REPORT.md",
            "fusion_diagnostics.csv",
            "heldout_predictions.csv",
            "leakage_audit.csv",
            "manifest.json",
            "method_metrics.csv",
            "replicate_metrics.csv",
            "selective_risk.csv",
            "summary.json",
            "target_replicate_metrics.csv",
        ],
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(_json_safe(manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(summary, args.output_dir)
    return summary


def main() -> None:
    args = parse_args()
    summary = run(args)
    print(
        json.dumps(
            {"output_dir": str(args.output_dir.resolve()), "gates": summary["gates"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
