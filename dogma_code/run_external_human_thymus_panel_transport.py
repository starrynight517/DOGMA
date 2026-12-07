from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import spearmanr
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, normalize


DOGMA_ROOT = Path(__file__).resolve().parents[2]
PAPER_BIO_SRC = DOGMA_ROOT / "biology_benchmarks" / "src"
if str(PAPER_BIO_SRC) not in sys.path:
    sys.path.insert(0, str(PAPER_BIO_SRC))

from dogma_bio_bench.external_human_thymus import (  # noqa: E402
    _donor_oof_residuals,
    _fold_rna_features,
    _normalize_rna,
    _reconstruction_metrics_with_all_targets,
    _select_cross_residual_panel,
    load_external_thymus,
)


METHODS = (
    "rna_only_ridge",
    "rna_plus_panel_ridge",
    "rna_plus_panel_knn",
    "equal_weight_dual_kernel",
    "dogma_posterior_mean",
    "dogma_q05_edges",
)
SUMMARY_METRICS = (
    "unmeasured_protein_macro_spearman",
    "mae_over_train_sd",
    "rna_state_marker_spearman",
    "all_protein_macro_spearman",
    "all_mae_over_train_sd",
)


@dataclass
class CandidateRow:
    query_index: int
    reference_indices: np.ndarray
    rna_scores: np.ndarray
    panel_scores: np.ndarray


@dataclass
class PanelCalibration:
    rna_rho: float
    panel_rho: float
    conflict_rho: float
    rna_reliability: float
    panel_reliability: float
    rna_alpha: float
    rna_beta: float
    panel_alpha: float
    panel_beta: float
    conflict_penalty: float
    interval_multipliers: np.ndarray
    n_pairs: int
    n_cells: int


@dataclass
class ECTPrediction:
    mean: np.ndarray
    q05_edge: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    uncertainty: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Strict donor-held-out RNA plus eight-ADT DOGMA transport "
            "for GSE271304 human thymus"
        )
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-cells-per-sample", type=int, default=5000)
    parser.add_argument("--min-genes", type=int, default=500)
    parser.add_argument("--min-rna-counts", type=int, default=1000)
    parser.add_argument("--max-mito-fraction", type=float, default=0.20)
    parser.add_argument("--min-adt-counts", type=int, default=10)
    parser.add_argument("--n-variable-genes", type=int, default=2500)
    parser.add_argument("--n-components", type=int, default=50)
    parser.add_argument("--rna-ridge-alpha", type=float, default=10.0)
    parser.add_argument("--panel-ridge-alpha", type=float, default=1.0)
    parser.add_argument("--panel-size", type=int, default=8)
    parser.add_argument("--random-panels", type=int, default=5)
    parser.add_argument("--neighbors", type=int, default=20)
    parser.add_argument("--rna-state-clusters", type=int, default=8)
    parser.add_argument("--posterior-samples", type=int, default=48)
    parser.add_argument("--posterior-temperature", type=float, default=0.7)
    parser.add_argument("--reliability-strength", type=float, default=30.0)
    parser.add_argument("--calibration-max-cells", type=int, default=3000)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _finite_spearman(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    finite = np.isfinite(left) & np.isfinite(right)
    if int(finite.sum()) < 3:
        return float("nan")
    left = left[finite]
    right = right[finite]
    if np.std(left) < 1e-12 or np.std(right) < 1e-12:
        return float("nan")
    return float(spearmanr(left, right).statistic)


def _unit_blocks(
    train_rna: np.ndarray,
    query_rna: np.ndarray,
    train_panel: np.ndarray,
    query_panel: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rna_scaler = StandardScaler().fit(train_rna)
    panel_scaler = StandardScaler().fit(train_panel)
    return (
        normalize(rna_scaler.transform(train_rna), norm="l2"),
        normalize(rna_scaler.transform(query_rna), norm="l2"),
        normalize(panel_scaler.transform(train_panel), norm="l2"),
        normalize(panel_scaler.transform(query_panel), norm="l2"),
    )


def _neighbor_indices(
    reference: np.ndarray, query: np.ndarray, neighbors: int
) -> tuple[np.ndarray, np.ndarray]:
    resolved = min(max(1, neighbors), len(reference))
    model = NearestNeighbors(
        n_neighbors=resolved,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    ).fit(reference)
    distances, indices = model.kneighbors(query)
    return indices.astype(np.int64), distances.astype(np.float64)


def _candidate_rows(
    reference_rna: np.ndarray,
    query_rna: np.ndarray,
    reference_panel: np.ndarray,
    query_panel: np.ndarray,
    *,
    neighbors: int,
    query_indices: np.ndarray | None = None,
    reference_indices: np.ndarray | None = None,
) -> list[CandidateRow]:
    rna_neighbors, _ = _neighbor_indices(reference_rna, query_rna, neighbors)
    panel_neighbors, _ = _neighbor_indices(reference_panel, query_panel, neighbors)
    if query_indices is None:
        query_indices = np.arange(len(query_rna), dtype=np.int64)
    if reference_indices is None:
        reference_indices = np.arange(len(reference_rna), dtype=np.int64)
    rows: list[CandidateRow] = []
    for local_query in range(len(query_rna)):
        local_references = np.unique(
            np.concatenate(
                (rna_neighbors[local_query], panel_neighbors[local_query])
            )
        )
        rna_similarity = reference_rna[local_references] @ query_rna[local_query]
        panel_similarity = (
            reference_panel[local_references] @ query_panel[local_query]
        )
        rows.append(
            CandidateRow(
                query_index=int(query_indices[local_query]),
                reference_indices=reference_indices[local_references],
                rna_scores=np.clip((rna_similarity + 1.0) / 2.0, 0.01, 0.99),
                panel_scores=np.clip(
                    (panel_similarity + 1.0) / 2.0, 0.01, 0.99
                ),
            )
        )
    return rows


def _softmax_weights(values: np.ndarray, temperature: float) -> np.ndarray:
    return softmax(np.asarray(values, dtype=np.float64) / temperature)


def _posterior_for_row(
    row: CandidateRow,
    reference_targets: np.ndarray,
    calibration: PanelCalibration,
    *,
    posterior_samples: int,
    temperature: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = len(row.reference_indices)
    rna_reliability = rng.beta(
        calibration.rna_alpha,
        calibration.rna_beta,
        size=(posterior_samples, count),
    )
    panel_reliability = rng.beta(
        calibration.panel_alpha,
        calibration.panel_beta,
        size=(posterior_samples, count),
    )
    rna_logit = np.log(row.rna_scores / (1.0 - row.rna_scores))
    panel_logit = np.log(row.panel_scores / (1.0 - row.panel_scores))
    conflict = np.abs(row.rna_scores - row.panel_scores)
    logits = (
        rna_reliability * rna_logit[None, :]
        + panel_reliability * panel_logit[None, :]
        - calibration.conflict_penalty * conflict[None, :]
    )
    weights = softmax(logits / temperature, axis=1)
    targets = reference_targets[row.reference_indices]
    prediction_samples = weights @ targets
    mean_weights = weights.mean(axis=0)
    mean_prediction = mean_weights @ targets
    q05_weights = np.quantile(weights, 0.05, axis=0)
    q05_weights /= max(float(q05_weights.sum()), 1e-12)
    q05_prediction = q05_weights @ targets
    local_variance = mean_weights @ ((targets - mean_prediction[None, :]) ** 2)
    posterior_variance = np.var(prediction_samples, axis=0)
    predictive_scale = np.sqrt(np.maximum(local_variance + posterior_variance, 1e-10))
    return mean_prediction, q05_prediction, predictive_scale


def _calibration_rows(
    rna: np.ndarray,
    panel: np.ndarray,
    targets: np.ndarray,
    donors: np.ndarray,
    hidden_mask: np.ndarray,
    *,
    neighbors: int,
    max_cells: int,
    seed: int,
) -> list[CandidateRow]:
    rna_unit = normalize(StandardScaler().fit_transform(rna), norm="l2")
    panel_unit = normalize(StandardScaler().fit_transform(panel), norm="l2")
    rng = np.random.default_rng(seed)
    unique_donors = np.unique(donors)
    per_donor = max(1, max_cells // max(len(unique_donors), 1))
    rows: list[CandidateRow] = []
    for donor in unique_donors:
        query_indices = np.flatnonzero(donors == donor)
        reference_indices = np.flatnonzero(donors != donor)
        if len(query_indices) > per_donor:
            query_indices = np.sort(
                rng.choice(query_indices, size=per_donor, replace=False)
            )
        rows.extend(
            _candidate_rows(
                rna_unit[reference_indices],
                rna_unit[query_indices],
                panel_unit[reference_indices],
                panel_unit[query_indices],
                neighbors=neighbors,
                query_indices=query_indices,
                reference_indices=reference_indices,
            )
        )
    if not rows:
        raise ValueError("No donor-out-of-fold calibration rows were constructed")
    return rows


def _estimate_calibration(
    rna: np.ndarray,
    panel: np.ndarray,
    targets: np.ndarray,
    donors: np.ndarray,
    hidden_mask: np.ndarray,
    *,
    neighbors: int,
    max_cells: int,
    posterior_samples: int,
    temperature: float,
    reliability_strength: float,
    seed: int,
) -> PanelCalibration:
    rows = _calibration_rows(
        rna,
        panel,
        targets,
        donors,
        hidden_mask,
        neighbors=neighbors,
        max_cells=max_cells,
        seed=seed,
    )
    target_scaler = StandardScaler().fit(targets[:, hidden_mask])
    target_unit = normalize(
        target_scaler.transform(targets[:, hidden_mask]), norm="l2"
    )
    rna_scores: list[np.ndarray] = []
    panel_scores: list[np.ndarray] = []
    target_scores: list[np.ndarray] = []
    conflicts: list[np.ndarray] = []
    for row in rows:
        truth = target_unit[row.query_index]
        similarity = target_unit[row.reference_indices] @ truth
        normalized_truth = np.clip((similarity + 1.0) / 2.0, 0.0, 1.0)
        rna_scores.append(row.rna_scores)
        panel_scores.append(row.panel_scores)
        target_scores.append(normalized_truth)
        conflicts.append(np.abs(row.rna_scores - row.panel_scores))
    rna_all = np.concatenate(rna_scores)
    panel_all = np.concatenate(panel_scores)
    target_all = np.concatenate(target_scores)
    conflict_all = np.concatenate(conflicts)
    rna_rho = _finite_spearman(rna_all, target_all)
    panel_rho = _finite_spearman(panel_all, target_all)
    conflict_rho = _finite_spearman(conflict_all, target_all)
    rna_rho = 0.0 if not np.isfinite(rna_rho) else rna_rho
    panel_rho = 0.0 if not np.isfinite(panel_rho) else panel_rho
    conflict_rho = 0.0 if not np.isfinite(conflict_rho) else conflict_rho
    rna_reliability = float(np.clip(0.5 + 0.45 * rna_rho, 0.05, 0.95))
    panel_reliability = float(np.clip(0.5 + 0.45 * panel_rho, 0.05, 0.95))
    conflict_penalty = float(2.0 * np.clip(-conflict_rho, 0.0, 1.0))

    provisional = PanelCalibration(
        rna_rho=rna_rho,
        panel_rho=panel_rho,
        conflict_rho=conflict_rho,
        rna_reliability=rna_reliability,
        panel_reliability=panel_reliability,
        rna_alpha=1.0 + reliability_strength * rna_reliability,
        rna_beta=1.0 + reliability_strength * (1.0 - rna_reliability),
        panel_alpha=1.0 + reliability_strength * panel_reliability,
        panel_beta=1.0 + reliability_strength * (1.0 - panel_reliability),
        conflict_penalty=conflict_penalty,
        interval_multipliers=np.ones(targets.shape[1], dtype=np.float64),
        n_pairs=int(len(target_all)),
        n_cells=int(len(rows)),
    )
    rng = np.random.default_rng(seed + 1709)
    residuals: list[np.ndarray] = []
    scales: list[np.ndarray] = []
    for row in rows:
        mean, _q05, scale = _posterior_for_row(
            row,
            targets,
            provisional,
            posterior_samples=posterior_samples,
            temperature=temperature,
            rng=rng,
        )
        residuals.append(np.abs(targets[row.query_index] - mean))
        scales.append(scale)
    residual_matrix = np.vstack(residuals)
    scale_matrix = np.maximum(np.vstack(scales), 1e-6)
    ratios = residual_matrix / scale_matrix
    multipliers = np.quantile(ratios, 0.90, axis=0)
    multipliers = np.clip(np.nan_to_num(multipliers, nan=1.645), 0.25, 10.0)
    provisional.interval_multipliers = multipliers
    return provisional


def _predict_dogma(
    train_rna: np.ndarray,
    query_rna: np.ndarray,
    train_panel: np.ndarray,
    query_panel: np.ndarray,
    train_targets: np.ndarray,
    calibration: PanelCalibration,
    *,
    neighbors: int,
    posterior_samples: int,
    temperature: float,
    seed: int,
) -> ECTPrediction:
    train_rna_unit, query_rna_unit, train_panel_unit, query_panel_unit = (
        _unit_blocks(train_rna, query_rna, train_panel, query_panel)
    )
    rows = _candidate_rows(
        train_rna_unit,
        query_rna_unit,
        train_panel_unit,
        query_panel_unit,
        neighbors=neighbors,
    )
    rng = np.random.default_rng(seed)
    means: list[np.ndarray] = []
    q05_predictions: list[np.ndarray] = []
    scales: list[np.ndarray] = []
    for row in rows:
        mean, q05_prediction, scale = _posterior_for_row(
            row,
            train_targets,
            calibration,
            posterior_samples=posterior_samples,
            temperature=temperature,
            rng=rng,
        )
        means.append(mean)
        q05_predictions.append(q05_prediction)
        scales.append(scale)
    mean_matrix = np.vstack(means)
    q05_matrix = np.vstack(q05_predictions)
    scale_matrix = np.vstack(scales)
    half_width = scale_matrix * calibration.interval_multipliers[None, :]
    train_scale = np.std(train_targets, axis=0)
    train_scale[train_scale < 1e-6] = 1.0
    uncertainty = np.mean(2.0 * half_width / train_scale[None, :], axis=1)
    return ECTPrediction(
        mean=mean_matrix,
        q05_edge=q05_matrix,
        lower=mean_matrix - half_width,
        upper=mean_matrix + half_width,
        uncertainty=uncertainty,
    )


def _knn_prediction(
    train_rna: np.ndarray,
    query_rna: np.ndarray,
    train_panel: np.ndarray,
    query_panel: np.ndarray,
    train_targets: np.ndarray,
    *,
    neighbors: int,
) -> np.ndarray:
    train_rna_unit, query_rna_unit, train_panel_unit, query_panel_unit = (
        _unit_blocks(train_rna, query_rna, train_panel, query_panel)
    )
    train_combined = np.column_stack((train_rna_unit, train_panel_unit)) / np.sqrt(2.0)
    query_combined = np.column_stack((query_rna_unit, query_panel_unit)) / np.sqrt(2.0)
    indices, distances = _neighbor_indices(train_combined, query_combined, neighbors)
    similarities = np.clip(1.0 - distances, -1.0, 1.0)
    weights = softmax(similarities / 0.10, axis=1)
    return np.einsum("nk,nkp->np", weights, train_targets[indices])


def _equal_dual_prediction(
    train_rna: np.ndarray,
    query_rna: np.ndarray,
    train_panel: np.ndarray,
    query_panel: np.ndarray,
    train_targets: np.ndarray,
    *,
    neighbors: int,
    temperature: float,
) -> np.ndarray:
    train_rna_unit, query_rna_unit, train_panel_unit, query_panel_unit = (
        _unit_blocks(train_rna, query_rna, train_panel, query_panel)
    )
    rows = _candidate_rows(
        train_rna_unit,
        query_rna_unit,
        train_panel_unit,
        query_panel_unit,
        neighbors=neighbors,
    )
    predictions: list[np.ndarray] = []
    for row in rows:
        rna_logit = np.log(row.rna_scores / (1.0 - row.rna_scores))
        panel_logit = np.log(row.panel_scores / (1.0 - row.panel_scores))
        score = 0.5 * rna_logit + 0.5 * panel_logit
        weights = _softmax_weights(score, temperature)
        predictions.append(weights @ train_targets[row.reference_indices])
    return np.vstack(predictions)


def _panel_ridge_prediction(
    train_rna: np.ndarray,
    query_rna: np.ndarray,
    train_panel: np.ndarray,
    query_panel: np.ndarray,
    train_targets: np.ndarray,
    *,
    alpha: float,
) -> np.ndarray:
    panel_scaler = StandardScaler().fit(train_panel)
    train_design = np.column_stack(
        (train_rna, panel_scaler.transform(train_panel))
    )
    query_design = np.column_stack(
        (query_rna, panel_scaler.transform(query_panel))
    )
    return Ridge(alpha=alpha).fit(train_design, train_targets).predict(query_design)


def _bootstrap_mean(
    values: np.ndarray, *, replicates: int, seed: int
) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
        }
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(replicates, len(values)), replace=True).mean(axis=1)
    return {
        "n": int(len(values)),
        "mean": float(np.mean(values)),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
    }


def _selective_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    uncertainty: np.ndarray,
    train_targets: np.ndarray,
    hidden_mask: np.ndarray,
) -> tuple[list[dict[str, float]], dict[str, float]]:
    scale = np.std(train_targets[:, hidden_mask], axis=0)
    scale[scale < 1e-6] = 1.0
    cell_error = np.mean(
        np.abs(truth[:, hidden_mask] - prediction[:, hidden_mask])
        / scale[None, :],
        axis=1,
    )
    order = np.argsort(uncertainty, kind="stable")
    rows: list[dict[str, float]] = []
    risks: list[float] = []
    for coverage in (0.25, 0.50, 0.75, 1.0):
        count = max(1, int(np.ceil(coverage * len(order))))
        selected = order[:count]
        risk = float(np.mean(cell_error[selected]))
        risks.append(risk)
        rows.append(
            {
                "coverage": coverage,
                "n_retained": float(count),
                "risk": risk,
                "uncertainty_threshold": float(np.max(uncertainty[selected])),
            }
        )
    return rows, {
        "selective_aurc_discrete": float(np.mean(risks)),
        "uncertainty_error_spearman": _finite_spearman(uncertainty, cell_error),
    }


def _calibration_metrics(
    truth: np.ndarray,
    prediction: ECTPrediction,
    train_targets: np.ndarray,
    hidden_mask: np.ndarray,
) -> dict[str, float]:
    inside = (truth[:, hidden_mask] >= prediction.lower[:, hidden_mask]) & (
        truth[:, hidden_mask] <= prediction.upper[:, hidden_mask]
    )
    train_scale = np.std(train_targets[:, hidden_mask], axis=0)
    train_scale[train_scale < 1e-6] = 1.0
    interval_width = np.mean(
        (prediction.upper[:, hidden_mask] - prediction.lower[:, hidden_mask])
        / train_scale[None, :]
    )
    _rows, selective = _selective_metrics(
        truth,
        prediction.mean,
        prediction.uncertainty,
        train_targets,
        hidden_mask,
    )
    return {
        "coverage90": float(np.mean(inside)),
        "interval_width_over_train_sd": float(interval_width),
        **selective,
    }


def _strategy_predictions(
    train_rna: np.ndarray,
    query_rna: np.ndarray,
    train_panel: np.ndarray,
    query_panel: np.ndarray,
    train_targets: np.ndarray,
    calibration: PanelCalibration,
    *,
    rna_prediction: np.ndarray,
    ridge_alpha: float,
    neighbors: int,
    posterior_samples: int,
    posterior_temperature: float,
    seed: int,
) -> tuple[dict[str, np.ndarray], ECTPrediction]:
    panel_ridge = _panel_ridge_prediction(
        train_rna,
        query_rna,
        train_panel,
        query_panel,
        train_targets,
        alpha=ridge_alpha,
    )
    panel_knn = _knn_prediction(
        train_rna,
        query_rna,
        train_panel,
        query_panel,
        train_targets,
        neighbors=neighbors,
    )
    equal_dual = _equal_dual_prediction(
        train_rna,
        query_rna,
        train_panel,
        query_panel,
        train_targets,
        neighbors=neighbors,
        temperature=posterior_temperature,
    )
    dogma = _predict_dogma(
        train_rna,
        query_rna,
        train_panel,
        query_panel,
        train_targets,
        calibration,
        neighbors=neighbors,
        posterior_samples=posterior_samples,
        temperature=posterior_temperature,
        seed=seed,
    )
    return (
        {
            "rna_only_ridge": rna_prediction,
            "rna_plus_panel_ridge": panel_ridge,
            "rna_plus_panel_knn": panel_knn,
            "equal_weight_dual_kernel": equal_dual,
            "dogma_posterior_mean": dogma.mean,
            "dogma_q05_edges": dogma.q05_edge,
        },
        dogma,
    )


def evaluate(
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    data = load_external_thymus(
        args.data_dir,
        args.manifest,
        min_genes=args.min_genes,
        min_rna_counts=args.min_rna_counts,
        max_mito_fraction=args.max_mito_fraction,
        min_adt_counts=args.min_adt_counts,
        max_cells_per_sample=args.max_cells_per_sample,
        seed=args.seed,
    )
    normalized = _normalize_rna(data.counts)
    donors = data.obs["donor"].astype(str).to_numpy()
    unique_donors = sorted(np.unique(donors).tolist())
    if len(unique_donors) < 3:
        raise ValueError("Strict LODO requires at least three donors")
    if not 0 < args.panel_size < data.proteins.shape[1]:
        raise ValueError("panel-size must be between 1 and n_proteins - 1")

    donor_metric_rows: list[dict[str, object]] = []
    panel_rows: list[dict[str, object]] = []
    calibration_rows: list[dict[str, object]] = []
    selective_rows: list[dict[str, object]] = []
    fold_diagnostics: list[dict[str, object]] = []

    for fold_index, held_donor in enumerate(unique_donors):
        query = donors == held_donor
        train = ~query
        if np.any(donors[train] == held_donor):
            raise AssertionError("Held-out donor leaked into the outer training set")
        features, variable, explained = _fold_rna_features(
            normalized,
            train,
            data.gene_names,
            n_variable_genes=args.n_variable_genes,
            n_components=args.n_components,
            seed=args.seed + fold_index,
        )
        train_rna = features[train]
        query_rna = features[query]
        train_targets = data.proteins[train]
        train_panel_inputs = data.panel_inputs[train]
        query_panel_inputs = data.panel_inputs[query]
        train_isotypes = data.isotype_inputs[train]
        query_isotypes = data.isotype_inputs[query]
        train_donors = donors[train]

        target_residuals = _donor_oof_residuals(
            train_rna,
            train_targets,
            train_donors,
            alpha=args.rna_ridge_alpha,
        )
        panel_residuals = _donor_oof_residuals(
            train_rna,
            train_panel_inputs,
            train_donors,
            alpha=args.rna_ridge_alpha,
        )
        selected = _select_cross_residual_panel(
            panel_residuals,
            target_residuals,
            args.panel_size,
        )
        rng = np.random.default_rng(args.seed + 1009 * fold_index)
        strategies: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]] = [
            (
                "selected8",
                "selected8",
                selected,
                train_panel_inputs[:, selected],
                query_panel_inputs[:, selected],
            )
        ]
        for replicate in range(args.random_panels):
            random_panel = np.sort(
                rng.choice(
                    data.proteins.shape[1],
                    size=args.panel_size,
                    replace=False,
                )
            )
            strategies.append(
                (
                    "random8",
                    f"random8_{replicate:03d}",
                    random_panel,
                    train_panel_inputs[:, random_panel],
                    query_panel_inputs[:, random_panel],
                )
            )
        strategies.append(
            (
                "isotype7",
                "isotype7",
                np.asarray([], dtype=np.int64),
                train_isotypes,
                query_isotypes,
            )
        )

        cluster_model = MiniBatchKMeans(
            n_clusters=args.rna_state_clusters,
            random_state=args.seed + fold_index,
            n_init=10,
            batch_size=4096,
        ).fit(train_rna)
        query_clusters = cluster_model.predict(query_rna)
        rna_prediction = Ridge(alpha=args.rna_ridge_alpha).fit(
            train_rna, train_targets
        ).predict(query_rna)

        fold_diagnostics.append(
            {
                "held_out_donor": held_donor,
                "n_train": int(train.sum()),
                "n_query": int(query.sum()),
                "n_training_donors": int(len(np.unique(train_donors))),
                "n_variable_genes": int(len(variable)),
                "rna_explained_variance_ratio": explained,
                "held_out_endpoint_used_for_fit": False,
            }
        )

        for strategy_index, (
            strategy_kind,
            panel_id,
            panel_indices,
            strategy_train_panel,
            strategy_query_panel,
        ) in enumerate(strategies):
            hidden_mask = np.ones(data.proteins.shape[1], dtype=bool)
            hidden_mask[panel_indices] = False
            if not hidden_mask.any():
                raise AssertionError("A panel cannot expose every evaluation endpoint")
            measured_names = (
                data.protein_names[panel_indices]
                if len(panel_indices)
                else data.isotype_names
            )
            for rank, name in enumerate(measured_names, start=1):
                panel_rows.append(
                    {
                        "held_out_donor": held_donor,
                        "strategy_kind": strategy_kind,
                        "panel_id": panel_id,
                        "rank": rank,
                        "protein": str(name),
                        "is_target_protein": bool(len(panel_indices)),
                    }
                )

            calibration = _estimate_calibration(
                train_rna,
                strategy_train_panel,
                train_targets,
                train_donors,
                hidden_mask,
                neighbors=args.neighbors,
                max_cells=args.calibration_max_cells,
                posterior_samples=args.posterior_samples,
                temperature=args.posterior_temperature,
                reliability_strength=args.reliability_strength,
                seed=args.seed + fold_index * 10007 + strategy_index * 101,
            )
            predictions, dogma = _strategy_predictions(
                train_rna,
                query_rna,
                strategy_train_panel,
                strategy_query_panel,
                train_targets,
                calibration,
                rna_prediction=rna_prediction,
                ridge_alpha=args.panel_ridge_alpha,
                neighbors=args.neighbors,
                posterior_samples=args.posterior_samples,
                posterior_temperature=args.posterior_temperature,
                seed=args.seed + fold_index * 10007 + strategy_index * 101 + 17,
            )

            # The held-out CLR endpoints enter only below, after all models,
            # panel choices, reliability estimates, and predictions are frozen.
            query_truth = data.proteins[query]
            for method, prediction in predictions.items():
                metrics = _reconstruction_metrics_with_all_targets(
                    query_truth,
                    prediction,
                    train_targets,
                    query_clusters,
                    hidden_mask,
                )
                record: dict[str, object] = {
                    "held_out_donor": held_donor,
                    "strategy_kind": strategy_kind,
                    "panel_id": panel_id,
                    "method": method,
                    "panel_size": int(len(measured_names)),
                    "n_query": int(query.sum()),
                    "n_unmeasured_proteins": int(hidden_mask.sum()),
                    **metrics,
                }
                if method == "dogma_posterior_mean":
                    record.update(
                        _calibration_metrics(
                            query_truth,
                            dogma,
                            train_targets,
                            hidden_mask,
                        )
                    )
                donor_metric_rows.append(record)

            selective, selective_summary = _selective_metrics(
                query_truth,
                dogma.mean,
                dogma.uncertainty,
                train_targets,
                hidden_mask,
            )
            for row in selective:
                selective_rows.append(
                    {
                        "held_out_donor": held_donor,
                        "strategy_kind": strategy_kind,
                        "panel_id": panel_id,
                        **row,
                    }
                )
            calibration_rows.extend(
                [
                    {
                        "held_out_donor": held_donor,
                        "strategy_kind": strategy_kind,
                        "panel_id": panel_id,
                        "evidence": "rna_similarity",
                        "training_pair_spearman": calibration.rna_rho,
                        "reliability_mean": calibration.rna_reliability,
                        "reliability_alpha": calibration.rna_alpha,
                        "reliability_beta": calibration.rna_beta,
                        "conflict_penalty": calibration.conflict_penalty,
                        "n_training_pairs": calibration.n_pairs,
                        "n_calibration_cells": calibration.n_cells,
                        **selective_summary,
                    },
                    {
                        "held_out_donor": held_donor,
                        "strategy_kind": strategy_kind,
                        "panel_id": panel_id,
                        "evidence": "panel_similarity",
                        "training_pair_spearman": calibration.panel_rho,
                        "reliability_mean": calibration.panel_reliability,
                        "reliability_alpha": calibration.panel_alpha,
                        "reliability_beta": calibration.panel_beta,
                        "conflict_penalty": calibration.conflict_penalty,
                        "n_training_pairs": calibration.n_pairs,
                        "n_calibration_cells": calibration.n_cells,
                        **selective_summary,
                    },
                    {
                        "held_out_donor": held_donor,
                        "strategy_kind": strategy_kind,
                        "panel_id": panel_id,
                        "evidence": "rna_panel_conflict",
                        "training_pair_spearman": calibration.conflict_rho,
                        "reliability_mean": np.nan,
                        "reliability_alpha": np.nan,
                        "reliability_beta": np.nan,
                        "conflict_penalty": calibration.conflict_penalty,
                        "n_training_pairs": calibration.n_pairs,
                        "n_calibration_cells": calibration.n_cells,
                        **selective_summary,
                    },
                ]
            )
        print(
            f"completed held-out donor={held_donor} train={int(train.sum())} "
            f"query={int(query.sum())}",
            flush=True,
        )

    donor_metrics = pd.DataFrame(donor_metric_rows)
    panels = pd.DataFrame(panel_rows)
    calibrations = pd.DataFrame(calibration_rows)
    selective = pd.DataFrame(selective_rows)
    summary = _summarize(
        donor_metrics,
        panels,
        fold_diagnostics,
        args=args,
        dataset={
            "accession": "GSE271304",
            "n_cells": int(len(data.obs)),
            "n_donors": int(len(unique_donors)),
            "n_libraries": int(data.obs["sample"].nunique()),
            "n_proteins": int(data.proteins.shape[1]),
            "n_isotypes": int(data.isotype_inputs.shape[1]),
        },
    )
    return donor_metrics, panels, calibrations, selective, summary


def _aggregate_method_rows(
    donor_metrics: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    numeric_metrics = list(SUMMARY_METRICS) + [
        "coverage90",
        "interval_width_over_train_sd",
        "selective_aurc_discrete",
        "uncertainty_error_spearman",
    ]
    for (strategy, method), frame in donor_metrics.groupby(
        ["strategy_kind", "method"], observed=True
    ):
        available = [metric for metric in numeric_metrics if metric in frame.columns]
        if strategy == "random8":
            donor_values = (
                frame.groupby(["held_out_donor", "panel_id"])[available]
                .mean()
                .groupby("held_out_donor")
                .median()
            )
        else:
            donor_values = frame.groupby("held_out_donor")[available].mean()
        for metric in available:
            if not np.isfinite(donor_values[metric].to_numpy(dtype=float)).any():
                continue
            values = _bootstrap_mean(
                donor_values[metric].to_numpy(),
                replicates=replicates,
                seed=seed,
            )
            rows.append(
                {
                    "strategy_kind": strategy,
                    "method": method,
                    "metric": metric,
                    **values,
                }
            )
    return pd.DataFrame(rows)


def _paired_delta_rows(
    donor_metrics: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    selected = donor_metrics[
        (donor_metrics.strategy_kind == "selected8")
        & (donor_metrics.method == "dogma_posterior_mean")
    ].set_index("held_out_donor")
    comparisons: list[tuple[str, pd.DataFrame, tuple[str, ...]]] = []
    for method in METHODS:
        if method == "dogma_posterior_mean":
            continue
        baseline = donor_metrics[
            (donor_metrics.strategy_kind == "selected8")
            & (donor_metrics.method == method)
        ].set_index("held_out_donor")
        comparisons.append(
            (f"selected8|{method}", baseline, tuple(SUMMARY_METRICS))
        )
    random = donor_metrics[
        (donor_metrics.strategy_kind == "random8")
        & (donor_metrics.method == "dogma_posterior_mean")
    ]
    if not random.empty:
        random = (
            random.groupby(["held_out_donor", "panel_id"])[list(SUMMARY_METRICS)]
            .mean()
            .groupby("held_out_donor")
            .median()
        )
        comparisons.append(
            (
                "random8|dogma_posterior_mean",
                random,
                ("all_protein_macro_spearman", "all_mae_over_train_sd"),
            )
        )
    isotype = donor_metrics[
        (donor_metrics.strategy_kind == "isotype7")
        & (donor_metrics.method == "dogma_posterior_mean")
    ].set_index("held_out_donor")
    comparisons.append(
        (
            "isotype7|dogma_posterior_mean",
            isotype,
            ("all_protein_macro_spearman", "all_mae_over_train_sd"),
        )
    )

    rows: list[dict[str, object]] = []
    for comparison, baseline, metrics in comparisons:
        common = selected.index.intersection(baseline.index)
        for metric in metrics:
            left = selected.loc[common, metric].to_numpy(dtype=float)
            right = baseline.loc[common, metric].to_numpy(dtype=float)
            if "mae" in metric:
                delta = right - left
                definition = "baseline_minus_selected_dogma; positive favors selected DOGMA"
            else:
                delta = left - right
                definition = "selected_dogma_minus_baseline; positive favors selected DOGMA"
            values = _bootstrap_mean(
                delta,
                replicates=replicates,
                seed=seed,
            )
            rows.append(
                {
                    "comparison": comparison,
                    "metric": metric,
                    "comparison_scope": (
                        "fixed_all_proteins"
                        if comparison.startswith(("random8|", "isotype7|"))
                        else "same_selected8_panel"
                    ),
                    "delta_definition": definition,
                    **values,
                }
            )
    return pd.DataFrame(rows)


def _summarize(
    donor_metrics: pd.DataFrame,
    panels: pd.DataFrame,
    fold_diagnostics: list[dict[str, object]],
    *,
    args: argparse.Namespace,
    dataset: dict[str, object],
) -> dict[str, object]:
    method_summary = _aggregate_method_rows(
        donor_metrics,
        replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    paired = _paired_delta_rows(
        donor_metrics,
        replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    selected_frequency = (
        panels[panels.strategy_kind == "selected8"]
        .groupby("protein", as_index=False)
        .agg(
            folds_selected=("held_out_donor", "nunique"),
            mean_rank=("rank", "mean"),
        )
        .sort_values(["folds_selected", "mean_rank"], ascending=[False, True])
    )

    def paired_result(comparison: str, metric: str) -> dict[str, object]:
        match = paired[
            (paired.comparison == comparison) & (paired.metric == metric)
        ]
        if len(match) != 1:
            raise ValueError(f"Missing paired gate result for {comparison}/{metric}")
        return match.iloc[0].to_dict()

    ridge_rho = paired_result(
        "selected8|rna_plus_panel_ridge",
        "unmeasured_protein_macro_spearman",
    )
    ridge_mae = paired_result(
        "selected8|rna_plus_panel_ridge", "mae_over_train_sd"
    )
    equal_rho = paired_result(
        "selected8|equal_weight_dual_kernel",
        "unmeasured_protein_macro_spearman",
    )
    equal_mae = paired_result(
        "selected8|equal_weight_dual_kernel", "mae_over_train_sd"
    )
    random_rho = paired_result(
        "random8|dogma_posterior_mean", "all_protein_macro_spearman"
    )
    random_mae = paired_result(
        "random8|dogma_posterior_mean", "all_mae_over_train_sd"
    )
    isotype_rho = paired_result(
        "isotype7|dogma_posterior_mean", "all_protein_macro_spearman"
    )
    isotype_mae = paired_result(
        "isotype7|dogma_posterior_mean", "all_mae_over_train_sd"
    )
    selected_dogma = donor_metrics[
        (donor_metrics.strategy_kind == "selected8")
        & (donor_metrics.method == "dogma_posterior_mean")
    ]
    coverage_mean = float(selected_dogma.coverage90.mean())
    width_mean = float(selected_dogma.interval_width_over_train_sd.mean())
    uncertainty_rho_mean = float(selected_dogma.uncertainty_error_spearman.mean())
    beats_ridge = bool(
        ridge_rho["ci95_low"] > 0.0 and ridge_mae["ci95_low"] > 0.0
    )
    beats_equal_dual = bool(
        equal_rho["ci95_low"] > 0.0 and equal_mae["ci95_low"] > 0.0
    )
    panel_beats_controls = bool(
        random_rho["ci95_low"] > 0.0
        and random_mae["ci95_low"] > 0.0
        and isotype_rho["ci95_low"] > 0.0
        and isotype_mae["ci95_low"] > 0.0
    )
    interval_gate = bool(0.85 <= coverage_mean <= 0.95 and width_mean <= 2.0)
    uncertainty_ranking_gate = bool(uncertainty_rho_mean > 0.0)
    return {
        "dataset": dataset,
        "protocol": {
            "outer_split": "leave one complete donor out",
            "held_out_unmeasured_proteins_used_for_fit": False,
            "panel_selection": (
                "outer-training donor-OOF residual coverage; no held-out donor endpoint"
            ),
            "rna_features": (
                "variable genes, SVD, and scaling fit separately in each outer training fold"
            ),
            "transport_support": (
                "query-to-outer-training union of RNA and observed-panel kNN candidates"
            ),
            "reliability": (
                "fold-global beta reliability from outer-training donor-OOF pairwise "
                "hidden-protein concordance"
            ),
            "q05_method": (
                "renormalized 5th-percentile edge weights; not a lower protein-value quantile"
            ),
            "intervals": (
                "approximate 90% OOF scale-calibrated transport intervals; exploratory, "
                "not split-conformal"
            ),
            "random_panel_comparison": (
                "all-protein metrics are the fair common endpoint; hidden-only metrics "
                "exclude each strategy's own measured panel"
            ),
            "implementation_scope": (
                "DOGMA-inspired two-evidence downstream runner; core DOGMA code and frozen "
                "artifacts are unchanged"
            ),
        },
        "config": {
            key: value
            for key, value in vars(args).items()
            if key not in {"data_dir", "manifest", "output_dir"}
        },
        "fold_diagnostics": fold_diagnostics,
        "selected_panel_frequency": selected_frequency.to_dict("records"),
        "method_summary": method_summary.to_dict("records"),
        "paired_deltas": paired.to_dict("records"),
        "decision": {
            "gate_definition": {
                "full_method": (
                    "selected-8 DOGMA must beat RNA+8 ridge and the equal-weight "
                    "dual kernel on both hidden-protein Spearman and normalized MAE, "
                    "with donor-bootstrap CI lower bounds above zero"
                ),
                "panel_evidence": (
                    "selected-8 DOGMA must beat random-8 and isotype-7 DOGMA on the "
                    "fixed all-139-protein Spearman and normalized MAE endpoints"
                ),
                "uncertainty": (
                    "uncertainty must rank cell error positively; nominal coverage "
                    "must be 0.85-0.95 with mean width no more than 2 train SD"
                ),
                "status": (
                    "retrospective smoke interpretation; freeze unchanged before "
                    "any larger confirmatory run"
                ),
            },
            "beats_rna_plus_panel_ridge": beats_ridge,
            "beats_equal_weight_dual_kernel": beats_equal_dual,
            "panel_beats_random_and_isotype": panel_beats_controls,
            "uncertainty_ranking_gate": uncertainty_ranking_gate,
            "interval_gate": interval_gate,
            "full_method_gate_passed": bool(beats_ridge and beats_equal_dual),
            "overall_dogma_application_passed": bool(
                beats_ridge and beats_equal_dual and interval_gate
            ),
            "coverage90_mean": coverage_mean,
            "interval_width_over_train_sd_mean": width_mean,
            "uncertainty_error_spearman_mean": uncertainty_rho_mean,
            "claim_boundary": (
                "A positive panel-control result supports biological information in "
                "the measured panel, not an DOGMA method advantage. Full DOGMA value "
                "requires the full-method and interval gates."
            ),
        },
    }


def _json_default(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value)!r}")


def write_outputs(
    donor_metrics: pd.DataFrame,
    panels: pd.DataFrame,
    calibrations: pd.DataFrame,
    selective: pd.DataFrame,
    summary: dict[str, object],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    donor_metrics.to_csv(output_dir / "donor_metrics.csv", index=False)
    panels.to_csv(output_dir / "panel_selections.csv", index=False)
    calibrations.to_csv(output_dir / "calibration_metrics.csv", index=False)
    selective.to_csv(output_dir / "selective_metrics.csv", index=False)
    method_summary = pd.DataFrame(summary["method_summary"])
    paired = pd.DataFrame(summary["paired_deltas"])
    method_summary.to_csv(output_dir / "method_summary.csv", index=False)
    paired.to_csv(output_dir / "paired_deltas.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )

    selected = method_summary[method_summary.strategy_kind == "selected8"]
    table = selected[
        selected.metric.isin(
            ["unmeasured_protein_macro_spearman", "mae_over_train_sd"]
        )
    ]
    lines = [
        "# GSE271304 donor-held-out multi-evidence panel transport",
        "",
        "All feature fitting, panel selection, reliability calibration, and prediction "
        "exclude the complete query donor. The query donor contributes only RNA and its "
        "explicitly measured panel/isotype inputs before scoring; unmeasured CLR proteins "
        "are read only for final evaluation.",
        "",
        f"Run size: {summary['dataset']['n_cells']} cells, "
        f"{summary['dataset']['n_donors']} donors, "
        f"max {summary['config']['max_cells_per_sample']} cells per library, "
        f"{summary['config']['random_panels']} random panel replicate(s), and "
        f"{summary['config']['bootstrap_replicates']} donor-bootstrap draws.",
        "",
        "| Selected-8 method | Metric | Mean | 95% donor bootstrap CI |",
        "|---|---|---:|---:|",
    ]
    for row in table.itertuples(index=False):
        lines.append(
            f"| {row.method} | {row.metric} | {row.mean:.4f} | "
            f"[{row.ci95_low:.4f}, {row.ci95_high:.4f}] |"
        )
    lines.extend(
        [
            "",
            "## Gates",
            "",
            f"- Beats RNA+8 ridge on both hidden-protein rho and MAE: "
            f"{summary['decision']['beats_rna_plus_panel_ridge']}.",
            f"- Beats equal-weight dual kernel on both hidden-protein rho and MAE: "
            f"{summary['decision']['beats_equal_weight_dual_kernel']}.",
            f"- Selected panel beats random/isotype panels on fixed all-protein endpoints: "
            f"{summary['decision']['panel_beats_random_and_isotype']}.",
            f"- Uncertainty ranking gate: "
            f"{summary['decision']['uncertainty_ranking_gate']}; interval gate: "
            f"{summary['decision']['interval_gate']} "
            f"(coverage={summary['decision']['coverage90_mean']:.3f}, "
            f"width={summary['decision']['interval_width_over_train_sd_mean']:.3f} "
            "train SD).",
            f"- Overall DOGMA application gate: "
            f"{summary['decision']['overall_dogma_application_passed']}.",
            "",
            "Panel-versus-panel claims use only fixed all-139-protein metrics. "
            "Hidden-only metrics have panel-specific endpoint masks and are diagnostic only "
            "for those comparisons.",
            "",
            "## Interpretation boundary",
            "",
            "This is a CPU downstream adapter that mirrors DOGMA's calibrated-evidence "
            "posterior over a query-to-training support. It does not call or alter the core "
            "DOGMA graph builder. Reliability is fold-global, the q05 method renormalizes "
            "edge lower bounds, and intervals reuse outer-training OOF cells for both "
            "reliability and scale calibration; interval results are exploratory rather "
            "than formal split-conformal guarantees.",
            "",
            "Random-panel fairness should be judged on the fixed all-protein metrics. "
            "Hidden-only metrics exclude the particular markers measured by each panel.",
            "A positive selected-panel comparison shows that its observed ADTs contain "
            "biological information; it does not establish an DOGMA method advantage when "
            "the RNA+panel ridge or interval gates fail.",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    donor_metrics, panels, calibrations, selective, summary = evaluate(args)
    write_outputs(
        donor_metrics,
        panels,
        calibrations,
        selective,
        summary,
        args.output_dir,
    )
    print((args.output_dir / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
