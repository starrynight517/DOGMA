#!/usr/bin/env python3
"""Donor-held-out chronological-age regression for sampled mouse OPCs.

The experiment is deliberately donor-level. Cell labels are normalized to one
unit of mass per donor, graph hyperparameters are selected in an inner donor
CV, and every reported prediction is aggregated before scoring. The frozen
graph and PCA coordinates make this a transductive RNA-only label-holdout test,
not an inductive trajectory experiment.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import kendalltau, spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOGMA_ROOT = PROJECT_ROOT.parent / "data"
DEFAULT_ARTIFACT = (
    PROJECT_ROOT
    / "runs"
    / "pca100_go200_dogma_20260726"
    / "graph1"
    / "frozen_transport_graph"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "runs" / "opc_donor_age_regression_20260726"
DEFAULT_SAMPLING_TABLE = (
    DOGMA_ROOT / "datasets_sampled_leiden" / "sampling_by_cluster.csv"
)

AGE_MONTHS = {
    "4-week-old stage": 1.0,
    "6-month-old stage": 6.0,
    "12-month-old stage": 12.0,
    "24-month-old stage": 24.0,
}
DIFFUSION_STEPS = (1, 2, 4, 8, 16, 32)
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


@dataclass
class CoefficientModel:
    name: str
    hyperparameters: tuple[float | int | str, ...]
    outer: np.ndarray
    inner: np.ndarray
    outer_coverage: np.ndarray | None = None


@dataclass
class PreparedData:
    nodes: pd.DataFrame
    features: np.ndarray
    mouse_mask: np.ndarray
    mouse_indices: np.ndarray
    donors: np.ndarray
    donor_names: np.ndarray
    donor_index: np.ndarray
    ages_months: np.ndarray
    ages_log2: np.ndarray
    donor_batches: np.ndarray
    donor_sexes: np.ndarray
    cell_weights: np.ndarray
    donor_ess: np.ndarray
    donor_features: np.ndarray
    nuisance_features: np.ndarray
    sampling_diagnostics: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--sampling-table", type=Path, default=DEFAULT_SAMPLING_TABLE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ipw-cap", type=float, default=50.0)
    return parser.parse_args()


def _mode(values: pd.Series) -> str:
    counts = values.astype(str).value_counts()
    return str(counts.index[0])


def _sampling_weights(
    nodes: pd.DataFrame,
    mouse_mask: np.ndarray,
    donors: np.ndarray,
    donor_index: np.ndarray,
    table_path: Path,
    cap: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    table = pd.read_csv(table_path)
    table = table.loc[table["group_id"].astype(str).eq("graph1_mouse")].copy()
    if table.empty:
        raise ValueError("sampling_by_cluster.csv has no graph1_mouse rows")
    fraction = {
        str(int(row.cluster)): float(row.sampling_fraction)
        for row in table.itertuples(index=False)
    }
    clusters = nodes.loc[mouse_mask, "leiden"].astype(str).to_numpy()
    missing = sorted(set(clusters).difference(fraction))
    if missing:
        raise ValueError(f"Mouse Leiden clusters lack sampling fractions: {missing}")
    inverse = np.asarray([1.0 / fraction[value] for value in clusters], dtype=np.float64)
    inverse_uncapped = inverse.copy()
    inverse = np.minimum(inverse, float(cap))

    weights = np.zeros(len(nodes), dtype=np.float64)
    weights[mouse_mask] = inverse
    ess = np.zeros(len(donors), dtype=np.float64)
    for donor_id in range(len(donors)):
        selected = mouse_mask & (donor_index == donor_id)
        total = float(weights[selected].sum())
        if total <= 0:
            raise ValueError(f"Donor {donors[donor_id]} has zero sampling weight")
        weights[selected] /= total
        local = weights[selected]
        ess[donor_id] = float(local.sum() ** 2 / np.square(local).sum())
    return weights, ess, {
        "weighting": "inverse Leiden-cluster sampling fraction, capped then normalized to total one per donor",
        "ipw_cap": float(cap),
        "uncapped_min": float(inverse_uncapped.min()),
        "uncapped_max": float(inverse_uncapped.max()),
        "capped_cells": int(np.sum(inverse_uncapped > cap)),
        "donor_ess_min": float(ess.min()),
        "donor_ess_median": float(np.median(ess)),
        "donor_ess_max": float(ess.max()),
        "remaining_limitation": (
            "Cluster IPW does not exactly invert the second-stage metadata-diverse "
            "allocation; no cell abundance or age prevalence is interpreted."
        ),
    }


def prepare_data(artifact: Path, sampling_table: Path, ipw_cap: float) -> PreparedData:
    nodes = pd.read_parquet(artifact / "nodes.parquet").sort_values("node_index")
    nodes = nodes.reset_index(drop=True)
    expected = np.arange(len(nodes), dtype=np.int64)
    if not np.array_equal(nodes["node_index"].to_numpy(dtype=np.int64), expected):
        raise ValueError("Frozen node indices are not dense")
    with (artifact / "manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    slices = manifest.get("node_features", {}).get("feature_slices", {})
    pca_start, pca_stop = map(int, slices.get("pca", [0, 100]))
    latent = np.stack(nodes["latent_mean"].map(np.asarray)).astype(np.float64)
    if pca_stop > latent.shape[1]:
        raise ValueError("Artifact does not contain the declared PCA feature slice")
    features = latent[:, pca_start:pca_stop]

    mouse_mask = nodes["domain"].astype(str).eq("graph1/Mus musculus.h5ad").to_numpy()
    mouse_indices = np.flatnonzero(mouse_mask)
    if mouse_indices.size != 2500:
        raise ValueError(f"Expected 2,500 sampled mouse OPCs, found {mouse_indices.size}")
    cell_types = nodes.loc[mouse_mask, "cell_type"].astype(str).unique().tolist()
    if cell_types != ["oligodendrocyte precursor cell"]:
        raise ValueError(f"Mouse age experiment is not OPC-only: {cell_types}")

    donor_names = np.asarray(sorted(nodes.loc[mouse_mask, "donor"].astype(str).unique()))
    donors = nodes["donor"].astype(str).to_numpy()
    donor_lookup = {value: index for index, value in enumerate(donor_names)}
    donor_index = np.full(len(nodes), -1, dtype=np.int64)
    donor_index[mouse_mask] = np.asarray(
        [donor_lookup[value] for value in donors[mouse_mask]], dtype=np.int64
    )
    n_donors = len(donor_names)
    if n_donors != 20:
        raise ValueError(f"Expected 20 mouse donors, found {n_donors}")

    ages_months = np.zeros(n_donors, dtype=np.float64)
    donor_batches = np.empty(n_donors, dtype=object)
    donor_sexes = np.empty(n_donors, dtype=object)
    for donor_id, donor in enumerate(donor_names):
        frame = nodes.loc[mouse_mask & (donor_index == donor_id)]
        stages = frame["development_stage"].astype(str).unique().tolist()
        if len(stages) != 1 or stages[0] not in AGE_MONTHS:
            raise ValueError(f"Donor {donor} has invalid age labels: {stages}")
        sexes = frame["sex"].astype(str).unique().tolist()
        if len(sexes) != 1:
            raise ValueError(f"Donor {donor} spans multiple sexes: {sexes}")
        ages_months[donor_id] = AGE_MONTHS[stages[0]]
        donor_batches[donor_id] = _mode(frame["batch"])
        donor_sexes[donor_id] = sexes[0]
    ages_log2 = np.log2(ages_months)

    cell_weights, donor_ess, sampling_diagnostics = _sampling_weights(
        nodes,
        mouse_mask,
        donor_names,
        donor_index,
        sampling_table,
        ipw_cap,
    )
    donor_features = np.zeros((n_donors, features.shape[1]), dtype=np.float64)
    for donor_id in range(n_donors):
        selected = mouse_mask & (donor_index == donor_id)
        donor_features[donor_id] = np.average(
            features[selected], axis=0, weights=cell_weights[selected]
        )

    batches = sorted(set(donor_batches.tolist()))
    sexes = sorted(set(donor_sexes.tolist()))
    nuisance_features = np.zeros((n_donors, len(batches) + len(sexes)), dtype=np.float64)
    for donor_id in range(n_donors):
        nuisance_features[donor_id, batches.index(str(donor_batches[donor_id]))] = 1.0
        nuisance_features[
            donor_id, len(batches) + sexes.index(str(donor_sexes[donor_id]))
        ] = 1.0
    sampling_diagnostics.update(
        {
            "age_counts": {
                str(age): int(np.sum(ages_months == age))
                for age in sorted(np.unique(ages_months))
            },
            "donors": n_donors,
            "mouse_cells": int(mouse_indices.size),
            "pca_dimensions": int(features.shape[1]),
            "batch_categories": batches,
            "sex_categories": sexes,
        }
    )
    return PreparedData(
        nodes=nodes,
        features=features,
        mouse_mask=mouse_mask,
        mouse_indices=mouse_indices,
        donors=donors,
        donor_names=donor_names,
        donor_index=donor_index,
        ages_months=ages_months,
        ages_log2=ages_log2,
        donor_batches=donor_batches,
        donor_sexes=donor_sexes,
        cell_weights=cell_weights,
        donor_ess=donor_ess,
        donor_features=donor_features,
        nuisance_features=nuisance_features,
        sampling_diagnostics=sampling_diagnostics,
    )


def _transition_matrix(
    frame: pd.DataFrame,
    n_nodes: int,
    *,
    weight_column: str,
) -> sparse.csr_matrix:
    matrix = sparse.coo_matrix(
        (
            frame[weight_column].to_numpy(dtype=np.float64),
            (
                frame["src"].to_numpy(dtype=np.int64),
                frame["dst"].to_numpy(dtype=np.int64),
            ),
        ),
        shape=(n_nodes, n_nodes),
    ).tocsr()
    matrix = matrix.maximum(matrix.T).tocsr()
    matrix.setdiag(0.0)
    matrix.eliminate_zeros()
    degree = np.asarray(matrix.sum(axis=1)).ravel()
    inverse = np.divide(
        1.0,
        degree,
        out=np.zeros_like(degree, dtype=np.float64),
        where=degree > 0,
    )
    walk = (sparse.diags(inverse) @ matrix).tocsr()
    return (0.5 * sparse.eye(n_nodes, format="csr") + 0.5 * walk).tocsr()


def load_transitions(
    artifact: Path,
    prepared: PreparedData,
) -> tuple[dict[str, sparse.csr_matrix], dict[str, Any]]:
    edges = pd.read_parquet(artifact / "edges.parquet")
    edges = edges.loc[edges["is_message_passing_edge"].astype(bool)].copy()
    mnn = pd.read_parquet(artifact / "baselines" / "mnn_edges.parquet")
    mouse = prepared.mouse_mask
    mnn_mouse = mnn.loc[
        mouse[mnn["src"].to_numpy(dtype=np.int64)]
        & mouse[mnn["dst"].to_numpy(dtype=np.int64)]
    ].copy()
    dogma_mouse = edges.loc[
        mouse[edges["src"].to_numpy(dtype=np.int64)]
        & mouse[edges["dst"].to_numpy(dtype=np.int64)]
    ].copy()
    transitions = {
        "mnn_mouse": _transition_matrix(
            mnn_mouse, len(prepared.nodes), weight_column="transition_prob"
        ),
        "dogma_mouse_only": _transition_matrix(
            dogma_mouse, len(prepared.nodes), weight_column="transition_prob_mean"
        ),
        "dogma_full": _transition_matrix(
            edges, len(prepared.nodes), weight_column="transition_prob_mean"
        ),
    }
    diagnostics = {
        "mnn_mouse_directed_edges": int(len(mnn_mouse)),
        "dogma_mouse_directed_edges": int(len(dogma_mouse)),
        "dogma_full_directed_edges": int(len(edges)),
        "dogma_cross_species_directed_edges": int(
            edges["relation_type"].astype(str).str.startswith("cross_species").sum()
        ),
        "symmetrization": "maximum of the two directed weights",
        "walk": "0.5 identity + 0.5 row-normalized adjacency",
    }
    return transitions, diagnostics


def _uniform_coefficients(n_donors: int) -> CoefficientModel:
    outer = np.zeros((1, n_donors, n_donors), dtype=np.float64)
    inner = np.zeros((1, n_donors, n_donors, n_donors), dtype=np.float64)
    for outer_id in range(n_donors):
        allowed = np.arange(n_donors) != outer_id
        outer[0, outer_id, allowed] = 1.0 / int(allowed.sum())
        for inner_id in range(n_donors):
            if inner_id == outer_id:
                continue
            allowed = (np.arange(n_donors) != outer_id) & (
                np.arange(n_donors) != inner_id
            )
            inner[0, outer_id, inner_id, allowed] = 1.0 / int(allowed.sum())
    return CoefficientModel(
        name="donor_mean",
        hyperparameters=("mean",),
        outer=outer,
        inner=inner,
    )


def _ridge_coefficients(
    name: str,
    features: np.ndarray,
    alphas: tuple[float, ...],
) -> CoefficientModel:
    n_donors = len(features)
    outer = np.zeros((len(alphas), n_donors, n_donors), dtype=np.float64)
    inner = np.zeros(
        (len(alphas), n_donors, n_donors, n_donors), dtype=np.float64
    )

    def coefficients(train: np.ndarray, query: int, alpha: float) -> np.ndarray:
        scaler = StandardScaler().fit(features[train])
        train_x = scaler.transform(features[train])
        query_x = scaler.transform(features[[query]])
        model = Ridge(alpha=float(alpha), fit_intercept=True)
        model.fit(train_x, np.eye(len(train), dtype=np.float64))
        local = np.asarray(model.predict(query_x)).reshape(-1)
        result = np.zeros(n_donors, dtype=np.float64)
        result[train] = local
        return result

    all_ids = np.arange(n_donors)
    for alpha_index, alpha in enumerate(alphas):
        for outer_id in range(n_donors):
            train = all_ids[all_ids != outer_id]
            outer[alpha_index, outer_id] = coefficients(train, outer_id, alpha)
            for inner_id in range(n_donors):
                if inner_id == outer_id:
                    continue
                train = all_ids[(all_ids != outer_id) & (all_ids != inner_id)]
                inner[alpha_index, outer_id, inner_id] = coefficients(
                    train, inner_id, alpha
                )
    return CoefficientModel(
        name=name,
        hyperparameters=tuple(alphas),
        outer=outer,
        inner=inner,
    )


def _graph_coefficients(
    name: str,
    transition: sparse.csr_matrix,
    prepared: PreparedData,
    steps: tuple[int, ...],
) -> CoefficientModel:
    n_nodes = len(prepared.nodes)
    n_donors = len(prepared.donor_names)
    seeds = np.zeros((n_nodes, n_donors), dtype=np.float64)
    for donor_id in range(n_donors):
        selected = prepared.mouse_mask & (prepared.donor_index == donor_id)
        seeds[selected, donor_id] = prepared.cell_weights[selected]

    outer = np.zeros((len(steps), n_donors, n_donors), dtype=np.float64)
    inner = np.zeros(
        (len(steps), n_donors, n_donors, n_donors), dtype=np.float64
    )
    coverage = np.zeros((len(steps), n_donors), dtype=np.float64)

    def aggregate_coefficients(
        basis: np.ndarray,
        query_id: int,
        excluded: tuple[int, ...],
    ) -> tuple[np.ndarray, float]:
        query = prepared.mouse_mask & (prepared.donor_index == query_id)
        query_basis = basis[query]
        query_weights = prepared.cell_weights[query]
        allowed = np.ones(n_donors, dtype=bool)
        allowed[list(excluded)] = False
        denominator = query_basis[:, allowed].sum(axis=1)
        valid = denominator > 1e-14
        result = np.zeros(n_donors, dtype=np.float64)
        if valid.any():
            scaled = query_weights[valid] / denominator[valid]
            result[allowed] = scaled @ query_basis[valid][:, allowed]
        missing_mass = float(query_weights[~valid].sum())
        if missing_mass > 0:
            result[allowed] += missing_mass / int(allowed.sum())
        total = float(result.sum())
        if total <= 0:
            result[allowed] = 1.0 / int(allowed.sum())
        else:
            result /= total
        return result, float(query_weights[valid].sum())

    step_lookup = {step: index for index, step in enumerate(steps)}
    basis = seeds
    for iteration in range(1, max(steps) + 1):
        basis = transition @ basis
        if iteration not in step_lookup:
            continue
        step_index = step_lookup[iteration]
        for outer_id in range(n_donors):
            values, covered = aggregate_coefficients(
                basis, outer_id, (outer_id,)
            )
            outer[step_index, outer_id] = values
            coverage[step_index, outer_id] = covered
            for inner_id in range(n_donors):
                if inner_id == outer_id:
                    continue
                values, _ = aggregate_coefficients(
                    basis, inner_id, (outer_id, inner_id)
                )
                inner[step_index, outer_id, inner_id] = values
    return CoefficientModel(
        name=name,
        hyperparameters=tuple(steps),
        outer=outer,
        inner=inner,
        outer_coverage=coverage,
    )


def _nested_predictions(
    labels: np.ndarray,
    model: CoefficientModel,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_hyperparameters, n_donors, _ = model.outer.shape
    outer_predictions = np.einsum("hqd,d->hq", model.outer, labels)
    inner_predictions = np.einsum("hqrd,d->hqr", model.inner, labels)
    truth = labels[None, None, :]
    error = np.abs(inner_predictions - truth)
    mask = ~np.eye(n_donors, dtype=bool)
    scores = np.sum(error * mask[None, :, :], axis=2) / (n_donors - 1)
    if n_hyperparameters == 1:
        best = np.zeros(n_donors, dtype=np.int64)
    else:
        best = np.argmin(scores, axis=0)
    predictions = outer_predictions[best, np.arange(n_donors)]
    selected = np.asarray([model.hyperparameters[index] for index in best], dtype=object)
    if model.outer_coverage is None:
        coverage = np.ones(n_donors, dtype=np.float64)
    else:
        coverage = model.outer_coverage[best, np.arange(n_donors)]
    return predictions, selected, coverage


def _finite_correlation(function, truth: np.ndarray, prediction: np.ndarray) -> float:
    value = function(truth, prediction).statistic
    return float(value) if np.isfinite(value) else float("nan")


def _metrics(truth_log2: np.ndarray, prediction_log2: np.ndarray) -> dict[str, float]:
    truth_months = np.power(2.0, truth_log2)
    prediction_months = np.power(2.0, prediction_log2)
    return {
        "log2_age_mae": float(np.mean(np.abs(truth_log2 - prediction_log2))),
        "age_month_mae": float(np.mean(np.abs(truth_months - prediction_months))),
        "spearman": _finite_correlation(spearmanr, truth_log2, prediction_log2),
        "kendall_tau": _finite_correlation(kendalltau, truth_log2, prediction_log2),
    }


def evaluate_models(
    labels: np.ndarray,
    models: dict[str, CoefficientModel],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    predictions: dict[str, np.ndarray] = {}
    selections: dict[str, np.ndarray] = {}
    coverage: dict[str, np.ndarray] = {}
    for name, model in models.items():
        prediction, selected, covered = _nested_predictions(labels, model)
        predictions[name] = prediction
        selections[name] = selected
        coverage[name] = covered
    return predictions, selections, coverage


def audit_coefficient_models(
    models: dict[str, CoefficientModel],
) -> dict[str, Any]:
    audits: dict[str, Any] = {}
    for name, model in models.items():
        n_hyperparameters, n_donors, _ = model.outer.shape
        outer_sum_error = float(np.max(np.abs(model.outer.sum(axis=2) - 1.0)))
        outer_query_weight = float(
            max(
                abs(model.outer[hyperparameter, donor, donor])
                for hyperparameter in range(n_hyperparameters)
                for donor in range(n_donors)
            )
        )
        inner_sum_error = 0.0
        inner_held_weight = 0.0
        for hyperparameter in range(n_hyperparameters):
            for outer_id in range(n_donors):
                for inner_id in range(n_donors):
                    if inner_id == outer_id:
                        continue
                    row = model.inner[hyperparameter, outer_id, inner_id]
                    inner_sum_error = max(inner_sum_error, abs(float(row.sum()) - 1.0))
                    inner_held_weight = max(
                        inner_held_weight,
                        abs(float(row[outer_id])),
                        abs(float(row[inner_id])),
                    )
        if outer_sum_error > 1e-8 or inner_sum_error > 1e-8:
            raise AssertionError(f"{name} coefficient rows are not normalized")
        if outer_query_weight > 1e-12 or inner_held_weight > 1e-12:
            raise AssertionError(f"{name} coefficient table leaks held-out labels")
        audits[name] = {
            "outer_max_row_sum_error": outer_sum_error,
            "inner_max_row_sum_error": inner_sum_error,
            "outer_max_query_label_weight": outer_query_weight,
            "inner_max_held_label_weight": inner_held_weight,
        }
    return audits


def _stratified_bootstrap_indices(
    ages: np.ndarray,
    replicates: int,
    rng: np.random.Generator,
) -> np.ndarray:
    parts = []
    for age in sorted(np.unique(ages)):
        indices = np.flatnonzero(ages == age)
        parts.append(rng.choice(indices, size=(replicates, len(indices)), replace=True))
    return np.concatenate(parts, axis=1)


def bootstrap_summaries(
    prepared: PreparedData,
    predictions: dict[str, np.ndarray],
    replicates: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    draws = _stratified_bootstrap_indices(prepared.ages_months, replicates, rng)
    truth = prepared.ages_log2
    summaries: dict[str, Any] = {}
    for method, prediction in predictions.items():
        log_error = np.abs(truth - prediction)
        month_error = np.abs(np.power(2.0, truth) - np.power(2.0, prediction))
        log_draw = log_error[draws].mean(axis=1)
        month_draw = month_error[draws].mean(axis=1)
        point = _metrics(truth, prediction)
        summaries[method] = {
            **point,
            "log2_age_mae_ci95": [
                float(np.quantile(log_draw, 0.025)),
                float(np.quantile(log_draw, 0.975)),
            ],
            "age_month_mae_ci95": [
                float(np.quantile(month_draw, 0.025)),
                float(np.quantile(month_draw, 0.975)),
            ],
            "bootstrap_unit": "donor, stratified by the four age groups",
            "n_donors": int(len(truth)),
        }

    comparisons = [
        ("pca100_donor_ridge", "donor_mean"),
        ("pca100_donor_ridge", "batch_sex_nuisance"),
        ("mnn_mouse", "pca100_donor_ridge"),
        ("dogma_mouse_only", "mnn_mouse"),
        ("dogma_mouse_only", "pca100_donor_ridge"),
        ("dogma_full", "dogma_mouse_only"),
        ("dogma_full", "mnn_mouse"),
        ("dogma_full", "pca100_donor_ridge"),
    ]
    paired: list[dict[str, Any]] = []
    for method, baseline in comparisons:
        if method not in predictions or baseline not in predictions:
            continue
        method_error = np.abs(truth - predictions[method])
        baseline_error = np.abs(truth - predictions[baseline])
        improvement = baseline_error - method_error
        sampled = improvement[draws].mean(axis=1)
        paired.append(
            {
                "method": method,
                "baseline": baseline,
                "metric": "log2_age_mae_improvement",
                "mean": float(improvement.mean()),
                "ci95_low": float(np.quantile(sampled, 0.025)),
                "ci95_high": float(np.quantile(sampled, 0.975)),
                "wins": int(np.sum(improvement > 1e-12)),
                "ties": int(np.sum(np.abs(improvement) <= 1e-12)),
                "losses": int(np.sum(improvement < -1e-12)),
                "n_donors": int(len(truth)),
            }
        )
    return summaries, paired


def _permutation_labels(
    labels: np.ndarray,
    batches: np.ndarray,
    rng: np.random.Generator,
    scheme: str,
) -> np.ndarray:
    if scheme == "donor_global":
        return rng.permutation(labels)
    if scheme != "within_batch":
        raise ValueError(scheme)
    result = labels.copy()
    for batch in sorted(set(batches.tolist())):
        selected = np.flatnonzero(batches == batch)
        result[selected] = rng.permutation(result[selected])
    return result


def run_permutations(
    prepared: PreparedData,
    models: dict[str, CoefficientModel],
    observed: dict[str, Any],
    permutations: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for scheme in ("donor_global", "within_batch"):
        for replicate in range(permutations):
            labels = _permutation_labels(
                prepared.ages_log2, prepared.donor_batches, rng, scheme
            )
            predictions, _, _ = evaluate_models(labels, models)
            for method, prediction in predictions.items():
                rows.append(
                    {
                        "scheme": scheme,
                        "replicate": replicate,
                        "method": method,
                        **_metrics(labels, prediction),
                    }
                )
    frame = pd.DataFrame(rows)
    summary: dict[str, Any] = {}
    for scheme in ("donor_global", "within_batch"):
        summary[scheme] = {}
        for method in models:
            subset = frame.loc[
                frame["scheme"].eq(scheme) & frame["method"].eq(method)
            ]
            observed_metrics = observed[method]
            summary[scheme][method] = {
                "permutations": int(len(subset)),
                "log2_age_mae_null_mean": float(subset["log2_age_mae"].mean()),
                "log2_age_mae_p_lower": float(
                    (1 + np.sum(subset["log2_age_mae"] <= observed_metrics["log2_age_mae"]))
                    / (len(subset) + 1)
                ),
                "spearman_null_mean": float(subset["spearman"].mean()),
                "spearman_p_greater": float(
                    (1 + np.sum(subset["spearman"] >= observed_metrics["spearman"]))
                    / (len(subset) + 1)
                ),
                "kendall_null_mean": float(subset["kendall_tau"].mean()),
                "kendall_p_greater": float(
                    (1 + np.sum(subset["kendall_tau"] >= observed_metrics["kendall_tau"]))
                    / (len(subset) + 1)
                ),
            }
    return frame, summary


def _prediction_frame(
    prepared: PreparedData,
    predictions: dict[str, np.ndarray],
    selections: dict[str, np.ndarray],
    coverage: dict[str, np.ndarray],
) -> pd.DataFrame:
    rows = []
    for method, values in predictions.items():
        for donor_id, donor in enumerate(prepared.donor_names):
            test_cells = int(
                np.sum(prepared.mouse_mask & (prepared.donor_index == donor_id))
            )
            rows.append(
                {
                    "held_out_donor": str(donor),
                    "method": method,
                    "true_age_months": float(prepared.ages_months[donor_id]),
                    "true_log2_age": float(prepared.ages_log2[donor_id]),
                    "predicted_log2_age": float(values[donor_id]),
                    "predicted_age_months": float(np.power(2.0, values[donor_id])),
                    "absolute_log2_error": float(
                        abs(values[donor_id] - prepared.ages_log2[donor_id])
                    ),
                    "absolute_month_error": float(
                        abs(
                            np.power(2.0, values[donor_id])
                            - prepared.ages_months[donor_id]
                        )
                    ),
                    "selected_hyperparameter": str(selections[method][donor_id]),
                    "diffusion_coverage": float(coverage[method][donor_id]),
                    "test_cells": test_cells,
                    "test_weight_ess": float(prepared.donor_ess[donor_id]),
                    "batch": str(prepared.donor_batches[donor_id]),
                    "sex": str(prepared.donor_sexes[donor_id]),
                }
            )
    return pd.DataFrame(rows)


def _report(summary: dict[str, Any]) -> str:
    lines = [
        "# Donor-held-out mouse OPC chronological-age regression",
        "",
        "This is a transductive RNA-only label-holdout experiment on a frozen graph. "
        "It is not a trajectory, velocity, longitudinal-aging, or abundance analysis.",
        "",
        "All cell labels and aggregation weights sum to one within each donor. "
        "Intervals resample donors within age strata.",
        "",
        "| Method | log2-age MAE (95% CI) | Month MAE (95% CI) | Spearman | Kendall |",
        "|---|---:|---:|---:|---:|",
    ]
    for method, values in summary["method_metrics"].items():
        log_ci = values["log2_age_mae_ci95"]
        month_ci = values["age_month_mae_ci95"]
        lines.append(
            f"| {method} | {values['log2_age_mae']:.4f} "
            f"[{log_ci[0]:.4f}, {log_ci[1]:.4f}] | "
            f"{values['age_month_mae']:.3f} "
            f"[{month_ci[0]:.3f}, {month_ci[1]:.3f}] | "
            f"{values['spearman']:.4f} | {values['kendall_tau']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Paired donor bootstrap",
            "",
            "Positive values favor the method over the baseline.",
            "",
            "| Method | Baseline | log2-MAE improvement (95% CI) | W/T/L |",
            "|---|---|---:|---:|",
        ]
    )
    for row in summary["paired_bootstrap"]:
        lines.append(
            f"| {row['method']} | {row['baseline']} | {row['mean']:.4f} "
            f"[{row['ci95_low']:.4f}, {row['ci95_high']:.4f}] | "
            f"{row['wins']}/{row['ties']}/{row['losses']} |"
        )
    lines.extend(
        [
            "",
            "## Permutation controls",
            "",
            "P-values rerun the complete nested donor-CV selection after permuting donor ages.",
            "",
            "| Scheme | Method | MAE p | Spearman p | Kendall p |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for scheme, methods in summary["permutation_controls"].items():
        for method, values in methods.items():
            lines.append(
                f"| {scheme} | {method} | {values['log2_age_mae_p_lower']:.4f} | "
                f"{values['spearman_p_greater']:.4f} | "
                f"{values['kendall_p_greater']:.4f} |"
            )
    decision = summary["decision"]
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- Donor-level RNA age signal detected: **{decision['donor_level_age_signal_detected']}**.",
            f"- DOGMA log2-MAE advantage over MNN established: **{decision['dogma_advantage_over_mnn_established']}**.",
            f"- Cross-species DOGMA increment established: **{decision['cross_species_increment_established']}**.",
            f"- Maximum full-versus-mouse-only prediction difference: "
            f"`{decision['dogma_full_mouse_max_abs_prediction_delta']:.3g}`.",
        ]
    )
    lines.extend(
        [
            "",
            "## Claim boundary",
            "",
            "The sampled cells were selected by Leiden cluster and metadata diversity. "
            "Cluster inverse-probability weights reduce, but do not exactly invert, that "
            "design. Results concern donor-level age-associated OPC RNA state only; cell "
            "proportions, prevalence, source/sink, growth, and physical aging dynamics are "
            "not identifiable.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    if args.bootstrap_replicates < 100:
        raise ValueError("bootstrap-replicates must be at least 100")
    if args.permutations < 100:
        raise ValueError("permutations must be at least 100")
    started = time.perf_counter()
    prepared = prepare_data(args.artifact, args.sampling_table, args.ipw_cap)
    transitions, graph_diagnostics = load_transitions(args.artifact, prepared)

    print("Precomputing donor-level model coefficients", flush=True)
    models: dict[str, CoefficientModel] = {
        "donor_mean": _uniform_coefficients(len(prepared.donor_names)),
        "batch_sex_nuisance": _ridge_coefficients(
            "batch_sex_nuisance", prepared.nuisance_features, RIDGE_ALPHAS
        ),
        "pca100_donor_ridge": _ridge_coefficients(
            "pca100_donor_ridge", prepared.donor_features, RIDGE_ALPHAS
        ),
    }
    for name in ("mnn_mouse", "dogma_mouse_only", "dogma_full"):
        print(f"Precomputing diffusion influence: {name}", flush=True)
        models[name] = _graph_coefficients(
            name, transitions[name], prepared, DIFFUSION_STEPS
        )

    predictions, selections, coverage = evaluate_models(prepared.ages_log2, models)
    coefficient_audit = audit_coefficient_models(models)
    method_metrics, paired = bootstrap_summaries(
        prepared,
        predictions,
        args.bootstrap_replicates,
        args.seed,
    )
    print(
        f"Running {args.permutations} donor and within-batch permutations",
        flush=True,
    )
    permutation_frame, permutation_summary = run_permutations(
        prepared,
        models,
        method_metrics,
        args.permutations,
        args.seed + 1701,
    )
    prediction_frame = _prediction_frame(prepared, predictions, selections, coverage)

    paired_lookup = {
        (row["method"], row["baseline"]): row for row in paired
    }
    dogma_vs_mnn = paired_lookup[("dogma_full", "mnn_mouse")]
    cross_delta = float(
        np.max(np.abs(predictions["dogma_full"] - predictions["dogma_mouse_only"]))
    )
    signal_methods = ("pca100_donor_ridge", "mnn_mouse", "dogma_mouse_only", "dogma_full")
    signal_detected = all(
        permutation_summary["donor_global"][method]["spearman_p_greater"] < 0.01
        and permutation_summary["within_batch"][method]["spearman_p_greater"] < 0.01
        for method in signal_methods
    )
    decision = {
        "donor_level_age_signal_detected": bool(signal_detected),
        "dogma_advantage_over_mnn_established": bool(dogma_vs_mnn["ci95_low"] > 0.0),
        "cross_species_increment_established": bool(
            cross_delta > 1e-8
            and paired_lookup[("dogma_full", "dogma_mouse_only")]["ci95_low"] > 0.0
        ),
        "dogma_full_mouse_max_abs_prediction_delta": cross_delta,
        "interpretation": (
            "Chronological-age information generalizes across OPC donors, but this run "
            "does not establish an DOGMA advantage over matched RNA/MNN controls."
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prediction_frame.to_csv(args.output_dir / "per_donor_predictions.csv", index=False)
    permutation_frame.to_csv(args.output_dir / "permutation_metrics.csv", index=False)
    pd.DataFrame(paired).to_csv(args.output_dir / "paired_bootstrap.csv", index=False)
    summary = {
        "protocol": {
            "artifact": str(args.artifact.resolve()),
            "outer_split": "leave one complete mouse donor out (20 folds)",
            "inner_split": "leave one additional donor out inside each outer training set",
            "target": "log2 chronological age in months: 1, 6, 12, 24",
            "cell_label_weighting": "cluster IPW normalized to one total unit per donor",
            "query_labels_visible": False,
            "query_rna_visible": True,
            "graph_status": "frozen transductive graph",
            "primary_statistical_unit": "donor",
            "bootstrap_replicates": int(args.bootstrap_replicates),
            "permutations_per_scheme": int(args.permutations),
            "diffusion_steps": list(DIFFUSION_STEPS),
            "ridge_alphas": list(RIDGE_ALPHAS),
        },
        "claim_guards": [
            "not_trajectory",
            "not_velocity",
            "not_longitudinal_aging",
            "not_cell_abundance_or_prevalence",
            "not_growth_or_source_sink",
            "not_inductive_query_mapping",
        ],
        "sampling": prepared.sampling_diagnostics,
        "graph": graph_diagnostics,
        "coefficient_leakage_audit": coefficient_audit,
        "method_metrics": method_metrics,
        "paired_bootstrap": paired,
        "permutation_controls": permutation_summary,
        "selected_hyperparameter_counts": {
            method: {
                str(value): int(np.sum(selected == value))
                for value in np.unique(selected)
            }
            for method, selected in selections.items()
        },
        "decision": decision,
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report = _report(summary)
    (args.output_dir / "REPORT.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
