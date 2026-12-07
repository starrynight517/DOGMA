from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


DOGMA_ROOT = Path(__file__).resolve().parents[2]
PAPER_BIO_SRC = DOGMA_ROOT / "biology_benchmarks" / "src"
if str(PAPER_BIO_SRC) not in sys.path:
    sys.path.insert(0, str(PAPER_BIO_SRC))

from dogma_bio_bench.external_human_thymus import (  # noqa: E402
    AGGREGATE_AFFECTED,
    _donor_oof_residuals,
    _fold_rna_features,
    _normalize_rna,
    _reconstruction_metrics_with_all_targets,
    load_external_thymus,
)
from dogma_bio_bench.minimal_panel import _select_residual_panel  # noqa: E402
from dogma_bio_bench.post_transcriptional import _load_modalities  # noqa: E402


PANEL_SIZE = 4
OLD_MOUSE_DEPLOYMENT_EXPECTED = (
    "CD11a",
    "CD134(OX-40)",
    "CD49f",
    "integrinb7",
)
CANONICAL_MOUSE_PANEL = ("CD4", "CD8a", "CD5", "CD69")
SUMMARY_METRICS = (
    "fixed_never_measured_protein_macro_spearman",
    "fixed_never_measured_mae_over_train_sd",
    "fixed_never_measured_rna_state_marker_spearman",
    "all_protein_macro_spearman",
    "all_mae_over_train_sd",
    "all_rna_state_marker_spearman",
)
FIXED_COMPARISON_METRICS = (
    "fixed_never_measured_protein_macro_spearman",
    "fixed_never_measured_mae_over_train_sd",
    "fixed_never_measured_rna_state_marker_spearman",
)
SENSITIVITY_COMPARISON_METRICS = (
    "all_protein_macro_spearman",
    "all_mae_over_train_sd",
    "all_rna_state_marker_spearman",
)
ALL_COMPARISON_METRICS = FIXED_COMPARISON_METRICS + SENSITIVITY_COMPARISON_METRICS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze four-antibody panels in mouse thymus and evaluate them without "
            "reselection in donor-held-out GSE271304 human thymus"
        )
    )
    parser.add_argument("--mouse-graph", type=Path, required=True)
    parser.add_argument("--mouse-h5ad", type=Path, required=True)
    parser.add_argument("--mouse-protein-gene-map", type=Path, required=True)
    parser.add_argument("--human-data-dir", type=Path, required=True)
    parser.add_argument("--human-manifest", type=Path, required=True)
    parser.add_argument("--human-feature-reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-cells-per-sample", type=int, default=1000)
    parser.add_argument("--min-genes", type=int, default=500)
    parser.add_argument("--min-rna-counts", type=int, default=1000)
    parser.add_argument("--max-mito-fraction", type=float, default=0.20)
    parser.add_argument("--min-adt-counts", type=int, default=10)
    parser.add_argument("--n-variable-genes", type=int, default=2500)
    parser.add_argument("--n-components", type=int, default=50)
    parser.add_argument("--rna-ridge-alpha", type=float, default=10.0)
    parser.add_argument("--panel-ridge-alpha", type=float, default=1.0)
    parser.add_argument("--rna-state-clusters", type=int, default=8)
    parser.add_argument("--random-panels", type=int, default=20)
    parser.add_argument("--mouse-posterior-draws", type=int, default=5000)
    parser.add_argument("--human-reliability-draws", type=int, default=5000)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _canonical_key(name: str) -> str:
    base = str(name).split("(", maxsplit=1)[0].lower()
    key = re.sub(r"[^a-z0-9]", "", base)
    aliases = {
        "cd8a": "cd8",
        "integrinb7": "integrinb7",
        "notch1": "notch1",
    }
    return aliases.get(key, key)


def _human_assay_names(feature_reference: Path) -> list[str]:
    frame = pd.read_csv(feature_reference)
    required = {"name", "feature_type"}
    if not required.issubset(frame.columns):
        raise ValueError(
            f"Human feature reference lacks columns: {sorted(required - set(frame.columns))}"
        )
    names = [
        str(name)
        for name in frame.loc[
            frame.feature_type.eq("Antibody Capture"), "name"
        ].tolist()
        if not str(name).startswith("Isotype-")
        and str(name) not in AGGREGATE_AFFECTED
    ]
    if len(names) != len(set(names)):
        raise ValueError("Human antibody names must be unique")
    return names


def _shared_marker_table(
    mouse_names: np.ndarray, human_names: list[str]
) -> pd.DataFrame:
    human_by_key: dict[str, str] = {}
    for name in human_names:
        key = _canonical_key(name)
        if key in human_by_key:
            raise ValueError(f"Ambiguous human antibody key {key!r}")
        human_by_key[key] = name
    rows: list[dict[str, object]] = []
    for mouse_index, mouse_name_object in enumerate(mouse_names):
        mouse_name = str(mouse_name_object)
        key = _canonical_key(mouse_name)
        if key in human_by_key:
            rows.append(
                {
                    "mouse_index": int(mouse_index),
                    "mouse_protein": mouse_name,
                    "human_protein": human_by_key[key],
                    "canonical_key": key,
                }
            )
    result = pd.DataFrame(rows)
    if result.empty or result.human_protein.duplicated().any():
        raise ValueError("Mouse-human antibody mapping is empty or non-unique")
    return result.sort_values("mouse_index").reset_index(drop=True)


def _fixed_never_measured_endpoint_names(
    human_assay_names: list[str] | np.ndarray,
    deployable_panel_candidates: list[str] | np.ndarray,
) -> list[str]:
    """Construct the primary endpoint from feature names, never assay values."""
    assay_names = [str(name) for name in human_assay_names]
    deployable = {str(name) for name in deployable_panel_candidates}
    missing = sorted(deployable - set(assay_names))
    if missing:
        raise ValueError(f"Deployable candidates absent from human assay: {missing}")
    fixed = [name for name in assay_names if name not in deployable]
    if not fixed:
        raise ValueError("Fixed never-measured endpoint cannot be empty")
    return fixed


def _fixed_endpoint_mask(
    analyzed_protein_names: np.ndarray,
    fixed_endpoint_names: list[str] | np.ndarray,
) -> np.ndarray:
    analyzed = [str(name) for name in analyzed_protein_names]
    endpoint = {str(name) for name in fixed_endpoint_names}
    missing = sorted(endpoint - set(analyzed))
    if missing:
        raise ValueError(f"Fixed endpoints absent after human QC loading: {missing}")
    mask = np.asarray([name in endpoint for name in analyzed], dtype=bool)
    if int(mask.sum()) != len(endpoint):
        raise ValueError("Fixed endpoint mask is not one-to-one")
    return mask


def _correlation_matrix(values: np.ndarray) -> np.ndarray:
    centered = np.asarray(values, dtype=np.float64) - np.mean(values, axis=0)
    scale = np.std(centered, axis=0)
    scale[scale < 1e-8] = 1.0
    standardized = centered / scale[None, :]
    return standardized.T @ standardized / max(len(standardized), 1)


def _coverage_from_correlation(
    correlation: np.ndarray, panel: list[int] | np.ndarray
) -> float:
    selected = np.asarray(panel, dtype=np.int64)
    remaining = np.setdiff1d(
        np.arange(correlation.shape[0], dtype=np.int64), selected, assume_unique=True
    )
    covariance = correlation[np.ix_(selected, selected)]
    cross = correlation[np.ix_(remaining, selected)]
    inverse = np.linalg.pinv(covariance + 1e-6 * np.eye(len(selected)))
    explained = np.einsum("ti,ij,tj->t", cross, inverse, cross)
    return float(np.mean(np.clip(explained, 0.0, 1.0)))


def _bayesian_block_summary(
    block_values: np.ndarray,
    *,
    draws: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    values = np.asarray(block_values, dtype=np.float64)
    weights = rng.dirichlet(np.ones(len(values)), size=draws)
    posterior = weights @ values
    return {
        "posterior_mean": float(np.mean(posterior)),
        "posterior_q05": float(np.quantile(posterior, 0.05)),
        "posterior_q95": float(np.quantile(posterior, 0.95)),
        "block_std": float(np.std(values)),
        "block_min": float(np.min(values)),
        "block_max": float(np.max(values)),
    }


def _select_global_residual_panel(
    correlation: np.ndarray,
    candidates: np.ndarray,
    *,
    panel_size: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    selected: list[int] = []
    remaining_candidates = [int(value) for value in candidates]
    rows: list[dict[str, object]] = []
    for rank in range(1, panel_size + 1):
        scored = [
            (candidate, _coverage_from_correlation(correlation, selected + [candidate]))
            for candidate in remaining_candidates
        ]
        candidate, score = max(scored, key=lambda item: (item[1], -item[0]))
        rows.append(
            {
                "selector": "mouse_global_residual_shared4",
                "rank": rank,
                "mouse_index": candidate,
                "score": score,
            }
        )
        selected.append(candidate)
        remaining_candidates.remove(candidate)
    return np.asarray(selected, dtype=np.int64), pd.DataFrame(rows)


def _select_dogma_q05_panel(
    block_correlations: dict[str, np.ndarray],
    candidates: np.ndarray,
    *,
    panel_size: int,
    posterior_draws: int,
    seed: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    selected: list[int] = []
    remaining_candidates = [int(value) for value in candidates]
    rows: list[dict[str, object]] = []
    block_names = sorted(block_correlations)
    rng = np.random.default_rng(seed)
    for rank in range(1, panel_size + 1):
        candidate_records: list[dict[str, object]] = []
        for candidate in remaining_candidates:
            proposed = selected + [candidate]
            utilities = np.asarray(
                [
                    _coverage_from_correlation(block_correlations[name], proposed)
                    for name in block_names
                ],
                dtype=np.float64,
            )
            summary = _bayesian_block_summary(
                utilities,
                draws=posterior_draws,
                rng=rng,
            )
            candidate_records.append(
                {
                    "selector": "mouse_dogma_q05_shared4",
                    "rank": rank,
                    "mouse_index": candidate,
                    **summary,
                    **{
                        f"utility_{name}": float(value)
                        for name, value in zip(block_names, utilities, strict=True)
                    },
                }
            )
        winner = max(
            candidate_records,
            key=lambda record: (
                float(record["posterior_q05"]),
                float(record["posterior_mean"]),
                -int(record["mouse_index"]),
            ),
        )
        for record in candidate_records:
            record["selected_at_rank"] = bool(record is winner)
        rows.extend(candidate_records)
        chosen = int(winner["mouse_index"])
        selected.append(chosen)
        remaining_candidates.remove(chosen)
    return np.asarray(selected, dtype=np.int64), pd.DataFrame(rows)


def _freeze_mouse_panels(
    proteins: np.ndarray,
    transcripts: np.ndarray,
    features: np.ndarray,
    donors: np.ndarray,
    genotypes: np.ndarray,
    mouse_names: np.ndarray,
    shared: pd.DataFrame,
    *,
    random_panels: int,
    ridge_alpha: float,
    posterior_draws: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    residuals = _donor_oof_residuals(
        features, proteins, donors, alpha=ridge_alpha
    )
    old_full_indices = _select_residual_panel(residuals, 8)
    shared_indices = set(shared.mouse_index.astype(int).tolist())
    old_shared = [int(index) for index in old_full_indices if int(index) in shared_indices]
    if len(old_shared) != PANEL_SIZE:
        raise ValueError(
            "The frozen old 8-marker deployment panel does not have exactly four "
            f"deployable human markers: found {len(old_shared)}"
        )
    old_names = tuple(str(mouse_names[index]) for index in old_shared)
    if old_names != OLD_MOUSE_DEPLOYMENT_EXPECTED:
        raise ValueError(
            f"Old deployment panel drifted: expected {OLD_MOUSE_DEPLOYMENT_EXPECTED}, "
            f"found {old_names}"
        )

    global_correlation = _correlation_matrix(residuals)
    shared_array = shared.mouse_index.to_numpy(dtype=np.int64)
    global_panel, global_trace = _select_global_residual_panel(
        global_correlation, shared_array, panel_size=PANEL_SIZE
    )
    block_correlations = {
        str(genotype): _correlation_matrix(residuals[genotypes == genotype])
        for genotype in sorted(np.unique(genotypes).tolist())
    }
    dogma_panel, dogma_trace = _select_dogma_q05_panel(
        block_correlations,
        shared_array,
        panel_size=PANEL_SIZE,
        posterior_draws=posterior_draws,
        seed=seed,
    )

    expression_variance = np.var(transcripts, axis=0)
    expression_panel = np.asarray(
        sorted(
            shared_array.tolist(),
            key=lambda index: (-float(expression_variance[index]), int(index)),
        )[:PANEL_SIZE],
        dtype=np.int64,
    )
    mouse_lookup = {str(name): index for index, name in enumerate(mouse_names)}
    canonical_panel = np.asarray(
        [mouse_lookup[name] for name in CANONICAL_MOUSE_PANEL], dtype=np.int64
    )
    if not set(canonical_panel.tolist()).issubset(shared_indices):
        raise ValueError("Canonical four-marker panel is not fully cross-species deployable")

    deterministic = [
        ("old_deployment_intersection4", "old_deployment_intersection4", old_shared),
        ("mouse_global_residual_shared4", "mouse_global_residual_shared4", global_panel),
        ("mouse_rna_variance4", "mouse_rna_variance4", expression_panel),
        ("mouse_dogma_q05_shared4", "mouse_dogma_q05_shared4", dogma_panel),
        ("canonical4", "canonical4", canonical_panel),
    ]
    rng = np.random.default_rng(seed + 911)
    random_sets: set[tuple[int, ...]] = set()
    deterministic_sets = {
        tuple(sorted(np.asarray(indices, dtype=int).tolist()))
        for _kind, _panel_id, indices in deterministic
    }
    while len(random_sets) < random_panels:
        panel = tuple(
            sorted(
                rng.choice(shared_array, size=PANEL_SIZE, replace=False).astype(int).tolist()
            )
        )
        if panel not in deterministic_sets:
            random_sets.add(panel)

    strategies = list(deterministic)
    for random_index, indices in enumerate(sorted(random_sets)):
        strategies.append(("random4", f"random4_{random_index:03d}", indices))

    shared_by_mouse = shared.set_index("mouse_index")
    panel_rows: list[dict[str, object]] = []
    for strategy_kind, panel_id, indices in strategies:
        for rank, index in enumerate(np.asarray(indices, dtype=int), start=1):
            mapping = shared_by_mouse.loc[index]
            panel_rows.append(
                {
                    "strategy_kind": strategy_kind,
                    "panel_id": panel_id,
                    "rank": rank,
                    "mouse_index": int(index),
                    "mouse_protein": str(mapping.mouse_protein),
                    "human_protein": str(mapping.human_protein),
                    "selection_species": "Mus_musculus",
                    "human_endpoint_values_used_for_selection": False,
                }
            )
    panels = pd.DataFrame(panel_rows)
    trace = pd.concat([global_trace, dogma_trace], ignore_index=True, sort=False)
    trace = trace.merge(
        shared[["mouse_index", "mouse_protein", "human_protein"]],
        on="mouse_index",
        how="left",
        validate="many_to_one",
    )
    audit = {
        "n_mouse_cells": int(len(proteins)),
        "n_mouse_genotypes": int(len(np.unique(genotypes))),
        "n_mouse_donors": int(len(np.unique(donors))),
        "n_mouse_proteins": int(proteins.shape[1]),
        "n_cross_species_deployable_candidates": int(len(shared)),
        "old_full_deployment_panel": [
            str(mouse_names[index]) for index in old_full_indices
        ],
        "selection_endpoint": "mouse CITE-seq CLR only",
        "dogma_selector": (
            "greedy maximization of the 5th posterior percentile of residual-coverage "
            "utility under a Bayesian bootstrap over seven mouse genotype blocks"
        ),
        "human_values_used_for_panel_selection": False,
    }
    return panels, trace, audit


def _panel_reliability(
    observed_residuals: np.ndarray,
    target_residuals: np.ndarray,
    donors: np.ndarray,
    hidden_mask: np.ndarray,
    *,
    alpha: float,
    posterior_draws: int,
    seed: int,
) -> dict[str, object]:
    donor_improvements: list[float] = []
    for held_donor in sorted(np.unique(donors).tolist()):
        query = donors == held_donor
        train = ~query
        scaler = StandardScaler().fit(observed_residuals[train])
        model = Ridge(alpha=alpha).fit(
            scaler.transform(observed_residuals[train]), target_residuals[train]
        )
        correction = model.predict(scaler.transform(observed_residuals[query]))
        scale = np.std(target_residuals[train][:, hidden_mask], axis=0)
        scale[scale < 1e-6] = 1.0
        baseline_error = np.mean(
            np.abs(target_residuals[query][:, hidden_mask]) / scale[None, :]
        )
        corrected_error = np.mean(
            np.abs(target_residuals[query][:, hidden_mask] - correction[:, hidden_mask])
            / scale[None, :]
        )
        donor_improvements.append(float(baseline_error - corrected_error))
    values = np.asarray(donor_improvements, dtype=np.float64)
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.ones(len(values)), size=posterior_draws)
    posterior = weights @ values
    return {
        "reliability_weight": float(np.mean(posterior > 0.0)),
        "utility_posterior_mean": float(np.mean(posterior)),
        "utility_posterior_q05": float(np.quantile(posterior, 0.05)),
        "utility_posterior_q95": float(np.quantile(posterior, 0.95)),
        "inner_donor_utilities": donor_improvements,
    }


def _evaluate_human(
    args: argparse.Namespace,
    panels: pd.DataFrame,
    fixed_endpoint_names: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    data = load_external_thymus(
        args.human_data_dir,
        args.human_manifest,
        min_genes=args.min_genes,
        min_rna_counts=args.min_rna_counts,
        max_mito_fraction=args.max_mito_fraction,
        min_adt_counts=args.min_adt_counts,
        max_cells_per_sample=args.max_cells_per_sample,
        seed=args.seed,
    )
    normalized = _normalize_rna(data.counts)
    donors = data.obs.donor.astype(str).to_numpy()
    unique_donors = sorted(np.unique(donors).tolist())
    if len(unique_donors) < 3:
        raise ValueError("Strict human LODO requires at least three donors")
    human_lookup = {str(name): index for index, name in enumerate(data.protein_names)}
    fixed_endpoint_mask = _fixed_endpoint_mask(
        data.protein_names, fixed_endpoint_names
    )
    missing = sorted(set(panels.human_protein) - set(human_lookup))
    if missing:
        raise ValueError(f"Frozen panels are absent from analyzed human targets: {missing}")
    strategies = [
        (str(panel_id), str(frame.strategy_kind.iloc[0]), frame)
        for panel_id, frame in panels.groupby("panel_id", sort=True)
    ]

    metric_rows: list[dict[str, object]] = []
    reliability_rows: list[dict[str, object]] = []
    diagnostic_rows: list[dict[str, object]] = []
    for fold_index, held_donor in enumerate(unique_donors):
        query = donors == held_donor
        train = ~query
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
        query_truth = data.proteins[query]
        train_donors = donors[train]
        target_residuals = _donor_oof_residuals(
            train_rna, train_targets, train_donors, alpha=args.rna_ridge_alpha
        )
        rna_model = Ridge(alpha=args.rna_ridge_alpha).fit(train_rna, train_targets)
        rna_prediction = rna_model.predict(query_rna)
        cluster_model = MiniBatchKMeans(
            n_clusters=args.rna_state_clusters,
            random_state=args.seed + fold_index,
            n_init=10,
            batch_size=4096,
        ).fit(train_rna)
        query_clusters = cluster_model.predict(query_rna)
        diagnostic_rows.append(
            {
                "held_out_donor": held_donor,
                "n_train": int(train.sum()),
                "n_query": int(query.sum()),
                "n_training_donors": int(len(np.unique(train_donors))),
                "n_variable_genes": int(len(variable)),
                "rna_explained_variance_ratio": float(explained),
                "n_fixed_never_measured_proteins": int(fixed_endpoint_mask.sum()),
                "human_panel_reselected": False,
                "held_out_human_endpoint_used_for_fit": False,
            }
        )

        for strategy_index, (panel_id, strategy_kind, panel_frame) in enumerate(strategies):
            panel_indices = np.asarray(
                [human_lookup[str(name)] for name in panel_frame.human_protein],
                dtype=np.int64,
            )
            train_panel = data.panel_inputs[train][:, panel_indices]
            query_panel = data.panel_inputs[query][:, panel_indices]
            panel_oof_residuals = _donor_oof_residuals(
                train_rna,
                train_panel,
                train_donors,
                alpha=args.rna_ridge_alpha,
            )
            panel_model = Ridge(alpha=args.rna_ridge_alpha).fit(train_rna, train_panel)
            query_panel_residuals = query_panel - panel_model.predict(query_rna)
            scaler = StandardScaler().fit(panel_oof_residuals)
            correction_model = Ridge(alpha=args.panel_ridge_alpha).fit(
                scaler.transform(panel_oof_residuals), target_residuals
            )
            correction = correction_model.predict(
                scaler.transform(query_panel_residuals)
            )
            hidden_mask = np.ones(data.proteins.shape[1], dtype=bool)
            hidden_mask[panel_indices] = False
            reliability = _panel_reliability(
                panel_oof_residuals,
                target_residuals,
                train_donors,
                hidden_mask,
                alpha=args.panel_ridge_alpha,
                posterior_draws=args.human_reliability_draws,
                seed=args.seed + 10007 * fold_index + 101 * strategy_index,
            )
            reliability_rows.append(
                {
                    "held_out_donor": held_donor,
                    "strategy_kind": strategy_kind,
                    "panel_id": panel_id,
                    "n_strategy_hidden_proteins": int(hidden_mask.sum()),
                    **reliability,
                }
            )
            predictions = {
                "rna_only_ridge": rna_prediction,
                "rna_plus_panel_residual_ridge": rna_prediction + correction,
                "dogma_calibrated_panel_correction": (
                    rna_prediction
                    + float(reliability["reliability_weight"]) * correction
                ),
            }
            for method, prediction in predictions.items():
                raw_metrics = _reconstruction_metrics_with_all_targets(
                    query_truth,
                    prediction,
                    train_targets,
                    query_clusters,
                    fixed_endpoint_mask,
                )
                metrics = {
                    "fixed_never_measured_protein_macro_spearman": raw_metrics[
                        "unmeasured_protein_macro_spearman"
                    ],
                    "fixed_never_measured_mae_over_train_sd": raw_metrics[
                        "mae_over_train_sd"
                    ],
                    "fixed_never_measured_sample_profile_spearman": raw_metrics[
                        "sample_profile_spearman"
                    ],
                    "fixed_never_measured_rna_state_marker_spearman": raw_metrics[
                        "rna_state_marker_spearman"
                    ],
                    "all_protein_macro_spearman": raw_metrics[
                        "all_protein_macro_spearman"
                    ],
                    "all_mae_over_train_sd": raw_metrics["all_mae_over_train_sd"],
                    "all_sample_profile_spearman": raw_metrics[
                        "all_sample_profile_spearman"
                    ],
                    "all_rna_state_marker_spearman": raw_metrics[
                        "all_rna_state_marker_spearman"
                    ],
                }
                metric_rows.append(
                    {
                        "held_out_donor": held_donor,
                        "strategy_kind": strategy_kind,
                        "panel_id": panel_id,
                        "method": method,
                        "panel_size": PANEL_SIZE,
                        "n_query": int(query.sum()),
                        "n_strategy_hidden_proteins": int(hidden_mask.sum()),
                        "n_fixed_never_measured_proteins": int(
                            fixed_endpoint_mask.sum()
                        ),
                        **metrics,
                    }
                )
        print(
            f"completed human LODO donor={held_donor} train={int(train.sum())} "
            f"query={int(query.sum())}",
            flush=True,
        )
    dataset = {
        "accession": "GSE271304",
        "n_cells": int(len(data.obs)),
        "n_donors": int(len(unique_donors)),
        "n_libraries": int(data.obs["sample"].nunique()),
        "n_proteins": int(data.proteins.shape[1]),
        "n_cross_species_deployable_candidates": int(
            data.proteins.shape[1] - fixed_endpoint_mask.sum()
        ),
        "n_fixed_never_measured_proteins": int(fixed_endpoint_mask.sum()),
    }
    return (
        pd.DataFrame(metric_rows),
        pd.DataFrame(reliability_rows),
        pd.DataFrame(diagnostic_rows),
        dataset,
    )


def _bootstrap_mean(
    values: np.ndarray, *, replicates: int, seed: int
) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"n": 0, "mean": np.nan, "ci95_low": np.nan, "ci95_high": np.nan}
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(replicates, len(values)), replace=True).mean(axis=1)
    return {
        "n": int(len(values)),
        "mean": float(np.mean(values)),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
    }


def _method_summary(
    metrics: pd.DataFrame, *, replicates: int, seed: int
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (strategy, method), frame in metrics.groupby(["strategy_kind", "method"]):
        if strategy == "random4":
            donor_values = (
                frame.groupby(["held_out_donor", "panel_id"])[list(SUMMARY_METRICS)]
                .mean()
                .groupby("held_out_donor")
                .median()
            )
        else:
            donor_values = frame.groupby("held_out_donor")[list(SUMMARY_METRICS)].mean()
        for metric in SUMMARY_METRICS:
            rows.append(
                {
                    "strategy_kind": strategy,
                    "method": method,
                    "metric": metric,
                    **_bootstrap_mean(
                        donor_values[metric].to_numpy(),
                        replicates=replicates,
                        seed=seed,
                    ),
                }
            )
    return pd.DataFrame(rows)


def _paired_improvement(
    left: pd.Series,
    right: pd.Series,
    *,
    metric: str,
    replicates: int,
    seed: int,
) -> dict[str, float | int]:
    common = left.index.intersection(right.index)
    left_values = left.loc[common].to_numpy(dtype=np.float64)
    right_values = right.loc[common].to_numpy(dtype=np.float64)
    if "mae" in metric:
        improvement = right_values - left_values
    else:
        improvement = left_values - right_values
    return _bootstrap_mean(improvement, replicates=replicates, seed=seed)


def _paired_deltas(
    metrics: pd.DataFrame, *, replicates: int, seed: int
) -> pd.DataFrame:
    method = "rna_plus_panel_residual_ridge"
    per_donor = (
        metrics.groupby(
            ["strategy_kind", "panel_id", "method", "held_out_donor"]
        )[list(ALL_COMPARISON_METRICS)]
        .mean()
        .reset_index()
    )

    def deterministic(strategy: str, selected_method: str = method) -> pd.DataFrame:
        return (
            per_donor[
                per_donor.strategy_kind.eq(strategy)
                & per_donor.method.eq(selected_method)
            ]
            .groupby("held_out_donor")[list(ALL_COMPARISON_METRICS)]
            .mean()
        )

    random = (
        per_donor[
            per_donor.strategy_kind.eq("random4") & per_donor.method.eq(method)
        ]
        .groupby(["held_out_donor", "panel_id"])[list(ALL_COMPARISON_METRICS)]
        .mean()
        .groupby("held_out_donor")
        .median()
    )
    comparisons: list[tuple[str, pd.DataFrame, str, pd.DataFrame]] = []
    dogma = deterministic("mouse_dogma_q05_shared4")
    for right_name in (
        "old_deployment_intersection4",
        "mouse_global_residual_shared4",
        "mouse_rna_variance4",
        "canonical4",
    ):
        comparisons.append(
            ("mouse_dogma_q05_shared4", dogma, right_name, deterministic(right_name))
        )
    comparisons.append(("mouse_dogma_q05_shared4", dogma, "random4_median", random))
    comparisons.append(
        (
            "old_deployment_intersection4",
            deterministic("old_deployment_intersection4"),
            "random4_median",
            random,
        )
    )
    comparisons.append(
        (
            "mouse_dogma_q05_shared4|dogma_calibrated_panel_correction",
            deterministic(
                "mouse_dogma_q05_shared4", "dogma_calibrated_panel_correction"
            ),
            "mouse_dogma_q05_shared4|rna_plus_panel_residual_ridge",
            dogma,
        )
    )
    rows: list[dict[str, object]] = []
    for left_name, left, right_name, right in comparisons:
        for metric in ALL_COMPARISON_METRICS:
            rows.append(
                {
                    "left": left_name,
                    "right": right_name,
                    "metric": metric,
                    "endpoint_role": (
                        "primary_fixed_never_measured"
                        if metric in FIXED_COMPARISON_METRICS
                        else "legacy_all139_sensitivity"
                    ),
                    "positive_favors_left": True,
                    **_paired_improvement(
                        left[metric],
                        right[metric],
                        metric=metric,
                        replicates=replicates,
                        seed=seed,
                    ),
                }
            )
    return pd.DataFrame(rows)


def _result(
    paired: pd.DataFrame, left: str, right: str, metric: str
) -> pd.Series:
    matched = paired[
        paired.left.eq(left) & paired.right.eq(right) & paired.metric.eq(metric)
    ]
    if len(matched) != 1:
        raise ValueError(f"Expected one paired result for {left}, {right}, {metric}")
    return matched.iloc[0]


def _json_default(value: object) -> object:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value)!r}")


def write_outputs(
    panels: pd.DataFrame,
    selection_trace: pd.DataFrame,
    donor_metrics: pd.DataFrame,
    reliability: pd.DataFrame,
    diagnostics: pd.DataFrame,
    method_summary: pd.DataFrame,
    paired: pd.DataFrame,
    fixed_endpoint_names: list[str],
    summary: dict[str, object],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    panels.to_csv(output_dir / "frozen_panels.csv", index=False)
    selection_trace.to_csv(output_dir / "mouse_selection_trace.csv", index=False)
    donor_metrics.to_csv(output_dir / "donor_metrics.csv", index=False)
    reliability.to_csv(output_dir / "training_reliability.csv", index=False)
    diagnostics.to_csv(output_dir / "fold_diagnostics.csv", index=False)
    method_summary.to_csv(output_dir / "method_summary.csv", index=False)
    paired.to_csv(output_dir / "paired_deltas.csv", index=False)
    pd.DataFrame(
        {
            "human_protein": fixed_endpoint_names,
            "endpoint_role": "primary_fixed_never_measured",
            "constructed_from_feature_names_only": True,
        }
    ).to_csv(output_dir / "fixed_primary_endpoints.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )

    dogma_panel = panels[
        panels.strategy_kind.eq("mouse_dogma_q05_shared4")
    ].sort_values("rank")
    primary_table = method_summary[
        method_summary.metric.isin(
            [
                "fixed_never_measured_protein_macro_spearman",
                "fixed_never_measured_mae_over_train_sd",
            ]
        )
        & method_summary.method.eq("rna_plus_panel_residual_ridge")
    ]
    sensitivity_table = method_summary[
        method_summary.metric.isin(
            ["all_protein_macro_spearman", "all_mae_over_train_sd"]
        )
        & method_summary.method.eq("rna_plus_panel_residual_ridge")
    ]
    lines = [
        "# Mouse-to-human frozen four-antibody panel design",
        "",
        "All panels are frozen from mouse CITE-seq or declared controls before any human "
        "protein endpoint value is loaded. Human models use strict leave-one-donor-out "
        "fitting; the held-out donor contributes RNA and the four explicitly measured ADTs "
        "only before its remaining proteins are scored.",
        "",
        f"Human run: {summary['human_dataset']['n_cells']} cells, "
        f"{summary['human_dataset']['n_donors']} donors, "
        f"{summary['human_dataset']['n_libraries']} libraries, and "
        f"{summary['config']['random_panels']} frozen random panels.",
        "",
        "## Audit-driven endpoint correction",
        "",
        "This endpoint correction is post-hoc and was not preregistered. The primary "
        f"comparison now contains {summary['human_dataset']['n_fixed_never_measured_proteins']} "
        "human ADTs outside all cross-species-deployable panel candidates. It is constructed "
        "from feature names only and is identical for every panel strategy. The v1 all-139 "
        "endpoint is retained below as sensitivity only.",
        "",
        "DOGMA-q05 mouse panel: "
        + ", ".join(dogma_panel.human_protein.astype(str).tolist()),
        "",
        "| Frozen panel strategy | Fixed-unmeasured rho | Fixed-unmeasured MAE/train SD |",
        "|---|---:|---:|",
    ]
    pivot = primary_table.pivot(index="strategy_kind", columns="metric", values="mean")
    for strategy, row in pivot.sort_index().iterrows():
        lines.append(
            f"| {strategy} | "
            f"{row['fixed_never_measured_protein_macro_spearman']:.4f} | "
            f"{row['fixed_never_measured_mae_over_train_sd']:.4f} |"
        )
    lines.extend(
        [
            "",
            "### Legacy all-139 sensitivity",
            "",
            "| Frozen panel strategy | All-139 rho | All-139 MAE/train SD |",
            "|---|---:|---:|",
        ]
    )
    sensitivity_pivot = sensitivity_table.pivot(
        index="strategy_kind", columns="metric", values="mean"
    )
    for strategy, row in sensitivity_pivot.sort_index().iterrows():
        lines.append(
            f"| {strategy} | {row['all_protein_macro_spearman']:.4f} | "
            f"{row['all_mae_over_train_sd']:.4f} |"
        )
    decision = summary["decision"]
    lines.extend(
        [
            "",
            "## Corrected gates",
            "",
            "These gates are recomputed post-hoc on the audit-corrected fixed endpoint; "
            "they must not be described as preregistered confirmation.",
            "",
            f"- DOGMA-q05 selector beats frozen random-4 on rho and MAE: "
            f"{decision['dogma_selector_beats_random4']}.",
            f"- DOGMA-q05 selector beats old deployment intersection on rho and MAE: "
            f"{decision['dogma_selector_beats_old_panel']}.",
            f"- Calibrated correction beats unshrunk residual ridge on rho and MAE: "
            f"{decision['dogma_calibrated_method_beats_ridge']}.",
            f"- Overall cross-species DOGMA panel-design gate: "
            f"{decision['overall_cross_species_panel_gate']}.",
            "",
            "Positive paired deltas always favor the left method; MAE deltas are sign-flipped "
            "as right minus left. Confidence intervals resample the five human donors, not "
            "individual cells.",
            "",
            "## Interpretation boundary",
            "",
            "The DOGMA-q05 selector is an application-specific downstream adapter: it applies "
            "a DOGMA lower-bound rule to genotype-block panel utility, but it "
            "does not call or modify the core DOGMA graph builder. Human training donors are "
            "used to fit the protein reconstruction model, so this tests cross-species panel "
            "design rather than zero-shot cross-species protein prediction. A panel advantage "
            "does not imply that the calibrated correction method beats ordinary ridge.",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    (
        mouse_proteins,
        mouse_transcripts,
        mouse_features,
        mouse_donors,
        mouse_genotypes,
        _mouse_experiments,
        _mouse_clusters,
        mouse_names,
        _mouse_mapping,
        _mouse_missing,
    ) = _load_modalities(
        args.mouse_graph,
        args.mouse_h5ad,
        args.mouse_protein_gene_map,
        "rna_kmeans_4",
        args.seed,
    )
    human_assay_names = _human_assay_names(args.human_feature_reference)
    shared = _shared_marker_table(mouse_names, human_assay_names)
    fixed_endpoint_names = _fixed_never_measured_endpoint_names(
        human_assay_names, shared.human_protein.to_numpy(dtype=object)
    )
    panels, selection_trace, mouse_audit = _freeze_mouse_panels(
        mouse_proteins,
        mouse_transcripts,
        mouse_features,
        mouse_donors,
        mouse_genotypes,
        mouse_names,
        shared,
        random_panels=args.random_panels,
        ridge_alpha=args.rna_ridge_alpha,
        posterior_draws=args.mouse_posterior_draws,
        seed=args.seed,
    )
    donor_metrics, reliability, diagnostics, human_dataset = _evaluate_human(
        args, panels, fixed_endpoint_names
    )
    method_summary = _method_summary(
        donor_metrics,
        replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    paired = _paired_deltas(
        donor_metrics,
        replicates=args.bootstrap_replicates,
        seed=args.seed,
    )

    def wins_both(left: str, right: str) -> bool:
        rho = _result(
            paired,
            left,
            right,
            "fixed_never_measured_protein_macro_spearman",
        )
        mae = _result(
            paired,
            left,
            right,
            "fixed_never_measured_mae_over_train_sd",
        )
        return bool(float(rho.ci95_low) > 0.0 and float(mae.ci95_low) > 0.0)

    selector_random = wins_both("mouse_dogma_q05_shared4", "random4_median")
    selector_old = wins_both(
        "mouse_dogma_q05_shared4", "old_deployment_intersection4"
    )
    method_win = wins_both(
        "mouse_dogma_q05_shared4|dogma_calibrated_panel_correction",
        "mouse_dogma_q05_shared4|rna_plus_panel_residual_ridge",
    )
    summary = {
        "protocol": {
            "panel_size": PANEL_SIZE,
            "selection_species": "Mus_musculus",
            "deployment_species": "Homo_sapiens",
            "human_accession": "GSE271304",
            "human_outer_split": "leave one complete donor out",
            "panel_reselection_in_human": False,
            "primary_fixed_comparison_endpoint": (
                "human ADTs outside all cross-species-deployable panel candidates"
            ),
            "primary_endpoint_construction": "feature names only, before human values",
            "primary_endpoint_status": (
                "post_hoc_audit_driven_correction_not_preregistered"
            ),
            "legacy_all139_endpoint_role": "sensitivity_only",
            "uncertainty_unit": "human donor",
        },
        "mouse_selection_audit": mouse_audit,
        "human_dataset": human_dataset,
        "config": {
            "max_cells_per_sample": args.max_cells_per_sample,
            "random_panels": args.random_panels,
            "mouse_posterior_draws": args.mouse_posterior_draws,
            "human_reliability_draws": args.human_reliability_draws,
            "bootstrap_replicates": args.bootstrap_replicates,
            "seed": args.seed,
        },
        "frozen_deterministic_panels": (
            panels[~panels.strategy_kind.eq("random4")]
            .groupby("strategy_kind")["human_protein"]
            .apply(list)
            .to_dict()
        ),
        "decision": {
            "dogma_selector_beats_random4": selector_random,
            "dogma_selector_beats_old_panel": selector_old,
            "dogma_calibrated_method_beats_ridge": method_win,
            "overall_cross_species_panel_gate": bool(selector_random and selector_old),
        },
    }
    write_outputs(
        panels,
        selection_trace,
        donor_metrics,
        reliability,
        diagnostics,
        method_summary,
        paired,
        fixed_endpoint_names,
        summary,
        args.output_dir,
    )
    print((args.output_dir / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
