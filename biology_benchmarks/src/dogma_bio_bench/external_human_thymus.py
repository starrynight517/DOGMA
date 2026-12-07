from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from .protein_transfer import _clr, _finite_spearman, _safe_nanmean
from .statistics import bootstrap_mean_ci
from .virtual_flow import _gmm_gate


STATES = (
    "double_negative",
    "CD4_single_positive",
    "CD8_single_positive",
    "double_positive",
)

CANONICAL_HUMAN_PANEL = (
    "CD4",
    "CD8",
    "CD5",
    "CD69",
    "CD24",
    "CD62L",
    "CD25",
    "CD127",
)

MOUSE_PANEL_EXACT_SHARED = (
    "CD11a",
    "CD134",
    "CD49f",
    "Integrin-B7",
)

AGGREGATE_AFFECTED = {"CD199", "CD357", "CD370", "XCR1"}

PANEL_METRICS = (
    "unmeasured_protein_macro_spearman",
    "mae_over_train_sd",
    "sample_profile_spearman",
    "rna_state_marker_spearman",
    "all_protein_macro_spearman",
    "all_mae_over_train_sd",
    "all_sample_profile_spearman",
    "all_rna_state_marker_spearman",
)


@dataclass
class ExternalThymusData:
    counts: sparse.csr_matrix
    proteins: np.ndarray
    panel_inputs: np.ndarray
    isotype_inputs: np.ndarray
    isotype_names: np.ndarray
    obs: pd.DataFrame
    gene_names: np.ndarray
    protein_names: np.ndarray
    qc_by_sample: pd.DataFrame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run donor-held-out lineage and minimal-panel validation on GSE271304 "
            "human thymus CITE-seq"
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
    parser.add_argument("--random-panels", type=int, default=20)
    parser.add_argument("--rna-state-clusters", type=int, default=8)
    parser.add_argument("--bootstrap-replicates", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _decode(values: np.ndarray) -> np.ndarray:
    return np.asarray(
        [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in values],
        dtype=object,
    )


def _read_10x_h5(
    path: Path,
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as handle:
        matrix = handle["matrix"]
        shape = tuple(int(value) for value in matrix["shape"][:])
        feature_matrix = sparse.csc_matrix(
            (
                matrix["data"][:],
                matrix["indices"][:],
                matrix["indptr"][:],
            ),
            shape=shape,
        ).T.tocsr()
        features = matrix["features"]
        names = _decode(features["name"][:])
        feature_types = _decode(features["feature_type"][:])
        barcodes = _decode(matrix["barcodes"][:])

    gene_mask = feature_types == "Gene Expression"
    antibody_mask = feature_types == "Antibody Capture"
    if int(gene_mask.sum()) == 0 or int(antibody_mask.sum()) == 0:
        raise ValueError(f"Expected paired RNA and ADT features in {path}")
    counts = feature_matrix[:, gene_mask].tocsr()
    proteins = feature_matrix[:, antibody_mask].toarray()
    return counts, proteins, names[gene_mask], names[antibody_mask], barcodes


def _sample_indices(
    frame: pd.DataFrame,
    max_cells: int,
    *,
    seed: int,
) -> np.ndarray:
    if max_cells <= 0 or len(frame) <= max_cells:
        return np.arange(len(frame), dtype=int)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(len(frame), size=max_cells, replace=False))


def load_external_thymus(
    data_dir: Path,
    manifest_path: Path,
    *,
    min_genes: int,
    min_rna_counts: int,
    max_mito_fraction: float,
    min_adt_counts: int,
    max_cells_per_sample: int,
    seed: int,
) -> ExternalThymusData:
    manifest = pd.read_csv(manifest_path, sep="\t", dtype=str)
    required = {
        "sample",
        "geo_accession",
        "donor",
        "sort",
        "filename",
        "expected_bytes",
    }
    if not required.issubset(manifest.columns):
        raise ValueError(f"Manifest is missing columns: {sorted(required - set(manifest.columns))}")

    all_counts: list[sparse.csr_matrix] = []
    all_proteins: list[np.ndarray] = []
    all_obs: list[pd.DataFrame] = []
    qc_rows: list[dict[str, object]] = []
    reference_genes: np.ndarray | None = None
    reference_proteins: np.ndarray | None = None

    for sample_number, record in manifest.reset_index(drop=True).iterrows():
        path = data_dir / record.filename
        expected_bytes = int(record.expected_bytes)
        if not path.exists():
            raise FileNotFoundError(path)
        actual_bytes = path.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"Incomplete file {path}: expected {expected_bytes} bytes, got {actual_bytes}"
            )
        counts, protein_counts, genes, protein_names, barcodes = _read_10x_h5(path)
        if reference_genes is None:
            reference_genes = genes
            reference_proteins = protein_names
        elif not np.array_equal(reference_genes, genes) or not np.array_equal(
            reference_proteins, protein_names
        ):
            raise ValueError(f"Feature order differs in {path}")

        rna_totals = np.asarray(counts.sum(axis=1)).ravel()
        n_genes_by_cell = np.asarray((counts > 0).sum(axis=1)).ravel()
        mitochondrial = np.char.startswith(genes.astype(str), "MT-")
        mitochondrial_counts = np.asarray(counts[:, mitochondrial].sum(axis=1)).ravel()
        mito_fraction = mitochondrial_counts / np.maximum(rna_totals, 1.0)
        adt_totals = np.asarray(protein_counts.sum(axis=1)).ravel()
        quality = (
            (n_genes_by_cell >= min_genes)
            & (rna_totals >= min_rna_counts)
            & (mito_fraction <= max_mito_fraction)
            & (adt_totals >= min_adt_counts)
        )
        quality_indices = np.flatnonzero(quality)
        local_frame = pd.DataFrame({"source_index": quality_indices})
        selected_local = _sample_indices(
            local_frame,
            max_cells_per_sample,
            seed=seed + sample_number,
        )
        selected = quality_indices[selected_local]
        prefixed_barcodes = np.asarray(
            [f"{record['sample']}-{barcodes[index].removesuffix('-1')}" for index in selected],
            dtype=object,
        )
        obs = pd.DataFrame(
            {
                "cell_id": prefixed_barcodes,
                "barcode": barcodes[selected],
                "sample": record["sample"],
                "geo_accession": record["geo_accession"],
                "donor": record["donor"],
                "sort": record["sort"],
                "n_genes": n_genes_by_cell[selected],
                "rna_counts": rna_totals[selected],
                "mito_fraction": mito_fraction[selected],
                "adt_counts": adt_totals[selected],
            }
        )
        all_counts.append(counts[selected].tocsr())
        all_proteins.append(protein_counts[selected])
        all_obs.append(obs)
        qc_rows.append(
            {
                "sample": record["sample"],
                "donor": record["donor"],
                "sort": record["sort"],
                "n_cellranger_filtered": int(counts.shape[0]),
                "n_after_qc": int(quality.sum()),
                "n_analyzed": int(len(selected)),
                "median_genes_analyzed": float(np.median(n_genes_by_cell[selected])),
                "median_rna_counts_analyzed": float(np.median(rna_totals[selected])),
                "median_adt_counts_analyzed": float(np.median(adt_totals[selected])),
                "median_mito_fraction_analyzed": float(np.median(mito_fraction[selected])),
            }
        )

    assert reference_genes is not None
    assert reference_proteins is not None
    raw_proteins = np.vstack(all_proteins)
    proteins = _clr(raw_proteins)
    retained = np.asarray(
        [
            not str(name).startswith("Isotype-") and str(name) not in AGGREGATE_AFFECTED
            for name in reference_proteins
        ],
        dtype=bool,
    )
    isotypes = np.char.startswith(reference_proteins.astype(str), "Isotype-")
    return ExternalThymusData(
        counts=sparse.vstack(all_counts, format="csr"),
        proteins=proteins[:, retained],
        panel_inputs=np.log1p(raw_proteins[:, retained].astype(np.float64)),
        isotype_inputs=np.log1p(raw_proteins[:, isotypes].astype(np.float64)),
        isotype_names=reference_proteins[isotypes],
        obs=pd.concat(all_obs, ignore_index=True),
        gene_names=reference_genes,
        protein_names=reference_proteins[retained],
        qc_by_sample=pd.DataFrame(qc_rows),
    )


def _normalize_rna(counts: sparse.csr_matrix) -> sparse.csr_matrix:
    normalized = counts.astype(np.float32, copy=True)
    totals = np.asarray(normalized.sum(axis=1)).ravel()
    factors = np.asarray(1e4 / np.maximum(totals, 1.0), dtype=np.float32)
    normalized.data *= np.repeat(factors, np.diff(normalized.indptr))
    np.log1p(normalized.data, out=normalized.data)
    return normalized


def _select_variable_genes(
    normalized: sparse.csr_matrix,
    train: np.ndarray,
    gene_names: np.ndarray,
    n_genes: int,
) -> np.ndarray:
    train_matrix = normalized[train]
    means = np.asarray(train_matrix.mean(axis=0)).ravel()
    second_moments = np.asarray(train_matrix.power(2).mean(axis=0)).ravel()
    variance = np.maximum(second_moments - means**2, 0.0)
    dispersion = variance / np.maximum(means, 1e-3)
    names = gene_names.astype(str)
    excluded = (
        np.char.startswith(names, "MT-")
        | np.char.startswith(names, "RPL")
        | np.char.startswith(names, "RPS")
    )
    eligible = (means >= 0.01) & ~excluded & np.isfinite(dispersion)
    candidates = np.flatnonzero(eligible)
    if len(candidates) < n_genes:
        raise ValueError(
            f"Only {len(candidates)} genes pass variable-gene filters; requested {n_genes}"
        )
    order = np.argsort(dispersion[candidates], kind="stable")[::-1]
    return candidates[order[:n_genes]]


def _fold_rna_features(
    normalized: sparse.csr_matrix,
    train: np.ndarray,
    gene_names: np.ndarray,
    *,
    n_variable_genes: int,
    n_components: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    variable = _select_variable_genes(
        normalized,
        train,
        gene_names,
        n_variable_genes,
    )
    components = min(n_components, len(variable) - 1, int(train.sum()) - 1)
    if components < 2:
        raise ValueError("At least two RNA components are required")
    model = TruncatedSVD(
        n_components=components,
        algorithm="randomized",
        n_iter=5,
        random_state=seed,
    )
    model.fit(normalized[train][:, variable])
    features = model.transform(normalized[:, variable])
    scaler = StandardScaler().fit(features[train])
    return (
        scaler.transform(features),
        variable,
        float(model.explained_variance_ratio_.sum()),
    )


def _lineage_proportions(cd4_high: np.ndarray, cd8_high: np.ndarray) -> dict[str, float]:
    cd4_high = np.asarray(cd4_high, dtype=bool)
    cd8_high = np.asarray(cd8_high, dtype=bool)
    return {
        "double_negative": float(np.mean(~cd4_high & ~cd8_high)),
        "CD4_single_positive": float(np.mean(cd4_high & ~cd8_high)),
        "CD8_single_positive": float(np.mean(~cd4_high & cd8_high)),
        "double_positive": float(np.mean(cd4_high & cd8_high)),
    }


def _quadrant_codes(cd4_high: np.ndarray, cd8_high: np.ndarray) -> np.ndarray:
    return np.asarray(cd4_high, dtype=np.int8) + 2 * np.asarray(cd8_high, dtype=np.int8)


def _complete_class_probabilities(
    model: LogisticRegression,
    features: np.ndarray,
    *,
    n_classes: int = 4,
) -> np.ndarray:
    probabilities = np.zeros((len(features), n_classes), dtype=np.float64)
    probabilities[:, np.asarray(model.classes_, dtype=int)] = model.predict_proba(features)
    return probabilities


def _multinomial_state_probabilities(
    train_features: np.ndarray,
    train_codes: np.ndarray,
    query_features: np.ndarray,
    *,
    seed: int,
) -> np.ndarray:
    model = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        random_state=seed,
    ).fit(train_features, train_codes)
    return _complete_class_probabilities(model, query_features)


def _marker_state_probabilities(
    train_features: np.ndarray,
    train_high: np.ndarray,
    query_features: np.ndarray,
    *,
    seed: int,
) -> np.ndarray:
    marker_probabilities: list[np.ndarray] = []
    for marker in range(2):
        labels = np.asarray(train_high[:, marker], dtype=int)
        if len(np.unique(labels)) == 1:
            probability = np.full(len(query_features), float(labels[0]))
        else:
            model = LogisticRegression(
                C=1.0,
                solver="lbfgs",
                max_iter=1000,
                random_state=seed + marker,
            ).fit(train_features, labels)
            positive_column = int(np.flatnonzero(model.classes_ == 1)[0])
            probability = model.predict_proba(query_features)[:, positive_column]
        marker_probabilities.append(probability)
    cd4, cd8 = marker_probabilities
    return np.column_stack(
        [
            (1.0 - cd4) * (1.0 - cd8),
            cd4 * (1.0 - cd8),
            (1.0 - cd4) * cd8,
            cd4 * cd8,
        ]
    )


def _sort_matched_prediction(
    train_targets: np.ndarray,
    train_sorts: np.ndarray,
    query_sorts: np.ndarray,
) -> np.ndarray:
    fallback = train_targets.mean(axis=0)
    means = {
        value: train_targets[train_sorts == value].mean(axis=0)
        for value in np.unique(train_sorts)
    }
    return np.vstack([means.get(value, fallback) for value in query_sorts])


def _lineage_fold(
    normalized: sparse.csr_matrix,
    features: np.ndarray,
    proteins: np.ndarray,
    protein_names: np.ndarray,
    gene_names: np.ndarray,
    obs: pd.DataFrame,
    train: np.ndarray,
    query: np.ndarray,
    *,
    ridge_alpha: float,
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    protein_lookup = {str(name): index for index, name in enumerate(protein_names)}
    marker_indices = np.asarray([protein_lookup["CD4"], protein_lookup["CD8"]], dtype=int)
    targets = proteins[:, marker_indices]
    gates = [_gmm_gate(targets[train, index], seed=seed) for index in range(2)]
    thresholds = np.asarray([gate["threshold"] for gate in gates])
    component_gaps = np.asarray([gate["high_mean"] - gate["low_mean"] for gate in gates])

    rna_prediction = Ridge(alpha=ridge_alpha).fit(
        features[train], targets[train]
    ).predict(features[query])
    gene_lookup = {str(name): index for index, name in enumerate(gene_names)}
    cognate_indices = np.asarray(
        [gene_lookup["CD4"], gene_lookup["CD8A"], gene_lookup["CD8B"]], dtype=int
    )
    cognate = normalized[:, cognate_indices].toarray()
    cognate_scaler = StandardScaler().fit(cognate[train])
    cognate_scaled = cognate_scaler.transform(cognate)
    cognate_prediction = Ridge(alpha=ridge_alpha).fit(
        cognate_scaled[train], targets[train]
    ).predict(cognate_scaled[query])
    sort_binary = (obs["sort"].to_numpy() == "CD3_positive").astype(float)[:, None]
    cognate_sort = np.column_stack([cognate_scaled, sort_binary])
    rna_sort = np.column_stack([features, sort_binary])
    cognate_sort_prediction = Ridge(alpha=ridge_alpha).fit(
        cognate_sort[train], targets[train]
    ).predict(cognate_sort[query])
    sort_prediction = _sort_matched_prediction(
        targets[train],
        obs.loc[train, "sort"].to_numpy(),
        obs.loc[query, "sort"].to_numpy(),
    )
    continuous_predictions = {
        "rna_state_ridge": rna_prediction,
        "cognate_mrna": cognate_prediction,
        "cognate_mrna_plus_sort": cognate_sort_prediction,
        "sort_matched_mean": sort_prediction,
    }
    query_samples = obs.loc[query, "sample"].to_numpy()
    query_targets = targets[query]
    rows: list[dict[str, object]] = []
    threshold_rows: list[dict[str, object]] = []
    held_donor = str(obs.loc[query, "donor"].iloc[0])
    central_train_high = targets[train] > thresholds[None, :]
    central_train_codes = _quadrant_codes(
        central_train_high[:, 0], central_train_high[:, 1]
    )
    frozen_probability_predictions = {
        "rna_state_multinomial_frozen": _multinomial_state_probabilities(
            features[train], central_train_codes, features[query], seed=seed
        ),
        "rna_sort_state_multinomial_frozen": _multinomial_state_probabilities(
            rna_sort[train], central_train_codes, rna_sort[query], seed=seed
        ),
        "cognate_state_multinomial_frozen": _multinomial_state_probabilities(
            cognate_scaled[train],
            central_train_codes,
            cognate_scaled[query],
            seed=seed,
        ),
        "cognate_sort_state_multinomial_frozen": _multinomial_state_probabilities(
            cognate_sort[train],
            central_train_codes,
            cognate_sort[query],
            seed=seed,
        ),
    }

    for shift in (-0.1, 0.0, 0.1):
        shifted = thresholds + shift * component_gaps
        train_high = targets[train] > shifted[None, :]
        truth_high = query_targets > shifted[None, :]
        train_codes = _quadrant_codes(train_high[:, 0], train_high[:, 1])
        probability_predictions = {
            "rna_state_multinomial": _multinomial_state_probabilities(
                features[train], train_codes, features[query], seed=seed
            ),
            "rna_marker_logistic": _marker_state_probabilities(
                features[train], train_high, features[query], seed=seed
            ),
            "rna_sort_state_multinomial": _multinomial_state_probabilities(
                rna_sort[train], train_codes, rna_sort[query], seed=seed
            ),
            "cognate_state_multinomial": _multinomial_state_probabilities(
                cognate_scaled[train], train_codes, cognate_scaled[query], seed=seed
            ),
            "cognate_sort_state_multinomial": _multinomial_state_probabilities(
                cognate_sort[train], train_codes, cognate_sort[query], seed=seed
            ),
        }
        probability_predictions.update(frozen_probability_predictions)
        for marker, gate, threshold in zip(("CD4", "CD8"), gates, shifted, strict=True):
            threshold_rows.append(
                {
                    "held_out_donor": held_donor,
                    "threshold_shift_fraction": shift,
                    "marker": marker,
                    **gate,
                    "threshold": float(threshold),
                }
            )
        for sample in np.unique(query_samples):
            sample_mask = query_samples == sample
            truth = _lineage_proportions(
                truth_high[sample_mask, 0], truth_high[sample_mask, 1]
            )
            truth_codes = _quadrant_codes(
                truth_high[sample_mask, 0], truth_high[sample_mask, 1]
            )
            sort_value = str(obs.loc[query].loc[sample_mask, "sort"].iloc[0])
            for method, prediction in continuous_predictions.items():
                predicted_high = prediction[sample_mask] > shifted[None, :]
                predicted = _lineage_proportions(
                    predicted_high[:, 0], predicted_high[:, 1]
                )
                state_mae = float(
                    np.mean([abs(truth[state] - predicted[state]) for state in STATES])
                )
                marker_correlations = [
                    _finite_spearman(
                        query_targets[sample_mask, marker],
                        prediction[sample_mask, marker],
                    )
                    for marker in range(2)
                ]
                row: dict[str, object] = {
                    "held_out_donor": held_donor,
                    "sample": sample,
                    "sort": sort_value,
                    "method": method,
                    "threshold_shift_fraction": shift,
                    "n_query": int(sample_mask.sum()),
                    "state_fraction_mae": state_mae,
                    "cell_quadrant_macro_f1": float(
                        f1_score(
                            truth_codes,
                            _quadrant_codes(predicted_high[:, 0], predicted_high[:, 1]),
                            labels=[0, 1, 2, 3],
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    "marker_macro_spearman": _safe_nanmean(marker_correlations),
                }
                for state in STATES:
                    row[f"true_{state}"] = truth[state]
                    row[f"predicted_{state}"] = predicted[state]
                rows.append(row)
            for method, probabilities in probability_predictions.items():
                sample_probabilities = probabilities[sample_mask]
                predicted_codes = np.argmax(sample_probabilities, axis=1)
                predicted = {
                    state: float(sample_probabilities[:, index].mean())
                    for index, state in enumerate(STATES)
                }
                state_mae = float(
                    np.mean([abs(truth[state] - predicted[state]) for state in STATES])
                )
                marker_probabilities = np.column_stack(
                    [
                        sample_probabilities[:, 1] + sample_probabilities[:, 3],
                        sample_probabilities[:, 2] + sample_probabilities[:, 3],
                    ]
                )
                marker_correlations = [
                    _finite_spearman(
                        query_targets[sample_mask, marker],
                        marker_probabilities[:, marker],
                    )
                    for marker in range(2)
                ]
                row = {
                    "held_out_donor": held_donor,
                    "sample": sample,
                    "sort": sort_value,
                    "method": method,
                    "threshold_shift_fraction": shift,
                    "n_query": int(sample_mask.sum()),
                    "state_fraction_mae": state_mae,
                    "cell_quadrant_macro_f1": float(
                        f1_score(
                            truth_codes,
                            predicted_codes,
                            labels=[0, 1, 2, 3],
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    "marker_macro_spearman": _safe_nanmean(marker_correlations),
                }
                for state in STATES:
                    row[f"true_{state}"] = truth[state]
                    row[f"predicted_{state}"] = predicted[state]
                rows.append(row)
    return rows, threshold_rows


def _donor_oof_residuals(
    features: np.ndarray,
    targets: np.ndarray,
    donors: np.ndarray,
    *,
    alpha: float,
) -> np.ndarray:
    residuals = np.empty_like(targets, dtype=np.float64)
    for donor in np.unique(donors):
        query = donors == donor
        train = ~query
        if not train.any():
            raise ValueError("At least two donors are required for OOF residuals")
        prediction = Ridge(alpha=alpha).fit(features[train], targets[train]).predict(
            features[query]
        )
        residuals[query] = targets[query] - prediction
    return residuals


def _select_cross_residual_panel(
    observed_residuals: np.ndarray,
    target_residuals: np.ndarray,
    panel_size: int,
) -> np.ndarray:
    if observed_residuals.shape != target_residuals.shape:
        raise ValueError("Observed and target residual matrices must have the same shape")
    if not 0 < panel_size < observed_residuals.shape[1]:
        raise ValueError("panel_size must be between one and the number of proteins minus one")

    def standardize(values: np.ndarray) -> np.ndarray:
        centered = np.asarray(values, dtype=np.float64) - np.mean(values, axis=0)
        scale = np.std(centered, axis=0)
        scale[scale < 1e-8] = 1.0
        return centered / scale[None, :]

    observed = standardize(observed_residuals)
    targets = standardize(target_residuals)
    denominator = max(observed.shape[0], 1)
    observed_correlation = observed.T @ observed / denominator
    target_observed_correlation = targets.T @ observed / denominator
    selected: list[int] = []
    candidates = list(range(observed.shape[1]))
    for _rank in range(panel_size):
        best_candidate = -1
        best_score = -np.inf
        for candidate in candidates:
            proposed = selected + [candidate]
            unmeasured = [index for index in candidates if index != candidate]
            covariance = observed_correlation[np.ix_(proposed, proposed)]
            cross = target_observed_correlation[np.ix_(unmeasured, proposed)]
            inverse = np.linalg.pinv(covariance + 1e-6 * np.eye(len(proposed)))
            explained = np.einsum("ti,ij,tj->t", cross, inverse, cross)
            score = float(np.mean(np.clip(explained, 0.0, 1.0)))
            if score > best_score + 1e-12:
                best_candidate = candidate
                best_score = score
        selected.append(best_candidate)
        candidates.remove(best_candidate)
    return np.asarray(selected, dtype=int)


def _state_pseudobulk_residuals(
    observed_residuals: np.ndarray,
    target_residuals: np.ndarray,
    isotype_residuals: np.ndarray,
    sample_ids: np.ndarray,
    clusters: np.ndarray,
    *,
    min_cells: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    observed_means: list[np.ndarray] = []
    target_means: list[np.ndarray] = []
    isotype_means: list[np.ndarray] = []
    for sample in np.unique(sample_ids):
        for cluster in np.unique(clusters):
            group = (sample_ids == sample) & (clusters == cluster)
            if int(group.sum()) < min_cells:
                continue
            observed_means.append(observed_residuals[group].mean(axis=0))
            target_means.append(target_residuals[group].mean(axis=0))
            isotype_means.append(isotype_residuals[group].mean(axis=0))
    if len(observed_means) < 10:
        raise ValueError("Too few sample-by-state pseudobulks for panel selection")
    return (
        np.vstack(observed_means),
        np.vstack(target_means),
        np.vstack(isotype_means),
    )


def _residualize_nuisance(values: np.ndarray, nuisance: np.ndarray) -> np.ndarray:
    scaler = StandardScaler().fit(nuisance)
    design = scaler.transform(nuisance)
    prediction = Ridge(alpha=1.0).fit(design, values).predict(design)
    return values - prediction


def _reconstruction_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    train_targets: np.ndarray,
    clusters: np.ndarray,
    protein_mask: np.ndarray,
) -> dict[str, float]:
    truth = truth[:, protein_mask]
    prediction = prediction[:, protein_mask]
    train_targets = train_targets[:, protein_mask]
    correlations = [
        _finite_spearman(truth[:, index], prediction[:, index])
        for index in range(truth.shape[1])
    ]
    scale = np.std(train_targets, axis=0)
    scale[scale < 1e-6] = 1.0
    sample_truth_mean = truth.mean(axis=0)
    sample_prediction_mean = prediction.mean(axis=0)
    truth_global = truth.mean(axis=0, keepdims=True)
    prediction_global = prediction.mean(axis=0, keepdims=True)
    state_correlations: list[float] = []
    for label in np.unique(clusters):
        state = clusters == label
        if int(state.sum()) < 20:
            continue
        state_correlations.append(
            _finite_spearman(
                truth[state].mean(axis=0) - truth_global[0],
                prediction[state].mean(axis=0) - prediction_global[0],
            )
        )
    return {
        "unmeasured_protein_macro_spearman": _safe_nanmean(correlations),
        "mae_over_train_sd": float(
            np.mean(np.abs(truth - prediction) / scale[None, :])
        ),
        "sample_profile_spearman": _finite_spearman(
            sample_truth_mean, sample_prediction_mean
        ),
        "rna_state_marker_spearman": _safe_nanmean(state_correlations),
    }


def _reconstruction_metrics_with_all_targets(
    truth: np.ndarray,
    prediction: np.ndarray,
    train_targets: np.ndarray,
    clusters: np.ndarray,
    protein_mask: np.ndarray,
) -> dict[str, float]:
    metrics = _reconstruction_metrics(
        truth,
        prediction,
        train_targets,
        clusters,
        protein_mask,
    )
    all_targets = _reconstruction_metrics(
        truth,
        prediction,
        train_targets,
        clusters,
        np.ones(truth.shape[1], dtype=bool),
    )
    metrics.update(
        {
            "all_protein_macro_spearman": all_targets[
                "unmeasured_protein_macro_spearman"
            ],
            "all_mae_over_train_sd": all_targets["mae_over_train_sd"],
            "all_sample_profile_spearman": all_targets[
                "sample_profile_spearman"
            ],
            "all_rna_state_marker_spearman": all_targets[
                "rna_state_marker_spearman"
            ],
        }
    )
    return metrics


def _panel_fold(
    features: np.ndarray,
    proteins: np.ndarray,
    panel_inputs: np.ndarray,
    isotype_inputs: np.ndarray,
    isotype_names: np.ndarray,
    protein_names: np.ndarray,
    obs: pd.DataFrame,
    train: np.ndarray,
    query: np.ndarray,
    *,
    rna_alpha: float,
    panel_alpha: float,
    panel_size: int,
    random_panels: int,
    n_clusters: int,
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    train_features = features[train]
    query_features = features[query]
    train_targets = proteins[train]
    query_targets = proteins[query]
    train_panel_inputs = panel_inputs[train]
    query_panel_inputs = panel_inputs[query]
    train_isotype_inputs = isotype_inputs[train]
    query_isotype_inputs = isotype_inputs[query]
    train_donors = obs.loc[train, "donor"].to_numpy()
    held_donor = str(obs.loc[query, "donor"].iloc[0])
    target_oof_residuals = _donor_oof_residuals(
        train_features,
        train_targets,
        train_donors,
        alpha=rna_alpha,
    )
    input_oof_residuals = _donor_oof_residuals(
        train_features,
        train_panel_inputs,
        train_donors,
        alpha=rna_alpha,
    )
    isotype_oof_residuals = _donor_oof_residuals(
        train_features,
        train_isotype_inputs,
        train_donors,
        alpha=rna_alpha,
    )
    cluster_model = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=seed,
        n_init=10,
        batch_size=4096,
    ).fit(train_features)
    train_clusters = cluster_model.predict(train_features)
    query_clusters = cluster_model.predict(query_features)
    selected = _select_cross_residual_panel(
        input_oof_residuals,
        target_oof_residuals,
        panel_size,
    )
    state_observed, state_targets, state_isotypes = _state_pseudobulk_residuals(
        input_oof_residuals,
        target_oof_residuals,
        isotype_oof_residuals,
        obs.loc[train, "sample"].to_numpy(),
        train_clusters,
    )
    state_selected = _select_cross_residual_panel(
        state_observed,
        state_targets,
        panel_size,
    )
    state_conditional_selected = _select_cross_residual_panel(
        _residualize_nuisance(state_observed, state_isotypes),
        _residualize_nuisance(state_targets, state_isotypes),
        panel_size,
    )
    lookup = {str(name): index for index, name in enumerate(protein_names)}
    canonical = np.asarray([lookup[name] for name in CANONICAL_HUMAN_PANEL], dtype=int)
    fixed_shared = np.asarray([lookup[name] for name in MOUSE_PANEL_EXACT_SHARED], dtype=int)
    rng = np.random.default_rng(seed)
    strategies: list[tuple[str, str, np.ndarray]] = [
        ("residual_greedy", "residual_greedy", selected),
        ("state_residual_greedy", "state_residual_greedy", state_selected),
        (
            "state_conditional_greedy",
            "state_conditional_greedy",
            state_conditional_selected,
        ),
        ("canonical", "canonical", canonical),
        ("mouse_exact_shared", "mouse_exact_shared", fixed_shared),
    ]
    for random_index in range(random_panels):
        panel = np.sort(
            rng.choice(proteins.shape[1], size=panel_size, replace=False)
        )
        strategies.append(("random", f"random_{random_index:03d}", panel))
        random_shared_size = np.sort(
            rng.choice(
                proteins.shape[1],
                size=len(MOUSE_PANEL_EXACT_SHARED),
                replace=False,
            )
        )
        strategies.append(
            ("random4", f"random4_{random_index:03d}", random_shared_size)
        )

    rna_model = Ridge(alpha=rna_alpha).fit(train_features, train_targets)
    rna_prediction = rna_model.predict(query_features)
    panel_input_model = Ridge(alpha=rna_alpha).fit(
        train_features, train_panel_inputs
    )
    panel_input_prediction = panel_input_model.predict(query_features)
    isotype_input_model = Ridge(alpha=rna_alpha).fit(
        train_features, train_isotype_inputs
    )
    isotype_input_prediction = isotype_input_model.predict(query_features)
    query_samples = obs.loc[query, "sample"].to_numpy()
    metric_rows: list[dict[str, object]] = []
    panel_rows: list[dict[str, object]] = []

    def evaluate_strategy(
        strategy_kind: str,
        panel_id: str,
        observed_oof_residuals: np.ndarray,
        query_observed_residuals: np.ndarray,
        measured_target_indices: np.ndarray,
        measured_names: np.ndarray,
    ) -> None:
        for rank, protein_name in enumerate(measured_names, start=1):
            panel_rows.append(
                {
                    "held_out_donor": held_donor,
                    "strategy_kind": strategy_kind,
                    "panel_id": panel_id,
                    "rank": rank,
                    "protein": str(protein_name),
                }
            )
        correction_scaler = StandardScaler().fit(observed_oof_residuals)
        correction_model = Ridge(alpha=panel_alpha).fit(
            correction_scaler.transform(observed_oof_residuals),
            target_oof_residuals,
        )
        corrected_prediction = rna_prediction + correction_model.predict(
            correction_scaler.transform(query_observed_residuals)
        )
        protein_mask = np.ones(proteins.shape[1], dtype=bool)
        protein_mask[measured_target_indices] = False
        for sample in np.unique(query_samples):
            sample_mask = query_samples == sample
            sample_sort = str(obs.loc[query].loc[sample_mask, "sort"].iloc[0])
            predictions = {
                "rna_only": rna_prediction[sample_mask],
                "rna_plus_panel": corrected_prediction[sample_mask],
            }
            for method, prediction in predictions.items():
                metrics = _reconstruction_metrics_with_all_targets(
                    query_targets[sample_mask],
                    prediction,
                    train_targets,
                    query_clusters[sample_mask],
                    protein_mask,
                )
                metric_rows.append(
                    {
                        "held_out_donor": held_donor,
                        "sample": sample,
                        "sort": sample_sort,
                        "strategy_kind": strategy_kind,
                        "panel_id": panel_id,
                        "method": method,
                        "panel_size": int(len(measured_names)),
                        "n_unmeasured_proteins": int(protein_mask.sum()),
                        "n_query": int(sample_mask.sum()),
                        **metrics,
                    }
                )

    for strategy_kind, panel_id, panel in strategies:
        evaluate_strategy(
            strategy_kind,
            panel_id,
            input_oof_residuals[:, panel],
            query_panel_inputs[:, panel] - panel_input_prediction[:, panel],
            panel,
            protein_names[panel],
        )
    evaluate_strategy(
        "isotype_control",
        "isotype7",
        isotype_oof_residuals,
        query_isotype_inputs - isotype_input_prediction,
        np.asarray([], dtype=int),
        isotype_names,
    )
    return metric_rows, panel_rows


def _paired_donor_delta(
    left: pd.Series,
    right: pd.Series,
    *,
    replicates: int,
    seed: int,
) -> dict[str, float | int]:
    common = left.index.intersection(right.index)
    values = left.loc[common].to_numpy(dtype=float) - right.loc[common].to_numpy(
        dtype=float
    )
    return bootstrap_mean_ci(values, replicates=replicates, seed=seed)


def _lineage_summary(
    metrics: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> dict[str, object]:
    central = metrics[metrics.threshold_shift_fraction == 0.0]
    method_metrics: dict[str, object] = {}
    donor_mae: dict[str, pd.Series] = {}
    for method, frame in central.groupby("method"):
        true_state = frame[[f"true_{state}" for state in STATES]].to_numpy()
        predicted_state = frame[[f"predicted_{state}" for state in STATES]].to_numpy()
        per_donor = frame.groupby("held_out_donor").agg(
            state_fraction_mae=("state_fraction_mae", "mean"),
            cell_quadrant_macro_f1=("cell_quadrant_macro_f1", "mean"),
            marker_macro_spearman=("marker_macro_spearman", "mean"),
        )
        donor_mae[method] = per_donor.state_fraction_mae
        method_metrics[method] = {
            "state_vector_spearman": _finite_spearman(
                true_state.ravel(), predicted_state.ravel()
            ),
            "state_fraction_mae": bootstrap_mean_ci(
                per_donor.state_fraction_mae.to_numpy(),
                replicates=replicates,
                seed=seed,
            ),
            "cell_quadrant_macro_f1": bootstrap_mean_ci(
                per_donor.cell_quadrant_macro_f1.to_numpy(),
                replicates=replicates,
                seed=seed,
            ),
            "marker_macro_spearman": bootstrap_mean_ci(
                per_donor.marker_macro_spearman.to_numpy(),
                replicates=replicates,
                seed=seed,
            ),
        }

    improvements: dict[str, object] = {}
    primary_mae = donor_mae["rna_state_ridge"]
    for baseline in (
        "cognate_mrna",
        "cognate_mrna_plus_sort",
        "sort_matched_mean",
    ):
        improvements[baseline] = _paired_donor_delta(
            donor_mae[baseline],
            primary_mae,
            replicates=replicates,
            seed=seed,
        )

    direct_primary = "rna_state_multinomial_frozen"
    direct_improvements: dict[str, object] = {}
    for baseline in (
        "cognate_state_multinomial_frozen",
        "sort_matched_mean",
    ):
        direct_improvements[baseline] = _paired_donor_delta(
            donor_mae[baseline],
            donor_mae[direct_primary],
            replicates=replicates,
            seed=seed,
        )
    capture_aware_improvement = _paired_donor_delta(
        donor_mae["cognate_sort_state_multinomial_frozen"],
        donor_mae["rna_sort_state_multinomial_frozen"],
        replicates=replicates,
        seed=seed,
    )

    sensitivity: dict[str, object] = {}
    for shift, shift_frame in metrics.groupby("threshold_shift_fraction"):
        sensitivity[str(float(shift))] = {}
        for method, frame in shift_frame.groupby("method"):
            truth = frame[[f"true_{state}" for state in STATES]].to_numpy().ravel()
            prediction = frame[
                [f"predicted_{state}" for state in STATES]
            ].to_numpy().ravel()
            sensitivity[str(float(shift))][method] = {
                "state_vector_spearman": _finite_spearman(truth, prediction),
                "donor_mean_state_mae": float(
                    frame.groupby("held_out_donor").state_fraction_mae.mean().mean()
                ),
            }
    primary = method_metrics["rna_state_ridge"]
    stable = all(
        sensitivity[str(shift)]["rna_state_ridge"]["state_vector_spearman"] >= 0.80
        for shift in (-0.1, 0.0, 0.1)
    )
    direct_stable = all(
        sensitivity[str(shift)][direct_primary]["state_vector_spearman"] >= 0.80
        for shift in (-0.1, 0.0, 0.1)
    )
    direct = method_metrics[direct_primary]
    return {
        "protocol": {
            "endpoint": "raw-count CLR CD4/CD8 protein quadrants within capture libraries",
            "outer_split": "leave one complete donor out",
            "in_vivo_composition_claim": False,
            "success_gate": {
                "state_vector_spearman_minimum": 0.80,
                "paired_mae_ci_above_zero_vs_cognate_mrna": True,
                "paired_mae_ci_above_zero_vs_sort_matched_mean": True,
                "all_threshold_shifts_meet_spearman_gate": True,
            },
        },
        "method_metrics": method_metrics,
        "paired_state_mae_improvement_over_baselines": improvements,
        "direct_probability_alternative": {
            "primary_method": direct_primary,
            "paired_state_mae_improvement_over_baselines": direct_improvements,
            "capture_aware_rna_sort_improvement_over_cognate_sort": (
                capture_aware_improvement
            ),
            "success_gate": {
                "state_vector_spearman_minimum": 0.80,
                "paired_mae_ci_above_zero_vs_cognate_classifier": True,
                "all_threshold_shifts_meet_spearman_gate": True,
            },
            "application_passed": bool(
                direct["state_vector_spearman"] >= 0.80
                and direct_improvements["cognate_state_multinomial_frozen"][
                    "ci95_low"
                ]
                > 0.0
                and direct_stable
            ),
        },
        "threshold_sensitivity": sensitivity,
        "decision": {
            "application_passed": bool(
                primary["state_vector_spearman"] >= 0.80
                and improvements["cognate_mrna"]["ci95_low"] > 0.0
                and improvements["sort_matched_mean"]["ci95_low"] > 0.0
                and stable
            )
        },
    }


def _panel_strategy_summary(
    metrics: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> dict[str, object]:
    output: dict[str, object] = {}
    for (strategy, method), frame in metrics.groupby(["strategy_kind", "method"]):
        if strategy in {"random", "random4"}:
            donor_values = (
                frame.groupby(["held_out_donor", "panel_id"])[list(PANEL_METRICS)]
                .mean()
                .groupby("held_out_donor")
                .mean()
            )
        else:
            donor_values = frame.groupby("held_out_donor")[list(PANEL_METRICS)].mean()
        output[f"{strategy}|{method}"] = {
            metric: bootstrap_mean_ci(
                donor_values[metric].to_numpy(),
                replicates=replicates,
                seed=seed,
            )
            for metric in PANEL_METRICS
        }
    return output


def _panel_summary(
    metrics: pd.DataFrame,
    panels: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> tuple[dict[str, object], pd.DataFrame]:
    selected_plus = metrics[
        (metrics.strategy_kind == "residual_greedy")
        & (metrics.method == "rna_plus_panel")
    ].groupby("held_out_donor")[list(PANEL_METRICS)].mean()
    selected_rna = metrics[
        (metrics.strategy_kind == "residual_greedy") & (metrics.method == "rna_only")
    ].groupby("held_out_donor")[list(PANEL_METRICS)].mean()
    random_plus = (
        metrics[
            (metrics.strategy_kind == "random")
            & (metrics.method == "rna_plus_panel")
        ]
        .groupby(["held_out_donor", "panel_id"])[list(PANEL_METRICS)]
        .mean()
        .groupby("held_out_donor")
        .median()
    )
    fixed_plus = metrics[
        (metrics.strategy_kind == "mouse_exact_shared")
        & (metrics.method == "rna_plus_panel")
    ].groupby("held_out_donor")[list(PANEL_METRICS)].mean()
    fixed_rna = metrics[
        (metrics.strategy_kind == "mouse_exact_shared")
        & (metrics.method == "rna_only")
    ].groupby("held_out_donor")[list(PANEL_METRICS)].mean()
    random4_plus = (
        metrics[
            (metrics.strategy_kind == "random4")
            & (metrics.method == "rna_plus_panel")
        ]
        .groupby(["held_out_donor", "panel_id"])[list(PANEL_METRICS)]
        .mean()
        .groupby("held_out_donor")
        .median()
    )
    canonical_plus = metrics[
        (metrics.strategy_kind == "canonical")
        & (metrics.method == "rna_plus_panel")
    ].groupby("held_out_donor")[list(PANEL_METRICS)].mean()
    isotype_plus = metrics[
        (metrics.strategy_kind == "isotype_control")
        & (metrics.method == "rna_plus_panel")
    ].groupby("held_out_donor")[list(PANEL_METRICS)].mean()
    versus_rna = {
        metric: _paired_donor_delta(
            selected_plus[metric],
            selected_rna[metric],
            replicates=replicates,
            seed=seed,
        )
        for metric in PANEL_METRICS
    }
    versus_random = {
        metric: _paired_donor_delta(
            selected_plus[metric],
            random_plus[metric],
            replicates=replicates,
            seed=seed,
        )
        for metric in PANEL_METRICS
    }
    fixed_versus_rna = {
        metric: _paired_donor_delta(
            fixed_plus[metric],
            fixed_rna[metric],
            replicates=replicates,
            seed=seed,
        )
        for metric in PANEL_METRICS
    }
    fixed_versus_random4 = {
        metric: _paired_donor_delta(
            fixed_plus[metric],
            random4_plus[metric],
            replicates=replicates,
            seed=seed,
        )
        for metric in PANEL_METRICS
    }
    selected_versus_canonical = {
        metric: _paired_donor_delta(
            selected_plus[metric],
            canonical_plus[metric],
            replicates=replicates,
            seed=seed,
        )
        for metric in PANEL_METRICS
    }
    selected_versus_isotype = {
        metric: _paired_donor_delta(
            selected_plus[metric],
            isotype_plus[metric],
            replicates=replicates,
            seed=seed,
        )
        for metric in PANEL_METRICS
    }
    state_aware_results: dict[str, object] = {}
    for strategy in ("state_residual_greedy", "state_conditional_greedy"):
        strategy_plus = metrics[
            (metrics.strategy_kind == strategy) & (metrics.method == "rna_plus_panel")
        ].groupby("held_out_donor")[list(PANEL_METRICS)].mean()
        strategy_rna = metrics[
            (metrics.strategy_kind == strategy) & (metrics.method == "rna_only")
        ].groupby("held_out_donor")[list(PANEL_METRICS)].mean()
        strategy_records = panels[panels.strategy_kind == strategy]
        strategy_frequency = (
            strategy_records.groupby("protein", as_index=False)
            .agg(
                folds_selected=("held_out_donor", "nunique"),
                mean_rank=("rank", "mean"),
            )
            .sort_values(
                ["folds_selected", "mean_rank", "protein"],
                ascending=[False, True, True],
            )
            .reset_index(drop=True)
        )
        state_aware_results[strategy] = {
            "paired_delta_vs_rna_only": {
                metric: _paired_donor_delta(
                    strategy_plus[metric],
                    strategy_rna[metric],
                    replicates=replicates,
                    seed=seed,
                )
                for metric in PANEL_METRICS
            },
            "paired_delta_vs_median_random": {
                metric: _paired_donor_delta(
                    strategy_plus[metric],
                    random_plus[metric],
                    replicates=replicates,
                    seed=seed,
                )
                for metric in PANEL_METRICS
            },
            "paired_delta_vs_cell_level_greedy": {
                metric: _paired_donor_delta(
                    strategy_plus[metric],
                    selected_plus[metric],
                    replicates=replicates,
                    seed=seed,
                )
                for metric in PANEL_METRICS
            },
            "selection_frequency": strategy_frequency.to_dict("records"),
            "formal_pass_fail_assigned": False,
        }
    selected_records = panels[panels.strategy_kind == "residual_greedy"]
    selection_frequency = (
        selected_records.groupby("protein", as_index=False)
        .agg(
            folds_selected=("held_out_donor", "nunique"),
            mean_rank=("rank", "mean"),
        )
        .sort_values(
            ["folds_selected", "mean_rank", "protein"],
            ascending=[False, True, True],
        )
        .reset_index(drop=True)
    )
    panel_size = int(
        selected_records.groupby("held_out_donor").size().iloc[0]
    )
    consensus = selection_frequency.head(panel_size).copy()
    consensus.insert(0, "rank", np.arange(1, len(consensus) + 1))
    reconstruction = versus_rna["all_protein_macro_spearman"]
    random_reconstruction = versus_random["all_protein_macro_spearman"]
    random_profile = versus_random["all_sample_profile_spearman"]
    summary = {
        "protocol": {
            "endpoint": "raw-count CLR surface-protein reconstruction",
            "fair_panel_comparison": (
                "all panel strategies scored on the same 139 target proteins"
            ),
            "outer_split": "leave one complete donor out",
            "panel_selection": (
                "greedy coverage of target residuals by donor-OOF per-marker raw-log "
                "observation residuals in outer training"
            ),
            "measured_panel_input": (
                "per-marker log1p raw ADT UMI; never CLR-normalized with unmeasured proteins"
            ),
            "panel_size": panel_size,
            "n_retained_proteins": int(
                metrics[
                    (metrics.strategy_kind == "residual_greedy")
                    & (metrics.method == "rna_plus_panel")
                ].n_unmeasured_proteins.iloc[0]
                + panel_size
            ),
            "success_gate": {
                "all_protein_spearman_delta_vs_rna_minimum": 0.03,
                "donor_bootstrap_ci_vs_rna_above_zero": True,
                "donor_bootstrap_ci_vs_random_above_zero_on_reconstruction_or_profile": True,
            },
        },
        "strategy_metrics": _panel_strategy_summary(
            metrics,
            replicates=replicates,
            seed=seed,
        ),
        "paired_selected_panel_delta_vs_rna_only": versus_rna,
        "paired_selected_panel_delta_vs_median_random": versus_random,
        "paired_selected_panel_delta_vs_canonical_panel": selected_versus_canonical,
        "paired_selected_panel_delta_vs_isotype7_control": selected_versus_isotype,
        "state_aware_panel_exploratory": state_aware_results,
        "mouse_exact_shared_four_marker_exploratory": {
            "markers": list(MOUSE_PANEL_EXACT_SHARED),
            "paired_delta_vs_rna_only": fixed_versus_rna,
            "paired_delta_vs_median_random4": fixed_versus_random4,
            "formal_pass_fail_assigned": False,
        },
        "consensus_panel": consensus.to_dict("records"),
        "selection_frequency": selection_frequency.to_dict("records"),
        "decision": {
            "application_passed": bool(
                reconstruction["mean"] >= 0.03
                and reconstruction["ci95_low"] > 0.0
                and (
                    random_reconstruction["ci95_low"] > 0.0
                    or random_profile["ci95_low"] > 0.0
                )
            )
        },
    }
    return summary, consensus


def evaluate(
    args: argparse.Namespace,
) -> tuple[
    ExternalThymusData,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, object],
]:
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
    donors = data.obs.donor.to_numpy()
    lineage_rows: list[dict[str, object]] = []
    threshold_rows: list[dict[str, object]] = []
    panel_metric_rows: list[dict[str, object]] = []
    panel_rows: list[dict[str, object]] = []
    hvg_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []

    for fold_number, held_out in enumerate(sorted(np.unique(donors).tolist())):
        query = donors == held_out
        train = ~query
        features, variable, explained_variance = _fold_rna_features(
            normalized,
            train,
            data.gene_names,
            n_variable_genes=args.n_variable_genes,
            n_components=args.n_components,
            seed=args.seed + fold_number,
        )
        fold_rows.append(
            {
                "held_out_donor": held_out,
                "n_train": int(train.sum()),
                "n_query": int(query.sum()),
                "n_variable_genes": int(len(variable)),
                "n_components": int(features.shape[1]),
                "svd_explained_variance_ratio_sum": explained_variance,
            }
        )
        for rank, gene_index in enumerate(variable, start=1):
            hvg_rows.append(
                {
                    "held_out_donor": held_out,
                    "rank": rank,
                    "gene": str(data.gene_names[gene_index]),
                }
            )
        fold_lineage, fold_thresholds = _lineage_fold(
            normalized,
            features,
            data.proteins,
            data.protein_names,
            data.gene_names,
            data.obs,
            train,
            query,
            ridge_alpha=args.rna_ridge_alpha,
            seed=args.seed + fold_number,
        )
        fold_metrics, fold_panels = _panel_fold(
            features,
            data.proteins,
            data.panel_inputs,
            data.isotype_inputs,
            data.isotype_names,
            data.protein_names,
            data.obs,
            train,
            query,
            rna_alpha=args.rna_ridge_alpha,
            panel_alpha=args.panel_ridge_alpha,
            panel_size=args.panel_size,
            random_panels=args.random_panels,
            n_clusters=args.rna_state_clusters,
            seed=args.seed + fold_number,
        )
        lineage_rows.extend(fold_lineage)
        threshold_rows.extend(fold_thresholds)
        panel_metric_rows.extend(fold_metrics)
        panel_rows.extend(fold_panels)
        print(
            f"completed external donor fold={held_out} cells={int(query.sum())}",
            flush=True,
        )

    lineage_metrics = pd.DataFrame(lineage_rows)
    thresholds = pd.DataFrame(threshold_rows).drop_duplicates()
    panel_metrics = pd.DataFrame(panel_metric_rows)
    panels = pd.DataFrame(panel_rows)
    hvgs = pd.DataFrame(hvg_rows)
    folds = pd.DataFrame(fold_rows)
    lineage_summary = _lineage_summary(
        lineage_metrics,
        replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    panel_summary, consensus = _panel_summary(
        panel_metrics,
        panels,
        replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    summary: dict[str, object] = {
        "dataset": {
            "accession": "GSE271304",
            "species": "Homo sapiens",
            "tissue": "paediatric thymus",
            "n_donors": int(data.obs.donor.nunique()),
            "n_libraries": int(data.obs["sample"].nunique()),
            "n_analyzed_cells": int(len(data.obs)),
            "n_genes": int(len(data.gene_names)),
            "n_raw_antibodies": 150,
            "n_retained_antibodies": int(len(data.protein_names)),
            "n_isotype_controls": int(len(data.isotype_names)),
            "protein_normalization": "per-cell log1p CLR",
            "measured_panel_input": "per-marker log1p raw UMI; no unmeasured-protein normalization",
        },
        "lineage": lineage_summary,
        "minimal_panel": panel_summary,
        "overall_decision": {
            "lineage_passed": lineage_summary["decision"]["application_passed"],
            "direct_probability_lineage_passed": lineage_summary[
                "direct_probability_alternative"
            ]["application_passed"],
            "minimal_panel_passed": panel_summary["decision"]["application_passed"],
        },
        "consensus_panel": consensus.to_dict("records"),
    }
    return data, lineage_metrics, thresholds, panel_metrics, panels, hvgs, folds, summary


def write_outputs(
    data: ExternalThymusData,
    lineage_metrics: pd.DataFrame,
    thresholds: pd.DataFrame,
    panel_metrics: pd.DataFrame,
    panels: pd.DataFrame,
    hvgs: pd.DataFrame,
    folds: pd.DataFrame,
    summary: dict[str, object],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    data.qc_by_sample.to_csv(output_dir / "qc_by_sample.csv", index=False)
    lineage_metrics.to_csv(output_dir / "lineage_per_sample.csv", index=False)
    thresholds.to_csv(output_dir / "lineage_thresholds.csv", index=False)
    panel_metrics.to_csv(output_dir / "panel_per_sample_metrics.csv", index=False)
    panels.to_csv(output_dir / "panel_per_fold.csv", index=False)
    hvgs.to_csv(output_dir / "variable_genes_per_fold.csv", index=False)
    folds.to_csv(output_dir / "fold_diagnostics.csv", index=False)
    pd.DataFrame(summary["consensus_panel"]).to_csv(
        output_dir / "consensus_panel.csv", index=False
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    lineage = summary["lineage"]
    panel = summary["minimal_panel"]
    lines = [
        "# GSE271304 donor-held-out external validation",
        "",
        f"Analyzed cells: {summary['dataset']['n_analyzed_cells']:,} from "
        f"{summary['dataset']['n_donors']} donors and "
        f"{summary['dataset']['n_libraries']} libraries.",
        "",
        f"Continuous-intensity lineage application passed: "
        f"**{lineage['decision']['application_passed']}**",
        f"Direct-probability lineage alternative passed: "
        f"**{lineage['direct_probability_alternative']['application_passed']}**",
        f"Minimal-panel application passed: **{panel['decision']['application_passed']}**",
        "",
        "Consensus human panel: "
        + ", ".join(record["protein"] for record in summary["consensus_panel"]),
        "",
        "See `summary.json` and the per-sample CSV files for all estimates and "
        "donor-bootstrap intervals.",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    outputs = evaluate(args)
    write_outputs(*outputs, args.output_dir)
    print((args.output_dir / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
