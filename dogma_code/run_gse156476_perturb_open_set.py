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

import h5py
import numpy as np
import pandas as pd
import scipy
from scipy import sparse, stats
from scipy.special import expit, logsumexp
import sklearn
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize


CONTROL = "NTC"
UNKNOWN_TARGETS = ("CD4", "CD3E", "CD3ECD4", "ZAP70", "NFKB2")
SOURCE_FEATURES = ("peak_similarity", "motif_support", "view_jaccard")
METHODS = (
    "mnn_distance",
    "motif_distance",
    "mahalanobis",
    "energy",
    "max_softmax",
    "learned_fusion",
    "dogma_signed_logit",
)
COVERAGES = (0.25, 0.5, 0.75, 1.0)


@dataclass(frozen=True)
class Dataset:
    metadata: pd.DataFrame
    adt: np.ndarray
    adt_names: tuple[str, ...]
    peaks: sparse.csr_matrix
    motifs: np.ndarray
    motif_names: tuple[str, ...]


@dataclass(frozen=True)
class Embedding:
    reference_donor: str
    peak: np.ndarray
    motif: np.ndarray
    peak_features: np.ndarray
    motif_features: np.ndarray
    peak_variance_explained: float
    motif_variance_explained: float
    n_reference_ntc: int


@dataclass(frozen=True)
class QueryScores:
    raw: pd.DataFrame
    adt_prediction: np.ndarray


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description=(
            "Frozen donor/target-block open-set abstention audit on GSE156476 "
            "perturb-ASAP with query ADT held out"
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=root / "biology_benchmarks" / "external_data" / "GSE156476",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=(
            Path(__file__).resolve().parents[1]
            / "protocols"
            / "gse156476_perturb_open_set_v1.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            Path(__file__).resolve().parents[1]
            / "runs"
            / "gse156476_perturb_open_set_20260727"
        ),
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _decode(values: np.ndarray) -> list[str]:
    return [value.decode() if isinstance(value, bytes) else str(value) for value in values]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_peak_matrix(path: Path, barcodes: pd.Index) -> sparse.csr_matrix:
    with h5py.File(path, "r") as handle:
        group = handle["matrix"]
        shape = tuple(int(value) for value in group["shape"][:])
        matrix = sparse.csc_matrix(
            (
                group["data"][:],
                group["indices"][:],
                group["indptr"][:],
            ),
            shape=shape,
        )
        source_barcodes = pd.Index(_decode(group["barcodes"][:]))
    positions = source_barcodes.get_indexer(barcodes)
    if np.any(positions < 0):
        missing = barcodes[positions < 0].tolist()[:5]
        raise ValueError(f"Peak matrix is missing final barcodes: {missing}")
    result = matrix.T.tocsr()[positions].astype(np.float32)
    if result.shape != (len(barcodes), shape[0]):
        raise AssertionError("Final peak matrix is not cell-by-peak aligned")
    return result


def load_dataset(data_dir: Path) -> Dataset:
    hto = pd.read_csv(data_dir / "HTO_res_filtered.txt", sep="\t")
    donor = pd.read_csv(
        data_dir / "CellBarcode_genotype_result.txt", sep="\t"
    ).rename(columns={"BARCODE": "CellBarcode", "SNG.BEST.GUESS": "donor"})
    adt = pd.read_csv(data_dir / "ADT_DSB_filtered.txt", sep="\t")

    if hto.CellBarcode.duplicated().any() or donor.CellBarcode.duplicated().any():
        raise ValueError("HTO or donor table contains duplicate cell barcodes")
    metadata = hto.merge(donor, on="CellBarcode", how="inner", validate="one_to_one")
    metadata["target"] = metadata.HTO_sgRNA.str.replace("^sg", "", regex=True)
    metadata["guide"] = metadata.HTO.str.replace("^sg", "", regex=True)
    metadata["donor"] = metadata.donor.astype(str)
    expected = {CONTROL, *UNKNOWN_TARGETS}
    if set(metadata.target) != expected:
        raise ValueError(
            f"Unexpected perturbation targets: {sorted(set(metadata.target))}"
        )

    adt = adt.set_index("CellBarcode").loc[metadata.CellBarcode]
    endpoint_names = tuple(name for name in adt.columns if name != "Mouse.IgG1")
    adt_values = adt.loc[:, endpoint_names].to_numpy(dtype=np.float32)
    if not np.isfinite(adt_values).all():
        raise ValueError("ADT endpoint contains non-finite values")

    motifs = pd.read_csv(
        data_dir / "motif_zscore_ChromVAR.txt",
        sep="\t",
        index_col=0,
    )
    motifs.columns = [str(column).split("#")[-1] for column in motifs.columns]
    if motifs.columns.duplicated().any():
        raise ValueError("chromVAR matrix contains duplicate cell barcodes")
    motifs = motifs.T.loc[metadata.CellBarcode]
    motif_values = motifs.to_numpy(dtype=np.float32)
    if not np.isfinite(motif_values).all():
        raise ValueError("chromVAR matrix contains non-finite values")

    metadata = metadata.set_index("CellBarcode", drop=False)
    peaks = _load_peak_matrix(data_dir / "filtered_peak_bc_matrix.h5", metadata.index)
    if not (len(metadata) == len(adt_values) == len(motif_values) == peaks.shape[0]):
        raise AssertionError("Final modalities are not cell-aligned")
    if metadata.donor.nunique() != 3:
        raise AssertionError("Frozen protocol requires exactly three genetic donors")
    return Dataset(
        metadata=metadata,
        adt=adt_values,
        adt_names=endpoint_names,
        peaks=peaks,
        motifs=motif_values,
        motif_names=tuple(str(name) for name in motifs.columns),
    )


def _safe_row_normalize(values: np.ndarray) -> np.ndarray:
    return normalize(values, norm="l2", axis=1).astype(np.float32, copy=False)


def fit_reference_embedding(
    dataset: Dataset,
    donor: str,
    seed: int,
    max_peak_features: int = 20_000,
    max_motif_features: int = 256,
) -> Embedding:
    metadata = dataset.metadata
    ntc = ((metadata.donor == donor) & (metadata.target == CONTROL)).to_numpy()
    ntc_indices = np.flatnonzero(ntc)
    if len(ntc_indices) < 100:
        raise ValueError(f"Reference donor {donor} has too few NTC cells: {len(ntc_indices)}")

    reference_peaks = dataset.peaks[ntc_indices]
    detection = np.asarray(reference_peaks.getnnz(axis=0)).ravel()
    frequency = detection / float(len(ntc_indices))
    eligible = np.flatnonzero((detection >= 3) & (frequency <= 0.98))
    peak_score = frequency[eligible] * (1.0 - frequency[eligible])
    if len(eligible) > max_peak_features:
        chosen = np.argpartition(peak_score, -max_peak_features)[-max_peak_features:]
        peak_features = np.sort(eligible[chosen])
    else:
        peak_features = np.sort(eligible)
    if len(peak_features) < 1000:
        raise ValueError("Too few informative NTC peak features")

    selected = dataset.peaks[:, peak_features].astype(np.float32)
    row_sum = np.asarray(selected.sum(axis=1)).ravel()
    inverse_depth = np.divide(
        1.0,
        row_sum,
        out=np.zeros_like(row_sum, dtype=np.float32),
        where=row_sum > 0,
    )
    tf = sparse.diags(inverse_depth).dot(selected)
    idf = np.log1p(
        len(ntc_indices) / (1.0 + detection[peak_features].astype(np.float32))
    )
    tfidf = tf.multiply(idf).tocsr()
    n_components = min(21, len(ntc_indices) - 1, len(peak_features) - 1)
    peak_svd = TruncatedSVD(
        n_components=n_components,
        n_iter=5,
        random_state=seed + int(donor),
    )
    peak_svd.fit(tfidf[ntc_indices])
    peak_all = peak_svd.transform(tfidf)
    if peak_all.shape[1] > 1:
        peak_all = peak_all[:, 1:21]
    peak_all = _safe_row_normalize(peak_all)

    motif_variance = np.var(dataset.motifs[ntc_indices], axis=0)
    eligible_motifs = np.flatnonzero(np.isfinite(motif_variance) & (motif_variance > 1e-8))
    if len(eligible_motifs) > max_motif_features:
        chosen = np.argpartition(
            motif_variance[eligible_motifs], -max_motif_features
        )[-max_motif_features:]
        motif_features = np.sort(eligible_motifs[chosen])
    else:
        motif_features = np.sort(eligible_motifs)
    motif_values = dataset.motifs[:, motif_features].astype(np.float64)
    center = motif_values[ntc_indices].mean(axis=0)
    scale = motif_values[ntc_indices].std(axis=0, ddof=1)
    scale = np.where(scale > 1e-8, scale, 1.0)
    motif_scaled = (motif_values - center) / scale
    motif_components = min(20, len(ntc_indices) - 1, len(motif_features))
    motif_pca = PCA(n_components=motif_components, random_state=seed + int(donor))
    motif_pca.fit(motif_scaled[ntc_indices])
    motif_all = _safe_row_normalize(motif_pca.transform(motif_scaled))

    return Embedding(
        reference_donor=donor,
        peak=peak_all,
        motif=motif_all,
        peak_features=peak_features,
        motif_features=motif_features,
        peak_variance_explained=float(np.sum(peak_svd.explained_variance_ratio_)),
        motif_variance_explained=float(np.sum(motif_pca.explained_variance_ratio_)),
        n_reference_ntc=len(ntc_indices),
    )


def _neighbor_jaccard(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    result = np.empty(len(left), dtype=np.float64)
    for row, (left_row, right_row) in enumerate(zip(left, right, strict=True)):
        left_set = set(int(value) for value in left_row)
        right_set = set(int(value) for value in right_row)
        union = left_set | right_set
        result[row] = len(left_set & right_set) / max(len(union), 1)
    return result


def _softmax(values: np.ndarray, axis: int = 1) -> np.ndarray:
    centered = values - np.max(values, axis=axis, keepdims=True)
    exponent = np.exp(centered)
    return exponent / np.sum(exponent, axis=axis, keepdims=True)


def score_query(
    dataset: Dataset,
    embedding: Embedding,
    reference_indices: np.ndarray,
    query_indices: np.ndarray,
    neighbors: int = 15,
) -> QueryScores:
    if len(reference_indices) < 50 or len(query_indices) < 50:
        raise ValueError("Reference and query each require at least 50 cells")
    k = min(neighbors, len(reference_indices), len(query_indices))
    peak_reference = embedding.peak[reference_indices]
    peak_query = embedding.peak[query_indices]
    motif_reference = embedding.motif[reference_indices]
    motif_query = embedding.motif[query_indices]

    peak_knn = NearestNeighbors(
        n_neighbors=k, metric="cosine", algorithm="brute", n_jobs=-1
    ).fit(peak_reference)
    peak_distance, peak_neighbors = peak_knn.kneighbors(peak_query)
    peak_similarity_matrix = 1.0 - peak_distance
    peak_similarity = peak_similarity_matrix.mean(axis=1)

    candidate_motif_similarity = np.einsum(
        "qd,qkd->qk",
        motif_query,
        motif_reference[peak_neighbors],
        optimize=True,
    )
    motif_support = candidate_motif_similarity.mean(axis=1)
    motif_knn = NearestNeighbors(
        n_neighbors=k, metric="cosine", algorithm="brute", n_jobs=-1
    ).fit(motif_reference)
    motif_distance, motif_neighbors = motif_knn.kneighbors(motif_query)
    motif_similarity = (1.0 - motif_distance).mean(axis=1)
    view_jaccard = _neighbor_jaccard(peak_neighbors, motif_neighbors)

    reverse_neighbors = NearestNeighbors(
        n_neighbors=k, metric="cosine", algorithm="brute", n_jobs=-1
    ).fit(peak_query).kneighbors(peak_reference, return_distance=False)
    query_ids = np.arange(len(query_indices))[:, None, None]
    mutual = np.any(reverse_neighbors[peak_neighbors] == query_ids, axis=2)
    mutual_fraction = mutual.mean(axis=1)

    reference_labels = dataset.metadata.target.to_numpy()[reference_indices]
    candidate_labels = reference_labels[peak_neighbors]
    classes = np.unique(reference_labels)
    class_counts = np.stack(
        [(candidate_labels == label).mean(axis=1) for label in classes], axis=1
    )
    neighbor_coherence = class_counts.max(axis=1)
    entropy = -np.sum(
        np.where(class_counts > 0, class_counts * np.log(class_counts + 1e-12), 0.0),
        axis=1,
    ) / max(math.log(len(classes)), 1e-12)

    pooled_variance = np.var(peak_reference, axis=0, ddof=1)
    pooled_variance = np.maximum(pooled_variance, np.median(pooled_variance) * 0.05 + 1e-6)
    class_distances = []
    for label in classes:
        center = peak_reference[reference_labels == label].mean(axis=0)
        class_distances.append(
            np.sqrt(np.mean((peak_query - center) ** 2 / pooled_variance, axis=1))
        )
    mahalanobis_distance = np.min(np.stack(class_distances, axis=1), axis=1)

    classifier = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    classifier.fit(peak_reference, reference_labels)
    logits = classifier.decision_function(peak_query)
    if logits.ndim == 1:
        logits = np.stack([-logits, logits], axis=1)
    energy = logsumexp(logits, axis=1)
    max_softmax = _softmax(logits).max(axis=1)

    weights = _softmax(peak_similarity_matrix / 0.1)
    reference_adt = dataset.adt[reference_indices]
    adt_prediction = np.einsum(
        "qk,qkp->qp", weights, reference_adt[peak_neighbors], optimize=True
    )
    raw = pd.DataFrame(
        {
            "peak_similarity": peak_similarity,
            "motif_support": motif_support,
            "motif_similarity": motif_similarity,
            "view_jaccard": view_jaccard,
            "mutual_fraction": mutual_fraction,
            "neighbor_coherence": neighbor_coherence,
            "neighbor_entropy": entropy,
            "mahalanobis_distance": mahalanobis_distance,
            "energy": energy,
            "max_softmax": max_softmax,
        },
        index=dataset.metadata.index[query_indices],
    )
    if not np.isfinite(raw.to_numpy()).all() or not np.isfinite(adt_prediction).all():
        raise ValueError("Query scoring produced non-finite values")
    return QueryScores(raw=raw, adt_prediction=adt_prediction)


def _balanced_weights(frame: pd.DataFrame) -> np.ndarray:
    weights = np.zeros(len(frame), dtype=np.float64)
    for _, indices in frame.groupby("inner_unknown", sort=False).indices.items():
        local = frame.iloc[indices]
        for value in (False, True):
            mask = local.is_unknown.to_numpy() == value
            count = int(mask.sum())
            if count:
                weights[np.asarray(indices)[mask]] = 0.5 / count
    return weights / max(frame.inner_unknown.nunique(), 1)


def _fit_probability_calibrator(
    train_x: np.ndarray,
    train_known: np.ndarray,
    train_weight: np.ndarray,
) -> Any:
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    )
    model.fit(train_x, train_known.astype(int), logisticregression__sample_weight=train_weight)
    return model


def _signed_probability_contribution(
    probability: np.ndarray,
    reliability: float,
    outlier_prior: float = 0.05,
) -> np.ndarray:
    trusted = np.clip(np.asarray(probability, dtype=np.float64), 0.01, 0.999)
    trusted_logit = np.log(trusted / (1.0 - trusted))
    tempered = expit(reliability * trusted_logit)
    fused = (1.0 - outlier_prior) * tempered + outlier_prior * 0.5
    fused = np.clip(fused, 1e-6, 1.0 - 1e-6)
    return np.log(fused / (1.0 - fused))


def _validate_framework_semantics() -> None:
    code_root = Path(__file__).resolve().parent
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))
    from dogma.evidence.base import EvidenceRecord
    from dogma.reliability.calibration import evidence_fusion_contribution

    reliability = 0.7
    for probability in (0.2, 0.5, 0.8):
        record = EvidenceRecord(
            evidence_type="gse156476_semantics_check",
            raw_score=probability,
            normalized_score=probability,
            reliability_alpha=7.0,
            reliability_beta=3.0,
            outlier_prior=0.05,
            time_scale="donor",
            source_asset="GSE156476_inner_calibration_only",
        )
        expected = evidence_fusion_contribution(record, reliability, "signed_logit")
        observed = _signed_probability_contribution(
            np.array([probability]), reliability
        )[0]
        if not np.isclose(expected, observed, atol=1e-12):
            raise AssertionError("Vectorized DOGMA contribution differs from dogma core")


def calibrate_methods(
    calibration: pd.DataFrame,
    test_raw: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, Any]]]:
    train_known = ~calibration.is_unknown.to_numpy()
    train_weight = _balanced_weights(calibration)
    method_calibration: dict[str, np.ndarray] = {
        "mnn_distance": calibration.peak_similarity.to_numpy(),
        "motif_distance": calibration.motif_support.to_numpy(),
        "mahalanobis": -calibration.mahalanobis_distance.to_numpy(),
        "energy": calibration.energy.to_numpy(),
        "max_softmax": calibration.max_softmax.to_numpy(),
    }
    method_test: dict[str, np.ndarray] = {
        "mnn_distance": test_raw.peak_similarity.to_numpy(),
        "motif_distance": test_raw.motif_support.to_numpy(),
        "mahalanobis": -test_raw.mahalanobis_distance.to_numpy(),
        "energy": test_raw.energy.to_numpy(),
        "max_softmax": test_raw.max_softmax.to_numpy(),
    }

    source_calibration_probability: list[np.ndarray] = []
    source_test_probability: list[np.ndarray] = []
    source_reliability: list[float] = []
    diagnostics: list[dict[str, Any]] = []
    for feature in SOURCE_FEATURES:
        model = _fit_probability_calibrator(
            calibration[[feature]].to_numpy(), train_known, train_weight
        )
        calibration_probability = model.predict_proba(
            calibration[[feature]].to_numpy()
        )[:, 1]
        test_probability = model.predict_proba(test_raw[[feature]].to_numpy())[:, 1]
        block_accuracy = []
        for _, block in calibration.assign(
            probability=calibration_probability
        ).groupby("inner_unknown", sort=False):
            block_accuracy.append(
                balanced_accuracy_score(
                    ~block.is_unknown.to_numpy(), block.probability.to_numpy() >= 0.5
                )
            )
        alpha = 1.0 + float(np.sum(block_accuracy))
        beta = 1.0 + float(np.sum(1.0 - np.asarray(block_accuracy)))
        reliability = alpha / (alpha + beta)
        source_calibration_probability.append(calibration_probability)
        source_test_probability.append(test_probability)
        source_reliability.append(reliability)
        diagnostics.append(
            {
                "evidence_type": feature,
                "reliability_alpha": alpha,
                "reliability_beta": beta,
                "reliability_mean": reliability,
                "inner_block_balanced_accuracy_mean": float(np.mean(block_accuracy)),
                "n_inner_target_blocks": len(block_accuracy),
                "source_asset": "GSE156476_inner_calibration_donor_only",
                "query_adt_used": False,
            }
        )

    calibration_logit = np.zeros(len(calibration), dtype=np.float64)
    test_logit = np.zeros(len(test_raw), dtype=np.float64)
    for probability, reliability in zip(
        source_calibration_probability, source_reliability, strict=True
    ):
        calibration_logit += _signed_probability_contribution(probability, reliability)
    for probability, reliability in zip(
        source_test_probability, source_reliability, strict=True
    ):
        test_logit += _signed_probability_contribution(probability, reliability)
    method_calibration["dogma_signed_logit"] = expit(calibration_logit)
    method_test["dogma_signed_logit"] = expit(test_logit)

    learned = _fit_probability_calibrator(
        calibration.loc[:, SOURCE_FEATURES].to_numpy(), train_known, train_weight
    )
    method_calibration["learned_fusion"] = learned.predict_proba(
        calibration.loc[:, SOURCE_FEATURES].to_numpy()
    )[:, 1]
    method_test["learned_fusion"] = learned.predict_proba(
        test_raw.loc[:, SOURCE_FEATURES].to_numpy()
    )[:, 1]
    return method_calibration, method_test, diagnostics


def _finite_spearman(left: np.ndarray, right: np.ndarray) -> float:
    mask = np.isfinite(left) & np.isfinite(right)
    if int(mask.sum()) < 3 or np.ptp(left[mask]) == 0 or np.ptp(right[mask]) == 0:
        return float("nan")
    return float(stats.spearmanr(left[mask], right[mask]).statistic)


def _selective_risk(error: np.ndarray, known_score: np.ndarray) -> tuple[float, dict[str, float]]:
    order = np.argsort(-known_score, kind="mergesort")
    risks: dict[str, float] = {}
    for coverage in COVERAGES:
        count = max(1, int(math.ceil(coverage * len(order))))
        risks[f"adt_mae_at_{coverage:.2f}"] = float(np.mean(error[order[:count]]))
    return float(np.mean(list(risks.values()))), risks


def evaluate_method(
    method: str,
    calibration_score: np.ndarray,
    calibration_unknown: np.ndarray,
    test_score: np.ndarray,
    test_unknown: np.ndarray,
    adt_error: np.ndarray,
    adt_shift: np.ndarray,
    threshold_quantile: float = 0.10,
) -> tuple[dict[str, float], np.ndarray, float]:
    threshold = float(
        np.quantile(calibration_score[~calibration_unknown], threshold_quantile)
    )
    reject = test_score < threshold
    known = ~test_unknown
    unknown_score = -test_score
    aurc, selective = _selective_risk(adt_error, test_score)
    accepted = ~reject
    metrics = {
        "auroc": float(roc_auc_score(test_unknown, unknown_score)),
        "auprc": float(average_precision_score(test_unknown, unknown_score)),
        "known_retention": float(np.mean(~reject[known])),
        "unknown_recall": float(np.mean(reject[test_unknown])),
        "unknown_precision": float(
            np.mean(test_unknown[reject]) if int(reject.sum()) else 0.0
        ),
        "threshold": threshold,
        "accepted_coverage": float(np.mean(accepted)),
        "accepted_adt_mae": float(
            np.mean(adt_error[accepted]) if int(accepted.sum()) else np.nan
        ),
        "full_adt_mae": float(np.mean(adt_error)),
        "adt_aurc": aurc,
        "uncertainty_adt_shift_spearman": _finite_spearman(
            unknown_score, adt_shift
        ),
        **selective,
    }
    return metrics, reject, threshold


def _bootstrap_mean_ci(
    values: np.ndarray, replicates: int, rng: np.random.Generator
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    bootstrap = rng.choice(values, size=(replicates, len(values)), replace=True).mean(axis=1)
    return (
        float(values.mean()),
        float(np.quantile(bootstrap, 0.025)),
        float(np.quantile(bootstrap, 0.975)),
    )


def summarize_results(
    fold_metrics: pd.DataFrame,
    bootstrap_replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    numeric_columns = [
        column
        for column in fold_metrics.columns
        if column
        not in {"fold_id", "test_donor", "reference_donor", "calibration_donor", "unknown_target", "method"}
    ]
    block = (
        fold_metrics.groupby(["test_donor", "unknown_target", "method"], as_index=False)[
            numeric_columns
        ]
        .mean()
        .sort_values(["test_donor", "unknown_target", "method"])
    )
    summary = (
        block.groupby("method", as_index=False)[numeric_columns]
        .mean()
        .sort_values("auroc", ascending=False)
    )

    pivot_auroc = block.pivot(
        index=["test_donor", "unknown_target"], columns="method", values="auroc"
    )
    pivot_aurc = block.pivot(
        index=["test_donor", "unknown_target"], columns="method", values="adt_aurc"
    )
    rng = np.random.default_rng(seed)
    comparison_rows: list[dict[str, Any]] = []
    for method in METHODS:
        if method == "mnn_distance":
            continue
        auroc_delta = pivot_auroc[method].to_numpy() - pivot_auroc["mnn_distance"].to_numpy()
        aurc_improvement = pivot_aurc["mnn_distance"].to_numpy() - pivot_aurc[method].to_numpy()
        auroc_mean, auroc_low, auroc_high = _bootstrap_mean_ci(
            auroc_delta, bootstrap_replicates, rng
        )
        aurc_mean, aurc_low, aurc_high = _bootstrap_mean_ci(
            aurc_improvement, bootstrap_replicates, rng
        )
        comparison_rows.append(
            {
                "comparison": f"{method}_vs_mnn_distance",
                "method": method,
                "reference": "mnn_distance",
                "n_outer_blocks": len(auroc_delta),
                "auroc_delta": auroc_mean,
                "auroc_delta_ci95_low": auroc_low,
                "auroc_delta_ci95_high": auroc_high,
                "adt_aurc_improvement": aurc_mean,
                "adt_aurc_improvement_ci95_low": aurc_low,
                "adt_aurc_improvement_ci95_high": aurc_high,
            }
        )

    baseline_methods = [method for method in METHODS if method != "dogma_signed_logit"]
    best_auroc = pivot_auroc[baseline_methods].max(axis=1).to_numpy()
    best_aurc = pivot_aurc[baseline_methods].min(axis=1).to_numpy()
    dogma_auroc_best = pivot_auroc.dogma_signed_logit.to_numpy() - best_auroc
    dogma_aurc_best = best_aurc - pivot_aurc.dogma_signed_logit.to_numpy()
    best_auroc_ci = _bootstrap_mean_ci(dogma_auroc_best, bootstrap_replicates, rng)
    best_aurc_ci = _bootstrap_mean_ci(dogma_aurc_best, bootstrap_replicates, rng)
    comparison_rows.append(
        {
            "comparison": "dogma_signed_logit_vs_best_matched_baseline_per_block",
            "method": "dogma_signed_logit",
            "reference": "best_matched_baseline_per_block",
            "n_outer_blocks": len(dogma_auroc_best),
            "auroc_delta": best_auroc_ci[0],
            "auroc_delta_ci95_low": best_auroc_ci[1],
            "auroc_delta_ci95_high": best_auroc_ci[2],
            "adt_aurc_improvement": best_aurc_ci[0],
            "adt_aurc_improvement_ci95_low": best_aurc_ci[1],
            "adt_aurc_improvement_ci95_high": best_aurc_ci[2],
        }
    )
    comparisons = pd.DataFrame(comparison_rows)

    dogma_mnn = comparisons.loc[
        comparisons.comparison == "dogma_signed_logit_vs_mnn_distance"
    ].iloc[0]
    dogma_best = comparisons.loc[
        comparisons.comparison
        == "dogma_signed_logit_vs_best_matched_baseline_per_block"
    ].iloc[0]
    dogma_summary = summary.loc[summary.method == "dogma_signed_logit"].iloc[0]
    component_gate = bool(
        dogma_mnn.auroc_delta_ci95_low > 0
        and dogma_mnn.adt_aurc_improvement_ci95_low > 0
        and dogma_summary.known_retention >= 0.80
    )
    framework_gate = bool(
        component_gate
        and dogma_best.auroc_delta_ci95_low > 0
        and dogma_best.adt_aurc_improvement_ci95_low > 0
    )
    gates = {
        "component_increment_gate": component_gate,
        "framework_increment_gate": framework_gate,
        "known_retention_gate": bool(dogma_summary.known_retention >= 0.80),
        "interpretation": (
            "framework increment established"
            if framework_gate
            else "framework increment not established; retain as a negative or feasibility audit"
        ),
    }
    return block, summary, comparisons, gates


def build_orthogonal_effect_table(dataset: Dataset) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    metadata = dataset.metadata
    for donor in sorted(metadata.donor.unique()):
        donor_mask = (metadata.donor == donor).to_numpy()
        control_mask = donor_mask & (metadata.target == CONTROL).to_numpy()
        control_center = np.median(dataset.adt[control_mask], axis=0)
        for target in UNKNOWN_TARGETS:
            target_mask = donor_mask & (metadata.target == target).to_numpy()
            effect = np.median(dataset.adt[target_mask], axis=0) - control_center
            order = np.argsort(-np.abs(effect))
            direct_name = "CD4" if target == "CD4" else "CD3" if target in {"CD3E", "CD3ECD4"} else None
            direct_effect = (
                float(effect[dataset.adt_names.index(direct_name)])
                if direct_name is not None
                else float("nan")
            )
            rows.append(
                {
                    "donor": donor,
                    "target": target,
                    "n_target_cells": int(target_mask.sum()),
                    "n_ntc_cells": int(control_mask.sum()),
                    "adt_effect_l1_mean": float(np.mean(np.abs(effect))),
                    "adt_effect_l2": float(np.linalg.norm(effect)),
                    "top_shifted_protein": dataset.adt_names[int(order[0])],
                    "top_shifted_effect": float(effect[int(order[0])]),
                    "direct_expected_protein": direct_name,
                    "direct_expected_effect": direct_effect,
                    "direct_expected_negative": bool(direct_effect < 0) if direct_name else None,
                }
            )
    return pd.DataFrame(rows)


def run(args: argparse.Namespace) -> dict[str, Any]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _validate_framework_semantics()
    dataset = load_dataset(args.data_dir)
    metadata = dataset.metadata
    donors = sorted(metadata.donor.unique())

    embedding_rows = []
    embeddings: dict[str, Embedding] = {}
    for donor in donors:
        embedding = fit_reference_embedding(dataset, donor, args.seed)
        embeddings[donor] = embedding
        embedding_rows.append(
            {
                "reference_donor": donor,
                "n_reference_ntc": embedding.n_reference_ntc,
                "n_peak_features": len(embedding.peak_features),
                "n_motif_features": len(embedding.motif_features),
                "peak_variance_explained": embedding.peak_variance_explained,
                "motif_variance_explained": embedding.motif_variance_explained,
            }
        )
        np.savez_compressed(
            args.output_dir / f"embedding_reference_donor_{donor}.npz",
            barcodes=metadata.index.to_numpy(dtype=str),
            peak=embedding.peak,
            motif=embedding.motif,
            peak_features=embedding.peak_features,
            motif_features=embedding.motif_features,
        )
    embedding_summary = pd.DataFrame(embedding_rows)

    fold_rows: list[dict[str, Any]] = []
    cell_rows: list[pd.DataFrame] = []
    reliability_rows: list[dict[str, Any]] = []
    fold_counter = 0
    target_values = metadata.target.to_numpy()
    donor_values = metadata.donor.to_numpy()
    for test_donor in donors:
        remaining = [donor for donor in donors if donor != test_donor]
        for reference_donor, calibration_donor in (remaining, remaining[::-1]):
            embedding = embeddings[reference_donor]
            for unknown_target in UNKNOWN_TARGETS:
                fold_counter += 1
                fold_id = (
                    f"test{test_donor}_ref{reference_donor}_cal{calibration_donor}_"
                    f"unknown{unknown_target}"
                )
                calibration_parts: list[pd.DataFrame] = []
                for inner_unknown in UNKNOWN_TARGETS:
                    if inner_unknown == unknown_target:
                        continue
                    reference_mask = (
                        (donor_values == reference_donor)
                        & (target_values != unknown_target)
                        & (target_values != inner_unknown)
                    )
                    calibration_mask = (
                        (donor_values == calibration_donor)
                        & (target_values != unknown_target)
                    )
                    inner = score_query(
                        dataset,
                        embedding,
                        np.flatnonzero(reference_mask),
                        np.flatnonzero(calibration_mask),
                    ).raw.copy()
                    inner["target"] = metadata.loc[inner.index, "target"].to_numpy()
                    inner["inner_unknown"] = inner_unknown
                    inner["is_unknown"] = inner.target == inner_unknown
                    calibration_parts.append(inner)
                calibration = pd.concat(calibration_parts, ignore_index=True)

                test_reference_mask = (
                    (donor_values == reference_donor)
                    & (target_values != unknown_target)
                )
                test_mask = donor_values == test_donor
                test_indices = np.flatnonzero(test_mask)
                test = score_query(
                    dataset,
                    embedding,
                    np.flatnonzero(test_reference_mask),
                    test_indices,
                )
                test_raw = test.raw.copy()
                test_target = metadata.loc[test_raw.index, "target"].to_numpy()
                test_unknown = test_target == unknown_target
                calibration_unknown = calibration.is_unknown.to_numpy()
                calibration_scores, test_scores, diagnostics = calibrate_methods(
                    calibration, test_raw
                )
                for diagnostic in diagnostics:
                    reliability_rows.append(
                        {
                            "fold_id": fold_id,
                            "test_donor": test_donor,
                            "reference_donor": reference_donor,
                            "calibration_donor": calibration_donor,
                            "unknown_target": unknown_target,
                            **diagnostic,
                        }
                    )

                adt_truth = dataset.adt[test_indices]
                adt_error = np.mean(np.abs(test.adt_prediction - adt_truth), axis=1)
                ntc_center = np.median(adt_truth[test_target == CONTROL], axis=0)
                adt_shift = np.mean(np.abs(adt_truth - ntc_center), axis=1)
                cell_frame = pd.DataFrame(
                    {
                        "fold_id": fold_id,
                        "test_donor": test_donor,
                        "reference_donor": reference_donor,
                        "calibration_donor": calibration_donor,
                        "unknown_target": unknown_target,
                        "CellBarcode": test_raw.index,
                        "target": test_target,
                        "is_unknown": test_unknown,
                        "adt_transport_mae": adt_error,
                        "adt_departure_from_test_donor_ntc": adt_shift,
                        **{
                            column: test_raw[column].to_numpy()
                            for column in test_raw.columns
                        },
                    }
                )
                for method in METHODS:
                    metrics, reject, threshold = evaluate_method(
                        method,
                        calibration_scores[method],
                        calibration_unknown,
                        test_scores[method],
                        test_unknown,
                        adt_error,
                        adt_shift,
                    )
                    fold_rows.append(
                        {
                            "fold_id": fold_id,
                            "test_donor": test_donor,
                            "reference_donor": reference_donor,
                            "calibration_donor": calibration_donor,
                            "unknown_target": unknown_target,
                            "method": method,
                            "n_reference_cells": int(test_reference_mask.sum()),
                            "n_test_cells": len(test_indices),
                            "n_unknown_cells": int(test_unknown.sum()),
                            **metrics,
                        }
                    )
                    cell_frame[f"known_score_{method}"] = test_scores[method]
                    cell_frame[f"reject_{method}"] = reject
                    cell_frame[f"threshold_{method}"] = threshold
                cell_rows.append(cell_frame)

    fold_metrics = pd.DataFrame(fold_rows)
    cell_scores = pd.concat(cell_rows, ignore_index=True)
    reliability = pd.DataFrame(reliability_rows)
    block_metrics, summary, comparisons, gates = summarize_results(
        fold_metrics, args.bootstrap_replicates, args.seed
    )
    orthogonal_effects = build_orthogonal_effect_table(dataset)

    embedding_summary.to_csv(args.output_dir / "embedding_summary.csv", index=False)
    fold_metrics.to_csv(args.output_dir / "fold_metrics.csv", index=False)
    block_metrics.to_csv(args.output_dir / "outer_block_metrics.csv", index=False)
    summary.to_csv(args.output_dir / "method_summary.csv", index=False)
    comparisons.to_csv(args.output_dir / "paired_block_comparisons.csv", index=False)
    reliability.to_csv(args.output_dir / "evidence_reliability.csv", index=False)
    orthogonal_effects.to_csv(args.output_dir / "orthogonal_adt_effects.csv", index=False)
    cell_scores.to_csv(
        args.output_dir / "cell_scores.csv.gz", index=False, compression="gzip"
    )

    input_paths = [
        args.data_dir / "ADT_DSB_filtered.txt",
        args.data_dir / "CellBarcode_genotype_result.txt",
        args.data_dir / "HTO_res_filtered.txt",
        args.data_dir / "filtered_peak_bc_matrix.h5",
        args.data_dir / "motif_zscore_ChromVAR.txt",
        args.protocol,
        Path(__file__),
    ]
    manifest = {
        "protocol_id": "gse156476_perturb_open_set_v1",
        "dataset": "GSE156476",
        "n_cells": len(metadata),
        "n_donors": len(donors),
        "n_outer_blocks": 15,
        "n_reference_calibration_role_folds": fold_counter,
        "n_adt_endpoints": len(dataset.adt_names),
        "n_motifs": len(dataset.motif_names),
        "n_peaks": dataset.peaks.shape[1],
        "query_adt_used_for_scoring": False,
        "input_sha256": {str(path): _sha256(path) for path in input_paths},
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "h5py": h5py.__version__,
        },
        "arguments": {
            "data_dir": str(args.data_dir),
            "protocol": str(args.protocol),
            "output_dir": str(args.output_dir),
            "bootstrap_replicates": args.bootstrap_replicates,
            "seed": args.seed,
        },
        "gates": gates,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(
            {
                "gates": gates,
                "method_summary": summary.to_dict(orient="records"),
                "paired_comparisons": comparisons.to_dict(orient="records"),
            },
            indent=2,
            ensure_ascii=True,
        ),
        encoding="utf-8",
    )
    command = (
        f"{sys.executable} {Path(__file__).resolve()} \\\n"
        f"  --data-dir {args.data_dir} \\\n"
        f"  --protocol {args.protocol} \\\n"
        f"  --output-dir {args.output_dir} \\\n"
        f"  --bootstrap-replicates {args.bootstrap_replicates} --seed {args.seed}\n"
    )
    (args.output_dir / "RUN_COMMAND.txt").write_text(command, encoding="utf-8")
    build_report(args.output_dir, dataset, summary, comparisons, gates, orthogonal_effects)
    return manifest


def _format_ci(row: pd.Series, value: str, low: str, high: str) -> str:
    return f"{row[value]:+.4f} [{row[low]:+.4f}, {row[high]:+.4f}]"


def build_report(
    output_dir: Path,
    dataset: Dataset,
    summary: pd.DataFrame,
    comparisons: pd.DataFrame,
    gates: dict[str, Any],
    orthogonal_effects: pd.DataFrame,
) -> None:
    dogma_mnn = comparisons.loc[
        comparisons.comparison == "dogma_signed_logit_vs_mnn_distance"
    ].iloc[0]
    dogma_best = comparisons.loc[
        comparisons.comparison
        == "dogma_signed_logit_vs_best_matched_baseline_per_block"
    ].iloc[0]
    direct = orthogonal_effects.loc[
        orthogonal_effects.direct_expected_protein.notna()
    ]
    direct_pass = int(direct.direct_expected_negative.eq(True).sum())
    lines = [
        "# GSE156476 perturb-ASAP 真实 open-set abstention 审计",
        "",
        "## 结论",
        "",
        (
            "冻结的 framework 增量 gate **通过**。"
            if gates["framework_increment_gate"]
            else "冻结的 framework 增量 gate **未通过**。"
        ),
        "本实验是 DOGMA signed-logit abstention adapter 的严格审计，不是 full DOGMA transport 复现。",
        "测试 donor 的 36 个非同型对照 ADT 从构图、校准、阈值和 abstention score 中完全隐藏，",
        "只在所有 score 固定以后用于蛋白 transport error 和正交生物终点评价。",
        "",
        "## 数据与设计",
        "",
        f"- 最终共同细胞：{len(dataset.metadata):,}；遗传 donor：{dataset.metadata.donor.nunique()}；",
        f"  ATAC peaks：{dataset.peaks.shape[1]:,}；motifs：{len(dataset.motif_names)}；",
        f"  hidden ADTs：{len(dataset.adt_names)}。",
        "- 每个 outer block 完整留出一个 donor 和一个 CRISPR target family；共 3 x 5 = 15 个生物 block。",
        "- 另外两个 donor 交换 reference/calibration 角色，所以每个 block 有两个技术角色重复；",
        "  统计前先在 block 内求平均，细胞和角色重复均不当作生物重复。",
        "- peak TF-IDF/LSI 与 motif PCA 只在 reference donor 的 NTC cells 上拟合。",
        "- peak-LSI 固定 top-15 candidate edges；motif 只评价同一 edges，并另算两视图邻居集合一致性。",
        "",
        "## 主结果",
        "",
        "| method | unknown AUROC | AUPRC | known retention | unknown recall | ADT AURC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.method} | {row.auroc:.4f} | {row.auprc:.4f} | "
            f"{row.known_retention:.4f} | {row.unknown_recall:.4f} | {row.adt_aurc:.4f} |"
        )
    lines.extend(
        [
            "",
            "DOGMA 相对 peak-MNN distance：",
            "",
            f"- AUROC delta：{_format_ci(dogma_mnn, 'auroc_delta', 'auroc_delta_ci95_low', 'auroc_delta_ci95_high')}。",
            f"- held-out ADT AURC improvement：{_format_ci(dogma_mnn, 'adt_aurc_improvement', 'adt_aurc_improvement_ci95_low', 'adt_aurc_improvement_ci95_high')}。",
            "",
            "DOGMA 相对每个 outer block 中最好的 matched non-DOGMA baseline：",
            "",
            f"- AUROC delta：{_format_ci(dogma_best, 'auroc_delta', 'auroc_delta_ci95_low', 'auroc_delta_ci95_high')}。",
            f"- held-out ADT AURC improvement：{_format_ci(dogma_best, 'adt_aurc_improvement', 'adt_aurc_improvement_ci95_low', 'adt_aurc_improvement_ci95_high')}。",
            "",
            f"component gate：`{str(gates['component_increment_gate']).lower()}`；",
            f"framework gate：`{str(gates['framework_increment_gate']).lower()}`。",
            "",
            "## 正交 ADT 生物学检查",
            "",
            f"CD4 KO 的 CD4 protein 与 CD3E/CD3E+CD4 KO 的 CD3 protein 在 {direct_pass}/{len(direct)} 个 donor-target 检查中方向为负。",
            "完整 donor-target protein effects 见 `orthogonal_adt_effects.csv`。这项检查只证明",
            "GSE156476 的 perturbation 在独立蛋白层有可测表型；它不能替代 DOGMA-vs-baseline 增量。",
            "",
            "## scArches / Symphony / scPoli 范围",
            "",
            "GSE156476 没有 RNA count modality。scArches/scPoli 的相关条件生成模型以 gene-expression",
            "count likelihood 为核心，把 ATAC peaks 冒充 genes 不是 modality-matched baseline，因此未运行。",
            "Symphony 可以在外部 LSI 上工程化运行，但不会增加独立证据；本 pilot 已用相同 frozen LSI",
            "上的 MNN distance、centroid Mahalanobis、energy 和 max-softmax 覆盖其可检验的 mapping-confidence",
            "部分。正式论文若仍加入 Symphony，必须固定同一 NTC-only LSI，不能让 query 重拟合表示。",
            "",
            "## 限制",
            "",
            "- 三个 donor 是最低可用规模，置信区间按 15 个 donor-target blocks bootstrap，不能按细胞缩窄。",
            "- peak-LSI 和 chromVAR 是同一 ATAC assay 的两个证据视图，不是两种正交测量模态；正交性来自完全隐藏的 ADT endpoint。",
            "- CD3E 与 CD3E+CD4 各只有一个 guide encoding；guide-level replication 不完整。",
            "- 当前结果已经查看后，不允许在这 15 个 outer blocks 上调整 source、权重或阈值再声称确认性增益。",
            "",
            "## 可复现文件",
            "",
            "- `fold_metrics.csv`：30 role folds x methods。",
            "- `outer_block_metrics.csv`：角色平均后的 15 个生物 blocks。",
            "- `paired_block_comparisons.csv`：冻结 paired bootstrap。",
            "- `cell_scores.csv.gz`：每个 query 的 score、拒绝决定与事后 ADT endpoint。",
            "- `evidence_reliability.csv`：每个 outer role fold 的 Beta reliability；`query_adt_used=false`。",
            "- `manifest.json`、`RUN_COMMAND.txt`：输入哈希、软件和运行命令。",
            "",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    manifest = run(args)
    print(json.dumps(manifest["gates"], indent=2))


if __name__ == "__main__":
    main()
