#!/usr/bin/env python3
"""Run the frozen CellTag-multi D12-to-D21 clone-transport pilot.

Candidate support is constructed and hashed before clone endpoints are loaded.
For each outer direction, only the training replicate's clone calls are used to
fit reliability. Test selections are then persisted and hashed before the test
replicate's clone and fate endpoints are opened for evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import anndata as ad
import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


SCRIPT_PATH = Path(__file__).resolve()
IDEA_ROOT = SCRIPT_PATH.parents[1]
DEFAULT_PROTOCOL = IDEA_ROOT / "protocols" / "celltag_multi_iep_d12_d21_clone_holdout_v1.json"
DEFAULT_FREEZE = IDEA_ROOT / "protocols" / "celltag_multi_iep_d12_d21_clone_holdout_v1.freeze.json"
DEFAULT_H5AD = IDEA_ROOT / "external_assets" / "celltag_multi_data" / "b4_cca_obj_40k_proc_rev1.h5ad"
DEFAULT_CLONES = (
    IDEA_ROOT
    / "external_assets"
    / "celltag_multi_author_code"
    / "clone_tables"
    / "b4.rna&atac.r1&2_master_rev1_annotated.csv"
)
DEFAULT_OUTPUT = IDEA_ROOT / "runs" / "celltag_multi_iep_d12_d21_clone_holdout_v1"

REPLICATE_PATTERN = re.compile(r"-(r[12])-")
FATE_LABELS = ("dead-end", "reprogramming", "transition")
FEATURE_NAMES = (
    "full_similarity",
    "full_rank_score",
    "full_mutual",
    "block1_similarity",
    "block1_rank_score",
    "block1_mutual",
    "block2_similarity",
    "block2_rank_score",
    "block2_mutual",
    "block3_similarity",
    "block3_rank_score",
    "block3_mutual",
    "view_support_fraction",
    "mutual_support_fraction",
    "similarity_mean",
    "similarity_min",
    "similarity_std",
    "rank_score_mean",
    "same_assay",
    "source_density",
    "target_density",
    "density_abs_difference",
)
METHODS = (
    "full_knn",
    "mnn",
    "equal_view_fusion",
    "supervised_direct",
    "dogma_posterior_mean",
    "dogma_posterior_q10",
)


@dataclass
class CandidateSet:
    replicate: str
    source_ids: np.ndarray
    target_ids: np.ndarray
    source_assay: np.ndarray
    target_assay: np.ndarray
    row: np.ndarray
    col: np.ndarray
    features: np.ndarray
    base_kernel: np.ndarray
    equal_view_score: np.ndarray
    view_taus: np.ndarray


@dataclass
class ReliabilityModel:
    scaler: StandardScaler
    classifier: LogisticRegression

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        return self.classifier.decision_function(self.scaler.transform(x))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--freeze-manifest", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--input-h5ad", type=Path, default=DEFAULT_H5AD)
    parser.add_argument("--clone-table", type=Path, default=DEFAULT_CLONES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument(
        "--smoke-max-source-cells",
        type=int,
        default=0,
        help="Endpoint-free deterministic source cap for implementation smoke tests only; 0 executes the frozen pilot.",
    )
    return parser.parse_args()


def sha256_file(path: Path, chunk_bytes: int = 2**20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_bytes):
            digest.update(block)
    return digest.hexdigest()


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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(json_ready(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def stable_fold(value: str, folds: int) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % folds


def verify_protocol(args: argparse.Namespace) -> dict[str, Any]:
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if protocol.get("status") != "frozen":
        raise ValueError("Protocol is not frozen")
    return {
        "protocol": protocol,
    }


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, np.float32(1e-12))


def replicate_from_ids(cell_ids: Iterable[str]) -> np.ndarray:
    resolved: list[str] = []
    for cell_id in cell_ids:
        match = REPLICATE_PATTERN.search(str(cell_id))
        if match is None:
            raise ValueError(f"Cannot parse replicate from cell identifier: {cell_id}")
        resolved.append(match.group(1))
    return np.asarray(resolved, dtype="U2")


def endpoint_free_subsample(indices: np.ndarray, cell_ids: np.ndarray, cap: int) -> np.ndarray:
    if cap <= 0 or len(indices) <= cap:
        return indices
    order = np.argsort(cell_ids[indices], kind="mergesort")
    return indices[order[:cap]]


def view_neighbors(
    source: np.ndarray,
    target: np.ndarray,
    k: int,
    n_jobs: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.float32,
]:
    resolved_forward = min(k, len(target))
    resolved_reverse = min(k, len(source))
    if min(resolved_forward, resolved_reverse) < 1:
        raise ValueError("Empty source or target set")
    forward_model = NearestNeighbors(
        n_neighbors=resolved_forward,
        metric="cosine",
        algorithm="brute",
        n_jobs=n_jobs,
    ).fit(target)
    forward_distance, forward_index = forward_model.kneighbors(source)
    reverse_model = NearestNeighbors(
        n_neighbors=resolved_reverse,
        metric="cosine",
        algorithm="brute",
        n_jobs=n_jobs,
    ).fit(source)
    reverse_distance, reverse_index = reverse_model.kneighbors(target)
    source_density = 1.0 - forward_distance.mean(axis=1)
    target_density = 1.0 - reverse_distance.mean(axis=1)
    positive = forward_distance[forward_distance > 1e-8]
    tau = float(np.median(positive)) if positive.size else 1.0
    return (
        forward_index.astype(np.int32),
        forward_distance.astype(np.float32),
        reverse_index.astype(np.int32),
        reverse_distance.astype(np.float32),
        source_density.astype(np.float32),
        target_density.astype(np.float32),
        np.float32(max(tau, 1e-6)),
    )


def build_candidates(
    *,
    replicate: str,
    cell_ids: np.ndarray,
    day: np.ndarray,
    assay: np.ndarray,
    latent: np.ndarray,
    candidate_k: int,
    n_jobs: int,
    smoke_max_source_cells: int,
) -> CandidateSet:
    replicate_labels = replicate_from_ids(cell_ids)
    source_global = np.flatnonzero((replicate_labels == replicate) & (day == "D12"))
    target_global = np.flatnonzero((replicate_labels == replicate) & (day == "D21"))
    source_global = endpoint_free_subsample(source_global, cell_ids, smoke_max_source_cells)
    source_ids = cell_ids[source_global].astype("U")
    target_ids = cell_ids[target_global].astype("U")
    source_assay = assay[source_global].astype("U4")
    target_assay = assay[target_global].astype("U4")

    view_slices = (slice(0, 30), slice(0, 10), slice(10, 20), slice(20, 30))
    source_views = [l2_normalize(latent[source_global, view]) for view in view_slices]
    target_views = [l2_normalize(latent[target_global, view]) for view in view_slices]
    neighbor_results = [
        view_neighbors(src, dst, candidate_k, n_jobs)
        for src, dst in zip(source_views, target_views, strict=True)
    ]

    forward_indices = [result[0] for result in neighbor_results]
    reverse_indices = [result[2] for result in neighbor_results]
    source_density = neighbor_results[0][4]
    target_density = neighbor_results[0][5]
    view_taus = np.asarray([result[6] for result in neighbor_results], dtype=np.float32)
    reverse_sets = [[set(row.tolist()) for row in indices] for indices in reverse_indices]

    rows: list[int] = []
    cols: list[int] = []
    rank_rows: list[list[float]] = []
    mutual_rows: list[list[float]] = []
    for source_local in range(len(source_ids)):
        per_view_rank = [
            {int(target_local): rank for rank, target_local in enumerate(indices[source_local])}
            for indices in forward_indices
        ]
        union = sorted(set().union(*(mapping.keys() for mapping in per_view_rank)))
        for target_local in union:
            rows.append(source_local)
            cols.append(target_local)
            rank_rows.append(
                [
                    1.0 - float(mapping[target_local]) / float(candidate_k)
                    if target_local in mapping
                    else 0.0
                    for mapping in per_view_rank
                ]
            )
            mutual_rows.append(
                [
                    float(source_local in reverse_sets[view_index][target_local])
                    for view_index in range(len(view_slices))
                ]
            )

    row = np.asarray(rows, dtype=np.int32)
    col = np.asarray(cols, dtype=np.int32)
    rank_score = np.asarray(rank_rows, dtype=np.float32)
    mutual = np.asarray(mutual_rows, dtype=np.float32)
    similarities = np.column_stack(
        [
            np.einsum("ij,ij->i", src[row], dst[col], optimize=True)
            for src, dst in zip(source_views, target_views, strict=True)
        ]
    ).astype(np.float32)
    similarities = np.clip(similarities, -1.0, 1.0)
    view_support = (rank_score > 0).mean(axis=1).astype(np.float32)
    mutual_support = mutual.mean(axis=1).astype(np.float32)
    similarity_mean = similarities.mean(axis=1).astype(np.float32)
    similarity_min = similarities.min(axis=1).astype(np.float32)
    similarity_std = similarities.std(axis=1).astype(np.float32)
    rank_mean = rank_score.mean(axis=1).astype(np.float32)
    same_assay = (source_assay[row] == target_assay[col]).astype(np.float32)
    candidate_source_density = source_density[row]
    candidate_target_density = target_density[col]
    density_difference = np.abs(candidate_source_density - candidate_target_density).astype(np.float32)

    features = np.column_stack(
        [
            similarities[:, 0],
            rank_score[:, 0],
            mutual[:, 0],
            similarities[:, 1],
            rank_score[:, 1],
            mutual[:, 1],
            similarities[:, 2],
            rank_score[:, 2],
            mutual[:, 2],
            similarities[:, 3],
            rank_score[:, 3],
            mutual[:, 3],
            view_support,
            mutual_support,
            similarity_mean,
            similarity_min,
            similarity_std,
            rank_mean,
            same_assay,
            candidate_source_density,
            candidate_target_density,
            density_difference,
        ]
    ).astype(np.float32)
    if features.shape[1] != len(FEATURE_NAMES):
        raise AssertionError("Feature-name mismatch")
    view_kernels = np.exp(
        -np.maximum(0.0, 1.0 - similarities) / view_taus.reshape(1, -1)
    ).astype(np.float32)
    base_kernel = view_kernels[:, 0]
    equal_view_score = view_kernels.mean(axis=1).astype(np.float32)
    return CandidateSet(
        replicate=replicate,
        source_ids=source_ids,
        target_ids=target_ids,
        source_assay=source_assay,
        target_assay=target_assay,
        row=row,
        col=col,
        features=features,
        base_kernel=base_kernel,
        equal_view_score=equal_view_score,
        view_taus=view_taus,
    )


def save_candidates(path: Path, candidates: CandidateSet) -> None:
    np.savez_compressed(
        path,
        replicate=np.asarray(candidates.replicate),
        source_ids=candidates.source_ids,
        target_ids=candidates.target_ids,
        source_assay=candidates.source_assay,
        target_assay=candidates.target_assay,
        row=candidates.row,
        col=candidates.col,
        features=candidates.features,
        feature_names=np.asarray(FEATURE_NAMES),
        base_kernel=candidates.base_kernel,
        equal_view_score=candidates.equal_view_score,
        view_taus=candidates.view_taus,
    )


def load_endpoint_partition(path: Path, replicate: str, minimum_density: float) -> pd.DataFrame:
    table = pd.read_csv(
        path,
        usecols=[
            "clone_id",
            "cell.bc",
            "edge.den",
            "day",
            "assay",
            "cell_type",
            "most_dominant_fate",
        ],
    )
    table = table[
        table["clone_id"].astype(str).str.startswith(f"{replicate}_")
        & (pd.to_numeric(table["edge.den"], errors="coerce") >= minimum_density)
        & table["day"].isin(["D12", "D21"])
    ].copy()
    if table["cell.bc"].duplicated().any():
        raise ValueError(f"Duplicate high-confidence endpoint cell identifiers in {replicate}")
    table["clone_id"] = table["clone_id"].astype(str)
    table["cell.bc"] = table["cell.bc"].astype(str)
    table["cell_type"] = table["cell_type"].astype(str)
    return table


def load_test_fate_annotations(path: Path, replicate: str) -> dict[str, str]:
    latent_object = ad.read_h5ad(path, backed="r")
    cell_ids = latent_object.obs_names.to_numpy(dtype="U")
    replicate_labels = replicate_from_ids(cell_ids)
    state = latent_object.obs["state_info"].astype(str).to_numpy(dtype="U16")
    latent_object.file.close()
    mask = replicate_labels == replicate
    return {
        str(cell_id): str(label)
        for cell_id, label in zip(cell_ids[mask], state[mask], strict=True)
        if label in FATE_LABELS
    }


def endpoint_arrays(
    candidates: CandidateSet,
    endpoint: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, set[str]]:
    mapping = endpoint.set_index("cell.bc")["clone_id"].to_dict()
    source_clone = np.asarray([mapping.get(cell_id, "") for cell_id in candidates.source_ids], dtype="U32")
    target_clone = np.asarray([mapping.get(cell_id, "") for cell_id in candidates.target_ids], dtype="U32")
    target_clones = set(endpoint.loc[endpoint["day"] == "D21", "clone_id"].astype(str))
    return source_clone, target_clone, target_clones


def known_training_rows(
    candidates: CandidateSet,
    endpoint: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    source_clone, target_clone, target_clones = endpoint_arrays(candidates, endpoint)
    eligible_source = np.asarray(
        [(clone != "") and (clone in target_clones) for clone in source_clone],
        dtype=bool,
    )
    mask = eligible_source[candidates.row] & (target_clone[candidates.col] != "")
    selected = np.flatnonzero(mask)
    row_clones = source_clone[candidates.row[selected]]
    y = (row_clones == target_clone[candidates.col[selected]]).astype(np.int8)
    weights = clone_balanced_weights(row_clones, y)
    return selected, y, row_clones, weights


def clone_balanced_weights(clones: np.ndarray, y: np.ndarray) -> np.ndarray:
    weights = np.zeros(len(y), dtype=np.float64)
    unique_clones = np.unique(clones)
    for clone in unique_clones:
        local = np.flatnonzero(clones == clone)
        positive = local[y[local] == 1]
        negative = local[y[local] == 0]
        if len(positive) and len(negative):
            weights[positive] = 0.5 / len(positive)
            weights[negative] = 0.5 / len(negative)
        elif len(positive):
            weights[positive] = 1.0 / len(positive)
        elif len(negative):
            weights[negative] = 1.0 / len(negative)
    weights /= max(float(weights.mean()), 1e-12)
    return weights


def fit_reliability(x: np.ndarray, y: np.ndarray, weights: np.ndarray, seed: int) -> ReliabilityModel:
    if np.unique(y).size != 2:
        raise ValueError("Reliability fitting requires both edge classes")
    scaler = StandardScaler()
    scaler.fit(x, sample_weight=weights)
    transformed = scaler.transform(x)
    classifier = LogisticRegression(
        C=1.0,
        penalty="l2",
        solver="lbfgs",
        max_iter=1000,
        random_state=seed,
    )
    classifier.fit(transformed, y, sample_weight=weights)
    return ReliabilityModel(scaler=scaler, classifier=classifier)


def fit_platt(scores: np.ndarray, y: np.ndarray, weights: np.ndarray, seed: int) -> LogisticRegression:
    calibrator = LogisticRegression(
        C=1.0,
        penalty="l2",
        solver="lbfgs",
        max_iter=1000,
        random_state=seed,
    )
    calibrator.fit(scores.reshape(-1, 1), y, sample_weight=weights)
    return calibrator


def calibrated_probability(calibrator: LogisticRegression, scores: np.ndarray) -> np.ndarray:
    return calibrator.predict_proba(scores.reshape(-1, 1))[:, 1]


def ranking_metrics(
    y: np.ndarray,
    score: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float]:
    if np.unique(y).size != 2:
        return math.nan, math.nan
    return (
        float(roc_auc_score(y, score, sample_weight=weights)),
        float(average_precision_score(y, score, sample_weight=weights)),
    )


def train_and_score(
    train: CandidateSet,
    test: CandidateSet,
    endpoint: pd.DataFrame,
    *,
    folds: int,
    bootstrap_models: int,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    selected, y, row_clones, weights = known_training_rows(train, endpoint)
    x = train.features[selected]
    clone_folds = np.asarray([stable_fold(clone, folds) for clone in row_clones], dtype=np.int8)
    oof = np.full(len(y), np.nan, dtype=np.float64)
    fold_rows: list[dict[str, Any]] = []
    observed_folds = np.unique(clone_folds)
    if len(observed_folds) < 2:
        raise ValueError("At least two nonempty clone folds are required")
    for fold in observed_folds:
        validation = clone_folds == fold
        fitting = ~validation
        model = fit_reliability(x[fitting], y[fitting], weights[fitting], seed + int(fold))
        oof[validation] = model.decision_function(x[validation])
        fold_rows.append(
            {
                "fold": fold,
                "training_clones": int(np.unique(row_clones[fitting]).size),
                "validation_clones": int(np.unique(row_clones[validation]).size),
                "validation_edges": int(validation.sum()),
                "validation_positives": int(y[validation].sum()),
            }
        )
    if not np.isfinite(oof).all():
        raise AssertionError("Incomplete out-of-fold reliability scores")
    calibrator = fit_platt(oof, y, weights, seed)
    full_model = fit_reliability(x, y, weights, seed)
    direct_score = calibrated_probability(calibrator, full_model.decision_function(test.features))

    rng = np.random.default_rng(seed)
    unique_clones = np.unique(row_clones)
    bootstrap_probability = np.empty((bootstrap_models, len(test.row)), dtype=np.float32)
    for bootstrap_index in range(bootstrap_models):
        sampled = rng.choice(unique_clones, size=len(unique_clones), replace=True)
        values, counts = np.unique(sampled, return_counts=True)
        multiplicity = dict(zip(values.tolist(), counts.tolist(), strict=True))
        bootstrap_weights = weights * np.asarray(
            [multiplicity.get(clone, 0) for clone in row_clones],
            dtype=np.float64,
        )
        fitting = bootstrap_weights > 0
        model = fit_reliability(
            x[fitting],
            y[fitting],
            bootstrap_weights[fitting],
            seed + 1000 + bootstrap_index,
        )
        bootstrap_probability[bootstrap_index] = calibrated_probability(
            calibrator,
            model.decision_function(test.features),
        ).astype(np.float32)
    posterior_mean = bootstrap_probability.mean(axis=0).astype(np.float32)
    posterior_q10 = np.quantile(bootstrap_probability, 0.10, axis=0).astype(np.float32)
    scores = {
        "full_knn": test.base_kernel.astype(np.float32),
        "mnn": (test.base_kernel * (1.0 + test.features[:, 2])).astype(np.float32),
        "equal_view_fusion": test.equal_view_score.astype(np.float32),
        "supervised_direct": direct_score.astype(np.float32),
        "dogma_posterior_mean": (test.base_kernel * posterior_mean).astype(np.float32),
        "dogma_posterior_q10": (test.base_kernel * posterior_q10).astype(np.float32),
    }
    oof_auroc, oof_ap = ranking_metrics(y, oof, weights)
    training_diagnostics = {
        "known_candidate_edges": int(len(y)),
        "positive_candidate_edges": int(y.sum()),
        "eligible_training_clones": int(unique_clones.size),
        "positive_training_clones": int(np.unique(row_clones[y == 1]).size),
        "oof_weighted_auroc": oof_auroc,
        "oof_weighted_average_precision": oof_ap,
        "requested_crossfit_folds": folds,
        "observed_crossfit_folds": int(len(observed_folds)),
        "folds": fold_rows,
        "bootstrap_models": bootstrap_models,
    }
    return scores, training_diagnostics


def select_edges(
    candidates: CandidateSet,
    scores: dict[str, np.ndarray],
    edges_per_source: int,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    boundaries = np.flatnonzero(np.r_[True, np.diff(candidates.row) != 0, True])
    for method, method_score in scores.items():
        chosen: list[np.ndarray] = []
        weights: list[np.ndarray] = []
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
            local = np.arange(start, stop, dtype=np.int64)
            destination = candidates.target_ids[candidates.col[local]]
            order = np.lexsort((destination, -method_score[local]))
            keep = local[order[: min(edges_per_source, len(order))]]
            chosen.append(keep)
            positive_score = np.maximum(method_score[keep].astype(np.float64), 0.0)
            if positive_score.sum() <= 0:
                positive_score = np.ones(len(keep), dtype=np.float64)
            weights.append((positive_score / positive_score.sum()).astype(np.float32))
        selected = np.concatenate(chosen)
        selected_weight = np.concatenate(weights)
        frames.append(
            pd.DataFrame(
                {
                    "method": method,
                    "source_local": candidates.row[selected],
                    "target_local": candidates.col[selected],
                    "source_cell": candidates.source_ids[candidates.row[selected]],
                    "target_cell": candidates.target_ids[candidates.col[selected]],
                    "score": method_score[selected],
                    "weight": selected_weight,
                }
            )
        )
    selected_frame = pd.concat(frames, ignore_index=True)
    expected = len(candidates.source_ids) * edges_per_source
    counts = selected_frame.groupby("method", observed=True).size()
    if not (counts == expected).all():
        raise AssertionError(f"Unequal selected edge budgets: {counts.to_dict()}")
    return selected_frame


def candidate_edge_diagnostics(
    candidates: CandidateSet,
    scores: dict[str, np.ndarray],
    endpoint: pd.DataFrame,
) -> list[dict[str, Any]]:
    selected, y, row_clones, weights = known_training_rows(candidates, endpoint)
    rows: list[dict[str, Any]] = []
    for method, score in scores.items():
        auroc, average_precision = ranking_metrics(y, score[selected], weights)
        rows.append(
            {
                "method": method,
                "known_edges": int(len(y)),
                "positive_edges": int(y.sum()),
                "eligible_clones": int(np.unique(row_clones).size),
                "weighted_auroc": auroc,
                "weighted_average_precision": average_precision,
            }
        )
    return rows


def evaluate_selections(
    candidates: CandidateSet,
    selections: pd.DataFrame,
    endpoint: pd.DataFrame,
    target_fate: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    source_clone, target_clone, target_clones = endpoint_arrays(candidates, endpoint)
    eligible_source = np.asarray(
        [(clone != "") and (clone in target_clones) for clone in source_clone],
        dtype=bool,
    )
    actual_fate_distribution = (
        endpoint[(endpoint["day"] == "D21") & endpoint["cell_type"].isin(FATE_LABELS)]
        .groupby("clone_id", observed=True)["cell_type"]
        .value_counts(normalize=True)
        .unstack(fill_value=0.0)
        .reindex(columns=FATE_LABELS, fill_value=0.0)
    )

    selected = selections.copy()
    selected["source_clone"] = source_clone[selected["source_local"].to_numpy(dtype=np.int32)]
    selected["target_clone"] = target_clone[selected["target_local"].to_numpy(dtype=np.int32)]
    selected["eligible_source"] = eligible_source[selected["source_local"].to_numpy(dtype=np.int32)]
    selected = selected[selected["eligible_source"]].copy()
    selected["target_known"] = selected["target_clone"] != ""
    selected["same_clone"] = selected["target_known"] & (
        selected["source_clone"] == selected["target_clone"]
    )
    selected["same_mass"] = selected["weight"] * selected["same_clone"].astype(float)
    selected["known_mass"] = selected["weight"] * selected["target_known"].astype(float)
    selected["target_fate"] = selected["target_cell"].map(target_fate).fillna("")

    cell_level = (
        selected.groupby(["method", "source_cell", "source_clone"], observed=True)
        .agg(
            lower_same_clone_mass=("same_mass", "sum"),
            known_target_mass=("known_mass", "sum"),
            any_known_descendant=("same_clone", "max"),
        )
        .reset_index()
    )
    cell_level["known_conditional_precision"] = np.where(
        cell_level["known_target_mass"] > 0,
        cell_level["lower_same_clone_mass"] / cell_level["known_target_mass"],
        np.nan,
    )
    per_clone = (
        cell_level.groupby(["method", "source_clone"], observed=True)
        .agg(
            source_cells=("source_cell", "nunique"),
            lower_same_clone_mass=("lower_same_clone_mass", "mean"),
            known_target_mass=("known_target_mass", "mean"),
            any_known_descendant=("any_known_descendant", "mean"),
            known_conditional_precision=("known_conditional_precision", "mean"),
        )
        .reset_index()
    )

    fate_rows: list[dict[str, Any]] = []
    for (method, source_clone_value), group in selected.groupby(
        ["method", "source_clone"], observed=True
    ):
        if source_clone_value not in actual_fate_distribution.index:
            continue
        source_cells = group["source_cell"].unique()
        per_cell_predictions: list[np.ndarray] = []
        for source_cell in source_cells:
            local = group[group["source_cell"] == source_cell]
            probability = np.asarray(
                [
                    float(local.loc[local["target_fate"] == fate, "weight"].sum())
                    for fate in FATE_LABELS
                ],
                dtype=float,
            )
            missing = max(0.0, 1.0 - float(probability.sum()))
            probability += missing / len(FATE_LABELS)
            probability /= max(float(probability.sum()), 1e-12)
            per_cell_predictions.append(probability)
        predicted = np.mean(per_cell_predictions, axis=0)
        actual = actual_fate_distribution.loc[source_clone_value, list(FATE_LABELS)].to_numpy(dtype=float)
        actual /= max(float(actual.sum()), 1e-12)
        fate_rows.append(
            {
                "method": method,
                "source_clone": source_clone_value,
                "dominant_fate_correct": float(np.argmax(predicted) == np.argmax(actual)),
                "fate_brier": float(np.mean((predicted - actual) ** 2)),
                **{f"predicted_{fate}": predicted[index] for index, fate in enumerate(FATE_LABELS)},
                **{f"actual_{fate}": actual[index] for index, fate in enumerate(FATE_LABELS)},
            }
        )
    fate_frame = pd.DataFrame(fate_rows)
    per_clone = per_clone.merge(
        fate_frame[["method", "source_clone", "dominant_fate_correct", "fate_brier"]],
        on=["method", "source_clone"],
        how="left",
        validate="one_to_one",
    )
    per_clone["source_replicate"] = candidates.replicate
    return per_clone, fate_frame


def summarize_per_clone(per_clone: pd.DataFrame, test_replicate: str) -> pd.DataFrame:
    return (
        per_clone.groupby("method", observed=True)
        .agg(
            test_clones=("source_clone", "nunique"),
            source_cells=("source_cells", "sum"),
            lower_same_clone_mass=("lower_same_clone_mass", "mean"),
            known_target_mass=("known_target_mass", "mean"),
            any_known_descendant=("any_known_descendant", "mean"),
            known_conditional_precision=("known_conditional_precision", "mean"),
            dominant_fate_accuracy=("dominant_fate_correct", "mean"),
            fate_brier=("fate_brier", "mean"),
        )
        .reset_index()
        .assign(test_replicate=test_replicate)
    )


def paired_clone_bootstrap(
    per_clone: pd.DataFrame,
    *,
    reference: str,
    comparator: str,
    metric: str,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    pivot = per_clone.pivot(index="source_clone", columns="method", values=metric)
    pivot = pivot[[reference, comparator]].dropna()
    delta = pivot[reference].to_numpy(dtype=float) - pivot[comparator].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    bootstrap = rng.choice(delta, size=(replicates, len(delta)), replace=True).mean(axis=1)
    return {
        "reference": reference,
        "comparator": comparator,
        "metric": metric,
        "clones": int(len(delta)),
        "mean_delta": float(delta.mean()),
        "median_delta": float(np.median(delta)),
        "ci95_low": float(np.quantile(bootstrap, 0.025)),
        "ci95_high": float(np.quantile(bootstrap, 0.975)),
    }


def dataframe_markdown(frame: pd.DataFrame) -> str:
    def format_value(value: Any) -> str:
        if pd.isna(value):
            return "NA"
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.6f}"
        return str(value).replace("|", "\\|")

    header = "| " + " | ".join(str(column) for column in frame.columns) + " |"
    separator = "| " + " | ".join("---" for _ in frame.columns) + " |"
    rows = [
        "| " + " | ".join(format_value(value) for value in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])


def render_report(
    manifest: dict[str, Any],
    metrics: pd.DataFrame,
    deltas: pd.DataFrame,
    gates: dict[str, Any],
) -> str:
    lines = [
        "# CellTag-multi D12->D21 clone transport pilot",
        "",
        "## 结论",
        "",
        f"- Frozen pilot success: **{gates['full_pilot_success']}**.",
        f"- DOGMA-vs-MNN gate: **{gates['mnn_increment']}**.",
        f"- DOGMA-vs-supervised-direct framework gate: **{gates['framework_increment']}**.",
        f"- Fate-consistency gate: **{gates['fate_consistency']}**.",
        "",
        "只有 framework gate 通过，才能把增量归因给 DOGMA，而不是共同的 CCA 表征、候选边或训练 replicate 的谱系监督。",
        "",
        "## Frozen design",
        "",
        f"- Protocol SHA256: `{manifest['protocol_sha256']}`.",
        "- Public Figshare subset: D12 and D21 only; the public object has no D3 cells.",
        "- Outer directions: r1 training -> r2 test and r2 training -> r1 test.",
        "- Every method uses the identical candidate union and five selected edges per source cell.",
        "- Test clone/fate endpoints were opened only after test scores and selections were persisted and hashed.",
        "- Unknown target CellTags stay in ranking and are not treated as observed negatives.",
        "",
        "## Method metrics",
        "",
        dataframe_markdown(metrics),
        "",
        "## Paired clone-bootstrap deltas",
        "",
        dataframe_markdown(deltas),
        "",
        "## Claim boundary",
        "",
        "This is direct held-out clonal validation of D12-to-D21 ranking in two CellTag populations, conditional on an author-generated joint CCA latent. It is not D3 fate prediction, raw RNA/ATAC integration, single-cell ancestry, causal Zfp281 evidence, or population-level biological replication.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    verified = verify_protocol(args)
    protocol = verified["protocol"]
    candidate_k = int(protocol["support"]["candidate_k_per_view"])
    edges_per_source = int(protocol["support"]["selected_edges_per_source"])
    folds = 5
    bootstrap_models = 24
    clone_bootstrap_replicates = int(protocol["inference"]["clone_bootstrap_replicates"])
    seed = int(protocol["inference"]["seed"])
    if args.smoke_max_source_cells > 0:
        bootstrap_models = min(4, bootstrap_models)
        clone_bootstrap_replicates = min(200, clone_bootstrap_replicates)

    # Phase 1: only explicitly allowed fields are copied from the public object.
    latent_object = ad.read_h5ad(args.input_h5ad, backed="r")
    cell_ids = latent_object.obs_names.to_numpy(dtype="U")
    day = latent_object.obs["day"].astype(str).to_numpy(dtype="U3")
    assay = latent_object.obs["assay"].astype(str).to_numpy(dtype="U4")
    latent = np.asarray(latent_object.obsm["X_ccal2"], dtype=np.float32)
    latent_object.file.close()
    if latent.shape[1] != 30:
        raise ValueError(f"Expected 30-dimensional X_ccal2, found {latent.shape}")

    support_manifest: dict[str, Any] = {}
    candidate_sets: dict[str, CandidateSet] = {}
    with config_context(working_memory=2048):
        for replicate in ("r1", "r2"):
            candidates = build_candidates(
                replicate=replicate,
                cell_ids=cell_ids,
                day=day,
                assay=assay,
                latent=latent,
                candidate_k=candidate_k,
                n_jobs=args.n_jobs,
                smoke_max_source_cells=args.smoke_max_source_cells,
            )
            support_path = args.output_dir / f"support_{replicate}.npz"
            save_candidates(support_path, candidates)
            support_manifest[replicate] = {
                "path": str(support_path),
                "sha256": sha256_file(support_path),
                "source_cells": len(candidates.source_ids),
                "target_cells": len(candidates.target_ids),
                "candidate_edges": len(candidates.row),
                "view_taus": candidates.view_taus,
            }
            candidate_sets[replicate] = candidates
    support_manifest_path = args.output_dir / "support_manifest.json"
    write_json(
        support_manifest_path,
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "endpoint_loaded": False,
            "allowed_fields": ["cell identifier", "day", "assay", "obsm/X_ccal2"],
            "replicates": support_manifest,
        },
    )
    support_manifest_hash = sha256_file(support_manifest_path)

    all_metrics: list[pd.DataFrame] = []
    all_per_clone: list[pd.DataFrame] = []
    all_fate: list[pd.DataFrame] = []
    all_deltas: list[dict[str, Any]] = []
    all_edge_diagnostics: list[dict[str, Any]] = []
    all_training_diagnostics: dict[str, Any] = {}
    score_hashes: dict[str, Any] = {}
    endpoint_phase_audit: list[dict[str, Any]] = []
    directions = (("r1", "r2"), ("r2", "r1"))
    for direction_index, (train_replicate, test_replicate) in enumerate(directions):
        train_candidates = candidate_sets[train_replicate]
        test_candidates = candidate_sets[test_replicate]

        # Phase 2: only the training replicate endpoint is opened.
        train_endpoint = load_endpoint_partition(args.clone_table, train_replicate, 0.8)
        scores, training_diagnostics = train_and_score(
            train_candidates,
            test_candidates,
            train_endpoint,
            folds=folds,
            bootstrap_models=bootstrap_models,
            seed=seed + direction_index * 10000,
        )
        all_training_diagnostics[f"{train_replicate}_to_{test_replicate}"] = training_diagnostics
        selections = select_edges(test_candidates, scores, edges_per_source)
        score_path = args.output_dir / f"scores_{train_replicate}_to_{test_replicate}.npz"
        np.savez_compressed(score_path, **scores)
        selection_path = args.output_dir / f"selected_{train_replicate}_to_{test_replicate}.parquet"
        selections.to_parquet(selection_path, index=False)
        score_hashes[f"{train_replicate}_to_{test_replicate}"] = {
            "scores_path": str(score_path),
            "scores_sha256": sha256_file(score_path),
            "selection_path": str(selection_path),
            "selection_sha256": sha256_file(selection_path),
            "test_endpoint_loaded_at_hash": False,
        }

        # Phase 3: test clone and fate endpoints are opened only after hashes exist.
        test_fate = load_test_fate_annotations(args.input_h5ad, test_replicate)
        test_endpoint = load_endpoint_partition(args.clone_table, test_replicate, 0.8)
        per_clone, fate = evaluate_selections(
            test_candidates,
            selections,
            test_endpoint,
            test_fate,
        )
        metrics = summarize_per_clone(per_clone, test_replicate)
        metrics.insert(0, "train_replicate", train_replicate)
        all_metrics.append(metrics)
        per_clone.insert(0, "train_replicate", train_replicate)
        all_per_clone.append(per_clone)
        fate.insert(0, "train_replicate", train_replicate)
        fate["test_replicate"] = test_replicate
        all_fate.append(fate)
        for comparator in ("mnn", "supervised_direct"):
            delta = paired_clone_bootstrap(
                per_clone,
                reference="dogma_posterior_q10",
                comparator=comparator,
                metric="lower_same_clone_mass",
                replicates=clone_bootstrap_replicates,
                seed=seed + direction_index * 100 + len(all_deltas),
            )
            delta.update(
                {
                    "train_replicate": train_replicate,
                    "test_replicate": test_replicate,
                }
            )
            all_deltas.append(delta)
        diagnostic_rows = candidate_edge_diagnostics(test_candidates, scores, test_endpoint)
        for row in diagnostic_rows:
            row.update(
                {
                    "train_replicate": train_replicate,
                    "test_replicate": test_replicate,
                }
            )
        all_edge_diagnostics.extend(diagnostic_rows)
        endpoint_phase_audit.append(
            {
                "train_replicate": train_replicate,
                "test_replicate": test_replicate,
                "support_manifest_sha256": support_manifest_hash,
                "score_sha256": score_hashes[f"{train_replicate}_to_{test_replicate}"]["scores_sha256"],
                "selection_sha256": score_hashes[f"{train_replicate}_to_{test_replicate}"]["selection_sha256"],
                "test_endpoint_loaded_after_score_hashes": True,
                "training_test_clone_overlap": int(
                    len(set(train_endpoint["clone_id"]) & set(test_endpoint["clone_id"]))
                ),
            }
        )

    metric_frame = pd.concat(all_metrics, ignore_index=True)
    per_clone_frame = pd.concat(all_per_clone, ignore_index=True)
    fate_frame = pd.concat(all_fate, ignore_index=True)
    delta_frame = pd.DataFrame(all_deltas)
    edge_diagnostic_frame = pd.DataFrame(all_edge_diagnostics)

    metric_frame.to_csv(args.output_dir / "method_metrics.csv", index=False)
    per_clone_frame.to_parquet(args.output_dir / "per_clone_metrics.parquet", index=False)
    fate_frame.to_parquet(args.output_dir / "per_clone_fate_predictions.parquet", index=False)
    delta_frame.to_csv(args.output_dir / "paired_clone_bootstrap_deltas.csv", index=False)
    edge_diagnostic_frame.to_csv(args.output_dir / "known_edge_diagnostics.csv", index=False)
    write_json(args.output_dir / "training_diagnostics.json", all_training_diagnostics)

    mnn_rows = delta_frame[delta_frame["comparator"] == "mnn"]
    supervised_rows = delta_frame[delta_frame["comparator"] == "supervised_direct"]
    mnn_increment = bool((mnn_rows["mean_delta"] > 0).all() and (mnn_rows["ci95_low"] > 0).all())
    framework_increment = bool(
        (supervised_rows["mean_delta"] > 0).all() and (supervised_rows["ci95_low"] > 0).all()
    )
    fate_consistency = True
    for test_replicate, group in metric_frame.groupby("test_replicate", observed=True):
        q10 = group[group["method"] == "dogma_posterior_q10"].iloc[0]
        comparators = group[group["method"] != "dogma_posterior_q10"]
        best_accuracy = float(comparators["dominant_fate_accuracy"].max())
        best_brier = float(comparators["fate_brier"].min())
        fate_consistency &= bool(
            float(q10["dominant_fate_accuracy"]) >= best_accuracy - 1e-12
            and float(q10["fate_brier"]) <= best_brier + 1e-12
        )
    gates = {
        "mnn_increment": mnn_increment,
        "framework_increment": framework_increment,
        "fate_consistency": fate_consistency,
        "full_pilot_success": bool(mnn_increment and framework_increment and fate_consistency),
    }
    manifest = {
        **{key: value for key, value in verified.items() if key != "protocol"},
        "protocol_id": protocol["protocol_id"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "smoke_max_source_cells": args.smoke_max_source_cells,
        "is_frozen_full_run": args.smoke_max_source_cells == 0,
        "support_manifest_path": str(support_manifest_path),
        "support_manifest_sha256": support_manifest_hash,
        "support": support_manifest,
        "score_hashes": score_hashes,
        "endpoint_phase_audit": endpoint_phase_audit,
        "gates": gates,
    }
    write_json(args.output_dir / "manifest.json", manifest)
    report = render_report(manifest, metric_frame, delta_frame, gates)
    (args.output_dir / "REPORT_CN.md").write_text(report, encoding="utf-8")
    print(json.dumps(json_ready({"gates": gates, "output_dir": args.output_dir}), indent=2))


if __name__ == "__main__":
    main()
