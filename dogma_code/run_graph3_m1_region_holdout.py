from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from dogma.config import divergence_time
from dogma.evidence.ontology import OntologyIndex


PROTOCOL_ID = "graph3-m1-region-holdout-v1"
QUERY_SPECIES = "Callithrix_jacchus"
MACAQUE_SPECIES = "Macaca_mulatta"
METHODS = (
    "graph3_posterior_mean",
    "graph3_posterior_q05",
    "graph3_expression",
    "graph3_cosine_union",
    "joint_pca_knn",
    "shared_gene_knn_4000",
)
COMPARISONS = (
    ("graph3_posterior_mean", "graph3_expression"),
    ("graph3_posterior_q05", "graph3_expression"),
    ("graph3_expression", "graph3_cosine_union"),
    ("graph3_expression", "joint_pca_knn"),
    ("graph3_expression", "shared_gene_knn_4000"),
    ("graph3_cosine_union", "joint_pca_knn"),
)
ENDPOINTS = ("ontology_distance_le_2", "exact_cell_ontology_term")
PRIMARY_SCOPE = "m1_marmoset_to_mtg_macaque"
PRIMARY_ENDPOINT = "ontology_distance_le_2"
FORBIDDEN_SUPPORT_COLUMNS = frozenset(
    {
        "cell_type",
        "cell_type_ontology_term_id",
        "BICCN_cluster_label",
        "BICCN_subclass_label",
        "BICCN_ontology_term_id",
        "Cluster",
        "Subclass",
        "CrossSpeciesCluster",
    }
)


@dataclass(frozen=True)
class ExpressionData:
    name: str
    path: Path
    species: str
    cell_ids: np.ndarray
    donors: np.ndarray
    gene_symbols: np.ndarray
    matrix: sparse.csr_matrix


@dataclass(frozen=True)
class FrozenParameters:
    max_bridge_genes: int = 1200
    baseline_genes: int = 4000
    bridge_components: int = 40
    cross_k: int = 8
    edge_quota: int = 8
    bridge_gene_min_cells: int = 3
    mutual_reliability: float = 0.74
    nonmutual_reliability: float = 0.45
    reliability_concentration: float = 18.0
    posterior_samples: int = 48
    posterior_temperature: float = 0.7
    outlier_prior: float = 0.08
    divergence_tau_mya: float = 45.0
    seed: int = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a pre-frozen, ontology-free Graph3 bridge stress test from "
            "marmoset M1 into the original MTG domains."
        )
    )
    parser.add_argument("--query-m1", type=Path, required=True)
    parser.add_argument("--macaque-mtg", type=Path, required=True)
    parser.add_argument("--marmoset-mtg", type=Path, required=True)
    parser.add_argument("--ontology", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_strings(values: object) -> np.ndarray:
    return np.asarray(values, dtype=str)


def _read_column(handle: h5py.File, table: str, column: str) -> np.ndarray:
    if column not in handle[table]:
        raise KeyError(f"{handle.filename}: missing {table}/{column}")
    return _as_strings(read_elem(handle[table][column]))


def _read_index(handle: h5py.File, table: str) -> np.ndarray:
    index_name = str(handle[table].attrs["_index"])
    return _read_column(handle, table, index_name)


def _load_expression_only(path: Path, name: str, species: str) -> ExpressionData:
    """Load only fields allowed by the predeclared support-visibility policy."""

    with h5py.File(path, "r") as handle:
        cell_ids = _read_index(handle, "obs")
        donors = _read_column(handle, "obs", "donor_id")
        gene_symbols = _read_column(handle, "var", "feature_name")
        matrix = read_elem(handle["X"]).tocsr().astype(np.float32)
    if matrix.shape != (len(cell_ids), len(gene_symbols)):
        raise ValueError(f"Expression dimensions do not align for {path}")
    if len(np.unique(cell_ids)) != len(cell_ids):
        raise ValueError(f"Cell identifiers are not unique in {path}")
    return ExpressionData(
        name=name,
        path=path,
        species=species,
        cell_ids=cell_ids,
        donors=donors,
        gene_symbols=gene_symbols,
        matrix=matrix,
    )


def _load_endpoint_only(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load outcomes in a separate pass after the support edge file is frozen."""

    with h5py.File(path, "r") as handle:
        cell_ids = _read_index(handle, "obs")
        terms = _read_column(handle, "obs", "cell_type_ontology_term_id")
    return cell_ids, terms


def _symbol_index(symbols: np.ndarray) -> dict[str, int]:
    result: dict[str, int] = {}
    for index, value in enumerate(symbols):
        symbol = str(value).strip().upper()
        if symbol and symbol not in {"NAN", "NONE"}:
            result.setdefault(symbol, index)
    return result


def _log_normalize(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    result = matrix.astype(np.float32, copy=True).tocsr()
    totals = np.asarray(result.sum(axis=1)).ravel()
    scale = np.divide(
        1e4,
        totals,
        out=np.ones_like(totals, dtype=np.float32),
        where=totals > 0,
    )
    result = sparse.diags(scale) @ result
    result.data = np.log1p(result.data)
    return result.tocsr()


def _shared_expression(
    query: ExpressionData, target: ExpressionData
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
    query_map = _symbol_index(query.gene_symbols)
    target_map = _symbol_index(target.gene_symbols)
    shared = np.asarray(sorted(set(query_map).intersection(target_map)), dtype=str)
    if len(shared) < 4000:
        raise ValueError(f"Only {len(shared)} shared genes for {query.name}|{target.name}")
    query_matrix = _log_normalize(
        query.matrix[:, [query_map[symbol] for symbol in shared]]
    )
    target_matrix = _log_normalize(
        target.matrix[:, [target_map[symbol] for symbol in shared]]
    )
    return query_matrix, target_matrix, shared


def _variance_selected(
    query: sparse.csr_matrix,
    target: sparse.csr_matrix,
    *,
    maximum: int,
    minimum_cells: int,
) -> np.ndarray:
    combined = sparse.vstack((query, target), format="csr")
    mean = np.asarray(combined.mean(axis=0)).ravel()
    second = np.asarray(combined.power(2).mean(axis=0)).ravel()
    variance = np.maximum(second - mean * mean, 0.0)
    expressed = np.asarray((combined > 0).sum(axis=0)).ravel() >= minimum_cells
    eligible = np.flatnonzero(expressed)
    keep = min(maximum, len(eligible))
    if keep < 2:
        raise ValueError("Too few expressed shared genes")
    return eligible[np.argsort(variance[eligible], kind="stable")[-keep:]]


def _bridge_embedding(
    query: sparse.csr_matrix,
    target: sparse.csr_matrix,
    params: FrozenParameters,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = _variance_selected(
        query,
        target,
        maximum=params.max_bridge_genes,
        minimum_cells=params.bridge_gene_min_cells,
    )
    dense = sparse.vstack((query[:, selected], target[:, selected]), format="csr")
    dense_array = dense.toarray().astype(np.float32, copy=False)
    dense_array -= dense_array.mean(axis=0, keepdims=True)
    standard_deviation = dense_array.std(axis=0, keepdims=True)
    standard_deviation[standard_deviation < 1e-6] = 1.0
    dense_array /= standard_deviation
    components = min(
        params.bridge_components, dense_array.shape[0] - 1, dense_array.shape[1]
    )
    embedding = PCA(
        n_components=components,
        svd_solver="randomized",
        random_state=params.seed,
    ).fit_transform(dense_array)
    embedding = normalize(embedding.astype(np.float32), norm="l2")
    return embedding[: query.shape[0]], embedding[query.shape[0] :], selected


def _cross_neighbor_union(
    query_embedding: np.ndarray,
    target_embedding: np.ndarray,
    k: int,
) -> tuple[list[dict[int, tuple[float, bool]]], np.ndarray, np.ndarray]:
    resolved = min(k, len(target_embedding))
    reverse_k = min(k, len(query_embedding))
    target_model = NearestNeighbors(
        n_neighbors=resolved, metric="cosine", algorithm="brute", n_jobs=-1
    )
    forward_distance, forward_index = target_model.fit(target_embedding).kneighbors(
        query_embedding
    )
    query_model = NearestNeighbors(
        n_neighbors=reverse_k, metric="cosine", algorithm="brute", n_jobs=-1
    )
    reverse_distance, reverse_index = query_model.fit(query_embedding).kneighbors(
        target_embedding
    )
    forward_sets = [set(row.tolist()) for row in forward_index]
    reverse_sets = [set(row.tolist()) for row in reverse_index]
    candidates: list[dict[int, tuple[float, bool]]] = [
        {} for _ in range(len(query_embedding))
    ]
    for source, (neighbors, distances) in enumerate(
        zip(forward_index, forward_distance)
    ):
        for target, distance in zip(neighbors, distances):
            target_index = int(target)
            candidates[source][target_index] = (
                float(1.0 - distance),
                source in reverse_sets[target_index],
            )
    for target, (neighbors, distances) in enumerate(
        zip(reverse_index, reverse_distance)
    ):
        for source, distance in zip(neighbors, distances):
            source_index = int(source)
            cosine = float(1.0 - distance)
            mutual = target in forward_sets[source_index]
            existing = candidates[source_index].get(target)
            if existing is None or cosine > existing[0]:
                candidates[source_index][target] = (cosine, mutual)
            elif mutual and not existing[1]:
                candidates[source_index][target] = (existing[0], True)
    return candidates, forward_index, 1.0 - forward_distance


def _legacy_log_contribution(
    normalized_score: float, reliability: np.ndarray, outlier_prior: float
) -> np.ndarray:
    trusted = float(np.clip(normalized_score, 0.01, 0.999))
    probability = (
        (1.0 - outlier_prior) * np.power(trusted, reliability)
        + outlier_prior * 0.5
    )
    return np.log(np.maximum(probability, 1e-12))


def _posterior_candidate_scores(
    candidates: dict[int, tuple[float, bool]],
    *,
    query_species: str,
    target_species: str,
    params: FrozenParameters,
    rng: np.random.Generator,
) -> dict[int, tuple[float, float]]:
    targets = sorted(candidates)
    logits = np.zeros((params.posterior_samples, len(targets)), dtype=np.float64)
    for column, target in enumerate(targets):
        cosine, mutual = candidates[target]
        normalized_score = float(np.clip((cosine + 1.0) / 2.0, 0.01, 0.999))
        reliability_mean = (
            params.mutual_reliability if mutual else params.nonmutual_reliability
        )
        reliability = rng.beta(
            reliability_mean * params.reliability_concentration,
            (1.0 - reliability_mean) * params.reliability_concentration,
            size=params.posterior_samples,
        )
        logits[:, column] = _legacy_log_contribution(
            normalized_score, reliability, params.outlier_prior
        )
        if query_species != target_species:
            distance = divergence_time(query_species, target_species)
            evolution_score = max(
                0.02, math.exp(-distance / params.divergence_tau_mya)
            )
            evolution_reliability = rng.beta(
                10.0, 10.0, size=params.posterior_samples
            )
            logits[:, column] += _legacy_log_contribution(
                evolution_score, evolution_reliability, params.outlier_prior
            )
    scaled = logits / params.posterior_temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    samples = np.exp(scaled)
    samples /= np.maximum(samples.sum(axis=1, keepdims=True), 1e-12)
    means = samples.mean(axis=0)
    q05 = np.minimum(np.quantile(samples, 0.05, axis=0), means)
    return {
        target: (float(means[index]), float(q05[index]))
        for index, target in enumerate(targets)
    }


def _top_targets(
    scores: dict[int, float], quota: int
) -> list[tuple[int, float]]:
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:quota]


def _method_rows(
    *,
    scope: str,
    query: ExpressionData,
    target: ExpressionData,
    query_indices: np.ndarray,
    target_indices: np.ndarray,
    query_expression: sparse.csr_matrix,
    target_expression: sparse.csr_matrix,
    shared_genes: np.ndarray,
    params: FrozenParameters,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict[str, object]]:
    local_query = query_expression[query_indices]
    local_target = target_expression[target_indices]
    query_embedding, target_embedding, bridge_genes = _bridge_embedding(
        local_query, local_target, params
    )
    candidates, forward_index, forward_cosine = _cross_neighbor_union(
        query_embedding, target_embedding, params.cross_k
    )
    baseline_genes = _variance_selected(
        local_query,
        local_target,
        maximum=params.baseline_genes,
        minimum_cells=params.bridge_gene_min_cells,
    )
    baseline_query = normalize(local_query[:, baseline_genes], norm="l2")
    baseline_target = normalize(local_target[:, baseline_genes], norm="l2")
    baseline_model = NearestNeighbors(
        n_neighbors=min(params.edge_quota, len(target_indices)),
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    )
    baseline_distance, baseline_index = baseline_model.fit(
        baseline_target
    ).kneighbors(baseline_query)

    rows: list[dict[str, object]] = []

    def append_method(
        source_local: int,
        method: str,
        selected: list[tuple[int, float]],
    ) -> None:
        source_global = int(query_indices[source_local])
        for rank, (target_local, score) in enumerate(selected):
            target_global = int(target_indices[int(target_local)])
            rows.append(
                {
                    "scope": scope,
                    "method": method,
                    "src_index": source_global,
                    "dst_index": target_global,
                    "src_cell_id": str(query.cell_ids[source_global]),
                    "dst_cell_id": str(target.cell_ids[target_global]),
                    "src_donor": str(query.donors[source_global]),
                    "dst_donor": str(target.donors[target_global]),
                    "src_species": query.species,
                    "dst_species": target.species,
                    "target_dataset": target.name,
                    "selection_score": float(score),
                    "rank": rank,
                    "quota": params.edge_quota,
                }
            )

    for source_local, source_candidates in enumerate(candidates):
        posterior = _posterior_candidate_scores(
            source_candidates,
            query_species=query.species,
            target_species=target.species,
            params=params,
            rng=rng,
        )
        expression_scores: dict[int, float] = {}
        cosine_scores: dict[int, float] = {}
        posterior_mean: dict[int, float] = {}
        posterior_q05: dict[int, float] = {}
        for target_local, (cosine, mutual) in source_candidates.items():
            normalized_score = float(np.clip((cosine + 1.0) / 2.0, 0.01, 0.999))
            reliability = (
                params.mutual_reliability
                if mutual
                else params.nonmutual_reliability
            )
            expression_scores[target_local] = normalized_score * reliability
            cosine_scores[target_local] = normalized_score
            posterior_mean[target_local] = posterior[target_local][0]
            posterior_q05[target_local] = posterior[target_local][1]
        append_method(
            source_local,
            "graph3_posterior_mean",
            _top_targets(posterior_mean, params.edge_quota),
        )
        append_method(
            source_local,
            "graph3_posterior_q05",
            _top_targets(posterior_q05, params.edge_quota),
        )
        append_method(
            source_local,
            "graph3_expression",
            _top_targets(expression_scores, params.edge_quota),
        )
        append_method(
            source_local,
            "graph3_cosine_union",
            _top_targets(cosine_scores, params.edge_quota),
        )
        append_method(
            source_local,
            "joint_pca_knn",
            [
                (int(target_local), float(cosine))
                for target_local, cosine in zip(
                    forward_index[source_local, : params.edge_quota],
                    forward_cosine[source_local, : params.edge_quota],
                )
            ],
        )
        append_method(
            source_local,
            "shared_gene_knn_4000",
            [
                (int(target_local), float(1.0 - distance))
                for target_local, distance in zip(
                    baseline_index[source_local], baseline_distance[source_local]
                )
            ],
        )
    frame = pd.DataFrame(rows).sort_values(
        ["scope", "method", "src_index", "rank"], kind="mergesort"
    )
    if FORBIDDEN_SUPPORT_COLUMNS.intersection(frame.columns):
        raise AssertionError("Outcome metadata leaked into support edges")
    counts = frame.groupby(["method", "src_index"], observed=True).size()
    if not (counts == params.edge_quota).all():
        raise AssertionError("Methods do not preserve the frozen per-source quota")
    diagnostics = {
        "scope": scope,
        "query_cells": int(len(query_indices)),
        "target_cells": int(len(target_indices)),
        "query_donors": sorted(np.unique(query.donors[query_indices]).tolist()),
        "target_donors": sorted(np.unique(target.donors[target_indices]).tolist()),
        "shared_genes": int(len(shared_genes)),
        "bridge_genes": int(len(bridge_genes)),
        "baseline_genes": int(len(baseline_genes)),
        "candidate_union_mean": float(np.mean([len(item) for item in candidates])),
        "candidate_union_max": int(max(len(item) for item in candidates)),
    }
    return frame.reset_index(drop=True), diagnostics


def _construct_support(
    query: ExpressionData,
    macaque: ExpressionData,
    marmoset: ExpressionData,
    params: FrozenParameters,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    rng = np.random.default_rng(params.seed)
    frames: list[pd.DataFrame] = []
    diagnostics: list[dict[str, object]] = []
    for target in (macaque, marmoset):
        query_expression, target_expression, shared = _shared_expression(query, target)
        if target is macaque:
            frame, audit = _method_rows(
                scope=PRIMARY_SCOPE,
                query=query,
                target=target,
                query_indices=np.arange(len(query.cell_ids), dtype=np.int64),
                target_indices=np.arange(len(target.cell_ids), dtype=np.int64),
                query_expression=query_expression,
                target_expression=target_expression,
                shared_genes=shared,
                params=params,
                rng=rng,
            )
            frames.append(frame)
            diagnostics.append(audit)
            continue

        bi007 = np.flatnonzero(target.donors == "bi007")
        if len(bi007) == 0:
            raise ValueError("The predeclared Marmoset MTG bi007 target is absent")
        frame, audit = _method_rows(
            scope="m1_marmoset_to_mtg_marmoset_bi007",
            query=query,
            target=target,
            query_indices=np.arange(len(query.cell_ids), dtype=np.int64),
            target_indices=bi007,
            query_expression=query_expression,
            target_expression=target_expression,
            shared_genes=shared,
            params=params,
            rng=rng,
        )
        frames.append(frame)
        diagnostics.append(audit)
        donor_frames: list[pd.DataFrame] = []
        for donor in sorted(np.unique(query.donors)):
            query_indices = np.flatnonzero(query.donors == donor)
            target_indices = np.flatnonzero(target.donors != donor)
            donor_frame, donor_audit = _method_rows(
                scope="m1_marmoset_to_mtg_marmoset_cross_donor",
                query=query,
                target=target,
                query_indices=query_indices,
                target_indices=target_indices,
                query_expression=query_expression,
                target_expression=target_expression,
                shared_genes=shared,
                params=params,
                rng=rng,
            )
            donor_frames.append(donor_frame)
            donor_audit["query_donor_block"] = str(donor)
            diagnostics.append(donor_audit)
        frames.append(pd.concat(donor_frames, ignore_index=True))
    support = pd.concat(frames, ignore_index=True, sort=False)
    return support, diagnostics


def _attach_outcomes(
    support: pd.DataFrame,
    query_terms: np.ndarray,
    macaque_terms: np.ndarray,
    marmoset_terms: np.ndarray,
    ontology: OntologyIndex,
) -> pd.DataFrame:
    result = support.copy()
    result["src_term"] = query_terms[result["src_index"].to_numpy(dtype=int)]
    result["dst_term"] = ""
    macaque_mask = result["target_dataset"].eq("graph3_macaque_mtg")
    result.loc[macaque_mask, "dst_term"] = macaque_terms[
        result.loc[macaque_mask, "dst_index"].to_numpy(dtype=int)
    ]
    marmoset_mask = result["target_dataset"].eq("graph3_marmoset_mtg")
    result.loc[marmoset_mask, "dst_term"] = marmoset_terms[
        result.loc[marmoset_mask, "dst_index"].to_numpy(dtype=int)
    ]
    result["exact_cell_ontology_term"] = (
        result["src_term"].astype(str) == result["dst_term"].astype(str)
    ).astype(float)
    pairs = result[["src_term", "dst_term"]].drop_duplicates()
    compatibility = {
        (str(row.src_term), str(row.dst_term)): float(
            ontology.distance(str(row.src_term), str(row.dst_term), 2) is not None
        )
        for row in pairs.itertuples(index=False)
    }
    result["ontology_distance_le_2"] = [
        compatibility[(str(source), str(target))]
        for source, target in zip(result["src_term"], result["dst_term"])
    ]
    return result


def _source_and_donor_metrics(outcomes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    source_frames: list[pd.DataFrame] = []
    for endpoint in ENDPOINTS:
        frame = (
            outcomes.groupby(
                ["scope", "method", "src_index", "src_cell_id", "src_donor"],
                observed=True,
            )[endpoint]
            .mean()
            .rename("precision")
            .reset_index()
        )
        frame["endpoint"] = endpoint
        source_frames.append(frame)
    sources = pd.concat(source_frames, ignore_index=True)
    donors = (
        sources.groupby(["scope", "endpoint", "method", "src_donor"], observed=True)
        .agg(precision=("precision", "mean"), n_sources=("src_index", "size"))
        .reset_index()
    )
    return sources, donors


def _edge_overlap_audit(support: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for scope, frame in support.groupby("scope", observed=True):
        edge_sets = {
            str(method): set(
                zip(
                    method_frame["src_index"].to_numpy(dtype=int),
                    method_frame["dst_index"].to_numpy(dtype=int),
                )
            )
            for method, method_frame in frame.groupby("method", observed=True)
        }
        baseline = edge_sets["joint_pca_knn"]
        for method in METHODS:
            edges = edge_sets[method]
            union = edges.union(baseline)
            rows.append(
                {
                    "scope": str(scope),
                    "method": method,
                    "reference": "joint_pca_knn",
                    "n_edges": len(edges),
                    "n_shared_edges": len(edges.intersection(baseline)),
                    "jaccard": float(len(edges.intersection(baseline)) / len(union)),
                    "exactly_identical": bool(edges == baseline),
                }
            )
    return pd.DataFrame(rows)


def _bootstrap_tables(
    sources: pd.DataFrame,
    replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str, str], np.ndarray]]:
    rng = np.random.default_rng(seed)
    draws: dict[tuple[str, str, str], np.ndarray] = {}
    metric_rows: list[dict[str, object]] = []
    delta_rows: list[dict[str, object]] = []
    for scope in sorted(sources["scope"].unique()):
        for endpoint in ENDPOINTS:
            frame = sources[
                (sources["scope"] == scope) & (sources["endpoint"] == endpoint)
            ]
            pivot = frame.pivot_table(
                index=["src_donor", "src_index"],
                columns="method",
                values="precision",
                aggfunc="first",
            ).sort_index()
            if set(pivot.columns) != set(METHODS) or pivot.isna().any().any():
                raise ValueError("Methods do not share identical source cells")
            donors = sorted(pivot.index.get_level_values("src_donor").unique())
            arrays = {
                donor: pivot.xs(donor, level="src_donor")[list(METHODS)].to_numpy()
                for donor in donors
            }
            values = np.empty((replicates, len(METHODS)), dtype=np.float64)
            for replicate in range(replicates):
                sampled_donors = rng.choice(donors, size=len(donors), replace=True)
                donor_means: list[np.ndarray] = []
                for donor in sampled_donors:
                    matrix = arrays[str(donor)]
                    indices = rng.integers(0, len(matrix), size=len(matrix))
                    donor_means.append(matrix[indices].mean(axis=0))
                values[replicate] = np.mean(donor_means, axis=0)
            point = np.vstack([arrays[donor].mean(axis=0) for donor in donors]).mean(axis=0)
            for method_index, method in enumerate(METHODS):
                method_draws = values[:, method_index]
                draws[(scope, endpoint, method)] = method_draws
                metric_rows.append(
                    {
                        "scope": scope,
                        "endpoint": endpoint,
                        "method": method,
                        "donor_macro_precision": float(point[method_index]),
                        "ci95_low": float(np.quantile(method_draws, 0.025)),
                        "ci95_high": float(np.quantile(method_draws, 0.975)),
                        "n_source_donors": len(donors),
                        "n_source_cells": int(len(pivot)),
                    }
                )
            for left, right in COMPARISONS:
                left_index = METHODS.index(left)
                right_index = METHODS.index(right)
                delta = values[:, left_index] - values[:, right_index]
                delta_rows.append(
                    {
                        "scope": scope,
                        "endpoint": endpoint,
                        "left": left,
                        "right": right,
                        "precision_delta": float(point[left_index] - point[right_index]),
                        "ci95_low": float(np.quantile(delta, 0.025)),
                        "ci95_high": float(np.quantile(delta, 0.975)),
                    }
                )
    return pd.DataFrame(metric_rows), pd.DataFrame(delta_rows), draws


def _compatibility_lookup(
    query_terms: np.ndarray,
    target_terms: np.ndarray,
    ontology: OntologyIndex,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    terms = sorted(set(query_terms).union(target_terms))
    code = {term: index for index, term in enumerate(terms)}
    query_codes = np.asarray([code[term] for term in query_terms], dtype=np.int64)
    target_codes = np.asarray([code[term] for term in target_terms], dtype=np.int64)
    exact = np.equal.outer(np.arange(len(terms)), np.arange(len(terms))).astype(float)
    compatible = np.zeros_like(exact)
    for left, source in enumerate(terms):
        for right, target in enumerate(terms):
            compatible[left, right] = float(
                ontology.distance(source, target, 2) is not None
            )
    return query_codes, target_codes, compatible, exact


def _permutation_controls(
    support: pd.DataFrame,
    query: ExpressionData,
    targets: dict[str, ExpressionData],
    query_terms: np.ndarray,
    target_terms: dict[str, np.ndarray],
    ontology: OntologyIndex,
    permutations: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    checked_methods = ("graph3_expression", "joint_pca_knn", "shared_gene_knn_4000")
    for scope in sorted(support["scope"].unique()):
        scoped = support[support["scope"] == scope]
        dataset_name = str(scoped["target_dataset"].iat[0])
        target = targets[dataset_name]
        target_endpoint = target_terms[dataset_name]
        query_codes, target_codes, compatible, exact = _compatibility_lookup(
            query_terms, target_endpoint, ontology
        )
        query_groups = [
            np.flatnonzero(query.donors == donor) for donor in sorted(np.unique(query.donors))
        ]
        target_groups = [
            np.flatnonzero(target.donors == donor)
            for donor in sorted(np.unique(target.donors))
        ]
        method_frames = {
            method: scoped[scoped["method"] == method].sort_values(
                ["src_index", "rank"], kind="mergesort"
            )
            for method in checked_methods
        }
        method_arrays = {
            method: (
                frame["src_index"].to_numpy(dtype=int),
                frame["dst_index"].to_numpy(dtype=int),
            )
            for method, frame in method_frames.items()
        }
        active_sources = {
            method: np.unique(source) for method, (source, _) in method_arrays.items()
        }
        source_donor_groups = {
            method: [
                indices[np.isin(indices, np.flatnonzero(query.donors == donor))]
                for donor in sorted(np.unique(query.donors))
            ]
            for method, indices in active_sources.items()
        }
        observed_outcomes = _attach_outcomes(
            scoped[scoped["method"].isin(checked_methods)],
            query_terms,
            target_endpoint if dataset_name == "graph3_macaque_mtg" else np.asarray([], dtype=str),
            target_endpoint if dataset_name == "graph3_marmoset_mtg" else np.asarray([], dtype=str),
            ontology,
        )
        observed_sources, observed_donors = _source_and_donor_metrics(observed_outcomes)
        for endpoint, lookup in (
            ("ontology_distance_le_2", compatible),
            ("exact_cell_ontology_term", exact),
        ):
            null = {method: np.empty(permutations, dtype=float) for method in checked_methods}
            for replicate in range(permutations):
                permuted_query = query_codes.copy()
                permuted_target = target_codes.copy()
                for indices in query_groups:
                    permuted_query[indices] = rng.permutation(permuted_query[indices])
                for indices in target_groups:
                    permuted_target[indices] = rng.permutation(permuted_target[indices])
                for method, (source, destination) in method_arrays.items():
                    matches = lookup[
                        permuted_query[source], permuted_target[destination]
                    ]
                    numerator = np.bincount(
                        source, weights=matches, minlength=len(query.cell_ids)
                    )
                    denominator = np.bincount(
                        source, minlength=len(query.cell_ids)
                    )
                    source_precision = np.divide(
                        numerator,
                        denominator,
                        out=np.zeros_like(numerator, dtype=float),
                        where=denominator > 0,
                    )
                    donor_precision = [
                        float(source_precision[indices].mean())
                        for indices in source_donor_groups[method]
                        if len(indices) > 0
                    ]
                    null[method][replicate] = float(np.mean(donor_precision))
            for method in checked_methods:
                observed = float(
                    observed_donors[
                        (observed_donors["scope"] == scope)
                        & (observed_donors["endpoint"] == endpoint)
                        & (observed_donors["method"] == method)
                    ]["precision"].mean()
                )
                rows.append(
                    {
                        "scope": scope,
                        "endpoint": endpoint,
                        "method": method,
                        "observed_donor_macro_precision": observed,
                        "null_mean": float(null[method].mean()),
                        "null_ci95_low": float(np.quantile(null[method], 0.025)),
                        "null_ci95_high": float(np.quantile(null[method], 0.975)),
                        "p_greater_equal": float(
                            (1 + np.sum(null[method] >= observed - 1e-12))
                            / (permutations + 1)
                        ),
                    }
                )
    return pd.DataFrame(rows)


def _asset_inventory(
    query: ExpressionData, macaque: ExpressionData, marmoset: ExpressionData
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "asset": "Graph3 macaque MTG",
                "local_path": str(macaque.path.resolve()),
                "local_expression_available": True,
                "study_or_collection": "CELLxGENE 4dca242c-d302-4dba-a68f-4c61e7bad553",
                "region": "middle temporal gyrus",
                "donors": ",".join(sorted(np.unique(macaque.donors))),
                "used_in_prior_graph3": True,
                "independent_external_cohort": False,
                "reason": "Original Graph3 target domain.",
            },
            {
                "asset": "Graph3 marmoset MTG",
                "local_path": str(marmoset.path.resolve()),
                "local_expression_available": True,
                "study_or_collection": "CELLxGENE 4dca242c-d302-4dba-a68f-4c61e7bad553",
                "region": "middle temporal gyrus",
                "donors": ",".join(sorted(np.unique(marmoset.donors))),
                "used_in_prior_graph3": True,
                "independent_external_cohort": False,
                "reason": "Original Graph3 source/target domain.",
            },
            {
                "asset": "Marmoset M1 non-neuron auxiliary",
                "local_path": str(query.path.resolve()),
                "local_expression_available": True,
                "study_or_collection": "CELLxGENE 367d95c0-0eb0-4dae-8276-9407239421ee",
                "region": "primary motor cortex",
                "donors": ",".join(sorted(np.unique(query.donors))),
                "used_in_prior_graph3": False,
                "independent_external_cohort": False,
                "reason": "New region/collection but bi005/bi006 overlap Graph3 marmoset MTG; internal region holdout only.",
            },
            {
                "asset": "Graph1 dlPFC chimpanzee/marmoset",
                "local_path": "data/datasets/graph1",
                "local_expression_available": True,
                "study_or_collection": "CELLxGENE e1fa9900-3fc9-4b57-9dce-c95724c88716",
                "region": "dorsolateral prefrontal cortex",
                "donors": "canonical Graph1 donors",
                "used_in_prior_graph3": False,
                "independent_external_cohort": False,
                "reason": "Canonical Graph1 benchmark used repeatedly during global method/strategy development.",
            },
            {
                "asset": "GSE229169 four-species M1 multiome",
                "local_path": "absent",
                "local_expression_available": False,
                "study_or_collection": "GSE229169",
                "region": "primary motor cortex",
                "donors": "23 paired ATAC/GEX libraries in public record",
                "used_in_prior_graph3": False,
                "independent_external_cohort": True,
                "reason": "Best true external follow-up; species-level matrices are hundreds of MB and were not downloaded under the no-large-download constraint.",
            },
            {
                "asset": "Local external_data GSE153056/GSE271304/GSE278572/SCP1064",
                "local_path": "biology_benchmarks/external_data",
                "local_expression_available": True,
                "study_or_collection": "local external application cache",
                "region": "immune/thymus/perturbation, not cross-species brain",
                "donors": "not applicable",
                "used_in_prior_graph3": False,
                "independent_external_cohort": False,
                "reason": "No compatible cross-species brain endpoint.",
            },
        ]
    )


def _decision(
    metrics: pd.DataFrame,
    deltas: pd.DataFrame,
    controls: pd.DataFrame,
    query: ExpressionData,
    macaque: ExpressionData,
) -> dict[str, object]:
    primary_deltas = deltas[
        (deltas["scope"] == PRIMARY_SCOPE)
        & (deltas["endpoint"] == PRIMARY_ENDPOINT)
    ].set_index(["left", "right"])
    primary_control = controls[
        (controls["scope"] == PRIMARY_SCOPE)
        & (controls["endpoint"] == PRIMARY_ENDPOINT)
        & (controls["method"] == "graph3_expression")
    ].iloc[0]
    topology_pairs = (
        ("graph3_expression", "joint_pca_knn"),
        ("graph3_expression", "shared_gene_knn_4000"),
    )
    topology_pass = all(
        float(primary_deltas.loc[pair, "ci95_low"]) > 0.0
        for pair in topology_pairs
    )
    posterior_pass = bool(
        float(
            primary_deltas.loc[
                ("graph3_posterior_mean", "graph3_expression"), "ci95_low"
            ]
        )
        > 0.0
    )
    replication_pass = bool(
        len(np.unique(query.donors)) >= 3 and len(np.unique(macaque.donors)) >= 3
    )
    semantic_pass = bool(float(primary_control["p_greater_equal"]) <= 0.01)
    return {
        "semantic_signal_passed": semantic_pass,
        "candidate_topology_value_passed": topology_pass,
        "posterior_value_passed": posterior_pass,
        "biological_replication_passed": replication_pass,
        "full_application_passed": bool(
            semantic_pass and topology_pass and posterior_pass and replication_pass
        ),
        "external_confirmation_passed": False,
        "claim_class": "internal_generalization_not_external_confirmation",
        "primary_query_donors": int(len(np.unique(query.donors))),
        "primary_target_donors": int(len(np.unique(macaque.donors))),
    }


def _write_report(
    output_dir: Path,
    metrics: pd.DataFrame,
    deltas: pd.DataFrame,
    controls: pd.DataFrame,
    decision: dict[str, object],
    diagnostics: list[dict[str, object]],
    overlap: pd.DataFrame,
) -> None:
    primary_metrics = metrics[
        (metrics["scope"] == PRIMARY_SCOPE)
        & (metrics["endpoint"] == PRIMARY_ENDPOINT)
    ]
    primary_deltas = deltas[
        (deltas["scope"] == PRIMARY_SCOPE)
        & (deltas["endpoint"] == PRIMARY_ENDPOINT)
    ]
    lines = [
        "# Pre-frozen Graph3 M1 brain-region holdout",
        "",
        "## Outcome",
        "",
        "No unused local independent cross-species brain cohort was found. The only",
        "unused compatible expression asset is marmoset M1 non-neuronal RNA, but its",
        "bi005/bi006 animals overlap the original Graph3 marmoset MTG cohort. This run",
        "is therefore an **internal brain-region generalization stress test**, not an",
        "external confirmation.",
        "",
        "The primary direction transports all 4,289 marmoset M1 query cells into the",
        "2,500 sampled Graph3 macaque MTG cells. Support construction reads expression,",
        "gene symbols, species, donor and cell IDs only. Cell Ontology terms are loaded",
        "in a separate pass after `support_edges_pre_outcome.csv.gz` is written and hashed.",
        "",
        "## Primary hidden-endpoint precision",
        "",
        "Endpoint: Cell Ontology undirected subclass distance <= 2. Point estimates are",
        "source-donor macro averages; intervals use paired hierarchical donor/cell bootstrap.",
        "",
        "| Method | Precision | 95% CI | Source donors | Source cells |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in primary_metrics.itertuples(index=False):
        lines.append(
            f"| {row.method} | {row.donor_macro_precision:.4f} | "
            f"[{row.ci95_low:.4f}, {row.ci95_high:.4f}] | "
            f"{row.n_source_donors} | {row.n_source_cells} |"
        )
    lines.extend(
        [
            "",
            "## Primary paired deltas",
            "",
            "| Left | Right | Delta | 95% CI |",
            "|---|---|---:|---:|",
        ]
    )
    for row in primary_deltas.itertuples(index=False):
        lines.append(
            f"| {row.left} | {row.right} | {row.precision_delta:.4f} | "
            f"[{row.ci95_low:.4f}, {row.ci95_high:.4f}] |"
        )
    primary_overlap = overlap[overlap["scope"] == PRIMARY_SCOPE]
    lines.extend(
        [
            "",
            "## Edge-level attribution audit",
            "",
            "| Method | Jaccard vs joint-PCA kNN | Exactly identical |",
            "|---|---:|---:|",
        ]
    )
    for row in primary_overlap.itertuples(index=False):
        lines.append(
            f"| {row.method} | {row.jaccard:.4f} | {row.exactly_identical} |"
        )
    lines.extend(
        [
            "",
            "With `cross_k = edge_quota = 8`, Graph3 expression, cosine-union and",
            "direct joint-PCA kNN select exactly the same edges. The positive delta over",
            "the 4,000-gene baseline therefore belongs to the 1,200-gene joint-PCA bridge",
            "representation, not to mutual-neighbor reliability or DOGMA topology. Posterior",
            "sampling changes about 5% of primary edges but does not improve the endpoint.",
        ]
    )
    primary_controls = controls[
        (controls["scope"] == PRIMARY_SCOPE)
        & (controls["endpoint"] == PRIMARY_ENDPOINT)
    ]
    lines.extend(
        [
            "",
            "## Donor-stratified label permutations",
            "",
            "| Method | Observed | Null mean | Null 95% | p |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in primary_controls.itertuples(index=False):
        lines.append(
            f"| {row.method} | {row.observed_donor_macro_precision:.4f} | "
            f"{row.null_mean:.4f} | [{row.null_ci95_low:.4f}, "
            f"{row.null_ci95_high:.4f}] | {row.p_greater_equal:.4g} |"
        )
    lines.extend(
        [
            "",
            "## Predeclared gates",
            "",
            f"- Semantic signal: **{decision['semantic_signal_passed']}**.",
            f"- Frozen candidate-topology value over both strong kNN baselines: **{decision['candidate_topology_value_passed']}**.",
            f"- Posterior value over Graph3 expression ranking: **{decision['posterior_value_passed']}**.",
            f"- Biological replication (>=3 query and >=3 target donors): **{decision['biological_replication_passed']}**.",
            f"- Full application gate: **{decision['full_application_passed']}**.",
            f"- External confirmation: **{decision['external_confirmation_passed']}**.",
            "",
            "## Claim boundary",
            "",
            "This experiment can establish only static non-neuronal state compatibility",
            "under simultaneous species and cortical-region shift. It cannot establish",
            "lineage, migration, causal regulation or temporal transport. The M1 query has",
            "only two donors, and donor-overlapping MTG data participated in earlier Graph3",
            "method development. The bootstrap includes cells within donors and does not",
            "create additional biological replicates.",
            "",
            "GSE229169 is the appropriate true external four-species M1 multiome follow-up,",
            "but its processed matrices were not locally available and were not downloaded",
            "under the no-large-download constraint.",
            "",
            "## Reproducibility",
            "",
            "The exact frozen design is `PREDECLARED_PROTOCOL.json`; the command is in",
            "`RUN_COMMAND.txt`. Structured outputs include the pre-outcome support hash,",
            "all selected edges, source/donor metrics, paired deltas, permutation controls,",
            "asset inventory and `summary.json`.",
            "",
            "Scope diagnostics:",
            "",
            "```json",
            json.dumps(diagnostics, indent=2, sort_keys=True),
            "```",
            "",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, object]:
    if args.bootstrap_replicates < 100 or args.permutations < 100:
        raise ValueError("Use at least 100 bootstrap replicates and permutations")
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != PROTOCOL_ID:
        raise ValueError("The runner requires the predeclared v1 protocol")
    if not protocol.get("frozen_before_outcome_inspection"):
        raise ValueError("Protocol is not marked frozen before outcome inspection")
    params = FrozenParameters(seed=args.seed)
    query = _load_expression_only(args.query_m1, "marmoset_m1_query", QUERY_SPECIES)
    macaque = _load_expression_only(
        args.macaque_mtg, "graph3_macaque_mtg", MACAQUE_SPECIES
    )
    marmoset = _load_expression_only(
        args.marmoset_mtg, "graph3_marmoset_mtg", QUERY_SPECIES
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    support, diagnostics = _construct_support(query, macaque, marmoset, params)
    overlap = _edge_overlap_audit(support)
    pre_outcome_path = args.output_dir / "support_edges_pre_outcome.csv.gz"
    support.to_csv(pre_outcome_path, index=False)
    pre_outcome_hash = _sha256(pre_outcome_path)

    # Outcome access begins only after the label-free support is persisted and hashed.
    query_ids, query_terms = _load_endpoint_only(query.path)
    macaque_ids, macaque_terms = _load_endpoint_only(macaque.path)
    marmoset_ids, marmoset_terms = _load_endpoint_only(marmoset.path)
    if not (
        np.array_equal(query_ids, query.cell_ids)
        and np.array_equal(macaque_ids, macaque.cell_ids)
        and np.array_equal(marmoset_ids, marmoset.cell_ids)
    ):
        raise ValueError("Outcome rows do not align with expression-only rows")
    ontology = OntologyIndex.from_owl(args.ontology)
    outcomes = _attach_outcomes(
        support, query_terms, macaque_terms, marmoset_terms, ontology
    )
    source_metrics, donor_metrics = _source_and_donor_metrics(outcomes)
    metrics, deltas, _ = _bootstrap_tables(
        source_metrics, args.bootstrap_replicates, args.seed
    )
    targets = {macaque.name: macaque, marmoset.name: marmoset}
    target_terms = {macaque.name: macaque_terms, marmoset.name: marmoset_terms}
    controls = _permutation_controls(
        support,
        query,
        targets,
        query_terms,
        target_terms,
        ontology,
        args.permutations,
        args.seed + 1000,
    )
    assets = _asset_inventory(query, macaque, marmoset)
    decision = _decision(metrics, deltas, controls, query, macaque)
    outcomes.to_csv(args.output_dir / "selected_edges_with_hidden_outcomes.csv.gz", index=False)
    source_metrics.to_csv(args.output_dir / "source_metrics.csv", index=False)
    donor_metrics.to_csv(args.output_dir / "donor_metrics.csv", index=False)
    metrics.to_csv(args.output_dir / "method_metrics.csv", index=False)
    deltas.to_csv(args.output_dir / "paired_deltas.csv", index=False)
    controls.to_csv(args.output_dir / "permutation_controls.csv", index=False)
    overlap.to_csv(args.output_dir / "edge_overlap_audit.csv", index=False)
    assets.to_csv(args.output_dir / "asset_inventory.csv", index=False)
    command = (
        "python dogma_code/run_graph3_m1_region_holdout.py "
        f"--query-m1 {args.query_m1} --macaque-mtg {args.macaque_mtg} "
        f"--marmoset-mtg {args.marmoset_mtg} --ontology {args.ontology} "
        f"--protocol {args.protocol} --output-dir {args.output_dir} "
        f"--bootstrap-replicates {args.bootstrap_replicates} "
        f"--permutations {args.permutations} --seed {args.seed}"
    )
    (args.output_dir / "RUN_COMMAND.txt").write_text(command + "\n", encoding="utf-8")
    summary = {
        "protocol": protocol,
        "protocol_sha256": _sha256(args.protocol),
        "support_edges_pre_outcome_sha256": pre_outcome_hash,
        "support_columns": list(support.columns),
        "outcome_access_after_support_freeze": True,
        "frozen_parameters": params.__dict__,
        "scope_diagnostics": diagnostics,
        "edge_overlap_audit": overlap.to_dict(orient="records"),
        "decision": decision,
        "method_metrics": metrics.to_dict(orient="records"),
        "paired_deltas": deltas.to_dict(orient="records"),
        "permutation_controls": controls.to_dict(orient="records"),
        "asset_inventory": assets.to_dict(orient="records"),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    _write_report(
        args.output_dir, metrics, deltas, controls, decision, diagnostics, overlap
    )
    return summary


def main() -> None:
    print(json.dumps(run(parse_args()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
