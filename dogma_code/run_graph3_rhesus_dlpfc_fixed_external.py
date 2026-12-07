from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem, sparse_dataset
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import randomized_svd

from dogma.evidence.ontology import OntologyIndex
from run_graph3_m1_region_holdout import _read_column, _read_index, _sha256


PROTOCOL_ID = "graph3-rhesus-dlpfc-fixed-external-query-v1"
EXPECTED_PROTOCOL_SHA256 = (
    "f8d71bfb2c2a9c0956db0e78e1bdb528a1f9b21b305a986b7f10da3881b8473b"
)
QUERY_SPECIES = "Macaca_mulatta"
PRIMARY_SCOPE = "rhesus_dlpfc_to_marmoset_mtg"
SECONDARY_SCOPE = "rhesus_dlpfc_to_macaque_mtg"
PRIMARY_ENDPOINT = "ontology_distance_le_2"
NARROW_ENDPOINT = "exact_cell_ontology_term"
ENDPOINTS = (PRIMARY_ENDPOINT, NARROW_ENDPOINT)
METHODS = (
    "fixed_target_pca_knn_1200",
    "transductive_joint_pca_knn_1200",
    "direct_cosine_knn_1200",
    "direct_cosine_knn_4000",
    "random_exact_budget",
)
COMPARISONS = (
    ("fixed_target_pca_knn_1200", "direct_cosine_knn_4000"),
    ("transductive_joint_pca_knn_1200", "direct_cosine_knn_4000"),
    ("fixed_target_pca_knn_1200", "transductive_joint_pca_knn_1200"),
    ("fixed_target_pca_knn_1200", "direct_cosine_knn_1200"),
)
PERMUTATION_METHODS = ("fixed_target_pca_knn_1200",)
FORBIDDEN_SUPPORT_COLUMNS = frozenset(
    {
        "class",
        "subclass",
        "subtype",
        "cell_type",
        "cell_type_ontology_term_id",
        "BICCN_cluster_label",
        "BICCN_subclass_label",
        "BICCN_ontology_term_id",
        "Cluster",
        "Subclass",
        "CrossSpeciesCluster",
        PRIMARY_ENDPOINT,
        NARROW_ENDPOINT,
    }
)
EXCLUDED_SYMBOLS = frozenset(
    {
        "MALAT1",
        "XIST",
        "DDX3Y",
        "EIF1AY",
        "KDM5D",
        "RPS4Y1",
        "RPS4Y2",
        "TMSB4Y",
        "USP9Y",
        "UTY",
        "ZFY",
    }
)


@dataclass(frozen=True)
class ExpressionAsset:
    name: str
    path: Path
    species: str
    cell_ids: np.ndarray
    donors: np.ndarray
    gene_symbols: np.ndarray
    matrix: sparse.csr_matrix
    original_indices: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the frozen target-only rhesus dlPFC external-query Graph3 protocol."
        )
    )
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--marmoset-mtg", type=Path, required=True)
    parser.add_argument("--macaque-mtg", type=Path, required=True)
    parser.add_argument("--ontology", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _stable_digest(value: str) -> str:
    payload = f"rhesus-dlpfc-fixed-v1|{value}|42".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _stable_sample_indices(
    cell_ids: np.ndarray,
    donors: np.ndarray,
    donor_inventory: Iterable[str],
    cells_per_donor: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    expected = sorted(str(value) for value in donor_inventory)
    observed = sorted(np.unique(donors).astype(str).tolist())
    if observed != expected:
        raise ValueError(f"Query donor inventory differs: {observed} != {expected}")
    selected_rows: list[tuple[int, str, str, int]] = []
    for donor in expected:
        local = np.flatnonzero(donors.astype(str) == donor)
        if len(local) < cells_per_donor:
            raise ValueError(f"Donor {donor} has only {len(local)} cells")
        ranked = sorted(
            (
                (int(index), _stable_digest(str(cell_ids[index])), str(cell_ids[index]))
                for index in local
            ),
            key=lambda item: (item[1], item[2]),
        )
        for donor_rank, (index, digest, _) in enumerate(ranked[:cells_per_donor]):
            selected_rows.append((index, donor, digest, donor_rank))
    selected_rows.sort(key=lambda item: item[0])
    indices = np.asarray([row[0] for row in selected_rows], dtype=np.int64)
    audit = pd.DataFrame(
        {
            "sampled_index": np.arange(len(indices), dtype=np.int64),
            "original_index": indices,
            "cell_id": cell_ids[indices].astype(str),
            "donor_id": [row[1] for row in selected_rows],
            "selection_sha256": [row[2] for row in selected_rows],
            "donor_hash_rank": [row[3] for row in selected_rows],
        }
    )
    counts = audit.groupby("donor_id", observed=True).size()
    if len(indices) != cells_per_donor * len(expected) or not (
        counts == cells_per_donor
    ).all():
        raise AssertionError("Stable query sampling did not retain the exact quota")
    return indices, audit


def _assert_integer_counts(matrix: sparse.csr_matrix, label: str) -> None:
    if matrix.data.size and not np.allclose(matrix.data, np.rint(matrix.data)):
        raise ValueError(f"{label} is not an integer count matrix")
    if matrix.data.size and float(matrix.data.min()) < 0.0:
        raise ValueError(f"{label} contains negative counts")


def _load_sampled_query(
    path: Path,
    protocol: dict[str, object],
) -> tuple[ExpressionAsset, pd.DataFrame]:
    query_spec = dict(dict(protocol["assets"])["query"])
    sampling = dict(protocol["query_sampling"])
    with h5py.File(path, "r") as handle:
        cell_ids_all = _read_index(handle, "obs")
        donors_all = _read_column(handle, "obs", "donor_id")
        indices, audit = _stable_sample_indices(
            cell_ids_all,
            donors_all,
            query_spec["donors"],
            int(sampling["cells_per_donor"]),
        )
        raw = handle["raw"]
        gene_symbols = _read_column(handle, "raw/var", "feature_name")
        matrix = sparse_dataset(raw["X"])[indices].tocsr().astype(np.float32)
    if len(cell_ids_all) != int(query_spec["cells"]):
        raise ValueError("Query cell count differs from the frozen protocol")
    if len(indices) != int(sampling["total_cells"]):
        raise ValueError("Query sampled-cell count differs from the frozen protocol")
    _assert_integer_counts(matrix, "query raw.X")
    return (
        ExpressionAsset(
            name="query_rhesus_dlpfc",
            path=path,
            species=QUERY_SPECIES,
            cell_ids=cell_ids_all[indices].astype(str),
            donors=donors_all[indices].astype(str),
            gene_symbols=gene_symbols.astype(str),
            matrix=matrix,
            original_indices=indices,
        ),
        audit,
    )


def _load_target(
    path: Path,
    name: str,
    species: str,
    expected_cells: int,
    expected_donors: Iterable[str],
) -> ExpressionAsset:
    with h5py.File(path, "r") as handle:
        cell_ids = _read_index(handle, "obs")
        donors = _read_column(handle, "obs", "donor_id")
        gene_symbols = _read_column(handle, "var", "feature_name")
        matrix = read_elem(handle["X"]).tocsr().astype(np.float32)
    if len(cell_ids) != expected_cells:
        raise ValueError(f"{name} cell count differs from the frozen protocol")
    if sorted(np.unique(donors).astype(str).tolist()) != sorted(expected_donors):
        raise ValueError(f"{name} donor inventory differs from the frozen protocol")
    _assert_integer_counts(matrix, f"{name} X")
    return ExpressionAsset(
        name=name,
        path=path,
        species=species,
        cell_ids=cell_ids.astype(str),
        donors=donors.astype(str),
        gene_symbols=gene_symbols.astype(str),
        matrix=matrix,
        original_indices=np.arange(len(cell_ids), dtype=np.int64),
    )


def _validate_protocol(
    protocol_bytes: bytes, args: argparse.Namespace
) -> dict[str, object]:
    protocol = json.loads(protocol_bytes)
    if protocol.get("protocol_id") != PROTOCOL_ID:
        raise ValueError(f"Expected protocol_id={PROTOCOL_ID}")
    if tuple(protocol.get("methods", ())) != METHODS:
        raise ValueError("Method inventory differs from the frozen protocol")
    inference = dict(protocol["inference"])
    if int(inference["bootstrap_replicates"]) != args.bootstrap_replicates:
        raise ValueError("Bootstrap replicate count differs from protocol")
    if int(inference["permutations"]) != args.permutations:
        raise ValueError("Permutation count differs from protocol")
    method = dict(protocol["method_contract"])
    if int(method["edge_quota_per_source_target_donor"]) != 8:
        raise ValueError("Runner requires the frozen edge quota of eight")
    if int(method["seed"]) != args.seed or args.seed != 42:
        raise ValueError("Seed differs from the frozen protocol")
    feature = dict(protocol["feature_contract"])
    if (
        int(feature["pca_and_narrow_cosine_genes"]) != 1200
        or int(feature["wide_cosine_genes"]) != 4000
        or int(feature["pca_components"]) != 40
    ):
        raise ValueError("Feature dimensions differ from the frozen protocol")
    endpoints = dict(protocol["endpoints"])
    if int(endpoints["ontology_distance_cap"]) != 2:
        raise ValueError("Ontology-distance cap differs from the frozen protocol")
    return protocol


def _validate_asset_hashes(
    protocol: dict[str, object], args: argparse.Namespace
) -> dict[str, str]:
    assets = dict(protocol["assets"])
    expected = {
        "query": str(dict(assets["query"])["sha256"]),
        "primary_target": str(dict(assets["primary_target"])["sha256"]),
        "secondary_target": str(dict(assets["secondary_target"])["sha256"]),
        "ontology": str(dict(assets["ontology"])["sha256"]),
    }
    observed = {
        "query": _sha256(args.query),
        "primary_target": _sha256(args.marmoset_mtg),
        "secondary_target": _sha256(args.macaque_mtg),
        "ontology": _sha256(args.ontology),
    }
    if observed != expected:
        raise ValueError(f"Asset hashes differ: expected={expected}, observed={observed}")
    return observed


def _normalized_symbol(value: object) -> str:
    return str(value).strip().upper()


def _excluded_symbol(symbol: str) -> bool:
    return (
        symbol in EXCLUDED_SYMBOLS
        or symbol.startswith("RPL")
        or symbol.startswith("RPS")
        or symbol.startswith("MT-")
    )


def _unique_symbol_map(symbols: np.ndarray) -> dict[str, int]:
    normalized = np.asarray([_normalized_symbol(value) for value in symbols])
    values, counts = np.unique(normalized, return_counts=True)
    unique = set(values[counts == 1].tolist())
    return {
        symbol: int(index)
        for index, symbol in enumerate(normalized)
        if symbol in unique
        and symbol not in {"", "NAN", "NONE"}
        and not _excluded_symbol(symbol)
    }


def _shared_columns(
    query: ExpressionAsset, target: ExpressionAsset
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    query_map = _unique_symbol_map(query.gene_symbols)
    target_map = _unique_symbol_map(target.gene_symbols)
    symbols = np.asarray(sorted(set(query_map).intersection(target_map)), dtype=str)
    if len(symbols) < 4000:
        raise ValueError(f"Only {len(symbols)} eligible shared symbols")
    return (
        symbols,
        np.asarray([query_map[value] for value in symbols], dtype=np.int64),
        np.asarray([target_map[value] for value in symbols], dtype=np.int64),
    )


def _log_cp10k_selected(
    full_matrix: sparse.csr_matrix, columns: np.ndarray
) -> sparse.csr_matrix:
    totals = np.asarray(full_matrix.sum(axis=1)).ravel().astype(np.float64)
    scale = np.divide(
        1e4,
        totals,
        out=np.zeros_like(totals, dtype=np.float64),
        where=totals > 0,
    )
    selected = full_matrix[:, columns].astype(np.float32).tocsr(copy=True)
    selected = selected.multiply(scale[:, None]).tocsr()
    selected.data = np.log1p(selected.data).astype(np.float32)
    return selected


def _donor_balanced_weights(donors: np.ndarray) -> np.ndarray:
    inventory = sorted(np.unique(donors).astype(str).tolist())
    weights = np.zeros(len(donors), dtype=np.float64)
    for donor in inventory:
        indices = np.flatnonzero(donors.astype(str) == donor)
        weights[indices] = 1.0 / (len(inventory) * len(indices))
    if not np.isclose(weights.sum(), 1.0):
        raise AssertionError("Donor-balanced weights do not sum to one")
    return weights


def _target_ranked_features(
    symbols: np.ndarray,
    target_expression: sparse.csr_matrix,
    target_donors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    weights = _donor_balanced_weights(target_donors)
    mean = np.asarray(target_expression.T @ weights).ravel()
    second = np.asarray(target_expression.power(2).T @ weights).ravel()
    variance = np.maximum(second - mean * mean, 0.0)
    order = np.lexsort((symbols, -variance))
    return order.astype(np.int64), variance


def _weighted_pca_fit(
    expression: sparse.csr_matrix,
    donors: np.ndarray,
    components: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dense = expression.toarray().astype(np.float32, copy=False)
    weights = _donor_balanced_weights(donors)
    mean = np.sum(dense * weights[:, None], axis=0, dtype=np.float64)
    centered = dense - mean.astype(np.float32)
    variance = np.sum(
        np.square(centered, dtype=np.float64) * weights[:, None], axis=0
    )
    scale = np.sqrt(np.maximum(variance, 1e-12)).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    standardized = centered / scale
    weighted = standardized * np.sqrt(weights[:, None] * len(weights)).astype(
        np.float32
    )
    resolved = min(components, weighted.shape[0] - 1, weighted.shape[1])
    _, _, right = randomized_svd(
        weighted,
        n_components=resolved,
        n_iter=7,
        random_state=seed,
        flip_sign=True,
    )
    return mean.astype(np.float32), scale, right.astype(np.float32)


def _pca_project(
    expression: sparse.csr_matrix,
    mean: np.ndarray,
    scale: np.ndarray,
    components: np.ndarray,
) -> np.ndarray:
    dense = expression.toarray().astype(np.float32, copy=False)
    projected = ((dense - mean) / scale) @ components.T
    return normalize(projected.astype(np.float32), norm="l2")


def _topk_cosine(
    query: sparse.csr_matrix | np.ndarray,
    target: sparse.csr_matrix | np.ndarray,
    target_cell_ids: np.ndarray,
    quota: int,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    if len(target_cell_ids) < quota:
        raise ValueError("Target donor has fewer cells than the edge quota")
    target_order = np.argsort(target_cell_ids.astype(str), kind="stable")
    target_sorted = target[target_order]
    destinations = np.empty((query.shape[0], quota), dtype=np.int64)
    selected_scores = np.empty((query.shape[0], quota), dtype=np.float32)
    for start in range(0, query.shape[0], batch_size):
        stop = min(start + batch_size, query.shape[0])
        similarity = query[start:stop] @ target_sorted.T
        if sparse.issparse(similarity):
            similarity = similarity.toarray()
        similarity = np.asarray(similarity, dtype=np.float32)
        ranked = np.argsort(-similarity, axis=1, kind="stable")[:, :quota]
        destinations[start:stop] = target_order[ranked]
        selected_scores[start:stop] = np.take_along_axis(
            similarity, ranked, axis=1
        )
    return destinations, selected_scores


def _random_exact_budget(
    query_cell_ids: np.ndarray,
    target_cell_ids: np.ndarray,
    scope: str,
    target_donor: str,
    quota: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    destinations = np.empty((len(query_cell_ids), quota), dtype=np.int64)
    scores = np.empty((len(query_cell_ids), quota), dtype=np.float32)
    for source, cell_id in enumerate(query_cell_ids.astype(str)):
        key = f"{PROTOCOL_ID}|{scope}|{cell_id}|{target_donor}|{seed}"
        local_seed = int.from_bytes(
            hashlib.sha256(key.encode("utf-8")).digest()[:8], "little"
        )
        rng = np.random.default_rng(local_seed)
        destinations[source] = rng.choice(
            len(target_cell_ids), size=quota, replace=False
        )
        scores[source] = np.linspace(1.0, 0.125, quota, dtype=np.float32)
    return destinations, scores


def _edge_frame(
    *,
    scope: str,
    method: str,
    query: ExpressionAsset,
    target: ExpressionAsset,
    target_dataset: str,
    target_indices: np.ndarray,
    destination_local: np.ndarray,
    scores: np.ndarray,
) -> pd.DataFrame:
    quota = destination_local.shape[1]
    source = np.repeat(np.arange(len(query.cell_ids), dtype=np.int64), quota)
    destination = target_indices[destination_local.reshape(-1)]
    return pd.DataFrame(
        {
            "scope": scope,
            "target_dataset": target_dataset,
            "method": method,
            "src_index": source,
            "dst_index": destination,
            "src_cell_id": query.cell_ids[source],
            "dst_cell_id": target.cell_ids[destination],
            "src_donor": query.donors[source],
            "dst_donor": target.donors[destination],
            "rank": np.tile(np.arange(quota, dtype=np.int16), len(query.cell_ids)),
            "similarity_score": scores.reshape(-1).astype(np.float32),
        }
    )


def _scope_support(
    *,
    scope: str,
    query: ExpressionAsset,
    target: ExpressionAsset,
    target_dataset: str,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    symbols, query_columns, target_columns = _shared_columns(query, target)
    query_shared = _log_cp10k_selected(query.matrix, query_columns)
    target_shared = _log_cp10k_selected(target.matrix, target_columns)
    order, variance = _target_ranked_features(
        symbols, target_shared, target.donors
    )
    narrow = order[:1200]
    wide = order[:4000]
    query_narrow = query_shared[:, narrow]
    target_narrow = target_shared[:, narrow]
    query_wide = query_shared[:, wide]
    target_wide = target_shared[:, wide]

    fixed_mean, fixed_scale, fixed_components = _weighted_pca_fit(
        target_narrow, target.donors, components=40, seed=seed
    )
    fixed_query = _pca_project(
        query_narrow, fixed_mean, fixed_scale, fixed_components
    )
    fixed_target = _pca_project(
        target_narrow, fixed_mean, fixed_scale, fixed_components
    )

    joint = sparse.vstack((query_narrow, target_narrow), format="csr")
    joint_donors = np.concatenate(
        (
            np.asarray([f"query:{value}" for value in query.donors]),
            np.asarray([f"target:{value}" for value in target.donors]),
        )
    )
    joint_mean, joint_scale, joint_components = _weighted_pca_fit(
        joint, joint_donors, components=40, seed=seed
    )
    joint_embedding = _pca_project(
        joint, joint_mean, joint_scale, joint_components
    )
    joint_query = joint_embedding[: len(query.cell_ids)]
    joint_target = joint_embedding[len(query.cell_ids) :]

    cosine_query_narrow = normalize(query_narrow, norm="l2")
    cosine_target_narrow = normalize(target_narrow, norm="l2")
    cosine_query_wide = normalize(query_wide, norm="l2")
    cosine_target_wide = normalize(target_wide, norm="l2")

    frames: list[pd.DataFrame] = []
    for donor in sorted(np.unique(target.donors).astype(str).tolist()):
        target_indices = np.flatnonzero(target.donors.astype(str) == donor)
        methods: list[tuple[str, np.ndarray, np.ndarray]] = []
        fixed_destination, fixed_score = _topk_cosine(
            fixed_query,
            fixed_target[target_indices],
            target.cell_ids[target_indices],
            quota=8,
        )
        methods.append(
            ("fixed_target_pca_knn_1200", fixed_destination, fixed_score)
        )
        joint_destination, joint_score = _topk_cosine(
            joint_query,
            joint_target[target_indices],
            target.cell_ids[target_indices],
            quota=8,
        )
        methods.append(
            ("transductive_joint_pca_knn_1200", joint_destination, joint_score)
        )
        narrow_destination, narrow_score = _topk_cosine(
            cosine_query_narrow,
            cosine_target_narrow[target_indices],
            target.cell_ids[target_indices],
            quota=8,
        )
        methods.append(("direct_cosine_knn_1200", narrow_destination, narrow_score))
        wide_destination, wide_score = _topk_cosine(
            cosine_query_wide,
            cosine_target_wide[target_indices],
            target.cell_ids[target_indices],
            quota=8,
        )
        methods.append(("direct_cosine_knn_4000", wide_destination, wide_score))
        random_destination, random_score = _random_exact_budget(
            query.cell_ids,
            target.cell_ids[target_indices],
            scope,
            donor,
            quota=8,
            seed=seed,
        )
        methods.append(("random_exact_budget", random_destination, random_score))
        for method, destination, score in methods:
            frames.append(
                _edge_frame(
                    scope=scope,
                    method=method,
                    query=query,
                    target=target,
                    target_dataset=target_dataset,
                    target_indices=target_indices,
                    destination_local=destination,
                    scores=score,
                )
            )

    features = pd.DataFrame(
        {
            "scope": scope,
            "rank": np.arange(1, 4001, dtype=np.int64),
            "gene_symbol": symbols[wide],
            "target_donor_balanced_variance": variance[wide],
            "used_by_narrow_methods": np.arange(4000) < 1200,
        }
    )
    diagnostics = {
        "scope": scope,
        "eligible_shared_symbols": int(len(symbols)),
        "narrow_gene_sha256": hashlib.sha256(
            "\n".join(symbols[narrow]).encode("utf-8")
        ).hexdigest(),
        "wide_gene_sha256": hashlib.sha256(
            "\n".join(symbols[wide]).encode("utf-8")
        ).hexdigest(),
        "fixed_pca_fit_cells": int(len(target.cell_ids)),
        "fixed_pca_fit_donors": sorted(np.unique(target.donors).astype(str).tolist()),
        "joint_pca_fit_cells": int(len(query.cell_ids) + len(target.cell_ids)),
        "query_used_for_feature_ranking": False,
        "query_used_for_fixed_pca": False,
    }
    return pd.concat(frames, ignore_index=True), features, diagnostics


def _validate_support(support: pd.DataFrame, quota: int = 8) -> None:
    leaked = FORBIDDEN_SUPPORT_COLUMNS.intersection(support.columns)
    if leaked:
        raise AssertionError(f"Outcome metadata leaked into support: {sorted(leaked)}")
    required = {
        "scope",
        "target_dataset",
        "method",
        "src_index",
        "dst_index",
        "src_cell_id",
        "dst_cell_id",
        "src_donor",
        "dst_donor",
        "rank",
    }
    if missing := required.difference(support.columns):
        raise ValueError(f"Support columns missing: {sorted(missing)}")
    counts = support.groupby(
        ["scope", "method", "src_index", "dst_donor"], observed=True
    ).size()
    if counts.empty or not (counts == quota).all():
        raise AssertionError(
            "Every method must have exactly eight edges per source x target donor"
        )
    methods = support.groupby("scope", observed=True)["method"].unique()
    if any(set(values.tolist()) != set(METHODS) for values in methods):
        raise AssertionError("Every scope must contain the frozen method inventory")
    duplicates = support.duplicated(
        ["scope", "method", "src_index", "dst_donor", "dst_index"]
    )
    if duplicates.any():
        raise AssertionError("A method selected duplicate targets within a donor block")


def _construct_support(
    query: ExpressionAsset,
    marmoset: ExpressionAsset,
    macaque: ExpressionAsset,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, object]]]:
    primary, primary_features, primary_diagnostics = _scope_support(
        scope=PRIMARY_SCOPE,
        query=query,
        target=marmoset,
        target_dataset="graph3_marmoset_mtg",
        seed=seed,
    )
    secondary, secondary_features, secondary_diagnostics = _scope_support(
        scope=SECONDARY_SCOPE,
        query=query,
        target=macaque,
        target_dataset="graph3_macaque_mtg",
        seed=seed,
    )
    support = pd.concat((primary, secondary), ignore_index=True)
    support = support.sort_values(
        ["scope", "method", "src_index", "dst_donor", "rank"],
        kind="mergesort",
    ).reset_index(drop=True)
    _validate_support(support, quota=8)
    features = pd.concat((primary_features, secondary_features), ignore_index=True)
    return support, features, [primary_diagnostics, secondary_diagnostics]


def _load_query_endpoint_only(
    path: Path, original_indices: np.ndarray, expected_cell_ids: np.ndarray
) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        cell_ids = _read_index(handle, "obs")
        terms = _read_column(handle, "obs", "cell_type_ontology_term_id")
    if not np.array_equal(cell_ids[original_indices].astype(str), expected_cell_ids):
        raise ValueError("Query endpoint pass does not align to sampled support cells")
    return terms[original_indices].astype(str)


def _load_target_endpoint_only(
    path: Path, expected_cell_ids: np.ndarray
) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        cell_ids = _read_index(handle, "obs")
        terms = _read_column(handle, "obs", "cell_type_ontology_term_id")
    if not np.array_equal(cell_ids.astype(str), expected_cell_ids):
        raise ValueError("Target endpoint pass does not align to support cells")
    return terms.astype(str)


def _compatibility_lookup(
    query_terms: np.ndarray,
    target_terms: np.ndarray,
    ontology: OntologyIndex,
    distance_cap: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    inventory = sorted(set(query_terms.tolist()).union(target_terms.tolist()))
    code = {term: index for index, term in enumerate(inventory)}
    query_codes = np.asarray([code[term] for term in query_terms], dtype=np.int32)
    target_codes = np.asarray([code[term] for term in target_terms], dtype=np.int32)
    exact = np.eye(len(inventory), dtype=np.float32)
    compatible = np.zeros((len(inventory), len(inventory)), dtype=np.float32)
    for left, source in enumerate(inventory):
        distances = ontology.distances_from(source, distance_cap)
        for right, target in enumerate(inventory):
            compatible[left, right] = float(target in distances)
    return query_codes, target_codes, compatible, exact


def _attach_outcomes(
    support: pd.DataFrame,
    query_terms: np.ndarray,
    target_terms: dict[str, np.ndarray],
    ontology: OntologyIndex,
) -> pd.DataFrame:
    result = support.copy()
    distance_values = np.full(len(result), np.nan, dtype=np.float32)
    exact_values = np.full(len(result), np.nan, dtype=np.float32)
    for dataset, terms in target_terms.items():
        mask = result["target_dataset"].eq(dataset).to_numpy()
        if not mask.any():
            continue
        query_codes, target_codes, compatible, exact = _compatibility_lookup(
            query_terms, terms, ontology, distance_cap=2
        )
        source = result.loc[mask, "src_index"].to_numpy(dtype=np.int64)
        destination = result.loc[mask, "dst_index"].to_numpy(dtype=np.int64)
        distance_values[mask] = compatible[
            query_codes[source], target_codes[destination]
        ]
        exact_values[mask] = exact[query_codes[source], target_codes[destination]]
    if not np.isfinite(distance_values).all() or not np.isfinite(exact_values).all():
        raise ValueError("Some hidden outcomes were not attached")
    result[PRIMARY_ENDPOINT] = distance_values
    result[NARROW_ENDPOINT] = exact_values
    return result


def _source_and_block_metrics(
    outcomes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    source_frames: list[pd.DataFrame] = []
    for endpoint in ENDPOINTS:
        source = (
            outcomes.groupby(
                [
                    "scope",
                    "method",
                    "src_donor",
                    "dst_donor",
                    "src_index",
                    "src_cell_id",
                ],
                observed=True,
            )[endpoint]
            .mean()
            .rename("precision")
            .reset_index()
        )
        source["endpoint"] = endpoint
        source_frames.append(source)
    source_metrics = pd.concat(source_frames, ignore_index=True)
    block_metrics = (
        source_metrics.groupby(
            ["scope", "endpoint", "method", "src_donor", "dst_donor"],
            observed=True,
        )
        .agg(precision=("precision", "mean"), n_sources=("src_index", "size"))
        .reset_index()
    )
    return source_metrics, block_metrics


def _paired_two_way_bootstrap(
    source_metrics: pd.DataFrame,
    replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired two-way donor bootstrap followed by source-cell resampling."""

    if replicates < 1:
        raise ValueError("replicates must be positive")
    metric_rows: list[dict[str, object]] = []
    delta_rows: list[dict[str, object]] = []
    scope_inventory = sorted(source_metrics["scope"].unique())
    for scope_index, scope in enumerate(scope_inventory):
        for endpoint_index, endpoint in enumerate(ENDPOINTS):
            scoped = source_metrics[
                source_metrics["scope"].eq(scope)
                & source_metrics["endpoint"].eq(endpoint)
            ]
            pivot = scoped.pivot_table(
                index=["src_donor", "dst_donor", "src_index"],
                columns="method",
                values="precision",
                aggfunc="first",
            ).reindex(columns=list(METHODS))
            if pivot.empty or pivot.isna().any().any():
                raise ValueError("Methods do not share all donor-block source cells")
            source_donors = sorted(
                pivot.index.get_level_values("src_donor").unique()
            )
            target_donors = sorted(
                pivot.index.get_level_values("dst_donor").unique()
            )
            cubes: list[np.ndarray] = []
            source_cell_counts: list[int] = []
            for source_donor in source_donors:
                donor_blocks: list[np.ndarray] = []
                donor_index: np.ndarray | None = None
                for target_donor in target_donors:
                    block = pivot.xs(
                        (source_donor, target_donor),
                        level=("src_donor", "dst_donor"),
                    ).sort_index()
                    block_index = block.index.to_numpy(dtype=np.int64)
                    if donor_index is None:
                        donor_index = block_index
                    elif not np.array_equal(donor_index, block_index):
                        raise ValueError("Source cells differ across target donors")
                    donor_blocks.append(block.to_numpy(dtype=np.float64))
                assert donor_index is not None
                source_cell_counts.append(len(donor_index))
                cubes.append(np.stack(donor_blocks, axis=1))

            point = np.mean([cube.mean(axis=0) for cube in cubes], axis=(0, 1))
            rng = np.random.default_rng(
                np.random.SeedSequence([seed, scope_index, endpoint_index])
            )
            n_source = len(source_donors)
            n_target = len(target_donors)
            n_methods = len(METHODS)
            source_draw = rng.integers(0, n_source, size=(replicates, n_source))
            target_draw = rng.integers(0, n_target, size=(replicates, n_target))
            cell_means = np.empty(
                (replicates, n_source, n_target, n_methods), dtype=np.float64
            )
            batch_size = 32
            for source_slot in range(n_source):
                for source_index, cube in enumerate(cubes):
                    selected_replicates = np.flatnonzero(
                        source_draw[:, source_slot] == source_index
                    )
                    n_cells = cube.shape[0]
                    for start in range(0, len(selected_replicates), batch_size):
                        replicate_batch = selected_replicates[
                            start : start + batch_size
                        ]
                        sampled_cells = rng.integers(
                            0, n_cells, size=(len(replicate_batch), n_cells)
                        )
                        cell_means[replicate_batch, source_slot] = cube[
                            sampled_cells
                        ].mean(axis=1)

            values = np.zeros((replicates, n_methods), dtype=np.float64)
            replicate_index = np.arange(replicates)
            for source_slot in range(n_source):
                for target_slot in range(n_target):
                    values += cell_means[
                        replicate_index,
                        source_slot,
                        target_draw[:, target_slot],
                        :,
                    ]
            values /= float(n_source * n_target)

            for method_index, method in enumerate(METHODS):
                draws = values[:, method_index]
                metric_rows.append(
                    {
                        "scope": scope,
                        "endpoint": endpoint,
                        "method": method,
                        "donor_pair_macro_precision": float(point[method_index]),
                        "ci95_low": float(np.quantile(draws, 0.025)),
                        "ci95_high": float(np.quantile(draws, 0.975)),
                        "n_source_donors": n_source,
                        "n_target_donors": n_target,
                        "n_source_cells": int(sum(source_cell_counts)),
                    }
                )
            for left, right in COMPARISONS:
                left_index = METHODS.index(left)
                right_index = METHODS.index(right)
                draws = values[:, left_index] - values[:, right_index]
                delta_rows.append(
                    {
                        "scope": scope,
                        "endpoint": endpoint,
                        "left": left,
                        "right": right,
                        "precision_delta": float(
                            point[left_index] - point[right_index]
                        ),
                        "ci95_low": float(np.quantile(draws, 0.025)),
                        "ci95_high": float(np.quantile(draws, 0.975)),
                    }
                )
    return pd.DataFrame(metric_rows), pd.DataFrame(delta_rows)


def _donor_axis_deltas(source_metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    scoped = source_metrics[
        source_metrics["endpoint"].eq(PRIMARY_ENDPOINT)
        & source_metrics["method"].isin(
            ["fixed_target_pca_knn_1200", "direct_cosine_knn_4000"]
        )
    ]
    pivot = scoped.pivot_table(
        index=[
            "scope",
            "src_donor",
            "dst_donor",
            "src_index",
            "src_cell_id",
        ],
        columns="method",
        values="precision",
        aggfunc="first",
    )
    pivot["delta"] = (
        pivot["fixed_target_pca_knn_1200"]
        - pivot["direct_cosine_knn_4000"]
    )
    frame = pivot.reset_index()
    for scope in sorted(frame["scope"].unique()):
        local = frame[frame["scope"].eq(scope)]
        for donor, values in local.groupby("src_donor", observed=True):
            rows.append(
                {
                    "scope": scope,
                    "endpoint": PRIMARY_ENDPOINT,
                    "axis": "query_donor",
                    "donor": donor,
                    "precision_delta": float(values["delta"].mean()),
                }
            )
        for donor, values in local.groupby("dst_donor", observed=True):
            rows.append(
                {
                    "scope": scope,
                    "endpoint": PRIMARY_ENDPOINT,
                    "axis": "target_donor",
                    "donor": donor,
                    "precision_delta": float(values["delta"].mean()),
                }
            )
    return pd.DataFrame(rows)


def _destination_matrix(
    support: pd.DataFrame,
    method: str,
    target_donor: str,
    n_query_cells: int,
    quota: int,
) -> np.ndarray:
    block = support[
        support["method"].eq(method) & support["dst_donor"].eq(target_donor)
    ].sort_values(["src_index", "rank"], kind="mergesort")
    expected = np.repeat(np.arange(n_query_cells, dtype=np.int64), quota)
    if not np.array_equal(block["src_index"].to_numpy(dtype=np.int64), expected):
        raise ValueError("Permutation matrix lacks an exact source quota")
    return block["dst_index"].to_numpy(dtype=np.int64).reshape(
        n_query_cells, quota
    )


def _donor_stratified_permutations(
    support: pd.DataFrame,
    block_metrics: pd.DataFrame,
    query: ExpressionAsset,
    targets: dict[str, ExpressionAsset],
    query_terms: np.ndarray,
    target_terms: dict[str, np.ndarray],
    ontology: OntologyIndex,
    permutations: int,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    query_groups = [
        np.flatnonzero(query.donors == donor)
        for donor in sorted(np.unique(query.donors).astype(str).tolist())
    ]
    for scope_index, scope in enumerate(sorted(support["scope"].unique())):
        scoped = support[support["scope"].eq(scope)]
        dataset = str(scoped["target_dataset"].iat[0])
        target = targets[dataset]
        terms = target_terms[dataset]
        query_codes, target_codes, compatible, exact = _compatibility_lookup(
            query_terms, terms, ontology, distance_cap=2
        )
        target_donors = sorted(np.unique(target.donors).astype(str).tolist())
        target_groups = [
            np.flatnonzero(target.donors == donor) for donor in target_donors
        ]
        matrices = {
            (method, donor): _destination_matrix(
                scoped, method, donor, len(query.cell_ids), quota=8
            )
            for method in PERMUTATION_METHODS
            for donor in target_donors
        }
        null = {
            (method, endpoint): np.empty(permutations, dtype=np.float64)
            for method in PERMUTATION_METHODS
            for endpoint in ENDPOINTS
        }
        rng = np.random.default_rng(np.random.SeedSequence([seed, scope_index, 991]))
        for replicate in range(permutations):
            permuted_query = query_codes.copy()
            permuted_target = target_codes.copy()
            for indices in query_groups:
                permuted_query[indices] = rng.permutation(permuted_query[indices])
            for indices in target_groups:
                permuted_target[indices] = rng.permutation(permuted_target[indices])
            for method in PERMUTATION_METHODS:
                distance_blocks: list[float] = []
                exact_blocks: list[float] = []
                for donor in target_donors:
                    destination = matrices[(method, donor)]
                    distance_source = compatible[
                        permuted_query[:, None], permuted_target[destination]
                    ].mean(axis=1)
                    exact_source = exact[
                        permuted_query[:, None], permuted_target[destination]
                    ].mean(axis=1)
                    distance_blocks.extend(
                        float(distance_source[indices].mean())
                        for indices in query_groups
                    )
                    exact_blocks.extend(
                        float(exact_source[indices].mean()) for indices in query_groups
                    )
                null[(method, PRIMARY_ENDPOINT)][replicate] = float(
                    np.mean(distance_blocks)
                )
                null[(method, NARROW_ENDPOINT)][replicate] = float(
                    np.mean(exact_blocks)
                )
        for method in PERMUTATION_METHODS:
            for endpoint in ENDPOINTS:
                observed = float(
                    block_metrics[
                        block_metrics["scope"].eq(scope)
                        & block_metrics["endpoint"].eq(endpoint)
                        & block_metrics["method"].eq(method)
                    ]["precision"].mean()
                )
                values = null[(method, endpoint)]
                rows.append(
                    {
                        "scope": scope,
                        "endpoint": endpoint,
                        "method": method,
                        "observed_donor_pair_macro_precision": observed,
                        "null_mean": float(values.mean()),
                        "null_ci95_low": float(np.quantile(values, 0.025)),
                        "null_ci95_high": float(np.quantile(values, 0.975)),
                        "p_greater_equal": float(
                            (1 + np.sum(values >= observed - 1e-12))
                            / (permutations + 1)
                        ),
                    }
                )
    return pd.DataFrame(rows)


def _decision(
    deltas: pd.DataFrame,
    donor_axis: pd.DataFrame,
    controls: pd.DataFrame,
    query: ExpressionAsset,
    primary_target: ExpressionAsset,
) -> dict[str, object]:
    comparison = (
        "fixed_target_pca_knn_1200",
        "direct_cosine_knn_4000",
    )
    indexed = deltas.set_index(["scope", "endpoint", "left", "right"])
    primary = indexed.loc[(PRIMARY_SCOPE, PRIMARY_ENDPOINT, *comparison)]
    secondary = indexed.loc[(SECONDARY_SCOPE, PRIMARY_ENDPOINT, *comparison)]
    semantic = controls[
        controls["scope"].eq(PRIMARY_SCOPE)
        & controls["endpoint"].eq(PRIMARY_ENDPOINT)
        & controls["method"].eq("fixed_target_pca_knn_1200")
    ].iloc[0]
    primary_axes = donor_axis[
        donor_axis["scope"].eq(PRIMARY_SCOPE)
        & donor_axis["endpoint"].eq(PRIMARY_ENDPOINT)
    ]
    semantic_pass = bool(float(semantic["p_greater_equal"]) <= 0.01)
    primary_pass = bool(
        float(primary["ci95_low"]) > 0.0
        and not primary_axes.empty
        and (primary_axes["precision_delta"] > 0.0).all()
    )
    secondary_pass = bool(float(secondary["ci95_low"]) > 0.0)
    replication_pass = bool(
        len(np.unique(query.donors)) >= 4
        and len(np.unique(primary_target.donors)) >= 3
    )
    return {
        "semantic_signal_passed": semantic_pass,
        "fixed_reference_value_primary_passed": primary_pass,
        "same_species_replication_passed": secondary_pass,
        "biological_replication_passed": replication_pass,
        "full_fixed_external_query_claim_passed": bool(
            semantic_pass and primary_pass and secondary_pass and replication_pass
        ),
        "external_query_cohort": True,
        "external_target_atlas": False,
        "target_atlas_reused": True,
        "primary_query_donors": int(len(np.unique(query.donors))),
        "primary_target_donors": int(len(np.unique(primary_target.donors))),
    }


def _outcome_inventory(
    query_terms: np.ndarray, target_terms: dict[str, np.ndarray]
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for dataset, terms in (("query_rhesus_dlpfc", query_terms), *target_terms.items()):
        values, counts = np.unique(terms.astype(str), return_counts=True)
        rows.extend(
            {
                "dataset": dataset,
                "cell_type_ontology_term_id": str(value),
                "cells": int(count),
            }
            for value, count in zip(values, counts)
        )
    return pd.DataFrame(rows)


def _posthoc_term_robustness(
    source_metrics: pd.DataFrame,
    query_terms: np.ndarray,
    target_terms: dict[str, np.ndarray],
    target_donors: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Descriptive post-hoc audit; never feeds a frozen gate or method choice."""

    methods = ("fixed_target_pca_knn_1200", "direct_cosine_knn_4000")
    selected = source_metrics[source_metrics["method"].isin(methods)].copy()
    selected["query_ontology_term"] = query_terms[
        selected["src_index"].to_numpy(dtype=np.int64)
    ]
    pivot = selected.pivot_table(
        index=[
            "scope",
            "endpoint",
            "src_donor",
            "dst_donor",
            "src_index",
            "query_ontology_term",
        ],
        columns="method",
        values="precision",
        aggfunc="first",
    ).reset_index()
    if pivot[list(methods)].isna().any().any():
        raise ValueError("Post-hoc methods do not share all source-donor blocks")
    pivot["delta"] = pivot[methods[0]] - pivot[methods[1]]
    rows: list[dict[str, object]] = []
    scope_to_dataset = {
        PRIMARY_SCOPE: "graph3_marmoset_mtg",
        SECONDARY_SCOPE: "graph3_macaque_mtg",
    }
    for scope in sorted(pivot["scope"].unique()):
        dataset = scope_to_dataset[scope]
        target_values = target_terms[dataset].astype(str)
        target_donor_values = target_donors[dataset].astype(str)
        for term in sorted(np.unique(query_terms).astype(str).tolist()):
            term_mask = query_terms.astype(str) == term
            query_indices = np.flatnonzero(term_mask)
            target_mask = target_values == term
            target_donors_with_term = int(
                len(np.unique(target_donor_values[target_mask]))
            )
            row: dict[str, object] = {
                "summary_type": "ontology_term",
                "scope": scope,
                "query_ontology_term": term,
                "query_cells": int(len(query_indices)),
                "query_donors": int(
                    pivot[
                        pivot["scope"].eq(scope)
                        & pivot["src_index"].isin(query_indices)
                    ]["src_donor"].nunique()
                ),
                "target_exact_term_cells": int(target_mask.sum()),
                "target_exact_term_available": bool(target_mask.any()),
                "target_exact_term_donors": target_donors_with_term,
            }
            for endpoint in ENDPOINTS:
                local = pivot[
                    pivot["scope"].eq(scope)
                    & pivot["endpoint"].eq(endpoint)
                    & pivot["query_ontology_term"].eq(term)
                ]
                prefix = "distance2" if endpoint == PRIMARY_ENDPOINT else "exact_id"
                row[f"fixed_{prefix}_precision"] = float(local[methods[0]].mean())
                row[f"cosine4000_{prefix}_precision"] = float(
                    local[methods[1]].mean()
                )
                row[f"{prefix}_delta"] = float(local["delta"].mean())
            rows.append(row)

        term_frame = pd.DataFrame(
            [row for row in rows if row["scope"] == scope and row["summary_type"] == "ontology_term"]
        )
        for summary_type, weights in (
            ("cell_weighted", term_frame["query_cells"].to_numpy(dtype=float)),
            ("term_macro", np.ones(len(term_frame), dtype=float)),
        ):
            aggregate: dict[str, object] = {
                "summary_type": summary_type,
                "scope": scope,
                "query_ontology_term": f"__{summary_type.upper()}__",
                "query_cells": int(term_frame["query_cells"].sum()),
                "query_donors": int(
                    pivot[pivot["scope"].eq(scope)]["src_donor"].nunique()
                ),
                "target_exact_term_cells": int(
                    term_frame["target_exact_term_cells"].sum()
                ),
                "target_exact_term_available": bool(
                    term_frame["target_exact_term_available"].all()
                ),
                "target_exact_term_donors": int(
                    len(np.unique(target_donor_values))
                ),
            }
            for column in (
                "fixed_distance2_precision",
                "cosine4000_distance2_precision",
                "distance2_delta",
                "fixed_exact_id_precision",
                "cosine4000_exact_id_precision",
                "exact_id_delta",
            ):
                aggregate[column] = float(
                    np.average(term_frame[column].to_numpy(dtype=float), weights=weights)
                )
            rows.append(aggregate)

    result = pd.DataFrame(rows)
    audit: dict[str, object] = {
        "analysis_status": "post_hoc_descriptive",
        "affects_frozen_gates": False,
        "author_class_labels_used": False,
        "grouping": "query cell_type_ontology_term_id",
        "scopes": {},
    }
    for scope in sorted(result["scope"].unique()):
        terms = result[
            result["scope"].eq(scope) & result["summary_type"].eq("ontology_term")
        ].copy()
        largest = terms.sort_values(
            ["query_cells", "query_ontology_term"], ascending=[False, True]
        ).iloc[0]
        total_cells = float(terms["query_cells"].sum())
        weighted_numerator = (
            terms["query_cells"] * terms["distance2_delta"]
        ).to_numpy(dtype=float)
        total_delta_numerator = float(weighted_numerator.sum())
        positive = np.maximum(weighted_numerator, 0.0)
        denominator = float(positive.sum())
        maximum_positive_share = (
            float(positive.max() / denominator) if denominator > 0 else math.nan
        )
        largest_index = int(terms.index.get_loc(largest.name))
        largest_term_contribution_fraction = (
            float(weighted_numerator[largest_index] / total_delta_numerator)
            if abs(total_delta_numerator) > 1e-12
            else math.nan
        )
        leave_one_out: list[float] = []
        for index in range(len(terms)):
            retained = np.arange(len(terms)) != index
            retained_cells = terms["query_cells"].to_numpy(dtype=float)[retained]
            if retained_cells.sum() > 0:
                leave_one_out.append(
                    float(
                        np.average(
                            terms["distance2_delta"].to_numpy(dtype=float)[retained],
                            weights=retained_cells,
                        )
                    )
                )
        without_largest = terms[
            ~terms["query_ontology_term"].eq(largest["query_ontology_term"])
        ]
        audit["scopes"][scope] = {
            "ontology_terms": int(len(terms)),
            "positive_delta_terms": int((terms["distance2_delta"] > 0).sum()),
            "largest_term": str(largest["query_ontology_term"]),
            "largest_term_cells": int(largest["query_cells"]),
            "largest_term_cell_fraction": float(largest["query_cells"] / total_cells),
            "largest_term_contribution_fraction_of_total_delta": largest_term_contribution_fraction,
            "maximum_positive_term_contribution_share": maximum_positive_share,
            "cell_weighted_delta_without_largest_term": float(
                np.average(
                    without_largest["distance2_delta"],
                    weights=without_largest["query_cells"],
                )
            ),
            "minimum_leave_one_term_out_cell_weighted_delta": float(
                min(leave_one_out)
            ),
            "terms_with_exact_target_coverage": int(
                terms["target_exact_term_available"].sum()
            ),
        }
    return result, audit


def _write_posthoc_term_robustness(
    output_dir: Path,
    source_metrics: pd.DataFrame,
    query_terms: np.ndarray,
    target_terms: dict[str, np.ndarray],
    target_donors: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, dict[str, object]]:
    frame, audit = _posthoc_term_robustness(
        source_metrics, query_terms, target_terms, target_donors
    )
    frame.to_csv(output_dir / "POSTHOC_CELLTYPE_ROBUSTNESS.csv", index=False)
    lines = [
        "# Post-hoc Cell Ontology robustness audit",
        "",
        "**Status: post-hoc descriptive. This analysis does not change, select, or",
        "support any frozen gate.** Support and all primary results were already fixed.",
        "No author class/subclass label was used; groups are sampled-query",
        "`cell_type_ontology_term_id` values read only after support freeze.",
        "",
        "## Aggregate robustness",
        "",
        "| Scope | Average | Fixed distance<=2 | 4k cosine | Delta | Fixed exact ID | 4k exact ID | Exact-covered terms |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    aggregate = frame[frame["summary_type"].isin(["cell_weighted", "term_macro"])]
    for row in aggregate.itertuples(index=False):
        scope_audit = audit["scopes"][row.scope]
        lines.append(
            f"| {row.scope} | {row.summary_type} | {row.fixed_distance2_precision:.4f} | "
            f"{row.cosine4000_distance2_precision:.4f} | {row.distance2_delta:+.4f} | "
            f"{row.fixed_exact_id_precision:.4f} | {row.cosine4000_exact_id_precision:.4f} | "
            f"{scope_audit['terms_with_exact_target_coverage']}/{scope_audit['ontology_terms']} |"
        )
    lines.extend(
        [
            "",
            "## Driver audit",
            "",
            "| Scope | Positive terms | Largest term (cells) | Largest cell share | Largest-term share of total delta | Max positive-term share | Delta without largest | Minimum leave-one-term-out delta |",
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for scope, values in audit["scopes"].items():
        lines.append(
            f"| {scope} | {values['positive_delta_terms']}/{values['ontology_terms']} | "
            f"{values['largest_term']} ({values['largest_term_cells']}) | "
            f"{values['largest_term_cell_fraction']:.4f} | "
            f"{values['largest_term_contribution_fraction_of_total_delta']:.4f} | "
            f"{values['maximum_positive_term_contribution_share']:.4f} | "
            f"{values['cell_weighted_delta_without_largest_term']:+.4f} | "
            f"{values['minimum_leave_one_term_out_cell_weighted_delta']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "A positive delta after removing the largest term and a positive minimum",
            "leave-one-term-out delta argue against a result caused solely by one large",
            "ontology group. Term-level signs remain descriptive because ontology terms",
            "are not independent animals and rare terms can be noisy.",
            "",
            "## Per-term distance and exact-ID coverage",
            "",
            "| Scope | Query term | Cells | Donors | Exact target cells | Fixed distance<=2 | 4k cosine | Delta | Fixed exact ID | 4k exact ID |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    terms = frame[frame["summary_type"].eq("ontology_term")].sort_values(
        ["scope", "query_cells", "query_ontology_term"],
        ascending=[True, False, True],
    )
    for row in terms.itertuples(index=False):
        lines.append(
            f"| {row.scope} | {row.query_ontology_term} | {row.query_cells} | "
            f"{row.query_donors} | {row.target_exact_term_cells} | "
            f"{row.fixed_distance2_precision:.4f} | {row.cosine4000_distance2_precision:.4f} | "
            f"{row.distance2_delta:+.4f} | {row.fixed_exact_id_precision:.4f} | "
            f"{row.cosine4000_exact_id_precision:.4f} |"
        )
    lines.extend(
        [
            "",
            "`target_exact_term_cells=0` means exact-ID evaluation for that query term",
            "cannot succeed in that target scope; distance<=2 remains the frozen primary",
            "endpoint precisely because compatible annotations may differ in granularity.",
            "",
            "Structured values are in `POSTHOC_CELLTYPE_ROBUSTNESS.csv`.",
            "",
            "```json",
            json.dumps(audit, indent=2, sort_keys=True),
            "```",
            "",
        ]
    )
    (output_dir / "POSTHOC_CELLTYPE_ROBUSTNESS.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return frame, audit


def _asset_inventory(
    query: ExpressionAsset,
    marmoset: ExpressionAsset,
    macaque: ExpressionAsset,
    hashes: dict[str, str],
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "asset": "Independent rhesus dlPFC query",
                "path": str(query.path.resolve()),
                "species": query.species,
                "region": "dorsolateral prefrontal cortex",
                "cells_used": len(query.cell_ids),
                "donors": ",".join(sorted(np.unique(query.donors))),
                "expression_source": "raw.X integer counts",
                "used_in_prior_graph3": False,
                "external_query": True,
                "sha256": hashes["query"],
            },
            {
                "asset": "Graph3 marmoset MTG target",
                "path": str(marmoset.path.resolve()),
                "species": marmoset.species,
                "region": "middle temporal gyrus",
                "cells_used": len(marmoset.cell_ids),
                "donors": ",".join(sorted(np.unique(marmoset.donors))),
                "expression_source": "X integer counts",
                "used_in_prior_graph3": True,
                "external_query": False,
                "sha256": hashes["primary_target"],
            },
            {
                "asset": "Graph3 macaque MTG target",
                "path": str(macaque.path.resolve()),
                "species": macaque.species,
                "region": "middle temporal gyrus",
                "cells_used": len(macaque.cell_ids),
                "donors": ",".join(sorted(np.unique(macaque.donors))),
                "expression_source": "X integer counts",
                "used_in_prior_graph3": True,
                "external_query": False,
                "sha256": hashes["secondary_target"],
            },
        ]
    )


def _format_table(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for row in frame.itertuples(index=False):
        values: list[str] = []
        for column in columns:
            value = getattr(row, column)
            if isinstance(value, (float, np.floating)):
                values.append(f"{float(value):.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def _write_report(
    output_dir: Path,
    metrics: pd.DataFrame,
    deltas: pd.DataFrame,
    donor_axis: pd.DataFrame,
    controls: pd.DataFrame,
    decision: dict[str, object],
    support_hash: str,
    protocol_hash: str,
    diagnostics: list[dict[str, object]],
) -> None:
    primary_metrics = metrics[
        metrics["scope"].eq(PRIMARY_SCOPE)
        & metrics["endpoint"].eq(PRIMARY_ENDPOINT)
    ][
        [
            "method",
            "donor_pair_macro_precision",
            "ci95_low",
            "ci95_high",
        ]
    ]
    secondary_metrics = metrics[
        metrics["scope"].eq(SECONDARY_SCOPE)
        & metrics["endpoint"].eq(PRIMARY_ENDPOINT)
    ][
        [
            "method",
            "donor_pair_macro_precision",
            "ci95_low",
            "ci95_high",
        ]
    ]
    fixed_deltas = deltas[
        deltas["endpoint"].eq(PRIMARY_ENDPOINT)
        & deltas["left"].eq("fixed_target_pca_knn_1200")
        & deltas["right"].eq("direct_cosine_knn_4000")
    ][["scope", "precision_delta", "ci95_low", "ci95_high"]]
    narrow = metrics[metrics["endpoint"].eq(NARROW_ENDPOINT)][
        ["scope", "method", "donor_pair_macro_precision", "ci95_low", "ci95_high"]
    ]
    lines = [
        "# Pre-frozen independent rhesus dlPFC fixed-reference experiment",
        "",
        "## Outcome",
        "",
        "This run evaluates a label-hidden external rhesus dlPFC query against the",
        "previously used Graph3 MTG targets. It is an external-query experiment only;",
        "the target atlas is reused and is not an independent target confirmation.",
        "",
        "Exactly 2,000 cells per query donor (8,000 total; four animals) were selected",
        "by the frozen SHA-256 obs-name rule. Query support used integer `raw.X` counts;",
        "query `X` was never used. Features and the primary PCA were selected and fitted",
        "with equal donor weight on target cells only. The transductive PCA arm is a",
        "separately reported sensitivity and cannot substitute for the fixed gate.",
        "",
        "All support edges were written and hashed before Cell Ontology terms were read",
        "in a separate pass. Author class, subclass and subtype labels were never used.",
        "",
        f"- Frozen protocol SHA-256: `{protocol_hash}`",
        f"- Pre-outcome support SHA-256: `{support_hash}`",
        "",
        "## Primary cross-species scope",
        "",
        "Endpoint: undirected Cell Ontology distance <= 2. Point estimates equally",
        "average query-donor x target-donor blocks. Intervals use 10,000 paired",
        "two-way donor bootstrap replicates followed by source-cell resampling.",
        "",
        *_format_table(
            primary_metrics,
            ["method", "donor_pair_macro_precision", "ci95_low", "ci95_high"],
        ),
        "",
        "## Same-species replication scope",
        "",
        *_format_table(
            secondary_metrics,
            ["method", "donor_pair_macro_precision", "ci95_low", "ci95_high"],
        ),
        "",
        "## Fixed-reference deltas",
        "",
        "Positive values favor fixed target-only PCA over direct 4,000-gene cosine.",
        "",
        *_format_table(
            fixed_deltas, ["scope", "precision_delta", "ci95_low", "ci95_high"]
        ),
        "",
        "## Donor-axis replication audit",
        "",
        *_format_table(
            donor_axis[donor_axis["scope"].eq(PRIMARY_SCOPE)],
            ["axis", "donor", "precision_delta"],
        ),
        "",
        "## Donor-stratified ontology permutations",
        "",
        "Query and target ontology terms were independently permuted within donor",
        "1,000 times while support remained fixed.",
        "",
        *_format_table(
            controls,
            [
                "scope",
                "endpoint",
                "method",
                "observed_donor_pair_macro_precision",
                "null_mean",
                "p_greater_equal",
            ],
        ),
        "",
        "## Narrow exact-ID sensitivity",
        "",
        "Exact ontology-ID equality is not used for the same-species replication gate",
        "because compatible author annotations can use different ontology granularity.",
        "",
        *_format_table(
            narrow,
            [
                "scope",
                "method",
                "donor_pair_macro_precision",
                "ci95_low",
                "ci95_high",
            ],
        ),
        "",
        "## Frozen gates",
        "",
        f"- Semantic signal: **{decision['semantic_signal_passed']}**.",
        f"- Fixed-reference primary value: **{decision['fixed_reference_value_primary_passed']}**.",
        f"- Same-species replication: **{decision['same_species_replication_passed']}**.",
        f"- Biological replication (4 x 3 donors): **{decision['biological_replication_passed']}**.",
        f"- Full fixed external-query claim: **{decision['full_fixed_external_query_claim_passed']}**.",
        "",
        "## Claim boundary",
        "",
        "A passing run supports fixed-reference recovery of broad static cortical cell",
        "state ontology under study, region and species shift. It does not establish an",
        "independent target atlas, a new taxonomy, molecular-function transfer, DOGMA",
        "topology/posterior value, lineage, migration, temporal transport or causality.",
        "Cells and edges are not additional biological replicates.",
        "",
        "## Support diagnostics",
        "",
        "```json",
        json.dumps(diagnostics, indent=2, sort_keys=True),
        "```",
        "",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, object]:
    protocol_bytes = args.protocol.read_bytes()
    protocol_hash = hashlib.sha256(protocol_bytes).hexdigest()
    protocol = _validate_protocol(protocol_bytes, args)
    hashes = _validate_asset_hashes(protocol, args)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    assets = dict(protocol["assets"])
    query, sampling_audit = _load_sampled_query(args.query, protocol)
    primary_spec = dict(assets["primary_target"])
    secondary_spec = dict(assets["secondary_target"])
    marmoset = _load_target(
        args.marmoset_mtg,
        "graph3_marmoset_mtg",
        str(primary_spec["species"]),
        int(primary_spec["cells"]),
        primary_spec["donors"],
    )
    macaque = _load_target(
        args.macaque_mtg,
        "graph3_macaque_mtg",
        str(secondary_spec["species"]),
        int(secondary_spec["cells"]),
        secondary_spec["donors"],
    )
    sampling_audit.to_csv(output_dir / "query_sampling.csv", index=False)
    asset_inventory = _asset_inventory(query, marmoset, macaque, hashes)
    asset_inventory.to_csv(output_dir / "asset_inventory.csv", index=False)

    support, selected_features, diagnostics = _construct_support(
        query, marmoset, macaque, args.seed
    )
    selected_features.to_csv(output_dir / "selected_features.csv", index=False)
    support_path = output_dir / "support_edges_pre_outcome.csv.gz"
    support.to_csv(support_path, index=False, compression="gzip")
    support_hash = _sha256(support_path)
    support_audit = {
        "protocol_sha256": protocol_hash,
        "support_sha256": support_hash,
        "rows": int(len(support)),
        "query_cells": int(len(query.cell_ids)),
        "methods": list(METHODS),
        "edges_per_source_target_donor": 8,
        "outcome_columns_present": sorted(
            FORBIDDEN_SUPPORT_COLUMNS.intersection(support.columns)
        ),
        "diagnostics": diagnostics,
    }
    (output_dir / "SUPPORT_AUDIT_PRE_OUTCOME.json").write_text(
        json.dumps(support_audit, indent=2, sort_keys=True), encoding="utf-8"
    )

    # Outcome access begins only after the complete support artifact is persisted.
    query_terms = _load_query_endpoint_only(
        args.query, query.original_indices, query.cell_ids
    )
    target_terms = {
        "graph3_marmoset_mtg": _load_target_endpoint_only(
            args.marmoset_mtg, marmoset.cell_ids
        ),
        "graph3_macaque_mtg": _load_target_endpoint_only(
            args.macaque_mtg, macaque.cell_ids
        ),
    }
    ontology = OntologyIndex.from_owl(args.ontology)
    outcomes = _attach_outcomes(support, query_terms, target_terms, ontology)
    outcomes.to_csv(
        output_dir / "selected_edges_with_hidden_outcomes.csv.gz",
        index=False,
        compression="gzip",
    )
    outcome_inventory = _outcome_inventory(query_terms, target_terms)
    outcome_inventory.to_csv(output_dir / "outcome_inventory.csv", index=False)

    source_metrics, block_metrics = _source_and_block_metrics(outcomes)
    source_metrics.to_csv(
        output_dir / "source_metrics.csv.gz", index=False, compression="gzip"
    )
    block_metrics.to_csv(output_dir / "donor_pair_metrics.csv", index=False)
    _, posthoc_audit = _write_posthoc_term_robustness(
        output_dir,
        source_metrics,
        query_terms,
        target_terms,
        {
            "graph3_marmoset_mtg": marmoset.donors,
            "graph3_macaque_mtg": macaque.donors,
        },
    )
    method_metrics, paired_deltas = _paired_two_way_bootstrap(
        source_metrics, args.bootstrap_replicates, args.seed
    )
    method_metrics.to_csv(output_dir / "method_metrics.csv", index=False)
    paired_deltas.to_csv(output_dir / "paired_deltas.csv", index=False)
    donor_axis = _donor_axis_deltas(source_metrics)
    donor_axis.to_csv(output_dir / "donor_axis_deltas.csv", index=False)
    controls = _donor_stratified_permutations(
        support,
        block_metrics,
        query,
        {
            "graph3_marmoset_mtg": marmoset,
            "graph3_macaque_mtg": macaque,
        },
        query_terms,
        target_terms,
        ontology,
        args.permutations,
        args.seed,
    )
    controls.to_csv(output_dir / "permutation_controls.csv", index=False)
    decision = _decision(
        paired_deltas, donor_axis, controls, query, marmoset
    )

    summary: dict[str, object] = {
        "protocol_id": PROTOCOL_ID,
        "protocol_sha256": protocol_hash,
        "support_sha256": support_hash,
        "asset_hashes": hashes,
        "sampling": {
            "cells": int(len(query.cell_ids)),
            "donors": sorted(np.unique(query.donors).astype(str).tolist()),
            "cells_per_donor": sampling_audit.groupby("donor_id").size().to_dict(),
            "sampling_table_sha256": _sha256(output_dir / "query_sampling.csv"),
        },
        "support": {
            "rows": int(len(support)),
            "methods": list(METHODS),
            "scopes": sorted(support["scope"].unique().tolist()),
            "edge_quota": 8,
            "diagnostics": diagnostics,
        },
        "method_metrics": method_metrics.to_dict(orient="records"),
        "paired_deltas": paired_deltas.to_dict(orient="records"),
        "donor_axis_deltas": donor_axis.to_dict(orient="records"),
        "permutation_controls": controls.to_dict(orient="records"),
        "decision": decision,
        "posthoc_celltype_robustness": posthoc_audit,
        "claim_boundary": dict(protocol)["claim_boundary"],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    _write_report(
        output_dir,
        method_metrics,
        paired_deltas,
        donor_axis,
        controls,
        decision,
        support_hash,
        protocol_hash,
        diagnostics,
    )
    command = (
        "PYTHONPATH=dogma_code python dogma_code/run_graph3_rhesus_dlpfc_fixed_external.py "
        f"--query {args.query} --marmoset-mtg {args.marmoset_mtg} "
        f"--macaque-mtg {args.macaque_mtg} --ontology {args.ontology} "
        f"--protocol {args.protocol} --output-dir {args.output_dir} "
        f"--bootstrap-replicates {args.bootstrap_replicates} "
        f"--permutations {args.permutations} --seed {args.seed}"
    )
    (output_dir / "RUN_COMMAND.txt").write_text(command + "\n", encoding="utf-8")
    final_protocol_hash = hashlib.sha256(args.protocol.read_bytes()).hexdigest()
    if final_protocol_hash != protocol_hash:
        raise RuntimeError("Frozen protocol bytes changed during execution")
    postrun = {
        "protocol_sha256_before": protocol_hash,
        "protocol_sha256_after": final_protocol_hash,
        "protocol_unchanged": True,
        "query_expression_source": "raw.X",
        "query_X_used": False,
        "support_persisted_before_outcome_read": True,
        "support_sha256": support_hash,
        "author_labels_used": False,
        "target_atlas_reused": True,
        "external_query_only": True,
    }
    (output_dir / "POSTRUN_AUDIT.json").write_text(
        json.dumps(postrun, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
