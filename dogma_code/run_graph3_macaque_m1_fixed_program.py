from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import randomized_svd


PROTOCOL_ID = "graph3-macaque-m1-fixed-heldout-program-v1"
PRIMARY_SCOPE = "macaque_m1_to_marmoset_mtg"
SECONDARY_SCOPE = "macaque_m1_to_macaque_mtg"
METHODS = (
    "fixed_target_pca_knn_1200",
    "transductive_joint_pca_knn_1200",
    "direct_cosine_knn_1200",
    "direct_cosine_knn_4000",
    "target_donor_mean",
    "random_exact_budget",
)
EDGE_METHODS = tuple(method for method in METHODS if method != "target_donor_mean")
PRIMARY_METHOD = "fixed_target_pca_knn_1200"
COMPARATORS = ("target_donor_mean", "direct_cosine_knn_4000")
EDGE_QUOTA = 8
FORBIDDEN_SUPPORT_COLUMNS = frozenset(
    {
        "BICCN_subclass_label",
        "BICCN_cluster_label",
        "BICCN_ontology_term_id",
        "Subclass",
        "CrossSpeciesCluster",
        "cell_type",
        "cell_type_ontology_term_id",
        "layer",
        "evaluation_expression",
    }
)


@dataclass(frozen=True)
class Inventory:
    name: str
    path: Path
    species: str
    cell_ids: np.ndarray
    donors: np.ndarray
    gene_symbols: np.ndarray
    shape: tuple[int, int]


@dataclass(frozen=True)
class SupportData:
    inventory: Inventory
    genes: np.ndarray
    matrix: sparse.csr_matrix
    library_totals: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the pre-frozen target-only Graph3 held-out transcriptional "
            "program experiment."
        )
    )
    parser.add_argument("--query-m1", type=Path, required=True)
    parser.add_argument("--marmoset-mtg", type=Path, required=True)
    parser.add_argument("--macaque-mtg", type=Path, required=True)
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


def _json_dump(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _strings(values: object) -> np.ndarray:
    return np.asarray(values, dtype=str)


def _read_column(handle: h5py.File, table: str, column: str) -> np.ndarray:
    if column not in handle[table]:
        raise KeyError(f"{handle.filename}: missing {table}/{column}")
    return _strings(read_elem(handle[table][column]))


def _read_index(handle: h5py.File, table: str) -> np.ndarray:
    return _read_column(handle, table, str(handle[table].attrs["_index"]))


def _read_inventory(path: Path, name: str, species: str) -> Inventory:
    """Read identifiers and symbols, but no expression values or labels."""

    with h5py.File(path, "r") as handle:
        cell_ids = _read_index(handle, "obs")
        donors = _read_column(handle, "obs", "donor_id")
        genes = _read_column(handle, "var", "feature_name")
        encoding = str(handle["X"].attrs.get("encoding-type", ""))
        if encoding != "csr_matrix":
            raise ValueError(f"{path}: frozen runner requires CSR X, got {encoding}")
        shape = tuple(int(value) for value in handle["X"].attrs["shape"])
    if shape != (len(cell_ids), len(genes)):
        raise ValueError(f"{path}: X dimensions do not align with obs/var")
    if len(np.unique(cell_ids)) != len(cell_ids):
        raise ValueError(f"{path}: cell identifiers are not unique")
    return Inventory(name, path, species, cell_ids, donors, genes, shape)


def _symbol_index(symbols: np.ndarray) -> dict[str, int]:
    result: dict[str, int] = {}
    for index, raw in enumerate(symbols):
        symbol = str(raw).strip().upper()
        if symbol and symbol not in {"NAN", "NONE"}:
            result.setdefault(symbol, index)
    return result


def _program_inventory(
    protocol: dict[str, object],
) -> tuple[dict[str, dict[str, tuple[str, ...]]], tuple[str, ...]]:
    programs: dict[str, dict[str, tuple[str, ...]]] = {}
    flat: list[str] = []
    frozen_programs = dict(protocol["evaluation_programs"])
    metadata_keys = {"total_unique_genes", "interpretation"}
    for family, family_programs in frozen_programs.items():
        if family in metadata_keys:
            continue
        if not isinstance(family_programs, dict):
            raise ValueError(f"Frozen program family {family} is not a mapping")
        programs[str(family)] = {}
        for program, genes in dict(family_programs).items():
            canonical = tuple(str(gene).upper() for gene in genes)
            programs[str(family)][str(program)] = canonical
            flat.extend(canonical)
    if len(flat) != len(set(flat)):
        raise ValueError("Evaluation genes must be unique across frozen programs")
    expected = int(frozen_programs["total_unique_genes"])
    if len(flat) != expected:
        raise ValueError(f"Frozen evaluation inventory has {len(flat)} != {expected}")
    return programs, tuple(flat)


def _excluded_support_symbols(
    common: Iterable[str], evaluation_genes: Iterable[str]
) -> set[str]:
    exact = {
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
    exact.update(str(gene).upper() for gene in evaluation_genes)
    return {
        gene
        for gene in common
        if gene in exact
        or gene.startswith("RPL")
        or gene.startswith("RPS")
        or gene.startswith("MT-")
    }


def _validate_gene_partition(
    common: set[str], support_genes: Iterable[str], evaluation_genes: Iterable[str]
) -> None:
    support = tuple(support_genes)
    evaluation = tuple(evaluation_genes)
    overlap = set(support).intersection(evaluation)
    if overlap:
        raise AssertionError(f"Evaluation genes leaked into support: {sorted(overlap)}")
    missing = set(evaluation).difference(common)
    if missing:
        raise ValueError(f"Evaluation genes absent from common universe: {sorted(missing)}")
    if len(support) != len(set(support)):
        raise ValueError("Support-gene universe contains duplicate symbols")


def _row_totals(data: np.ndarray, indptr: np.ndarray) -> np.ndarray:
    totals = np.zeros(len(indptr) - 1, dtype=np.float64)
    nonempty = indptr[1:] > indptr[:-1]
    if nonempty.any():
        totals[nonempty] = np.add.reduceat(data, indptr[:-1][nonempty])
    return totals


def _filter_csr_columns(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    n_columns: int,
    selected_original: np.ndarray,
) -> sparse.csr_matrix:
    remap = np.full(n_columns, -1, dtype=np.int32)
    remap[selected_original] = np.arange(len(selected_original), dtype=np.int32)
    chunks_data: list[np.ndarray] = []
    chunks_indices: list[np.ndarray] = []
    out_indptr = np.zeros(len(indptr), dtype=np.int64)
    total = 0
    for row in range(len(indptr) - 1):
        start, stop = int(indptr[row]), int(indptr[row + 1])
        mapped = remap[indices[start:stop]]
        keep = mapped >= 0
        if keep.any():
            chunks_data.append(data[start:stop][keep])
            chunks_indices.append(mapped[keep])
            total += int(keep.sum())
        out_indptr[row + 1] = total
    out_data = (
        np.concatenate(chunks_data).astype(np.float32, copy=False)
        if chunks_data
        else np.empty(0, dtype=np.float32)
    )
    out_indices = (
        np.concatenate(chunks_indices).astype(np.int32, copy=False)
        if chunks_indices
        else np.empty(0, dtype=np.int32)
    )
    return sparse.csr_matrix(
        (out_data, out_indices, out_indptr),
        shape=(len(indptr) - 1, len(selected_original)),
    )


def _load_count_subset(
    inventory: Inventory, selected_genes: tuple[str, ...]
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Load only selected columns; nonselected values contribute only to row totals."""

    index = _symbol_index(inventory.gene_symbols)
    missing = set(selected_genes).difference(index)
    if missing:
        raise ValueError(f"{inventory.name}: missing genes {sorted(missing)}")
    selected_original = np.asarray([index[gene] for gene in selected_genes], dtype=int)
    with h5py.File(inventory.path, "r") as handle:
        group = handle["X"]
        data = np.asarray(group["data"], dtype=np.float32)
        indices = np.asarray(group["indices"], dtype=np.int32)
        indptr = np.asarray(group["indptr"], dtype=np.int64)
    totals = _row_totals(data, indptr)
    matrix = _filter_csr_columns(
        data,
        indices,
        indptr,
        inventory.shape[1],
        selected_original,
    )
    if (totals <= 0).any():
        raise ValueError(f"{inventory.name}: zero full-library total")
    return matrix, totals


def _log_cp10k(matrix: sparse.csr_matrix, totals: np.ndarray) -> sparse.csr_matrix:
    result = sparse.diags((1e4 / totals).astype(np.float32)) @ matrix
    result = result.tocsr().astype(np.float32)
    result.data = np.log1p(result.data)
    return result


def _load_support_data(
    inventory: Inventory, support_universe: tuple[str, ...]
) -> SupportData:
    counts, totals = _load_count_subset(inventory, support_universe)
    return SupportData(
        inventory=inventory,
        genes=np.asarray(support_universe, dtype=str),
        matrix=_log_cp10k(counts, totals),
        library_totals=totals,
    )


def _donor_weighted_mean_variance(
    matrix: sparse.csr_matrix | np.ndarray, donors: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    means: list[np.ndarray] = []
    seconds: list[np.ndarray] = []
    for donor in sorted(np.unique(donors)):
        block = matrix[donors == donor]
        means.append(np.asarray(block.mean(axis=0)).ravel())
        if sparse.issparse(block):
            seconds.append(np.asarray(block.power(2).mean(axis=0)).ravel())
        else:
            seconds.append(np.mean(np.square(block), axis=0))
    mean = np.mean(means, axis=0)
    second = np.mean(seconds, axis=0)
    return mean, np.maximum(second - np.square(mean), 0.0)


def _rank_target_genes(target: SupportData) -> np.ndarray:
    _, variance = _donor_weighted_mean_variance(
        target.matrix, target.inventory.donors
    )
    return np.lexsort((target.genes, -variance))


def _cell_donor_weights(donors: np.ndarray) -> np.ndarray:
    unique, counts = np.unique(donors, return_counts=True)
    count_map = dict(zip(unique.tolist(), counts.tolist()))
    return np.asarray(
        [1.0 / (len(unique) * count_map[donor]) for donor in donors],
        dtype=np.float64,
    )


def _weighted_pca_embeddings(
    query: np.ndarray,
    target: np.ndarray,
    query_donors: np.ndarray,
    target_donors: np.ndarray,
    components: int,
    seed: int,
    *,
    target_only: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    if target_only:
        fit = target
        fit_donors = target_donors
    else:
        fit = np.vstack((query, target))
        fit_donors = np.concatenate((query_donors, target_donors))
    weights = _cell_donor_weights(fit_donors)
    mean = np.sum(fit * weights[:, None], axis=0)
    variance = np.sum(np.square(fit - mean) * weights[:, None], axis=0)
    scale = np.sqrt(np.maximum(variance, 1e-8))
    standardized = (fit - mean) / scale
    weighted = standardized * np.sqrt(weights[:, None])
    resolved = min(components, weighted.shape[0] - 1, weighted.shape[1])
    _, singular, components_matrix = randomized_svd(
        weighted,
        n_components=resolved,
        random_state=seed,
    )
    query_embedding = normalize((query - mean) / scale @ components_matrix.T)
    target_embedding = normalize((target - mean) / scale @ components_matrix.T)
    audit = {
        "fit_cells": int(len(fit)),
        "fit_donors": sorted(np.unique(fit_donors).tolist()),
        "target_only": bool(target_only),
        "components": int(resolved),
        "component_sha256": hashlib.sha256(
            components_matrix.astype(np.float32).tobytes()
        ).hexdigest(),
        "leading_singular_values": singular[:5].tolist(),
    }
    return (
        query_embedding.astype(np.float32),
        target_embedding.astype(np.float32),
        audit,
    )


def _positive_similarity_weights(similarities: np.ndarray) -> np.ndarray:
    positive = np.where(similarities > 0, similarities + 1e-6, 0.0)
    totals = positive.sum(axis=1, keepdims=True)
    uniform = np.full_like(positive, 1.0 / positive.shape[1])
    return np.divide(positive, totals, out=uniform, where=totals > 0)


def _topk_by_target_id(
    similarities: np.ndarray, target_ids: np.ndarray, quota: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if similarities.shape[1] < quota:
        raise ValueError("Target donor has fewer cells than edge quota")
    id_order = np.argsort(target_ids, kind="stable")
    ordered = similarities[:, id_order]
    ranked = np.argsort(-ordered, axis=1, kind="stable")[:, :quota]
    selected = id_order[ranked]
    scores = np.take_along_axis(similarities, selected, axis=1)
    return selected, scores, _positive_similarity_weights(scores)


def _support_block_frame(
    scope: str,
    method: str,
    query: SupportData,
    target: SupportData,
    target_global: np.ndarray,
    selected_local: np.ndarray,
    scores: np.ndarray,
    weights: np.ndarray,
) -> pd.DataFrame:
    n_query, quota = selected_local.shape
    sources = np.repeat(np.arange(n_query, dtype=np.int32), quota)
    destinations = target_global[selected_local.reshape(-1)]
    return pd.DataFrame(
        {
            "scope": scope,
            "method": method,
            "src_index": sources,
            "dst_index": destinations,
            "src_cell_id": query.inventory.cell_ids[sources],
            "dst_cell_id": target.inventory.cell_ids[destinations],
            "src_donor": query.inventory.donors[sources],
            "dst_donor": target.inventory.donors[destinations],
            "target_dataset": target.inventory.name,
            "rank": np.tile(np.arange(quota, dtype=np.int8), n_query),
            "similarity": scores.reshape(-1),
            "prediction_weight": weights.reshape(-1),
        }
    )


def _validate_support(support: pd.DataFrame, quota: int) -> None:
    leaked = FORBIDDEN_SUPPORT_COLUMNS.intersection(support.columns)
    if leaked:
        raise AssertionError(f"Forbidden support columns: {sorted(leaked)}")
    if set(support["method"].unique()) != set(EDGE_METHODS):
        raise AssertionError("Persisted edge methods differ from frozen inventory")
    counts = support.groupby(
        ["scope", "method", "src_index", "dst_donor"], observed=True
    ).size()
    if counts.empty or not (counts == quota).all():
        raise AssertionError("Edge methods must preserve source x target-donor quota")
    sums = support.groupby(
        ["scope", "method", "src_index", "dst_donor"], observed=True
    )["prediction_weight"].sum()
    if not np.allclose(sums.to_numpy(), 1.0, atol=1e-6):
        raise AssertionError("Neighbor prediction weights must sum to one")


def _construct_scope_support(
    scope: str,
    scope_index: int,
    query: SupportData,
    target: SupportData,
    support_count: int,
    wide_count: int,
    components: int,
    quota: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    ranking = _rank_target_genes(target)
    selected_1200 = ranking[:support_count]
    selected_4000 = ranking[:wide_count]
    query_1200 = query.matrix[:, selected_1200].toarray().astype(np.float32)
    target_1200 = target.matrix[:, selected_1200].toarray().astype(np.float32)
    fixed_query, fixed_target, fixed_audit = _weighted_pca_embeddings(
        query_1200,
        target_1200,
        query.inventory.donors,
        target.inventory.donors,
        components,
        seed,
        target_only=True,
    )
    joint_query, joint_target, joint_audit = _weighted_pca_embeddings(
        query_1200,
        target_1200,
        query.inventory.donors,
        target.inventory.donors,
        components,
        seed,
        target_only=False,
    )
    direct_1200_query = normalize(query.matrix[:, selected_1200], norm="l2")
    direct_1200_target = normalize(target.matrix[:, selected_1200], norm="l2")
    direct_4000_query = normalize(query.matrix[:, selected_4000], norm="l2")
    direct_4000_target = normalize(target.matrix[:, selected_4000], norm="l2")
    similarities: dict[str, np.ndarray] = {
        "fixed_target_pca_knn_1200": fixed_query @ fixed_target.T,
        "transductive_joint_pca_knn_1200": joint_query @ joint_target.T,
        "direct_cosine_knn_1200": (
            direct_1200_query @ direct_1200_target.T
        ).toarray(),
        "direct_cosine_knn_4000": (
            direct_4000_query @ direct_4000_target.T
        ).toarray(),
    }
    frames: list[pd.DataFrame] = []
    for donor_index, donor in enumerate(sorted(np.unique(target.inventory.donors))):
        global_indices = np.flatnonzero(target.inventory.donors == donor)
        target_ids = target.inventory.cell_ids[global_indices]
        for method, full_similarity in similarities.items():
            selected, scores, weights = _topk_by_target_id(
                np.asarray(full_similarity[:, global_indices], dtype=np.float32),
                target_ids,
                quota,
            )
            frames.append(
                _support_block_frame(
                    scope,
                    method,
                    query,
                    target,
                    global_indices,
                    selected,
                    scores,
                    weights,
                )
            )
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, scope_index, donor_index, 991])
        )
        random_scores = rng.random(
            (len(query.inventory.cell_ids), len(global_indices)), dtype=np.float32
        )
        selected, _, _ = _topk_by_target_id(random_scores, target_ids, quota)
        random_weights = np.full(selected.shape, 1.0 / quota, dtype=np.float32)
        frames.append(
            _support_block_frame(
                scope,
                "random_exact_budget",
                query,
                target,
                global_indices,
                selected,
                np.zeros_like(random_weights),
                random_weights,
            )
        )
    selected_names_1200 = target.genes[selected_1200].tolist()
    selected_names_4000 = target.genes[selected_4000].tolist()
    audit = {
        "scope": scope,
        "target_dataset": target.inventory.name,
        "target_ranked_support_genes": int(len(ranking)),
        "selected_1200": selected_names_1200,
        "selected_4000": selected_names_4000,
        "selected_1200_sha256": hashlib.sha256(
            "\n".join(selected_names_1200).encode()
        ).hexdigest(),
        "selected_4000_sha256": hashlib.sha256(
            "\n".join(selected_names_4000).encode()
        ).hexdigest(),
        "fixed_pca": fixed_audit,
        "transductive_pca": joint_audit,
        "target_mean_edge_exempt": True,
    }
    return pd.concat(frames, ignore_index=True), audit


def _write_support_freeze(
    output_dir: Path,
    support: pd.DataFrame,
    manifest: dict[str, object],
    protocol_sha256: str,
) -> dict[str, object]:
    support_path = output_dir / "support_edges_pre_outcome.csv.gz"
    manifest_path = output_dir / "support_gene_manifest_pre_outcome.json"
    support.to_csv(
        support_path,
        index=False,
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )
    _json_dump(manifest_path, manifest)
    freeze = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": protocol_sha256,
        "support_edges_sha256": _sha256(support_path),
        "support_gene_manifest_sha256": _sha256(manifest_path),
        "evaluation_values_accessed_before_freeze": False,
    }
    _json_dump(output_dir / "SUPPORT_FREEZE.json", freeze)
    return freeze


def _validate_support_freeze(output_dir: Path, protocol_sha256: str) -> dict[str, object]:
    freeze_path = output_dir / "SUPPORT_FREEZE.json"
    if not freeze_path.exists():
        raise RuntimeError("Evaluation access denied: SUPPORT_FREEZE.json is absent")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    support_path = output_dir / "support_edges_pre_outcome.csv.gz"
    manifest_path = output_dir / "support_gene_manifest_pre_outcome.json"
    checks = {
        "protocol_sha256": protocol_sha256,
        "support_edges_sha256": _sha256(support_path),
        "support_gene_manifest_sha256": _sha256(manifest_path),
    }
    for key, observed in checks.items():
        if freeze.get(key) != observed:
            raise RuntimeError(f"Evaluation access denied: frozen {key} mismatch")
    if freeze.get("evaluation_values_accessed_before_freeze") is not False:
        raise RuntimeError("Evaluation access denied: invalid phase declaration")
    return freeze


def _load_evaluation_z(
    support_data: SupportData,
    evaluation_genes: tuple[str, ...],
    output_dir: Path,
    protocol_sha256: str,
) -> np.ndarray:
    _validate_support_freeze(output_dir, protocol_sha256)
    counts, totals = _load_count_subset(support_data.inventory, evaluation_genes)
    if not np.allclose(totals, support_data.library_totals):
        raise AssertionError("Full-library totals changed between support and outcome phase")
    values = _log_cp10k(counts, totals).toarray().astype(np.float64)
    result = np.empty_like(values)
    for donor in sorted(np.unique(support_data.inventory.donors)):
        selected = support_data.inventory.donors == donor
        block = values[selected]
        mean = block.mean(axis=0)
        scale = block.std(axis=0)
        constant = scale <= 1e-12
        safe_scale = scale.copy()
        safe_scale[constant] = 1.0
        standardized = (block - mean) / safe_scale
        standardized[:, constant] = 0.0
        result[selected] = standardized
    return result.astype(np.float32)


def _constant_gene_audit(
    dataset: str,
    values: np.ndarray,
    donors: np.ndarray,
    evaluation_genes: tuple[str, ...],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for donor in sorted(np.unique(donors)):
        block = values[donors == donor]
        scales = block.std(axis=0)
        for index, gene in enumerate(evaluation_genes):
            rows.append(
                {
                    "dataset": dataset,
                    "donor": str(donor),
                    "gene": gene,
                    "constant_after_donor_standardization": bool(
                        scales[index] <= 1e-12
                    ),
                }
            )
    return pd.DataFrame(rows)


def _edge_matrices(
    support: pd.DataFrame,
    scope: str,
    method: str,
    target_donor: str,
    n_query: int,
    quota: int,
) -> tuple[np.ndarray, np.ndarray]:
    block = support[
        support["scope"].eq(scope)
        & support["method"].eq(method)
        & support["dst_donor"].eq(target_donor)
    ].sort_values(["src_index", "rank"], kind="stable")
    expected = np.repeat(np.arange(n_query), quota)
    if not np.array_equal(block["src_index"].to_numpy(), expected):
        raise AssertionError("Persisted support does not have an exact ordered quota")
    return (
        block["dst_index"].to_numpy(dtype=int).reshape(n_query, quota),
        block["prediction_weight"].to_numpy(dtype=float).reshape(n_query, quota),
    )


def _predict_all_methods(
    support: pd.DataFrame,
    scope: str,
    query: SupportData,
    target: SupportData,
    target_z: np.ndarray,
    quota: int,
) -> tuple[dict[str, np.ndarray], list[str]]:
    target_donors = sorted(np.unique(target.inventory.donors).tolist())
    predictions: dict[str, np.ndarray] = {}
    n_query = len(query.inventory.cell_ids)
    n_genes = target_z.shape[1]
    for method in METHODS:
        result = np.empty((len(target_donors), n_query, n_genes), dtype=np.float32)
        for donor_index, donor in enumerate(target_donors):
            target_indices = np.flatnonzero(target.inventory.donors == donor)
            if method == "target_donor_mean":
                result[donor_index] = target_z[target_indices].mean(axis=0)
                continue
            neighbors, weights = _edge_matrices(
                support, scope, method, donor, n_query, quota
            )
            result[donor_index] = np.einsum(
                "qk,qkg->qg", weights, target_z[neighbors], optimize=True
            )
        predictions[method] = result
    return predictions, target_donors


def _safe_spearman(left: np.ndarray, right: np.ndarray) -> float:
    if np.std(left) < 1e-12 or np.std(right) < 1e-12:
        return float("nan")
    return float(spearmanr(left, right).statistic)


def _metric_tables(
    scope: str,
    actual: np.ndarray,
    predictions: dict[str, np.ndarray],
    source_donors: np.ndarray,
    target_donors: list[str],
    evaluation_genes: tuple[str, ...],
    programs: dict[str, dict[str, tuple[str, ...]]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    gene_to_position = {gene: index for index, gene in enumerate(evaluation_genes)}
    gene_rows: list[dict[str, object]] = []
    program_rows: list[dict[str, object]] = []
    for method in METHODS:
        predicted = predictions[method]
        for source_donor in sorted(np.unique(source_donors)):
            cells = np.flatnonzero(source_donors == source_donor)
            truth = actual[cells]
            centered = truth - truth.mean(axis=0)
            denominator = np.square(centered).sum(axis=0)
            for target_index, target_donor in enumerate(target_donors):
                estimate = predicted[target_index, cells]
                r2 = np.zeros(len(evaluation_genes), dtype=np.float64)
                defined = denominator > 1e-12
                r2[defined] = 1.0 - np.square(
                    truth[:, defined] - estimate[:, defined]
                ).sum(axis=0) / denominator[defined]
                for family, family_programs in programs.items():
                    for program, genes in family_programs.items():
                        positions = np.asarray(
                            [gene_to_position[gene] for gene in genes], dtype=int
                        )
                        for position in positions:
                            gene_rows.append(
                                {
                                    "scope": scope,
                                    "method": method,
                                    "family": family,
                                    "program": program,
                                    "gene": evaluation_genes[position],
                                    "src_donor": str(source_donor),
                                    "dst_donor": str(target_donor),
                                    "r2": float(r2[position]),
                                    "spearman": _safe_spearman(
                                        truth[:, position], estimate[:, position]
                                    ),
                                    "n_source_cells": int(len(cells)),
                                }
                            )
                        program_rows.append(
                            {
                                "scope": scope,
                                "method": method,
                                "family": family,
                                "program": program,
                                "src_donor": str(source_donor),
                                "dst_donor": str(target_donor),
                                "program_score_spearman": _safe_spearman(
                                    truth[:, positions].mean(axis=1),
                                    estimate[:, positions].mean(axis=1),
                                ),
                                "n_genes": int(len(positions)),
                                "n_source_cells": int(len(cells)),
                            }
                        )
    genes = pd.DataFrame(gene_rows)
    program_metrics = pd.DataFrame(program_rows)
    program_r2 = (
        genes.groupby(
            [
                "scope",
                "method",
                "family",
                "program",
                "src_donor",
                "dst_donor",
            ],
            observed=True,
        )["r2"]
        .mean()
        .rename("program_gene_macro_r2")
        .reset_index()
    )
    family_blocks = (
        program_r2.groupby(
            ["scope", "method", "family", "src_donor", "dst_donor"],
            observed=True,
        )["program_gene_macro_r2"]
        .mean()
        .rename("family_macro_r2")
        .reset_index()
    )
    family_summary = (
        family_blocks.groupby(["scope", "method", "family"], observed=True)
        .agg(
            family_macro_r2=("family_macro_r2", "mean"),
            n_source_donors=("src_donor", "nunique"),
            n_target_donors=("dst_donor", "nunique"),
        )
        .reset_index()
    )
    return genes, program_metrics, family_blocks, family_summary


def _paired_family_deltas(family_blocks: pd.DataFrame) -> pd.DataFrame:
    pivot = family_blocks.pivot_table(
        index=["scope", "family", "src_donor", "dst_donor"],
        columns="method",
        values="family_macro_r2",
        aggfunc="first",
    )
    rows: list[dict[str, object]] = []
    for comparator in COMPARATORS:
        delta = pivot[PRIMARY_METHOD] - pivot[comparator]
        for index, value in delta.items():
            rows.append(
                {
                    "scope": index[0],
                    "family": index[1],
                    "src_donor": index[2],
                    "dst_donor": index[3],
                    "left": PRIMARY_METHOD,
                    "right": comparator,
                    "r2_delta": float(value),
                }
            )
    return pd.DataFrame(rows)


def _hierarchical_point_delta(
    family_blocks: pd.DataFrame, scope: str, family: str, comparator: str
) -> float:
    scoped = family_blocks[
        family_blocks["scope"].eq(scope) & family_blocks["family"].eq(family)
    ]
    values = scoped.groupby("method", observed=True)["family_macro_r2"].mean()
    return float(values[PRIMARY_METHOD] - values[comparator])


def _bootstrap_family_deltas(
    scope: str,
    actual: np.ndarray,
    predictions: dict[str, np.ndarray],
    source_donor_labels: np.ndarray,
    target_donors: list[str],
    evaluation_genes: tuple[str, ...],
    programs: dict[str, dict[str, tuple[str, ...]]],
    family_blocks: pd.DataFrame,
    replicates: int,
    seed: int,
    batch_size: int = 25,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, int]]:
    gene_position = {gene: index for index, gene in enumerate(evaluation_genes)}
    families = list(programs)
    source_donors = sorted(np.unique(source_donor_labels).tolist())
    cells_by_donor = [
        np.flatnonzero(source_donor_labels == donor) for donor in source_donors
    ]
    comparisons = list(COMPARATORS)
    fixed = predictions[PRIMARY_METHOD]
    errors = np.stack(
        [
            np.square(predictions[comparator] - actual[None, :, :])
            - np.square(fixed - actual[None, :, :])
            for comparator in comparisons
        ],
        axis=-1,
    ).transpose(1, 0, 2, 3)
    draws = {
        family: np.empty((replicates, len(comparisons)), dtype=np.float32)
        for family in families
    }
    rng = np.random.default_rng(seed)
    degenerate = 0
    for start in range(0, replicates, batch_size):
        stop = min(replicates, start + batch_size)
        size = stop - start
        source_draw = rng.integers(
            0, len(source_donors), size=(size, len(source_donors))
        )
        target_draw = rng.integers(
            0, len(target_donors), size=(size, len(target_donors))
        )
        gene_draws = {
            program: rng.choice(
                np.asarray([gene_position[gene] for gene in genes], dtype=int),
                size=(size, len(genes)),
                replace=True,
            )
            for family_programs in programs.values()
            for program, genes in family_programs.items()
        }
        unit = np.empty(
            (
                size,
                len(source_donors),
                len(target_donors),
                len(evaluation_genes),
                len(comparisons),
            ),
            dtype=np.float32,
        )
        for donor_index, cells in enumerate(cells_by_donor):
            occurrences = np.argwhere(source_draw == donor_index)
            if not len(occurrences):
                continue
            probabilities = np.full(len(cells), 1.0 / len(cells))
            counts = rng.multinomial(
                len(cells), probabilities, size=len(occurrences)
            ).astype(np.float32)
            truth = actual[cells]
            donor_errors = errors[cells]
            flat = np.concatenate(
                (
                    donor_errors.reshape(len(cells), -1),
                    truth,
                    np.square(truth),
                ),
                axis=1,
            ).astype(np.float32, copy=False)
            stats = counts @ flat
            n_error = len(target_donors) * len(evaluation_genes) * len(comparisons)
            numerator = stats[:, :n_error].reshape(
                len(occurrences),
                len(target_donors),
                len(evaluation_genes),
                len(comparisons),
            )
            ysum = stats[:, n_error : n_error + len(evaluation_genes)]
            y2sum = stats[:, n_error + len(evaluation_genes) :]
            denominator = y2sum - np.square(ysum) / len(cells)
            defined = denominator > 1e-12
            degenerate += int((~defined).sum())
            values = np.divide(
                numerator,
                denominator[:, None, :, None],
                out=np.zeros_like(numerator),
                where=defined[:, None, :, None],
            )
            unit[occurrences[:, 0], occurrences[:, 1]] = values
        replicate_index = np.arange(size)
        for family, family_programs in programs.items():
            family_value = np.zeros((size, len(comparisons)), dtype=np.float64)
            for program in family_programs:
                program_value = np.zeros_like(family_value)
                selected_genes = gene_draws[program]
                for source_slot in range(len(source_donors)):
                    for target_slot in range(len(target_donors)):
                        cube = unit[
                            replicate_index,
                            source_slot,
                            target_draw[:, target_slot],
                        ]
                        selected = cube[
                            replicate_index[:, None], selected_genes, :
                        ]
                        program_value += selected.mean(axis=1)
                program_value /= len(source_donors) * len(target_donors)
                family_value += program_value
            family_value /= len(family_programs)
            draws[family][start:stop] = family_value
    rows: list[dict[str, object]] = []
    for family in families:
        for comparator_index, comparator in enumerate(comparisons):
            values = draws[family][:, comparator_index]
            rows.append(
                {
                    "scope": scope,
                    "family": family,
                    "left": PRIMARY_METHOD,
                    "right": comparator,
                    "r2_delta": _hierarchical_point_delta(
                        family_blocks, scope, family, comparator
                    ),
                    "ci95_low": float(np.quantile(values, 0.025)),
                    "ci95_high": float(np.quantile(values, 0.975)),
                    "bootstrap_replicates": int(replicates),
                }
            )
    return pd.DataFrame(rows), draws, {"degenerate_sst_floors": degenerate}


def _family_r2_from_prediction(
    actual: np.ndarray,
    predicted: np.ndarray,
    source_donors: np.ndarray,
    programs: dict[str, dict[str, tuple[str, ...]]],
    evaluation_genes: tuple[str, ...],
) -> dict[str, float]:
    positions = {gene: index for index, gene in enumerate(evaluation_genes)}
    family_values: dict[str, list[float]] = {family: [] for family in programs}
    for donor in sorted(np.unique(source_donors)):
        cells = source_donors == donor
        truth = actual[cells]
        estimate = predicted[cells]
        denominator = np.square(truth - truth.mean(axis=0)).sum(axis=0)
        r2 = np.zeros(actual.shape[1], dtype=np.float64)
        defined = denominator > 1e-12
        r2[defined] = 1.0 - np.square(
            truth[:, defined] - estimate[:, defined]
        ).sum(axis=0) / denominator[defined]
        for family, family_programs in programs.items():
            family_values[family].append(
                float(
                    np.mean(
                        [
                            np.mean([r2[positions[gene]] for gene in genes])
                            for genes in family_programs.values()
                        ]
                    )
                )
            )
    return {family: float(np.mean(values)) for family, values in family_values.items()}


def _permutation_controls(
    scope: str,
    actual: np.ndarray,
    target_z: np.ndarray,
    source_donors: np.ndarray,
    target_donor_labels: np.ndarray,
    target_donors: list[str],
    fixed_neighbors: dict[str, tuple[np.ndarray, np.ndarray]],
    programs: dict[str, dict[str, tuple[str, ...]]],
    evaluation_genes: tuple[str, ...],
    observed: dict[str, float],
    permutations: int,
    seed: int,
    batch_size: int = 10,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    nulls = {
        family: np.empty(permutations, dtype=np.float32) for family in programs
    }
    target_blocks = {
        donor: np.flatnonzero(target_donor_labels == donor) for donor in target_donors
    }
    for start in range(0, permutations, batch_size):
        stop = min(permutations, start + batch_size)
        size = stop - start
        family_accumulator = {
            family: np.zeros(size, dtype=np.float64) for family in programs
        }
        for donor in target_donors:
            target_indices = target_blocks[donor]
            local = np.full(len(target_donor_labels), -1, dtype=int)
            local[target_indices] = np.arange(len(target_indices))
            neighbors, weights = fixed_neighbors[donor]
            neighbor_local = local[neighbors]
            permutations_index = np.argsort(
                rng.random((size, len(target_indices))), axis=1, kind="stable"
            )
            permuted_neighbor_rows = permutations_index[:, neighbor_local]
            values = target_z[target_indices][permuted_neighbor_rows]
            predicted = np.einsum(
                "qk,bqkg->bqg", weights, values, optimize=True
            )
            for replicate in range(size):
                family_values = _family_r2_from_prediction(
                    actual,
                    predicted[replicate],
                    source_donors,
                    programs,
                    evaluation_genes,
                )
                for family, value in family_values.items():
                    family_accumulator[family][replicate] += value
        for family in programs:
            nulls[family][start:stop] = (
                family_accumulator[family] / len(target_donors)
            )
    rows: list[dict[str, object]] = []
    for family, values in nulls.items():
        rows.append(
            {
                "scope": scope,
                "family": family,
                "method": PRIMARY_METHOD,
                "observed_family_macro_r2": float(observed[family]),
                "null_mean": float(values.mean()),
                "null_ci95_low": float(np.quantile(values, 0.025)),
                "null_ci95_high": float(np.quantile(values, 0.975)),
                "p_greater_equal_raw": float(
                    (1 + np.sum(values >= observed[family])) / (len(values) + 1)
                ),
                "permutations": int(permutations),
            }
        )
    result = pd.DataFrame(rows)
    order = result["p_greater_equal_raw"].sort_values().index.tolist()
    adjusted = np.empty(len(result), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (len(result) - rank) * result.loc[index, "p_greater_equal_raw"])
        running = max(running, value)
        adjusted[index] = running
    result["p_holm"] = adjusted
    return result, nulls


def _program_macro_correlations(program_metrics: pd.DataFrame) -> pd.DataFrame:
    return (
        program_metrics.groupby(
            ["scope", "method", "family", "program"], observed=True
        )["program_score_spearman"]
        .mean()
        .rename("donor_pair_macro_program_spearman")
        .reset_index()
    )


def _decision_tables(
    family_summary: pd.DataFrame,
    family_blocks: pd.DataFrame,
    bootstrap: pd.DataFrame,
    controls: pd.DataFrame,
    program_macro: pd.DataFrame,
) -> tuple[dict[str, object], pd.DataFrame]:
    families = sorted(family_summary["family"].unique())
    donor_rows: list[dict[str, object]] = []
    decisions: dict[str, object] = {}
    for family in families:
        primary = family_blocks[
            family_blocks["scope"].eq(PRIMARY_SCOPE)
            & family_blocks["family"].eq(family)
        ]
        pivot = primary.pivot_table(
            index=["src_donor", "dst_donor"],
            columns="method",
            values="family_macro_r2",
            aggfunc="first",
        )
        pair_delta = pivot[PRIMARY_METHOD] - pivot["direct_cosine_knn_4000"]
        source_delta = pair_delta.groupby(level="src_donor").mean()
        target_delta = pair_delta.groupby(level="dst_donor").mean()
        for axis, values in (("source", source_delta), ("target", target_delta)):
            for donor, value in values.items():
                donor_rows.append(
                    {
                        "family": family,
                        "scope": PRIMARY_SCOPE,
                        "axis": axis,
                        "donor": donor,
                        "fixed_vs_4000_r2_delta": float(value),
                        "positive": bool(value > 0),
                    }
                )
        family_bootstrap = bootstrap[
            bootstrap["scope"].eq(PRIMARY_SCOPE)
            & bootstrap["family"].eq(family)
        ]
        ci_pass = bool((family_bootstrap["ci95_low"] > 0).all())
        p_holm = float(controls.loc[controls["family"].eq(family), "p_holm"].iat[0])
        primary_program = program_macro[
            program_macro["scope"].eq(PRIMARY_SCOPE)
            & program_macro["method"].eq(PRIMARY_METHOD)
            & program_macro["family"].eq(family)
        ]
        primary_program_pass = bool(
            len(primary_program) == 2
            and (primary_program["donor_pair_macro_program_spearman"] > 0).all()
        )
        secondary_summary = family_summary[
            family_summary["scope"].eq(SECONDARY_SCOPE)
            & family_summary["family"].eq(family)
        ].set_index("method")
        secondary_delta = float(
            secondary_summary.loc[PRIMARY_METHOD, "family_macro_r2"]
            - secondary_summary.loc[
                "direct_cosine_knn_4000", "family_macro_r2"
            ]
        )
        secondary_program = program_macro[
            program_macro["scope"].eq(SECONDARY_SCOPE)
            & program_macro["method"].eq(PRIMARY_METHOD)
            & program_macro["family"].eq(family)
        ]
        secondary_program_pass = bool(
            len(secondary_program) == 2
            and (secondary_program["donor_pair_macro_program_spearman"] > 0).all()
        )
        primary_pass = bool(
            ci_pass
            and p_holm <= 0.01
            and (source_delta > 0).all()
            and (target_delta > 0).all()
            and primary_program_pass
        )
        secondary_pass = bool(secondary_delta > 0 and secondary_program_pass)
        decisions[family] = {
            "primary_ci_both_comparators_passed": ci_pass,
            "primary_permutation_p_holm": p_holm,
            "primary_all_source_donors_positive_vs_4000": bool(
                (source_delta > 0).all()
            ),
            "primary_all_target_donors_positive_vs_4000": bool(
                (target_delta > 0).all()
            ),
            "primary_both_program_correlations_positive": primary_program_pass,
            "primary_family_gate_passed": primary_pass,
            "secondary_fixed_vs_4000_r2_delta": secondary_delta,
            "secondary_both_program_correlations_positive": secondary_program_pass,
            "secondary_directional_gate_passed": secondary_pass,
            "biological_argument_passed": bool(primary_pass and secondary_pass),
        }
    decisions["full_program_claim_passed"] = bool(
        all(
            bool(decisions[family]["biological_argument_passed"])
            for family in families
        )
    )
    return decisions, pd.DataFrame(donor_rows)


def _write_report(
    output_dir: Path,
    family_summary: pd.DataFrame,
    bootstrap: pd.DataFrame,
    controls: pd.DataFrame,
    program_macro: pd.DataFrame,
    decisions: dict[str, object],
    support_freeze: dict[str, object],
) -> None:
    lines = [
        "# Fixed-reference held-out transcriptional-program transport",
        "",
        "This frozen follow-up uses no author label. All 33 evaluation genes were",
        "excluded from gene ranking, PCA, distance, edge construction, and weighting.",
        "Support edges and the support-gene manifest were persisted and hashed before",
        "the evaluation-gene columns were loaded.",
        "",
        f"Support edge SHA-256: `{support_freeze['support_edges_sha256']}`.",
        "",
        "## Family-macro held-out R2",
        "",
        "| Scope | Family | Method | R2 |",
        "|---|---|---|---:|",
    ]
    for row in family_summary.itertuples(index=False):
        lines.append(
            f"| {row.scope} | {row.family} | {row.method} | "
            f"{row.family_macro_r2:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Paired nested-bootstrap deltas",
            "",
            "| Scope | Family | Left | Right | Delta | 95% CI |",
            "|---|---|---|---|---:|---:|",
        ]
    )
    for row in bootstrap.itertuples(index=False):
        lines.append(
            f"| {row.scope} | {row.family} | {row.left} | {row.right} | "
            f"{row.r2_delta:.4f} | [{row.ci95_low:.4f}, {row.ci95_high:.4f}] |"
        )
    lines.extend(
        [
            "",
            "## Primary target-vector permutation controls",
            "",
            "| Family | Observed R2 | Null mean | Raw p | Holm p |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in controls.itertuples(index=False):
        lines.append(
            f"| {row.family} | {row.observed_family_macro_r2:.4f} | "
            f"{row.null_mean:.4f} | {row.p_greater_equal_raw:.4g} | "
            f"{row.p_holm:.4g} |"
        )
    lines.extend(
        [
            "",
            "## Program-score correlations",
            "",
            "| Scope | Family | Program | Method | Spearman |",
            "|---|---|---|---|---:|",
        ]
    )
    fixed_programs = program_macro[program_macro["method"].eq(PRIMARY_METHOD)]
    for row in fixed_programs.itertuples(index=False):
        lines.append(
            f"| {row.scope} | {row.family} | {row.program} | {row.method} | "
            f"{row.donor_pair_macro_program_spearman:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Frozen decisions",
            "",
            "```json",
            json.dumps(decisions, indent=2, sort_keys=True),
            "```",
            "",
            "## Claim boundary",
            "",
            "These are held-out transcriptional programs from the same RNA assay, not",
            "independent modality validation. Cortical-identity genes do not directly",
            "measure axonal projection, and neuronal-function genes do not directly",
            "measure synaptic physiology or electrophysiology. The external cohort is",
            "on the query side; the target atlas is reused. Three source and three target",
            "donors are the biological replication units; cells and genes are not animals.",
            "",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def _validate_protocol(
    protocol: dict[str, object], args: argparse.Namespace
) -> tuple[dict[str, dict[str, tuple[str, ...]]], tuple[str, ...]]:
    if protocol.get("protocol_id") != PROTOCOL_ID:
        raise ValueError(f"Expected frozen protocol {PROTOCOL_ID}")
    if tuple(protocol.get("methods", ())) != METHODS:
        raise ValueError("Method inventory differs from frozen runner")
    method_contract = dict(protocol["method_contract"])
    inference = dict(protocol["inference"])
    if int(method_contract["seed"]) != args.seed:
        raise ValueError("Seed differs from frozen protocol")
    if int(method_contract["edge_quota_per_source_target_donor"]) != EDGE_QUOTA:
        raise ValueError("Edge quota differs from the frozen eight-edge contract")
    if "target_donor_mean" not in str(method_contract["edge_quota_exemption"]):
        raise ValueError("Target-mean quota exemption is absent from frozen protocol")
    if int(inference["bootstrap_replicates"]) != args.bootstrap_replicates:
        raise ValueError("Bootstrap count differs from frozen protocol")
    if int(inference["permutations"]) != args.permutations:
        raise ValueError("Permutation count differs from frozen protocol")
    return _program_inventory(protocol)


def _validate_assets(
    protocol: dict[str, object], paths: dict[str, Path]
) -> dict[str, str]:
    assets = dict(protocol["assets"])
    expected = {
        "query": str(dict(assets["query"])["sha256"]),
        "primary_target": str(dict(assets["primary_target"])["sha256"]),
        "secondary_target": str(dict(assets["secondary_target"])["sha256"]),
    }
    observed = {key: _sha256(paths[key]) for key in expected}
    if observed != expected:
        raise ValueError(f"Asset hashes differ: {observed} != {expected}")
    return observed


def _validate_inventory_against_protocol(
    protocol: dict[str, object], inventories: dict[str, Inventory]
) -> None:
    assets = dict(protocol["assets"])
    for key, inventory in inventories.items():
        spec = dict(assets[key])
        if inventory.shape[0] != int(spec["cells"]):
            raise ValueError(f"{key}: unexpected cell count")
        if set(np.unique(inventory.donors)) != set(spec["donors"]):
            raise ValueError(f"{key}: unexpected donor inventory")


def run(args: argparse.Namespace) -> dict[str, object]:
    protocol_bytes = args.protocol.read_bytes()
    protocol_sha256 = hashlib.sha256(protocol_bytes).hexdigest()
    protocol = json.loads(protocol_bytes)
    programs, evaluation_genes = _validate_protocol(protocol, args)
    paths = {
        "query": args.query_m1,
        "primary_target": args.marmoset_mtg,
        "secondary_target": args.macaque_mtg,
    }
    asset_hashes = _validate_assets(protocol, paths)
    inventories = {
        "query": _read_inventory(
            args.query_m1, "external_macaque_m1_query", "Macaca_mulatta"
        ),
        "primary_target": _read_inventory(
            args.marmoset_mtg, "graph3_marmoset_mtg", "Callithrix_jacchus"
        ),
        "secondary_target": _read_inventory(
            args.macaque_mtg, "graph3_macaque_mtg", "Macaca_mulatta"
        ),
    }
    _validate_inventory_against_protocol(protocol, inventories)
    maps = [_symbol_index(inventory.gene_symbols) for inventory in inventories.values()]
    common = set.intersection(*(set(index) for index in maps))
    audited_common = int(dict(protocol["gene_universe"])["audited_common_symbols"])
    if len(common) != audited_common:
        raise ValueError(f"Common symbol inventory changed: {len(common)} != {audited_common}")
    exclusions = _excluded_support_symbols(common, evaluation_genes)
    support_universe = tuple(sorted(common.difference(exclusions)))
    _validate_gene_partition(common, support_universe, evaluation_genes)

    # No evaluation-gene column is indexed before _write_support_freeze returns.
    query = _load_support_data(inventories["query"], support_universe)
    marmoset = _load_support_data(inventories["primary_target"], support_universe)
    macaque = _load_support_data(inventories["secondary_target"], support_universe)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_files = [
        args.output_dir / "support_edges_pre_outcome.csv.gz",
        args.output_dir / "summary.json",
    ]
    if any(path.exists() for path in result_files):
        raise FileExistsError("Refusing to overwrite an existing formal run")
    method_contract = dict(protocol["method_contract"])
    gene_contract = dict(protocol["gene_universe"])
    support_frames: list[pd.DataFrame] = []
    scope_audits: list[dict[str, object]] = []
    for scope_index, (scope, target) in enumerate(
        ((PRIMARY_SCOPE, marmoset), (SECONDARY_SCOPE, macaque))
    ):
        frame, audit = _construct_scope_support(
            scope,
            scope_index,
            query,
            target,
            int(gene_contract["support_gene_count"]),
            int(gene_contract["wide_cosine_gene_count"]),
            int(method_contract["pca_components"]),
            EDGE_QUOTA,
            args.seed,
        )
        support_frames.append(frame)
        scope_audits.append(audit)
    support = pd.concat(support_frames, ignore_index=True).sort_values(
        ["scope", "method", "src_index", "dst_donor", "rank"], kind="stable"
    )
    _validate_support(
        support, EDGE_QUOTA
    )
    manifest = {
        "protocol_id": PROTOCOL_ID,
        "protocol_sha256": protocol_sha256,
        "common_symbol_count": len(common),
        "evaluation_genes_known_by_name_but_values_not_accessed": list(
            evaluation_genes
        ),
        "support_exclusion_count": len(exclusions),
        "support_universe_count": len(support_universe),
        "evaluation_support_overlap": [],
        "scope_audits": scope_audits,
        "edge_methods": list(EDGE_METHODS),
        "target_donor_mean_edge_exempt": True,
        "author_labels_loaded": False,
    }
    support_freeze = _write_support_freeze(
        args.output_dir, support, manifest, protocol_sha256
    )

    # Evaluation values become visible only after persisted support hashes validate.
    query_z = _load_evaluation_z(
        query, evaluation_genes, args.output_dir, protocol_sha256
    )
    marmoset_z = _load_evaluation_z(
        marmoset, evaluation_genes, args.output_dir, protocol_sha256
    )
    macaque_z = _load_evaluation_z(
        macaque, evaluation_genes, args.output_dir, protocol_sha256
    )
    constant_audit = pd.concat(
        (
            _constant_gene_audit(
                query.inventory.name,
                query_z,
                query.inventory.donors,
                evaluation_genes,
            ),
            _constant_gene_audit(
                marmoset.inventory.name,
                marmoset_z,
                marmoset.inventory.donors,
                evaluation_genes,
            ),
            _constant_gene_audit(
                macaque.inventory.name,
                macaque_z,
                macaque.inventory.donors,
                evaluation_genes,
            ),
        ),
        ignore_index=True,
    )
    constant_audit.to_csv(
        args.output_dir / "evaluation_constant_gene_audit.csv", index=False
    )
    persisted_support = pd.read_csv(args.output_dir / "support_edges_pre_outcome.csv.gz")
    _validate_support(
        persisted_support,
        EDGE_QUOTA,
    )
    all_gene_metrics: list[pd.DataFrame] = []
    all_program_metrics: list[pd.DataFrame] = []
    all_family_blocks: list[pd.DataFrame] = []
    all_family_summaries: list[pd.DataFrame] = []
    predictions_by_scope: dict[str, dict[str, np.ndarray]] = {}
    target_donors_by_scope: dict[str, list[str]] = {}
    for scope, target, target_z in (
        (PRIMARY_SCOPE, marmoset, marmoset_z),
        (SECONDARY_SCOPE, macaque, macaque_z),
    ):
        predictions, target_donors = _predict_all_methods(
            persisted_support,
            scope,
            query,
            target,
            target_z,
            EDGE_QUOTA,
        )
        predictions_by_scope[scope] = predictions
        target_donors_by_scope[scope] = target_donors
        tables = _metric_tables(
            scope,
            query_z,
            predictions,
            query.inventory.donors,
            target_donors,
            evaluation_genes,
            programs,
        )
        all_gene_metrics.append(tables[0])
        all_program_metrics.append(tables[1])
        all_family_blocks.append(tables[2])
        all_family_summaries.append(tables[3])
    gene_metrics = pd.concat(all_gene_metrics, ignore_index=True)
    program_metrics = pd.concat(all_program_metrics, ignore_index=True)
    family_blocks = pd.concat(all_family_blocks, ignore_index=True)
    family_summary = pd.concat(all_family_summaries, ignore_index=True)
    paired_deltas = _paired_family_deltas(family_blocks)
    bootstrap_frames: list[pd.DataFrame] = []
    bootstrap_audits: dict[str, object] = {}
    bootstrap_draws: dict[str, np.ndarray] = {}
    for scope_index, scope in enumerate((PRIMARY_SCOPE, SECONDARY_SCOPE)):
        frame, draws, audit = _bootstrap_family_deltas(
            scope,
            query_z,
            predictions_by_scope[scope],
            query.inventory.donors,
            target_donors_by_scope[scope],
            evaluation_genes,
            programs,
            family_blocks,
            args.bootstrap_replicates,
            args.seed + 2000 + scope_index,
        )
        bootstrap_frames.append(frame)
        bootstrap_audits[scope] = audit
        for family, values in draws.items():
            bootstrap_draws[f"{scope}__{family}"] = values
    bootstrap = pd.concat(bootstrap_frames, ignore_index=True)

    primary_target_donors = target_donors_by_scope[PRIMARY_SCOPE]
    fixed_neighbors = {
        donor: _edge_matrices(
            persisted_support,
            PRIMARY_SCOPE,
            PRIMARY_METHOD,
            donor,
            len(query.inventory.cell_ids),
            EDGE_QUOTA,
        )
        for donor in primary_target_donors
    }
    observed_primary = {
        row.family: float(row.family_macro_r2)
        for row in family_summary[
            family_summary["scope"].eq(PRIMARY_SCOPE)
            & family_summary["method"].eq(PRIMARY_METHOD)
        ].itertuples(index=False)
    }
    controls, permutation_nulls = _permutation_controls(
        PRIMARY_SCOPE,
        query_z,
        marmoset_z,
        query.inventory.donors,
        marmoset.inventory.donors,
        primary_target_donors,
        fixed_neighbors,
        programs,
        evaluation_genes,
        observed_primary,
        args.permutations,
        args.seed + 4000,
    )
    program_macro = _program_macro_correlations(program_metrics)
    decisions, donor_audit = _decision_tables(
        family_summary, family_blocks, bootstrap, controls, program_macro
    )

    gene_metrics.to_csv(args.output_dir / "gene_metrics.csv.gz", index=False)
    program_metrics.to_csv(args.output_dir / "program_metrics.csv", index=False)
    program_macro.to_csv(args.output_dir / "program_macro_correlations.csv", index=False)
    family_blocks.to_csv(args.output_dir / "family_donor_pair_metrics.csv", index=False)
    family_summary.to_csv(args.output_dir / "family_method_metrics.csv", index=False)
    paired_deltas.to_csv(args.output_dir / "paired_family_deltas.csv", index=False)
    bootstrap.to_csv(args.output_dir / "bootstrap_family_deltas.csv", index=False)
    controls.to_csv(args.output_dir / "permutation_controls.csv", index=False)
    donor_audit.to_csv(args.output_dir / "donor_direction_audit.csv", index=False)
    np.savez_compressed(
        args.output_dir / "inference_draws.npz",
        **bootstrap_draws,
        **{f"primary_permutation__{key}": value for key, value in permutation_nulls.items()},
    )
    prediction_payload: dict[str, np.ndarray] = {
        "query_actual_z": query_z,
        "evaluation_genes": np.asarray(evaluation_genes),
        "query_donors": query.inventory.donors,
    }
    for scope, predictions in predictions_by_scope.items():
        for method, values in predictions.items():
            prediction_payload[f"{scope}__{method}"] = values
    np.savez_compressed(args.output_dir / "heldout_predictions.npz", **prediction_payload)
    _json_dump(args.output_dir / "decisions.json", decisions)

    protocol_unchanged = args.protocol.read_bytes() == protocol_bytes
    postrun = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": protocol_sha256,
        "protocol_preserved_byte_for_byte": protocol_unchanged,
        "support_freeze": support_freeze,
        "evaluation_access_after_support_hash_validation": True,
        "evaluation_support_gene_overlap": sorted(
            set(evaluation_genes).intersection(support_universe)
        ),
        "author_label_columns_opened": [],
        "target_donor_mean_edge_exempt_and_uses_all_target_donor_cells": True,
        "bootstrap_audit": bootstrap_audits,
        "pre_result_execution_notes": [
            (
                "The first formal command attempt aborted while parsing the frozen "
                "evaluation_programs.interpretation metadata field, before asset "
                "matrices, support, or evaluation values were accessed. The mechanical "
                "fix skips that metadata key; no method or protocol parameter changed."
            )
        ],
        "constant_donor_gene_units": int(
            constant_audit["constant_after_donor_standardization"].sum()
        ),
        "interpretation": (
            "Same-assay held-out RNA program prediction; no independent modality, "
            "direct projection, physiology, lineage, or causal claim."
        ),
    }
    if not protocol_unchanged:
        raise AssertionError("Frozen protocol bytes changed during execution")
    _json_dump(args.output_dir / "POSTRUN_AUDIT.json", postrun)
    command = (
        "python dogma_code/run_graph3_macaque_m1_fixed_program.py "
        f"--query-m1 {args.query_m1} --marmoset-mtg {args.marmoset_mtg} "
        f"--macaque-mtg {args.macaque_mtg} --protocol {args.protocol} "
        f"--output-dir {args.output_dir} "
        f"--bootstrap-replicates {args.bootstrap_replicates} "
        f"--permutations {args.permutations} --seed {args.seed}"
    )
    (args.output_dir / "RUN_COMMAND.txt").write_text(command + "\n", encoding="utf-8")
    summary = {
        "protocol_id": PROTOCOL_ID,
        "protocol_sha256": protocol_sha256,
        "protocol_frozen_at_utc": protocol["frozen_at_utc"],
        "protocol_preserved_byte_for_byte": protocol_unchanged,
        "asset_hashes": asset_hashes,
        "support_freeze": support_freeze,
        "evaluation_genes": list(evaluation_genes),
        "support_universe_count": len(support_universe),
        "constant_donor_gene_units": int(
            constant_audit["constant_after_donor_standardization"].sum()
        ),
        "scope_audits": scope_audits,
        "family_method_metrics": family_summary.to_dict(orient="records"),
        "bootstrap_family_deltas": bootstrap.to_dict(orient="records"),
        "permutation_controls": controls.to_dict(orient="records"),
        "program_macro_correlations": program_macro.to_dict(orient="records"),
        "decisions": decisions,
    }
    _json_dump(args.output_dir / "summary.json", summary)
    _write_report(
        args.output_dir,
        family_summary,
        bootstrap,
        controls,
        program_macro,
        decisions,
        support_freeze,
    )
    return summary


def main() -> None:
    summary = run(parse_args())
    print(json.dumps(summary["decisions"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
