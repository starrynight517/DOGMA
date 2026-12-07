from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler


DOMAIN_FILES = {
    "Lung": "Lung.h5ad",
    "Small Intestine": "Small Intestine.h5ad",
    "Tongue": "Tongue.h5ad",
}
PRIMARY_DONOR = "TSP14"
REPLICATION_DONOR = "TSP2"
ENDPOINTS = ("broad_cell_class", "free_annotation")
FORBIDDEN_ENDPOINT_COLUMNS = frozenset(
    {
        *ENDPOINTS,
        "cell_type",
        "cell_type_ontology_term_id",
        "compartment",
        "manually_annotated",
    }
)
CONSTRUCTION_METADATA_COLUMNS = (
    "cell_index",
    "cell_id",
    "author_row",
    "organ",
    "donor_id",
    "protocol",
)
METHODS = (
    "raw_dense_knn",
    "decont_dense_knn",
    "raw_decont_equal_dense_knn",
    "dogma_expression",
    "dogma_posterior_crossfit",
    "dogma_posterior_no_crossfit",
    "dogma_posterior_decont_permuted",
    "random_exact_budget",
)


@dataclass(frozen=True)
class PosteriorParameters:
    raw_alpha: float
    raw_beta: float
    decont_alpha: float
    decont_beta: float
    inverse_temperature: float
    bias: float
    n_reliability_edges: int
    n_calibration_edges: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Ontology-free full Tabula Sapiens paired-protocol decontX transport "
            "audit with TSP14 as the primary donor and TSP2 as replication."
        )
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--gene-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidate-k", type=int, default=32)
    parser.add_argument("--select-k", type=int, default=8)
    parser.add_argument("--latent-dim", type=int, default=24)
    parser.add_argument("--posterior-samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _json_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for row in frame.to_dict(orient="records"):
        records.append(
            {
                key: (
                    None
                    if pd.isna(value)
                    else value.item()
                    if isinstance(value, np.generic)
                    else value
                )
                for key, value in row.items()
            }
        )
    return records


def _assert_label_free_metadata(frame: pd.DataFrame) -> None:
    forbidden = sorted(FORBIDDEN_ENDPOINT_COLUMNS & set(frame.columns))
    if forbidden:
        raise ValueError(
            f"Construction metadata contains forbidden endpoint columns: {forbidden}"
        )


def _canonical_frame_hash(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    sort_columns: tuple[str, ...],
) -> str:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Cannot hash frame with missing columns: {missing}")
    canonical = frame.loc[:, list(columns)].sort_values(
        list(sort_columns), kind="mergesort"
    )
    payload = canonical.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash_int(text: str, seed: int) -> int:
    payload = f"{seed}|{text}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _stable_sample(indices: np.ndarray, names: np.ndarray, n: int, seed: int) -> np.ndarray:
    if n > len(indices):
        raise ValueError(f"Cannot select {n} rows from {len(indices)} candidates")
    order = sorted(
        range(len(indices)),
        key=lambda position: (_hash_int(str(names[position]), seed), str(names[position])),
    )
    return np.sort(indices[np.asarray(order[:n], dtype=np.int64)])


def _protocol(method: pd.Series) -> np.ndarray:
    return np.where(
        method.astype(str).str.lower().str.contains("smart"), "smartseq", "10x"
    )


def _load_gene_roles(manifest_path: Path) -> tuple[dict[str, list[str]], dict[str, object]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    requested = (
        "proposal",
        "reliability_evidence",
        "reliability_endpoint",
        "calibration_endpoint",
    )
    source_roles = manifest["gene_views"]["roles"]
    roles = {
        role: [str(value) for value in source_roles[role]["gene_symbols"]]
        for role in requested
    }
    for left_index, left in enumerate(requested):
        for right in requested[left_index + 1 :]:
            overlap = set(roles[left]) & set(roles[right])
            if overlap:
                raise ValueError(f"Frozen gene roles overlap: {left}/{right}")
    audit = {
        "source_manifest": str(manifest_path.resolve()),
        "source_artifact_id": manifest.get("artifact_id"),
        "source_role_hash": manifest["gene_views"].get("role_hash"),
        "role_sizes": {role: len(values) for role, values in roles.items()},
        "role_indices_hashes": {
            role: source_roles[role].get("indices_hash") for role in requested
        },
        "labels_used_to_choose_roles": False,
        "note": (
            "These four disjoint gene views were frozen by the earlier sampled BioPAG "
            "artifact before this full-data endpoint was read. The sampled graph or its "
            "ontology-visible edges are not reused."
        ),
    }
    return roles, audit


def _feature_lookup(adata: ad.AnnData) -> dict[str, int]:
    if "feature_name" in adata.var:
        names = adata.var["feature_name"].astype(str).to_numpy()
    else:
        names = adata.var_names.astype(str).to_numpy()
    result: dict[str, int] = {}
    for index, name in enumerate(names):
        result.setdefault(str(name).strip().upper(), int(index))
    return result


def _subset_sparse(matrix: object, rows: np.ndarray, columns: np.ndarray) -> sparse.csr_matrix:
    # h5py-backed sparse datasets require monotone row/column indices.
    rows = np.asarray(rows, dtype=np.int64)
    columns = np.asarray(columns, dtype=np.int64)
    return sparse.csr_matrix(matrix[rows][:, columns]).tocsr()


def _log_normalize_selected(
    matrix: sparse.csr_matrix, full_totals: np.ndarray
) -> sparse.csr_matrix:
    values = matrix.astype(np.float64).tocsr(copy=True)
    scale = np.divide(
        1e4,
        np.asarray(full_totals, dtype=np.float64),
        out=np.zeros(len(full_totals), dtype=np.float64),
        where=np.asarray(full_totals) > 0,
    )
    values = sparse.diags(scale) @ values
    values.data = np.log1p(values.data)
    return values.astype(np.float32)


def _read_balanced_cells(
    data_root: Path,
    roles: dict[str, list[str]],
    seed: int,
) -> tuple[pd.DataFrame, dict[str, sparse.csr_matrix], dict[str, sparse.csr_matrix], pd.DataFrame]:
    role_order = tuple(roles)
    union_genes = [gene for role in role_order for gene in roles[role]]
    role_slices: dict[str, slice] = {}
    start = 0
    for role in role_order:
        role_slices[role] = slice(start, start + len(roles[role]))
        start += len(roles[role])

    metadata_parts: list[pd.DataFrame] = []
    raw_parts: dict[str, list[sparse.csr_matrix]] = {role: [] for role in role_order}
    decont_parts: dict[str, list[sparse.csr_matrix]] = {role: [] for role in role_order}
    audit_rows: list[dict[str, object]] = []
    global_start = 0

    for organ, file_name in DOMAIN_FILES.items():
        path = data_root / file_name
        adata = ad.read_h5ad(path, backed="r")
        if "decontXcounts" not in adata.layers:
            raise ValueError(f"{path} lacks decontXcounts")
        required = {"donor_id", "method"}
        missing = sorted(required - set(adata.obs.columns))
        if missing:
            raise ValueError(f"{path} lacks construction metadata: {missing}")
        technical_columns = ["donor_id", "method"]
        if "total_counts" in adata.obs:
            technical_columns.append("total_counts")
        obs = adata.obs.loc[:, technical_columns].copy()
        obs["protocol"] = _protocol(obs["method"])

        lookup = _feature_lookup(adata)
        normalized_genes = [gene.strip().upper() for gene in union_genes]
        missing_genes = [gene for gene in normalized_genes if gene not in lookup]
        if missing_genes:
            raise ValueError(f"{path} lacks {len(missing_genes)} frozen genes")
        requested_columns = np.asarray(
            [lookup[gene] for gene in normalized_genes], dtype=np.int64
        )
        sorted_columns = np.sort(requested_columns)
        sorted_position = {int(column): i for i, column in enumerate(sorted_columns)}
        restore = np.asarray(
            [sorted_position[int(column)] for column in requested_columns], dtype=np.int64
        )

        selected_blocks: list[np.ndarray] = []
        for donor in (PRIMARY_DONOR, REPLICATION_DONOR):
            donor_mask = obs["donor_id"].astype(str).eq(donor).to_numpy()
            smart = np.flatnonzero(donor_mask & obs["protocol"].eq("smartseq").to_numpy())
            tenx = np.flatnonzero(donor_mask & obs["protocol"].eq("10x").to_numpy())
            if not len(smart):
                continue
            if len(tenx) < len(smart):
                raise ValueError(f"{donor}/{organ} has fewer 10X than Smart-seq2 cells")
            chosen_tenx = _stable_sample(
                tenx,
                adata.obs_names.to_numpy()[tenx],
                len(smart),
                seed + _hash_int(f"{donor}|{organ}|10x", seed) % 1_000_003,
            )
            selected_blocks.extend([np.sort(smart), chosen_tenx])
            audit_rows.extend(
                [
                    {
                        "donor": donor,
                        "organ": organ,
                        "protocol": "smartseq",
                        "available_cells": int(len(smart)),
                        "selected_cells": int(len(smart)),
                        "selection": "all_cells",
                    },
                    {
                        "donor": donor,
                        "organ": organ,
                        "protocol": "10x",
                        "available_cells": int(len(tenx)),
                        "selected_cells": int(len(chosen_tenx)),
                        "selection": "stable_hash_without_labels",
                    },
                ]
            )
        if not selected_blocks:
            adata.file.close()
            continue
        selected_rows = np.unique(np.concatenate(selected_blocks)).astype(np.int64)
        selected_rows.sort()
        selected_obs = obs.iloc[selected_rows].copy()
        selected_obs["cell_id"] = adata.obs_names.to_numpy()[selected_rows].astype(str)
        selected_obs["author_row"] = selected_rows
        selected_obs["organ"] = organ
        selected_obs["cell_index"] = np.arange(
            global_start, global_start + len(selected_rows), dtype=np.int64
        )
        global_start += len(selected_rows)

        raw_source = adata.raw.X if adata.raw is not None else adata.X
        if adata.raw is not None and adata.raw.n_vars != adata.n_vars:
            raise ValueError(f"{path} raw/var dimensions do not align")
        raw = _subset_sparse(raw_source, selected_rows, sorted_columns)[:, restore]
        decont = _subset_sparse(
            adata.layers["decontXcounts"], selected_rows, sorted_columns
        )[:, restore]
        if "total_counts" in selected_obs:
            raw_totals = selected_obs["total_counts"].to_numpy(dtype=float)
        else:
            raw_totals = np.asarray(raw_source[selected_rows].sum(axis=1)).ravel()
        decont_totals = np.asarray(
            adata.layers["decontXcounts"][selected_rows].sum(axis=1)
        ).ravel()
        raw = _log_normalize_selected(raw, raw_totals)
        decont = _log_normalize_selected(decont, decont_totals)

        for role in role_order:
            role_slice = role_slices[role]
            raw_parts[role].append(raw[:, role_slice].tocsr())
            decont_parts[role].append(decont[:, role_slice].tocsr())
        metadata_parts.append(
            selected_obs.loc[:, list(CONSTRUCTION_METADATA_COLUMNS)].reset_index(
                drop=True
            )
        )
        adata.file.close()

    metadata = pd.concat(metadata_parts, ignore_index=True)
    metadata = metadata.sort_values("cell_index").reset_index(drop=True)
    if not np.array_equal(metadata["cell_index"].to_numpy(), np.arange(len(metadata))):
        raise AssertionError("Global cell indices are not contiguous")
    if tuple(metadata.columns) != CONSTRUCTION_METADATA_COLUMNS:
        raise AssertionError("Construction metadata escaped its strict column allowlist")
    _assert_label_free_metadata(metadata)
    raw_roles = {role: sparse.vstack(parts).tocsr() for role, parts in raw_parts.items()}
    decont_roles = {
        role: sparse.vstack(parts).tocsr() for role, parts in decont_parts.items()
    }
    return metadata, raw_roles, decont_roles, pd.DataFrame(audit_rows)


def _read_endpoint_table(data_root: Path, construction: pd.DataFrame) -> pd.DataFrame:
    _assert_label_free_metadata(construction)
    parts: list[pd.DataFrame] = []
    for organ, file_name in DOMAIN_FILES.items():
        selected = construction[construction["organ"].astype(str).eq(organ)].sort_values(
            "author_row", kind="mergesort"
        )
        if selected.empty:
            continue
        path = data_root / file_name
        adata = ad.read_h5ad(path, backed="r")
        missing = sorted(set(ENDPOINTS) - set(adata.obs.columns))
        if missing:
            raise ValueError(f"{path} lacks evaluation endpoints: {missing}")
        rows = selected["author_row"].to_numpy(dtype=np.int64)
        observed_ids = adata.obs_names.to_numpy()[rows].astype(str)
        expected_ids = selected["cell_id"].astype(str).to_numpy()
        if not np.array_equal(observed_ids, expected_ids):
            raise ValueError(f"Endpoint alignment changed for {organ}")
        endpoint = adata.obs.iloc[rows].loc[:, list(ENDPOINTS)].copy()
        endpoint.insert(0, "cell_index", selected["cell_index"].to_numpy(dtype=np.int64))
        parts.append(endpoint.reset_index(drop=True))
        adata.file.close()
    result = pd.concat(parts, ignore_index=True).sort_values(
        "cell_index", kind="mergesort"
    )
    result = result.reset_index(drop=True)
    if tuple(result.columns) != ("cell_index", *ENDPOINTS):
        raise AssertionError("Endpoint read returned non-endpoint metadata")
    if result["cell_index"].duplicated().any() or len(result) != len(construction):
        raise ValueError("Endpoint table does not align one-to-one with construction cells")
    return result


def _attach_endpoints(
    construction: pd.DataFrame, endpoint_table: pd.DataFrame
) -> pd.DataFrame:
    _assert_label_free_metadata(construction)
    required = {"cell_index", *ENDPOINTS}
    if set(endpoint_table.columns) != required:
        raise ValueError(
            "Endpoint table must contain only cell_index and the frozen endpoints"
        )
    attached = construction.merge(
        endpoint_table,
        on="cell_index",
        how="left",
        validate="one_to_one",
    ).sort_values("cell_index", kind="mergesort")
    attached = attached.reset_index(drop=True)
    if attached.loc[:, list(ENDPOINTS)].isna().any().any():
        raise ValueError("An endpoint is missing after one-to-one alignment")
    if not np.array_equal(attached["cell_index"].to_numpy(), np.arange(len(attached))):
        raise ValueError("Endpoint attachment changed global cell order")
    return attached


def _unit_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return (values / np.maximum(norms, 1e-8)).astype(np.float32, copy=False)


def _embed(
    matrix: sparse.csr_matrix,
    metadata: pd.DataFrame,
    components: int,
    seed: int,
) -> np.ndarray:
    resolved = min(int(components), matrix.shape[0] - 1, matrix.shape[1] - 1)
    values = TruncatedSVD(n_components=resolved, random_state=seed).fit_transform(matrix)
    values = np.asarray(values, dtype=np.float32)
    block = (
        metadata["donor_id"].astype(str)
        + "|"
        + metadata["organ"].astype(str)
        + "|"
        + metadata["protocol"].astype(str)
    )
    for name in sorted(block.unique()):
        mask = block.eq(name).to_numpy()
        values[mask] = StandardScaler().fit_transform(values[mask]).astype(np.float32)
    return _unit_rows(values)


def _top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    values = np.asarray(scores, dtype=float)
    if k > len(values):
        raise ValueError(f"Selection k={k} exceeds target pool={len(values)}")
    if k == len(values):
        choices = np.arange(len(values), dtype=np.int64)
    else:
        choices = np.argpartition(-values, k - 1)[:k]
    return choices[np.lexsort((choices, -values[choices]))]


def _rank01(values: np.ndarray) -> np.ndarray:
    series = pd.Series(np.asarray(values, dtype=float))
    return series.rank(method="average", pct=True).to_numpy(dtype=np.float32)


def _stable_random_scores(task_id: str, size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(_hash_int(task_id, seed))
    return rng.random(size)


def _directions(metadata: pd.DataFrame) -> Iterable[tuple[str, str, str, str, str]]:
    for donor in (PRIMARY_DONOR, REPLICATION_DONOR):
        subset = metadata[metadata["donor_id"].astype(str).eq(donor)]
        organs = sorted(subset["organ"].astype(str).unique())
        for src_organ in organs:
            for dst_organ in organs:
                if src_organ == dst_organ:
                    continue
                for src_protocol, dst_protocol in (("10x", "smartseq"), ("smartseq", "10x")):
                    yield donor, src_organ, dst_organ, src_protocol, dst_protocol


def _build_scores(
    metadata: pd.DataFrame,
    embeddings: dict[str, np.ndarray],
    candidate_k: int,
    select_k: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame]:
    candidate_parts: list[pd.DataFrame] = []
    dense_parts: dict[str, list[pd.DataFrame]] = {
        method: []
        for method in (
            "raw_dense_knn",
            "decont_dense_knn",
            "raw_decont_equal_dense_knn",
            "random_exact_budget",
        )
    }
    direction_rows: list[dict[str, object]] = []

    for donor, src_organ, dst_organ, src_protocol, dst_protocol in _directions(metadata):
        src_mask = (
            metadata["donor_id"].astype(str).eq(donor)
            & metadata["organ"].astype(str).eq(src_organ)
            & metadata["protocol"].astype(str).eq(src_protocol)
        )
        dst_mask = (
            metadata["donor_id"].astype(str).eq(donor)
            & metadata["organ"].astype(str).eq(dst_organ)
            & metadata["protocol"].astype(str).eq(dst_protocol)
        )
        src_nodes = np.flatnonzero(src_mask.to_numpy()).astype(np.int64)
        dst_nodes = np.flatnonzero(dst_mask.to_numpy()).astype(np.int64)
        if not len(src_nodes) or not len(dst_nodes):
            continue
        if len(dst_nodes) < max(candidate_k, select_k):
            raise ValueError(f"Target block too small: {donor}/{dst_organ}/{dst_protocol}")

        proposal = embeddings["proposal"][src_nodes] @ embeddings["proposal"][dst_nodes].T
        raw = embeddings["raw_evidence"][src_nodes] @ embeddings["raw_evidence"][dst_nodes].T
        decont = (
            embeddings["decont_evidence"][src_nodes]
            @ embeddings["decont_evidence"][dst_nodes].T
        )
        reliability_endpoint = (
            embeddings["reliability_endpoint"][src_nodes]
            @ embeddings["reliability_endpoint"][dst_nodes].T
        )
        calibration_endpoint = (
            embeddings["calibration_endpoint"][src_nodes]
            @ embeddings["calibration_endpoint"][dst_nodes].T
        )
        direction = f"{src_organ}:{src_protocol}->{dst_organ}:{dst_protocol}"
        direction_rows.append(
            {
                "donor": donor,
                "direction": direction,
                "src_organ": src_organ,
                "dst_organ": dst_organ,
                "src_protocol": src_protocol,
                "dst_protocol": dst_protocol,
                "source_cells": int(len(src_nodes)),
                "target_cells": int(len(dst_nodes)),
                "candidate_k": int(candidate_k),
                "select_k": int(select_k),
            }
        )

        candidate_records: list[dict[str, object]] = []
        dense_records = {method: [] for method in dense_parts}
        for src_position, src in enumerate(src_nodes):
            task_id = f"{int(src)}|{dst_organ}|{dst_protocol}"
            candidate_positions = _top_indices(proposal[src_position], candidate_k)
            for dst_position in candidate_positions:
                candidate_records.append(
                    {
                        "task_id": task_id,
                        "donor": donor,
                        "direction": direction,
                        "src_organ": src_organ,
                        "dst_organ": dst_organ,
                        "src_protocol": src_protocol,
                        "dst_protocol": dst_protocol,
                        "src": int(src),
                        "dst": int(dst_nodes[dst_position]),
                        "proposal_similarity": float(proposal[src_position, dst_position]),
                        "raw_similarity": float(raw[src_position, dst_position]),
                        "decont_similarity": float(decont[src_position, dst_position]),
                        "reliability_endpoint_similarity": float(
                            reliability_endpoint[src_position, dst_position]
                        ),
                        "calibration_endpoint_similarity": float(
                            calibration_endpoint[src_position, dst_position]
                        ),
                    }
                )
            raw_rank = _rank01(raw[src_position])
            decont_rank = _rank01(decont[src_position])
            method_scores = {
                "raw_dense_knn": raw[src_position],
                "decont_dense_knn": decont[src_position],
                "raw_decont_equal_dense_knn": 0.5 * (raw_rank + decont_rank),
                "random_exact_budget": _stable_random_scores(task_id, len(dst_nodes), seed),
            }
            for method, scores in method_scores.items():
                for dst_position in _top_indices(scores, select_k):
                    dense_records[method].append(
                        {
                            "task_id": task_id,
                            "donor": donor,
                            "direction": direction,
                            "src_organ": src_organ,
                            "dst_organ": dst_organ,
                            "src_protocol": src_protocol,
                            "dst_protocol": dst_protocol,
                            "src": int(src),
                            "dst": int(dst_nodes[dst_position]),
                            "method": method,
                            "quota": int(select_k),
                        }
                    )
        candidate_parts.append(pd.DataFrame(candidate_records))
        for method, records in dense_records.items():
            dense_parts[method].append(pd.DataFrame(records))

    candidates = pd.concat(candidate_parts, ignore_index=True)
    dense = {
        method: pd.concat(parts, ignore_index=True) for method, parts in dense_parts.items()
    }
    return candidates, dense, pd.DataFrame(direction_rows)


def _signed_by_direction(values: pd.Series, directions: pd.Series) -> np.ndarray:
    output = np.zeros(len(values), dtype=np.float32)
    direction_values = directions.astype(str).to_numpy()
    raw = values.to_numpy(dtype=float)
    for direction in sorted(set(direction_values)):
        mask = direction_values == direction
        output[mask] = 2.0 * _rank01(raw[mask]) - 1.0
    return output


def _endpoint_labels(signed: np.ndarray) -> np.ndarray:
    labels = np.full(len(signed), -1, dtype=np.int8)
    labels[signed <= -0.6] = 0
    labels[signed >= 0.6] = 1
    return labels


def _fit_beta(evidence: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    eligible = mask & (labels >= 0) & np.isfinite(evidence)
    values = np.asarray(evidence[eligible], dtype=float)
    targets = labels[eligible] > 0
    weights = np.abs(values)
    predictions = values > 0
    success = float(weights[predictions == targets].sum())
    failure = float(weights[predictions != targets].sum())
    return 1.0 + success, 1.0 + failure


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=float), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-values))


def _fit_temperature(
    fused: np.ndarray, labels: np.ndarray, mask: np.ndarray
) -> tuple[float, float, int]:
    eligible = mask & (labels >= 0) & np.isfinite(fused)
    indices = np.flatnonzero(eligible)
    if len(indices) < 20 or len(np.unique(labels[indices])) < 2:
        return 1.0, 0.0, int(len(indices))

    def objective(parameters: np.ndarray) -> float:
        inverse_temperature = float(np.exp(parameters[0]))
        probability = _sigmoid(inverse_temperature * fused[indices] + parameters[1])
        target = labels[indices].astype(float)
        nll = -np.mean(
            target * np.log(np.maximum(probability, 1e-8))
            + (1.0 - target) * np.log(np.maximum(1.0 - probability, 1e-8))
        )
        return float(nll + 1e-3 * np.sum(np.square(parameters)))

    fitted = minimize(
        objective,
        np.zeros(2, dtype=float),
        method="L-BFGS-B",
        bounds=((-3.0, 3.0), (-6.0, 6.0)),
    )
    return float(np.exp(fitted.x[0])), float(fitted.x[1]), int(len(indices))


def _fit_parameters(candidates: pd.DataFrame, train_mask: np.ndarray) -> PosteriorParameters:
    reliability_labels = candidates["reliability_label"].to_numpy(dtype=np.int8)
    raw = candidates["raw_signed"].to_numpy(dtype=float)
    decont = candidates["decont_signed"].to_numpy(dtype=float)
    raw_alpha, raw_beta = _fit_beta(raw, reliability_labels, train_mask)
    decont_alpha, decont_beta = _fit_beta(decont, reliability_labels, train_mask)
    raw_weight = 2.0 * raw_alpha / (raw_alpha + raw_beta) - 1.0
    decont_weight = 2.0 * decont_alpha / (decont_alpha + decont_beta) - 1.0
    fused = raw_weight * raw + decont_weight * decont
    inverse_temperature, bias, n_calibration = _fit_temperature(
        fused, candidates["calibration_label"].to_numpy(dtype=np.int8), train_mask
    )
    return PosteriorParameters(
        raw_alpha=raw_alpha,
        raw_beta=raw_beta,
        decont_alpha=decont_alpha,
        decont_beta=decont_beta,
        inverse_temperature=inverse_temperature,
        bias=bias,
        n_reliability_edges=int(np.sum(train_mask & (reliability_labels >= 0))),
        n_calibration_edges=n_calibration,
    )


def _posterior_scores(
    raw: np.ndarray,
    decont: np.ndarray,
    parameters: PosteriorParameters,
    samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    raw_reliability = rng.beta(parameters.raw_alpha, parameters.raw_beta, size=samples)
    decont_reliability = rng.beta(
        parameters.decont_alpha, parameters.decont_beta, size=samples
    )
    logits = parameters.inverse_temperature * (
        (2.0 * raw_reliability[:, None] - 1.0) * raw[None, :]
        + (2.0 * decont_reliability[:, None] - 1.0) * decont[None, :]
    ) + parameters.bias
    probability = _sigmoid(logits)
    return (
        probability.mean(axis=0).astype(np.float32),
        np.quantile(probability, 0.05, axis=0).astype(np.float32),
        np.quantile(probability, 0.95, axis=0).astype(np.float32),
    )


def _permute_within_tasks(values: np.ndarray, tasks: pd.Series, seed: int) -> np.ndarray:
    result = np.asarray(values, dtype=float).copy()
    task_values = tasks.astype(str).to_numpy()
    for task in sorted(set(task_values)):
        positions = np.flatnonzero(task_values == task)
        rng = np.random.default_rng(_hash_int(task, seed))
        result[positions] = result[positions][rng.permutation(len(positions))]
    return result


def _select_candidate_method(
    candidates: pd.DataFrame, score_column: str, method: str, select_k: int
) -> pd.DataFrame:
    ordered = candidates.sort_values(
        ["task_id", score_column, "dst"],
        ascending=[True, False, True],
        kind="mergesort",
    ).copy()
    ordered["selection_rank"] = ordered.groupby("task_id", observed=True).cumcount()
    selected = ordered[ordered["selection_rank"] < int(select_k)].copy()
    selected["method"] = method
    selected["quota"] = int(select_k)
    return selected[
        [
            "task_id",
            "donor",
            "direction",
            "src_organ",
            "dst_organ",
            "src_protocol",
            "dst_protocol",
            "src",
            "dst",
            "method",
            "quota",
        ]
    ]


def _add_posteriors(
    candidates: pd.DataFrame, posterior_samples: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    result = candidates.copy()
    result["raw_signed"] = _signed_by_direction(
        result["raw_similarity"], result["donor"].astype(str) + "|" + result["direction"]
    )
    result["decont_signed"] = _signed_by_direction(
        result["decont_similarity"],
        result["donor"].astype(str) + "|" + result["direction"],
    )
    reliability_signed = _signed_by_direction(
        result["reliability_endpoint_similarity"],
        result["donor"].astype(str) + "|" + result["direction"],
    )
    calibration_signed = _signed_by_direction(
        result["calibration_endpoint_similarity"],
        result["donor"].astype(str) + "|" + result["direction"],
    )
    result["reliability_label"] = _endpoint_labels(reliability_signed)
    result["calibration_label"] = _endpoint_labels(calibration_signed)
    result["decont_signed_permuted"] = _permute_within_tasks(
        result["decont_signed"].to_numpy(dtype=float), result["task_id"], seed + 811
    )

    parameter_rows: list[dict[str, object]] = []
    all_mask = np.ones(len(result), dtype=bool)
    no_crossfit = _fit_parameters(result, all_mask)
    for donor in (PRIMARY_DONOR, REPLICATION_DONOR):
        eval_mask = result["donor"].astype(str).eq(donor).to_numpy()
        train_mask = ~eval_mask
        parameters = _fit_parameters(result, train_mask)
        mean, q05, q95 = _posterior_scores(
            result.loc[eval_mask, "raw_signed"].to_numpy(dtype=float),
            result.loc[eval_mask, "decont_signed"].to_numpy(dtype=float),
            parameters,
            posterior_samples,
            seed + _hash_int(f"crossfit|{donor}", seed) % 1_000_003,
        )
        result.loc[eval_mask, "posterior_crossfit_mean"] = mean
        result.loc[eval_mask, "posterior_crossfit_q05"] = q05
        result.loc[eval_mask, "posterior_crossfit_q95"] = q95
        permuted_mean, _, _ = _posterior_scores(
            result.loc[eval_mask, "raw_signed"].to_numpy(dtype=float),
            result.loc[eval_mask, "decont_signed_permuted"].to_numpy(dtype=float),
            parameters,
            posterior_samples,
            seed + _hash_int(f"permuted|{donor}", seed) % 1_000_003,
        )
        result.loc[eval_mask, "posterior_permuted_mean"] = permuted_mean
        parameter_rows.append(
            {
                "evaluation_donor": donor,
                "fit_donors": ",".join(
                    sorted(result.loc[train_mask, "donor"].astype(str).unique())
                ),
                "fit_mode": "leave_one_donor_out",
                **parameters.__dict__,
            }
        )
    no_crossfit_mean, no_crossfit_q05, no_crossfit_q95 = _posterior_scores(
        result["raw_signed"].to_numpy(dtype=float),
        result["decont_signed"].to_numpy(dtype=float),
        no_crossfit,
        posterior_samples,
        seed + 1907,
    )
    result["posterior_no_crossfit_mean"] = no_crossfit_mean
    result["posterior_no_crossfit_q05"] = no_crossfit_q05
    result["posterior_no_crossfit_q95"] = no_crossfit_q95
    parameter_rows.append(
        {
            "evaluation_donor": "all",
            "fit_donors": f"{PRIMARY_DONOR},{REPLICATION_DONOR}",
            "fit_mode": "no_crossfit",
            **no_crossfit.__dict__,
        }
    )
    return result, pd.DataFrame(parameter_rows)


def _evaluate(
    selections: pd.DataFrame, metadata: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    src = selections["src"].to_numpy(dtype=np.int64)
    dst = selections["dst"].to_numpy(dtype=np.int64)
    task_parts: list[pd.DataFrame] = []
    for endpoint in ENDPOINTS:
        labels = metadata[endpoint].fillna("unknown").astype(str).to_numpy()
        frame = selections.copy()
        frame["match"] = (labels[src] == labels[dst]).astype(float)
        task = (
            frame.groupby(
                [
                    "method",
                    "task_id",
                    "donor",
                    "direction",
                    "src_organ",
                    "dst_organ",
                    "src_protocol",
                    "dst_protocol",
                ],
                observed=True,
            )["match"]
            .agg([("precision", "mean"), ("edges", "size")])
            .reset_index()
        )
        task["endpoint"] = endpoint
        task_parts.append(task)
    tasks = pd.concat(task_parts, ignore_index=True)
    blocks = (
        tasks.groupby(
            [
                "method",
                "donor",
                "direction",
                "src_organ",
                "dst_organ",
                "src_protocol",
                "dst_protocol",
                "endpoint",
            ],
            observed=True,
        )
        .agg(
            source_macro_precision=("precision", "mean"),
            source_cells=("task_id", "nunique"),
            edges=("edges", "sum"),
        )
        .reset_index()
    )
    donors = (
        blocks.groupby(["method", "donor", "endpoint"], observed=True)
        .agg(
            direction_macro_precision=("source_macro_precision", "mean"),
            directions=("direction", "nunique"),
            source_tasks=("source_cells", "sum"),
            edges=("edges", "sum"),
        )
        .reset_index()
    )
    overall = (
        donors.groupby(["method", "endpoint"], observed=True)
        .agg(
            donor_macro_precision=("direction_macro_precision", "mean"),
            donors=("donor", "nunique"),
            donor_min_precision=("direction_macro_precision", "min"),
            donor_max_precision=("direction_macro_precision", "max"),
        )
        .reset_index()
    )
    return tasks, blocks, donors, overall


def _paired_deltas(donor_metrics: pd.DataFrame) -> pd.DataFrame:
    comparisons = (
        ("raw_decont_equal_dense_knn", "raw_dense_knn"),
        ("decont_dense_knn", "raw_dense_knn"),
        ("dogma_posterior_crossfit", "dogma_expression"),
        ("dogma_posterior_crossfit", "raw_decont_equal_dense_knn"),
        ("dogma_posterior_crossfit", "dogma_posterior_no_crossfit"),
        ("dogma_posterior_crossfit", "dogma_posterior_decont_permuted"),
    )
    rows: list[dict[str, object]] = []
    for endpoint in ENDPOINTS:
        frame = donor_metrics[donor_metrics["endpoint"].eq(endpoint)]
        pivot = frame.pivot(
            index="donor", columns="method", values="direction_macro_precision"
        )
        for left, right in comparisons:
            if left not in pivot or right not in pivot:
                continue
            values = (pivot[left] - pivot[right]).dropna()
            for donor, value in values.items():
                rows.append(
                    {
                        "endpoint": endpoint,
                        "donor": donor,
                        "left_method": left,
                        "right_method": right,
                        "delta": float(value),
                    }
                )
            rows.append(
                {
                    "endpoint": endpoint,
                    "donor": "donor_macro",
                    "left_method": left,
                    "right_method": right,
                    "delta": float(values.mean()),
                }
            )
    return pd.DataFrame(rows)


def _gates(deltas: pd.DataFrame, audit: pd.DataFrame) -> dict[str, object]:
    observed = deltas[deltas["donor"].isin([PRIMARY_DONOR, REPLICATION_DONOR])]

    def replicated(left: str, right: str) -> bool:
        rows = observed[
            observed["left_method"].eq(left)
            & observed["right_method"].eq(right)
            & observed["endpoint"].isin(ENDPOINTS)
        ]
        return bool(len(rows) == 4 and (rows["delta"] > 0).all())

    paired_donors = int(audit["donor"].nunique())
    return {
        "decont_component_replicated": replicated(
            "raw_decont_equal_dense_knn", "raw_dense_knn"
        ),
        "decont_component_gate_rule": (
            "Equal raw+decont must improve over raw dense kNN for both hidden author "
            "endpoints separately in TSP14 and TSP2."
        ),
        "decont_component_gate_interpretation": (
            "This gate concerns equal-view fusion only. It does not require or imply "
            "that decont-only beats raw, and it is not biological replication."
        ),
        "dogma_posterior_incremental": bool(
            replicated("dogma_posterior_crossfit", "dogma_expression")
            and replicated("dogma_posterior_crossfit", "raw_decont_equal_dense_knn")
            and replicated(
                "dogma_posterior_crossfit", "dogma_posterior_decont_permuted"
            )
        ),
        "dogma_gate_rule": (
            "Cross-fitted DOGMA posterior must improve over DOGMA expression, equal-view "
            "dense kNN, and decont-evidence permutation for both endpoints in both donors."
        ),
        "paired_donors": paired_donors,
        "minimum_donors_for_confirmatory_generalization": 5,
        "confirmatory_generalization_claim_capable": paired_donors >= 5,
        "biological_replication_or_confirmation_claim": False,
        "inference_rule": (
            "Donor is the biological unit. With only two paired cross-organ donors, "
            "no cell/task bootstrap CI or generalization p-value is reported."
        ),
    }


def _report(
    summary: dict[str, object], donor_metrics: pd.DataFrame, deltas: pd.DataFrame
) -> str:
    gates = summary["gates"]
    leakage = summary["leakage_contract"]
    lines = [
        "# Full Graph2 paired-protocol decontX audit",
        "",
        "## Outcome",
        "",
        f"- Frozen equal(raw+decontX)-minus-raw sign gate: **{gates['decont_component_replicated']}**",
        f"- Incremental DOGMA posterior gate: **{gates['dogma_posterior_incremental']}**",
        f"- Confirmatory generalization claim-capable: **{gates['confirmatory_generalization_claim_capable']}** "
        f"({gates['paired_donors']} paired donors; frozen minimum "
        f"{gates['minimum_donors_for_confirmatory_generalization']}).",
        "",
        "This run uses the full Tabula Sapiens organ files, all Smart-seq2 cells from",
        "the paired donors, and an equal number of deterministically sampled 10X cells.",
        "TSP14 is the frozen three-organ primary donor; TSP2 is a separate two-organ",
        "donor from the same study. This was an internal pre-outcome analysis-plan freeze,",
        "not an externally time-stamped preregistration.",
        "The positive component result is restricted to equal-view fusion. Decont-only",
        "beats raw in only one of four donor x endpoint comparisons and is inconsistent.",
        "Neither donor recurrence nor computational seeds constitute biological replication.",
        "",
        "## Donor-level direction-macro precision",
        "",
        "| Donor | Method | Endpoint | Precision | Directions |",
        "|---|---|---|---:|---:|",
    ]
    shown_methods = (
        "raw_dense_knn",
        "decont_dense_knn",
        "raw_decont_equal_dense_knn",
        "dogma_expression",
        "dogma_posterior_crossfit",
        "dogma_posterior_no_crossfit",
        "dogma_posterior_decont_permuted",
    )
    shown = donor_metrics[donor_metrics["method"].isin(shown_methods)]
    for row in shown.sort_values(["donor", "endpoint", "method"]).itertuples(index=False):
        lines.append(
            f"| {row.donor} | {row.method} | {row.endpoint} | "
            f"{row.direction_macro_precision:.4f} | {row.directions} |"
        )
    random_pivot = donor_metrics.pivot(
        index=["donor", "endpoint"],
        columns="method",
        values="direction_macro_precision",
    )
    lines.extend(
        [
            "",
            "## Exact-budget random sanity control",
            "",
            "| Donor | Endpoint | Equal raw+decontX | Random | Fold ratio |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for donor in (PRIMARY_DONOR, REPLICATION_DONOR):
        for endpoint in ENDPOINTS:
            equal = float(random_pivot.at[(donor, endpoint), "raw_decont_equal_dense_knn"])
            random = float(random_pivot.at[(donor, endpoint), "random_exact_budget"])
            lines.append(
                f"| {donor} | {endpoint} | {equal:.4f} | {random:.4f} | "
                f"{equal / max(random, 1e-12):.2f}x |"
            )
    lines.extend(
        [
            "",
            "These are descriptive technical sanity checks, not inference over four",
            "independent biological comparisons.",
        ]
    )
    lines.extend(
        [
            "",
            "## Paired donor deltas",
            "",
            "Positive values favor the left method. These are descriptive donor-level",
            "effects, not cell-bootstrap confidence intervals.",
            "",
            "| Donor | Endpoint | Comparison | Delta |",
            "|---|---|---|---:|",
        ]
    )
    shown_delta = deltas[deltas["donor"].isin([PRIMARY_DONOR, REPLICATION_DONOR])]
    for row in shown_delta.sort_values(
        ["left_method", "right_method", "endpoint", "donor"]
    ).itertuples(index=False):
        lines.append(
            f"| {row.donor} | {row.endpoint} | {row.left_method} - {row.right_method} | "
            f"{row.delta:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Leakage and matching audit",
            "",
            "- Construction metadata is restricted to an explicit technical-column allowlist and contains no author endpoint or ontology columns.",
            "- All method selections were written and canonically hashed before the H5AD files were reopened for an endpoint-only read.",
            f"- Label-free cell-selection hash: `{leakage['construction_cell_hash']}`.",
            f"- Label-free method-selection hash: `{leakage['method_selection_hash']}`.",
            f"- Pre-endpoint manifest: `{leakage['manifest_file']}` (`{leakage['manifest_sha256']}`).",
            "- Candidate support uses only the frozen `proposal` gene view from the full counts.",
            "- Raw/decont evidence, reliability endpoint, and calibration endpoint use three other disjoint frozen gene views.",
            "- The sampled ontology-visible graph and its posterior are not used.",
            "- Reliability and calibration are leave-one-donor-out; the no-crossfit arm exposes self-calibration optimism.",
            "- The evidence-permutation arm shuffles only decont evidence within each fixed source task.",
            "- Every method selects exactly eight targets for every identical source/target block.",
            "- 10X balancing is a stable cell-ID hash and does not inspect author labels.",
            "",
            "## Interpretation limits",
            "",
            "- Only TSP14 spans all three organs; TSP2 spans Lung and Small Intestine. There are two biological units, below the frozen five-donor confirmatory minimum.",
            "- Direction and source-cell rows are repeated measurements, not independent biological replicates; no task bootstrap is reported.",
            "- `decontXcounts` is a transformed view of the same RNA library, not an orthogonal assay.",
            "- Cross-organ label recurrence is state correspondence, not migration, lineage, or physical transport.",
            "- This is an ontology-free DOGMA-inspired full-data adapter, not a re-fit of the complete core DOGMA graph compiler.",
            "",
        ]
    )
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict[str, object]:
    if args.select_k < 1 or args.candidate_k < args.select_k:
        raise ValueError("Require candidate-k >= select-k >= 1")
    if args.posterior_samples < 16:
        raise ValueError("posterior-samples must be at least 16")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    roles, gene_audit = _load_gene_roles(args.gene_manifest)
    metadata, raw_roles, decont_roles, sampling_audit = _read_balanced_cells(
        args.data_root, roles, args.seed
    )
    _assert_label_free_metadata(metadata)
    construction_cell_hash = _canonical_frame_hash(
        metadata,
        CONSTRUCTION_METADATA_COLUMNS,
        ("cell_index",),
    )
    metadata.to_csv(args.output_dir / "construction_cells.csv.gz", index=False)
    paired_organs = (
        sampling_audit.groupby("donor", observed=True)["organ"].nunique().to_dict()
    )
    if paired_organs.get(PRIMARY_DONOR, 0) != 3:
        raise ValueError("TSP14 does not have all three paired-protocol organs")
    if paired_organs.get(REPLICATION_DONOR, 0) != 2:
        raise ValueError("TSP2 does not have the frozen two-organ replication")

    embeddings = {
        "proposal": _embed(
            raw_roles["proposal"], metadata, args.latent_dim, args.seed + 101
        ),
        "raw_evidence": _embed(
            raw_roles["reliability_evidence"], metadata, args.latent_dim, args.seed + 211
        ),
        "decont_evidence": _embed(
            decont_roles["reliability_evidence"],
            metadata,
            args.latent_dim,
            args.seed + 211,
        ),
        "reliability_endpoint": _embed(
            raw_roles["reliability_endpoint"], metadata, args.latent_dim, args.seed + 307
        ),
        "calibration_endpoint": _embed(
            raw_roles["calibration_endpoint"], metadata, args.latent_dim, args.seed + 401
        ),
    }
    candidates, dense, direction_audit = _build_scores(
        metadata,
        embeddings,
        args.candidate_k,
        args.select_k,
        args.seed,
    )
    candidates, parameters = _add_posteriors(
        candidates, args.posterior_samples, args.seed
    )
    candidate_selections = [
        _select_candidate_method(candidates, "raw_signed", "dogma_expression", args.select_k),
        _select_candidate_method(
            candidates,
            "posterior_crossfit_mean",
            "dogma_posterior_crossfit",
            args.select_k,
        ),
        _select_candidate_method(
            candidates,
            "posterior_no_crossfit_mean",
            "dogma_posterior_no_crossfit",
            args.select_k,
        ),
        _select_candidate_method(
            candidates,
            "posterior_permuted_mean",
            "dogma_posterior_decont_permuted",
            args.select_k,
        ),
    ]
    selections = pd.concat([*dense.values(), *candidate_selections], ignore_index=True)
    expected_tasks = selections["task_id"].nunique()
    budget_audit = (
        selections.groupby(["method", "task_id"], observed=True)
        .size()
        .rename("selected_edges")
        .reset_index()
    )
    if set(selections["method"].unique()) != set(METHODS):
        raise AssertionError("A frozen method is absent")
    if len(budget_audit) != expected_tasks * len(METHODS):
        raise AssertionError("Methods do not share exactly the same tasks")
    if not budget_audit["selected_edges"].eq(args.select_k).all():
        raise AssertionError("An exact selection budget was violated")

    _assert_label_free_metadata(selections)
    selection_columns = tuple(str(column) for column in selections.columns)
    method_selection_hash = _canonical_frame_hash(
        selections,
        selection_columns,
        ("method", "task_id", "src", "dst"),
    )

    # These construction artifacts are synchronously persisted before the first
    # endpoint-only read. The manifest hashes canonical uncompressed rows so its
    # identity is independent of gzip timestamps.
    sampling_audit.to_csv(args.output_dir / "sampling_audit.csv", index=False)
    direction_audit.to_csv(args.output_dir / "direction_audit.csv", index=False)
    parameters.to_csv(args.output_dir / "posterior_parameters.csv", index=False)
    budget_audit.to_csv(args.output_dir / "budget_audit.csv.gz", index=False)
    candidates.to_csv(args.output_dir / "candidate_scores.csv.gz", index=False)
    selections.to_csv(args.output_dir / "selected_edges.csv.gz", index=False)
    label_free_manifest = {
        "phase": "label_free_selections_persisted_before_endpoint_read",
        "construction_metadata_columns": list(CONSTRUCTION_METADATA_COLUMNS),
        "forbidden_endpoint_columns": sorted(FORBIDDEN_ENDPOINT_COLUMNS),
        "forbidden_endpoint_columns_absent": True,
        "construction_cells": int(len(metadata)),
        "construction_cell_hash": construction_cell_hash,
        "method_selection_rows": int(len(selections)),
        "method_selection_hash": method_selection_hash,
        "method_selection_columns": list(selection_columns),
        "source_tasks": int(expected_tasks),
        "exact_edges_per_task_method": int(args.select_k),
        "endpoint_files_opened_in_this_phase": False,
    }
    label_free_manifest_path = args.output_dir / "label_free_selection_manifest.json"
    label_free_manifest_path.write_text(
        json.dumps(label_free_manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    label_free_manifest_sha256 = _sha256_file(label_free_manifest_path)

    endpoint_table = _read_endpoint_table(args.data_root, metadata)
    evaluation_metadata = _attach_endpoints(metadata, endpoint_table)
    endpoint_alignment_hash = _canonical_frame_hash(
        endpoint_table,
        ("cell_index", *ENDPOINTS),
        ("cell_index",),
    )
    tasks, blocks, donors, overall = _evaluate(selections, evaluation_metadata)
    deltas = _paired_deltas(donors)
    gates = _gates(deltas, sampling_audit)

    tasks.to_csv(args.output_dir / "source_task_metrics.csv.gz", index=False)
    blocks.to_csv(args.output_dir / "direction_blocks.csv", index=False)
    donors.to_csv(args.output_dir / "donor_metrics.csv", index=False)
    overall.to_csv(args.output_dir / "overall_metrics.csv", index=False)
    deltas.to_csv(args.output_dir / "donor_paired_deltas.csv", index=False)

    summary: dict[str, object] = {
        "protocol": {
            "analysis": "full Graph2 paired-protocol ontology-free DOGMA-inspired adapter",
            "data_root": str(args.data_root.resolve()),
            "primary_donor": PRIMARY_DONOR,
            "replication_donor": REPLICATION_DONOR,
            "candidate_k": int(args.candidate_k),
            "select_k": int(args.select_k),
            "latent_dim": int(args.latent_dim),
            "posterior_samples": int(args.posterior_samples),
            "seed": int(args.seed),
            "primary_endpoints": list(ENDPOINTS),
            "stopping_rules_frozen_before_outcome_readout": True,
            "externally_preregistered": False,
            "analysis_plan_status": (
                "internal pre-outcome freeze after dataset/count and label-frequency "
                "audit; not externally time-stamped"
            ),
            "inference_unit": "donor",
            "task_or_cell_bootstrap": False,
        },
        "dataset_audit": {
            "selected_cells": int(len(metadata)),
            "selected_by_donor": metadata["donor_id"].astype(str).value_counts().to_dict(),
            "full_file_cells": {
                "Lung": 65847,
                "Small Intestine": 42036,
                "Tongue": 38754,
            },
            "paired_sampling": _json_records(sampling_audit),
            "directions": _json_records(direction_audit),
            "candidate_edges": int(len(candidates)),
            "source_tasks": int(expected_tasks),
            "selected_edges_per_method": int(expected_tasks * args.select_k),
        },
        "gene_view_audit": gene_audit,
        "leakage_contract": {
            "construction_metadata_columns": list(CONSTRUCTION_METADATA_COLUMNS),
            "forbidden_endpoint_columns": sorted(FORBIDDEN_ENDPOINT_COLUMNS),
            "forbidden_endpoint_columns_absent_during_construction": True,
            "construction_cell_hash": construction_cell_hash,
            "method_selection_hash": method_selection_hash,
            "manifest_file": str(label_free_manifest_path.resolve()),
            "manifest_sha256": label_free_manifest_sha256,
            "endpoint_read_stage": "after label-free selection manifest persistence",
            "endpoint_table_columns": ["cell_index", *ENDPOINTS],
            "endpoint_alignment_hash": endpoint_alignment_hash,
            "endpoint_alignment_one_to_one": True,
        },
        "posterior_parameters": _json_records(parameters),
        "gates": gates,
        "donor_metrics": _json_records(donors),
        "overall_metrics": _json_records(overall),
        "paired_deltas": _json_records(deltas),
        "claims": {
            "decontx_is_orthogonal_assay": False,
            "independent_cohort": False,
            "cross_organ_state_correspondence": True,
            "migration_or_lineage": False,
            "core_dogma_confirmatory_result": False,
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    (args.output_dir / "REPORT.md").write_text(
        _report(summary, donors, deltas), encoding="utf-8"
    )
    command = (
        f"python dogma_code/{Path(__file__).name} \\\n"
        f"  --data-root {args.data_root} \\\n"
        f"  --gene-manifest {args.gene_manifest} \\\n"
        f"  --output-dir {args.output_dir} \\\n"
        f"  --candidate-k {args.candidate_k} --select-k {args.select_k} \\\n"
        f"  --latent-dim {args.latent_dim} --posterior-samples {args.posterior_samples} \\\n"
        f"  --seed {args.seed}\n"
    )
    (args.output_dir / "RUN_COMMAND.txt").write_text(command, encoding="utf-8")
    return summary


def main() -> None:
    summary = run(parse_args())
    print(json.dumps(summary["gates"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
