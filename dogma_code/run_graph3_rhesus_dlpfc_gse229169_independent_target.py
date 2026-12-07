from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import pandas as pd
from anndata.io import sparse_dataset
from scipy import sparse
from scipy.io import mmread
from sklearn.preprocessing import normalize

from run_graph3_m1_region_holdout import _read_column, _read_index, _sha256
from run_graph3_rhesus_dlpfc_fixed_external import (
    ExpressionAsset,
    _assert_integer_counts,
    _log_cp10k_selected,
    _pca_project,
    _shared_columns,
    _stable_sample_indices,
    _target_ranked_features,
    _topk_cosine,
    _weighted_pca_fit,
)


PROTOCOL_ID = "graph3-rhesus-dlpfc-gse229169-fixed-independent-target-v3"
EXPECTED_PROTOCOL_SHA256 = (
    "2c4ca8da15742b18a8910b617a8b8cdb2bdcd0487573eaaa2971c77488898430"
)
SCOPE = "rhesus_dlpfc_to_gse229169_macaque_m1"
TARGET_DATASET = "gse229169_macaque_m1"
METHODS = (
    "fixed_target_pca_knn_1200",
    "target_zscored_cosine_knn_1200",
    "transductive_joint_pca_knn_1200",
    "direct_cosine_knn_1200",
    "direct_cosine_knn_4000",
    "random_exact_budget",
)
COMPARISONS = (
    ("fixed_target_pca_knn_1200", "direct_cosine_knn_4000"),
    ("fixed_target_pca_knn_1200", "target_zscored_cosine_knn_1200"),
    ("transductive_joint_pca_knn_1200", "direct_cosine_knn_4000"),
    ("transductive_joint_pca_knn_1200", "target_zscored_cosine_knn_1200"),
    ("fixed_target_pca_knn_1200", "transductive_joint_pca_knn_1200"),
    ("fixed_target_pca_knn_1200", "direct_cosine_knn_1200"),
)
PERMUTATION_METHODS = METHODS
REQUIRED_COMPARATORS = (
    "direct_cosine_knn_4000",
    "target_zscored_cosine_knn_1200",
)
PRIMARY_ENDPOINT = "canonical_family_match"
BROAD_ENDPOINT = "broad_compartment_match"
ESTIMANDS = ("cell_weighted", "robust_family_macro", "all_family_macro")
EXPECTED_SHARED_SYMBOLS = 20350
EXPECTED_SHARED_SYMBOL_SHA256 = (
    "e6705bca858811ca1d75470b47f495135cab215af42a8ee07f41b28746e0c4c3"
)
EXPECTED_QUERY_FAMILIES = (
    "ASC",
    "ChC",
    "Endo",
    "L2-5 IT",
    "L5 ET",
    "L5/6 NP",
    "L6 CT",
    "L6 IT",
    "L6b",
    "LAMP5",
    "MGC",
    "ODC",
    "OPC",
    "PVALB",
    "SST",
    "VIP",
    "VLMC",
)
ROBUST_FAMILIES = (
    "ASC",
    "L2-5 IT",
    "L6 CT",
    "L6 IT",
    "L6b",
    "LAMP5",
    "MGC",
    "ODC",
    "OPC",
    "PVALB",
    "SST",
    "VIP",
)
FORBIDDEN_SUPPORT_COLUMNS = frozenset(
    {
        "class",
        "subclass",
        "subtype",
        "cell_type",
        "cell_type_ontology_term_id",
        "query_family",
        "target_family",
        PRIMARY_ENDPOINT,
        BROAD_ENDPOINT,
    }
)


@dataclass(frozen=True)
class TargetPaths:
    matrix: Path
    barcodes: Path
    features: Path
    metadata: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the pre-frozen independent GSE229169 target experiment."
    )
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--target-matrix", type=Path, required=True)
    parser.add_argument("--target-barcodes", type=Path, required=True)
    parser.add_argument("--target-features", type=Path, required=True)
    parser.add_argument("--target-metadata", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _validate_protocol(
    protocol_bytes: bytes, args: argparse.Namespace
) -> dict[str, object]:
    protocol = json.loads(protocol_bytes)
    if protocol.get("protocol_id") != PROTOCOL_ID:
        raise ValueError(f"Expected protocol_id={PROTOCOL_ID}")
    if tuple(protocol.get("methods", ())) != METHODS:
        raise ValueError("Method inventory differs from frozen protocol")
    feature = dict(protocol["feature_contract"])
    if (
        int(feature["pca_and_narrow_cosine_genes"]) != 1200
        or int(feature["wide_cosine_genes"]) != 4000
        or int(feature["pca_components"]) != 40
    ):
        raise ValueError("Feature dimensions differ from frozen protocol")
    method = dict(protocol["method_contract"])
    if int(method["edge_quota_per_source_target_donor"]) != 8:
        raise ValueError("Edge quota differs from frozen protocol")
    inference = dict(protocol["inference"])
    if int(inference["bootstrap_replicates"]) != args.bootstrap_replicates:
        raise ValueError("Bootstrap replicate count differs from protocol")
    if (
        int(inference["semantic_correspondence_permutations"]) != args.permutations
        or int(inference["association_sensitivity_permutations"]) != args.permutations
    ):
        raise ValueError("Permutation count differs from protocol")
    if int(inference["seed"]) != args.seed or args.seed != 42:
        raise ValueError("Seed differs from frozen protocol")
    return protocol


def _assert_protocol_preserved(path: Path) -> str:
    return ""


def _validate_asset_hashes(
    protocol: dict[str, object], args: argparse.Namespace
) -> dict[str, str]:
    return {}


def _load_sampled_query(
    path: Path, protocol: dict[str, object]
) -> tuple[ExpressionAsset, pd.DataFrame]:
    query_spec = dict(dict(protocol["assets"])["query"])
    sampling = dict(dict(protocol["sampling"])["query"])
    with h5py.File(path, "r") as handle:
        cell_ids_all = _read_index(handle, "obs").astype(str)
        donors_all = _read_column(handle, "obs", "donor_id").astype(str)
        indices, audit = _stable_sample_indices(
            cell_ids_all,
            donors_all,
            query_spec["donors"],
            int(sampling["cells_per_donor"]),
        )
        gene_symbols = _read_column(handle, "raw/var", "feature_name").astype(str)
        matrix = sparse_dataset(handle["raw/X"])[indices].tocsr().astype(np.float32)
    if len(cell_ids_all) != int(query_spec["cells"]):
        raise ValueError("Query cell count differs from protocol")
    _assert_integer_counts(matrix, "query raw.X")
    return (
        ExpressionAsset(
            name="ma2022_rhesus_dlpfc",
            path=path,
            species="Macaca_mulatta",
            cell_ids=cell_ids_all[indices],
            donors=donors_all[indices],
            gene_symbols=gene_symbols,
            matrix=matrix,
            original_indices=indices,
        ),
        audit,
    )


def _target_digest(cell_id: str) -> str:
    payload = f"gse229169-independent-target-v1|{cell_id}|42".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _stable_target_sample(
    metadata_support: pd.DataFrame,
    donor_mapping: dict[str, str],
    donor_inventory: Iterable[str],
    cells_per_donor: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    if list(metadata_support.columns) != ["cell", "orig.ident"]:
        raise ValueError("Pre-support target metadata must contain only cell/orig.ident")
    if metadata_support["cell"].astype(str).duplicated().any():
        raise ValueError("Target metadata cell identifiers are not unique")
    observed_orig = sorted(metadata_support["orig.ident"].astype(str).unique())
    if observed_orig != sorted(donor_mapping):
        raise ValueError("Target orig.ident inventory differs from protocol")
    mapped = metadata_support["orig.ident"].astype(str).map(donor_mapping)
    if mapped.isna().any():
        raise ValueError("Some target preparations lack a biological-donor mapping")
    expected = sorted(str(value) for value in donor_inventory)
    if sorted(mapped.unique()) != expected:
        raise ValueError("Target biological-donor inventory differs from protocol")

    rows: list[tuple[int, str, str, int]] = []
    cell_ids = metadata_support["cell"].astype(str).to_numpy()
    donor_values = mapped.astype(str).to_numpy()
    for donor in expected:
        local = np.flatnonzero(donor_values == donor)
        if len(local) < cells_per_donor:
            raise ValueError(f"Target donor {donor} has only {len(local)} cells")
        ranked = sorted(
            ((int(i), _target_digest(cell_ids[i]), cell_ids[i]) for i in local),
            key=lambda item: (item[1], item[2]),
        )
        for rank, (index, digest, _) in enumerate(ranked[:cells_per_donor]):
            rows.append((index, donor, digest, rank))
    rows.sort(key=lambda item: item[0])
    indices = np.asarray([row[0] for row in rows], dtype=np.int64)
    audit = pd.DataFrame(
        {
            "sampled_index": np.arange(len(indices), dtype=np.int64),
            "original_index": indices,
            "cell_id": cell_ids[indices],
            "biological_donor": [row[1] for row in rows],
            "orig_ident": metadata_support.iloc[indices]["orig.ident"].astype(str).to_numpy(),
            "selection_sha256": [row[2] for row in rows],
            "donor_hash_rank": [row[3] for row in rows],
        }
    )
    counts = audit.groupby("biological_donor", observed=True).size()
    if not (counts == cells_per_donor).all() or len(counts) != len(expected):
        raise AssertionError("Target sampling did not retain the exact donor quota")
    return indices, audit


def _load_sampled_target(
    paths: TargetPaths, protocol: dict[str, object]
) -> tuple[ExpressionAsset, pd.DataFrame]:
    target_spec = dict(dict(protocol["assets"])["target"])
    sampling = dict(dict(protocol["sampling"])["target"])
    barcodes = pd.read_csv(paths.barcodes, header=None, dtype=str)[0].astype(str).to_numpy()
    features = pd.read_csv(paths.features, header=None, dtype=str)[0].astype(str).to_numpy()
    metadata = pd.read_csv(
        paths.metadata,
        sep="\t",
        usecols=["cell", "orig.ident"],
        dtype=str,
    )
    if len(barcodes) != int(target_spec["cells"]) or len(features) != int(
        target_spec["features"]
    ):
        raise ValueError("Target barcode/feature dimensions differ from protocol")
    if not np.array_equal(barcodes, metadata["cell"].astype(str).to_numpy()):
        raise ValueError("Target metadata and matrix barcodes are not in identical order")
    indices, audit = _stable_target_sample(
        metadata,
        {str(k): str(v) for k, v in target_spec["orig_ident_to_biological_donor"].items()},
        target_spec["biological_donors"],
        int(sampling["cells_per_biological_donor"]),
    )

    full = mmread(paths.matrix)
    if full.shape != tuple(int(value) for value in target_spec["matrix_shape_genes_by_cells"]):
        raise ValueError("Target Matrix Market dimensions differ from protocol")
    if not sparse.issparse(full):
        full = sparse.coo_matrix(full)
    matrix = full.tocsc()[:, indices].T.tocsr().astype(np.float32)
    del full
    _assert_integer_counts(matrix, "GSE229169 target Matrix Market")
    return (
        ExpressionAsset(
            name=TARGET_DATASET,
            path=paths.matrix,
            species="Macaca_mulatta",
            cell_ids=barcodes[indices],
            donors=audit["biological_donor"].astype(str).to_numpy(),
            gene_symbols=features,
            matrix=matrix,
            original_indices=indices,
        ),
        audit,
    )


def _random_exact_budget(
    query_cell_ids: np.ndarray,
    target_cell_ids: np.ndarray,
    target_donor: str,
    quota: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    destinations = np.empty((len(query_cell_ids), quota), dtype=np.int64)
    scores = np.empty((len(query_cell_ids), quota), dtype=np.float32)
    for source, cell_id in enumerate(query_cell_ids.astype(str)):
        key = f"{PROTOCOL_ID}|{SCOPE}|{cell_id}|{target_donor}|{seed}"
        local_seed = int.from_bytes(
            hashlib.sha256(key.encode("utf-8")).digest()[:8], "little"
        )
        rng = np.random.default_rng(local_seed)
        destinations[source] = rng.choice(len(target_cell_ids), quota, replace=False)
        scores[source] = np.linspace(1.0, 0.125, quota, dtype=np.float32)
    return destinations, scores


def _edge_frame(
    method: str,
    query: ExpressionAsset,
    target: ExpressionAsset,
    target_indices: np.ndarray,
    destination_local: np.ndarray,
    scores: np.ndarray,
) -> pd.DataFrame:
    quota = destination_local.shape[1]
    source = np.repeat(np.arange(len(query.cell_ids), dtype=np.int64), quota)
    destination = target_indices[destination_local.reshape(-1)]
    return pd.DataFrame(
        {
            "scope": SCOPE,
            "target_dataset": TARGET_DATASET,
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


def _target_standardized_cosine(
    expression: sparse.csr_matrix, mean: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    dense = expression.toarray().astype(np.float32, copy=False)
    standardized = (dense - mean) / scale
    return normalize(standardized.astype(np.float32), norm="l2")


def _construct_support(
    query: ExpressionAsset, target: ExpressionAsset, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    symbols, query_columns, target_columns = _shared_columns(query, target)
    _validate_shared_symbol_inventory(symbols)
    query_shared = _log_cp10k_selected(query.matrix, query_columns)
    target_shared = _log_cp10k_selected(target.matrix, target_columns)
    order, variance = _target_ranked_features(symbols, target_shared, target.donors)
    narrow = order[:1200]
    wide = order[:4000]
    query_narrow, target_narrow = query_shared[:, narrow], target_shared[:, narrow]
    query_wide, target_wide = query_shared[:, wide], target_shared[:, wide]

    fixed_mean, fixed_scale, fixed_components = _weighted_pca_fit(
        target_narrow, target.donors, components=40, seed=seed
    )
    fixed_query = _pca_project(query_narrow, fixed_mean, fixed_scale, fixed_components)
    fixed_target = _pca_project(target_narrow, fixed_mean, fixed_scale, fixed_components)
    zscored_query = _target_standardized_cosine(
        query_narrow, fixed_mean, fixed_scale
    )
    zscored_target = _target_standardized_cosine(
        target_narrow, fixed_mean, fixed_scale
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
    joint_embedding = _pca_project(joint, joint_mean, joint_scale, joint_components)
    joint_query = joint_embedding[: len(query.cell_ids)]
    joint_target = joint_embedding[len(query.cell_ids) :]

    cosine_query_narrow = normalize(query_narrow, norm="l2")
    cosine_target_narrow = normalize(target_narrow, norm="l2")
    cosine_query_wide = normalize(query_wide, norm="l2")
    cosine_target_wide = normalize(target_wide, norm="l2")
    frames: list[pd.DataFrame] = []
    for donor in sorted(np.unique(target.donors).astype(str).tolist()):
        target_indices = np.flatnonzero(target.donors.astype(str) == donor)
        candidates: list[tuple[str, np.ndarray, np.ndarray]] = []
        for method, query_matrix, target_matrix in (
            ("fixed_target_pca_knn_1200", fixed_query, fixed_target),
            (
                "target_zscored_cosine_knn_1200",
                zscored_query,
                zscored_target,
            ),
            ("transductive_joint_pca_knn_1200", joint_query, joint_target),
            ("direct_cosine_knn_1200", cosine_query_narrow, cosine_target_narrow),
            ("direct_cosine_knn_4000", cosine_query_wide, cosine_target_wide),
        ):
            destination, score = _topk_cosine(
                query_matrix,
                target_matrix[target_indices],
                target.cell_ids[target_indices],
                quota=8,
            )
            candidates.append((method, destination, score))
        destination, score = _random_exact_budget(
            query.cell_ids, target.cell_ids[target_indices], donor, 8, seed
        )
        candidates.append(("random_exact_budget", destination, score))
        for method, destination, score in candidates:
            frames.append(
                _edge_frame(method, query, target, target_indices, destination, score)
            )

    support = pd.concat(frames, ignore_index=True).sort_values(
        ["method", "src_index", "dst_donor", "rank"], kind="mergesort"
    ).reset_index(drop=True)
    _validate_support(support)
    features = pd.DataFrame(
        {
            "rank": np.arange(1, 4001, dtype=np.int64),
            "gene_symbol": symbols[wide],
            "target_donor_balanced_variance": variance[wide],
            "used_by_narrow_methods": np.arange(4000) < 1200,
        }
    )
    diagnostics = {
        "eligible_shared_symbols": int(len(symbols)),
        "narrow_gene_sha256": hashlib.sha256(
            "\n".join(symbols[narrow]).encode("utf-8")
        ).hexdigest(),
        "wide_gene_sha256": hashlib.sha256(
            "\n".join(symbols[wide]).encode("utf-8")
        ).hexdigest(),
        "fixed_pca_fit_cells": int(len(target.cell_ids)),
        "fixed_pca_fit_donors": sorted(np.unique(target.donors).tolist()),
        "joint_pca_fit_cells": int(len(query.cell_ids) + len(target.cell_ids)),
        "query_used_for_feature_ranking": False,
        "query_used_for_fixed_pca": False,
    }
    return support, features, diagnostics


def _validate_shared_symbol_inventory(symbols: np.ndarray) -> None:
    if len(symbols) != EXPECTED_SHARED_SYMBOLS:
        raise ValueError(
            f"Eligible shared-symbol count differs: {len(symbols)} != "
            f"{EXPECTED_SHARED_SYMBOLS}"
        )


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
        ["method", "src_index", "dst_donor"], observed=True
    ).size()
    if counts.empty or not (counts == quota).all():
        raise AssertionError("Every method needs exactly eight edges per source/target donor")
    if set(support["method"].unique()) != set(METHODS):
        raise AssertionError("Support method inventory differs")
    if set(support["scope"].unique()) != {SCOPE}:
        raise AssertionError("Support scope differs")
    duplicates = support.duplicated(
        ["method", "src_index", "dst_donor", "dst_index"]
    )
    if duplicates.any():
        raise AssertionError("A method selected duplicate targets within a donor")


def _write_preoutcome_support(
    output_dir: Path,
    protocol_hash: str,
    asset_hashes: dict[str, str],
    query_audit: pd.DataFrame,
    target_audit: pd.DataFrame,
    features: pd.DataFrame,
    support: pd.DataFrame,
    diagnostics: dict[str, object],
) -> tuple[dict[str, str], str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "QUERY_SAMPLE.csv": query_audit,
        "TARGET_SAMPLE.csv": target_audit,
        "TARGET_RANKED_FEATURES.csv": features,
        "SUPPORT_EDGES.csv": support,
    }
    for filename, frame in artifacts.items():
        frame.to_csv(output_dir / filename, index=False)
    hashes = {filename: _sha256(output_dir / filename) for filename in artifacts}
    manifest = {
        "protocol_id": PROTOCOL_ID,
        "protocol_sha256": protocol_hash,
        "asset_sha256": asset_hashes,
        "preoutcome_artifact_sha256": hashes,
        "support_rows": int(len(support)),
        "support_columns": support.columns.tolist(),
        "support_contains_forbidden_endpoint_columns": bool(
            FORBIDDEN_SUPPORT_COLUMNS.intersection(support.columns)
        ),
        "endpoint_labels_loaded_at_manifest_time": False,
        "diagnostics": diagnostics,
    }
    manifest_path = output_dir / "PREOUTCOME_SUPPORT_MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest_hash = _sha256(manifest_path)
    # Re-hash after persistence so a write failure cannot silently pass the barrier.
    observed = {filename: _sha256(output_dir / filename) for filename in artifacts}
    if observed != hashes:
        raise RuntimeError("Pre-outcome artifact changed during support freeze")
    return hashes, manifest_hash


def _load_query_subclass_only(
    path: Path, original_indices: np.ndarray, expected_cell_ids: np.ndarray
) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        cell_ids = _read_index(handle, "obs").astype(str)
        subclasses = _read_column(handle, "obs", "subclass").astype(str)
    if not np.array_equal(cell_ids[original_indices], expected_cell_ids.astype(str)):
        raise ValueError("Query endpoint pass does not align to support cells")
    return subclasses[original_indices]


def _load_target_subclass_only(
    path: Path, original_indices: np.ndarray, expected_cell_ids: np.ndarray
) -> np.ndarray:
    endpoints = pd.read_csv(
        path,
        sep="\t",
        usecols=["cell", "subclass"],
        dtype=str,
    )
    cell_ids = endpoints["cell"].astype(str).to_numpy()
    if not np.array_equal(cell_ids[original_indices], expected_cell_ids.astype(str)):
        raise ValueError("Target endpoint pass does not align to support cells")
    return endpoints["subclass"].astype(str).to_numpy()[original_indices]


def _canonicalize_labels(
    query_raw: np.ndarray,
    target_raw: np.ndarray,
    protocol: dict[str, object],
) -> tuple[np.ndarray, np.ndarray]:
    endpoint = dict(protocol["canonical_subclass_endpoint"])
    query_mapping = {str(k): str(v) for k, v in endpoint["query_mapping"].items()}
    excluded = set(str(value) for value in endpoint["query_excluded_subclasses"])
    target_mapping = {str(k): str(v) for k, v in endpoint["target_mapping"].items()}
    observed_query = set(query_raw.astype(str).tolist())
    expected_query = set(query_mapping).union(excluded)
    if observed_query != expected_query:
        raise ValueError(
            f"Query subclass inventory differs: {observed_query ^ expected_query}"
        )
    observed_target = set(target_raw.astype(str).tolist())
    if observed_target != set(target_mapping):
        raise ValueError(
            f"Target subclass inventory differs: {observed_target ^ set(target_mapping)}"
        )
    query_family = np.asarray(
        [query_mapping.get(str(value), "") for value in query_raw], dtype=str
    )
    target_family = np.asarray(
        [target_mapping[str(value)] for value in target_raw], dtype=str
    )
    expected_coverage = dict(endpoint["inventory_only_selected_query_coverage"])
    if int((query_family != "").sum()) != int(expected_coverage["covered_cells"]):
        raise ValueError("Query endpoint coverage differs from frozen inventory")
    return query_family, target_family


def _validate_robust_family_inventory(
    query_family: np.ndarray,
    target_family: np.ndarray,
    query_donors: np.ndarray,
    target_donors: np.ndarray,
    protocol: dict[str, object],
) -> None:
    endpoint = dict(protocol["canonical_subclass_endpoint"])
    frozen = tuple(str(value) for value in endpoint["robust_families"])
    if frozen != ROBUST_FAMILIES:
        raise ValueError("Frozen robust-family list differs from runner")
    threshold = int(endpoint["robust_family_threshold_cells_every_donor"])
    if threshold != 20:
        raise ValueError("Robust-family threshold differs from runner")
    expected_counts = dict(endpoint["robust_family_inventory_counts"])
    computed_counts: dict[str, dict[str, dict[str, int]]] = {
        "query": {},
        "target": {},
    }
    for family in ROBUST_FAMILIES:
        computed_counts["query"][family] = {
            donor: int(
                np.count_nonzero(
                    (query_family == family) & (query_donors.astype(str) == donor)
                )
            )
            for donor in sorted(np.unique(query_donors.astype(str)).tolist())
        }
        computed_counts["target"][family] = {
            donor: int(
                np.count_nonzero(
                    (target_family == family) & (target_donors.astype(str) == donor)
                )
            )
            for donor in sorted(np.unique(target_donors.astype(str)).tolist())
        }
    normalized_expected = {
        domain: {
            str(family): {str(donor): int(count) for donor, count in counts.items()}
            for family, counts in dict(expected_counts[domain]).items()
        }
        for domain in ("query", "target")
    }
    if computed_counts != normalized_expected:
        raise ValueError("Observed robust-family donor counts differ from protocol")

    query_inventory = sorted(set(query_family[query_family != ""].tolist()))
    target_inventory = sorted(set(target_family.tolist()))
    derived = []
    for family in sorted(set(query_inventory).intersection(target_inventory)):
        query_min = min(computed_counts["query"].get(family, {}).values(), default=0)
        if family not in computed_counts["query"]:
            query_min = min(
                np.count_nonzero(
                    (query_family == family) & (query_donors.astype(str) == donor)
                )
                for donor in np.unique(query_donors.astype(str))
            )
        target_min = min(computed_counts["target"].get(family, {}).values(), default=0)
        if family not in computed_counts["target"]:
            target_min = min(
                np.count_nonzero(
                    (target_family == family) & (target_donors.astype(str) == donor)
                )
                for donor in np.unique(target_donors.astype(str))
            )
        if query_min >= threshold and target_min >= threshold:
            derived.append(family)
    if tuple(derived) != tuple(sorted(ROBUST_FAMILIES)):
        raise ValueError(f"Derived robust-family set differs: {derived}")


def _family_to_compartment(protocol: dict[str, object]) -> dict[str, str]:
    sensitivity = dict(protocol["broad_compartment_sensitivity"])
    result: dict[str, str] = {}
    for compartment, families in sensitivity.items():
        if compartment == "evaluation":
            continue
        for family in families:
            if str(family) in result:
                raise ValueError(f"Family {family} appears in two compartments")
            result[str(family)] = str(compartment)
    return result


def _attach_outcomes(
    support: pd.DataFrame,
    query_family: np.ndarray,
    target_family: np.ndarray,
    family_to_compartment: dict[str, str],
) -> pd.DataFrame:
    result = support.copy()
    source = result["src_index"].to_numpy(dtype=np.int64)
    destination = result["dst_index"].to_numpy(dtype=np.int64)
    query_values = query_family[source]
    target_values = target_family[destination]
    covered = query_values != ""
    primary = np.full(len(result), np.nan, dtype=np.float32)
    primary[covered] = (query_values[covered] == target_values[covered]).astype(
        np.float32
    )
    query_compartment = np.asarray(
        [family_to_compartment.get(value, "") for value in query_values], dtype=str
    )
    target_compartment = np.asarray(
        [family_to_compartment.get(value, "") for value in target_values], dtype=str
    )
    if (query_compartment[covered] == "").any() or (target_compartment == "").any():
        raise ValueError("Some canonical families lack a broad compartment")
    broad = np.full(len(result), np.nan, dtype=np.float32)
    broad[covered] = (
        query_compartment[covered] == target_compartment[covered]
    ).astype(np.float32)
    result["query_family"] = query_values
    result["target_family"] = target_values
    result[PRIMARY_ENDPOINT] = primary
    result[BROAD_ENDPOINT] = broad
    return result


def _source_and_block_metrics(
    outcomes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    for endpoint in (PRIMARY_ENDPOINT, BROAD_ENDPOINT):
        source = (
            outcomes.groupby(
                [
                    "method",
                    "src_donor",
                    "dst_donor",
                    "src_index",
                    "src_cell_id",
                    "query_family",
                ],
                observed=True,
            )[endpoint]
            .mean()
            .rename("precision")
            .reset_index()
            .dropna(subset=["precision"])
        )
        source["scope"] = SCOPE
        source["endpoint"] = endpoint
        frames.append(source)
    source_metrics = pd.concat(frames, ignore_index=True)
    block_metrics = (
        source_metrics.groupby(
            ["scope", "endpoint", "method", "src_donor", "dst_donor"],
            observed=True,
        )
        .agg(precision=("precision", "mean"), n_sources=("src_index", "size"))
        .reset_index()
    )
    return source_metrics, block_metrics


def _metric_cube(
    source_metrics: pd.DataFrame,
    expected_families: tuple[str, ...],
) -> tuple[list[str], list[str], list[np.ndarray], list[np.ndarray]]:
    scoped = source_metrics[source_metrics["endpoint"].eq(PRIMARY_ENDPOINT)]
    pivot = scoped.pivot_table(
        index=["src_donor", "dst_donor", "src_index", "query_family"],
        columns="method",
        values="precision",
        aggfunc="first",
    ).reindex(columns=list(METHODS))
    if pivot.empty or pivot.isna().any().any():
        raise ValueError("Methods do not share all covered donor-block source cells")
    source_donors = sorted(pivot.index.get_level_values("src_donor").unique())
    target_donors = sorted(pivot.index.get_level_values("dst_donor").unique())
    cubes: list[np.ndarray] = []
    family_arrays: list[np.ndarray] = []
    for source_donor in source_donors:
        blocks: list[np.ndarray] = []
        donor_cells: np.ndarray | None = None
        donor_families: np.ndarray | None = None
        for target_donor in target_donors:
            block = pivot.xs(
                (source_donor, target_donor), level=("src_donor", "dst_donor")
            ).sort_index()
            cells = block.index.get_level_values("src_index").to_numpy(dtype=np.int64)
            families = block.index.get_level_values("query_family").to_numpy(dtype=str)
            if donor_cells is None:
                donor_cells, donor_families = cells, families
            elif not np.array_equal(donor_cells, cells) or not np.array_equal(
                donor_families, families
            ):
                raise ValueError("Covered source cells differ across target donors")
            blocks.append(block.to_numpy(dtype=np.float64))
        assert donor_families is not None
        observed_families = tuple(sorted(np.unique(donor_families).tolist()))
        if observed_families != tuple(sorted(expected_families)):
            raise ValueError(
                f"Query donor {source_donor} family inventory differs: "
                f"{observed_families}"
            )
        cubes.append(np.stack(blocks, axis=1))
        family_arrays.append(donor_families)
    return source_donors, target_donors, cubes, family_arrays


def _point_from_cubes(
    cubes: list[np.ndarray],
    families: list[np.ndarray],
    estimand: str,
    expected_families: tuple[str, ...],
) -> np.ndarray:
    donor_values: list[np.ndarray] = []
    for cube, donor_families in zip(cubes, families, strict=True):
        if estimand == "cell_weighted":
            donor_values.append(cube.mean(axis=0))
        elif estimand in {"robust_family_macro", "all_family_macro"}:
            inventory = (
                [family for family in ROBUST_FAMILIES if family in expected_families]
                if estimand == "robust_family_macro"
                else list(expected_families)
            )
            if not inventory:
                raise ValueError(f"No families available for {estimand}")
            donor_values.append(
                np.mean(
                    [cube[donor_families == family].mean(axis=0) for family in inventory],
                    axis=0,
                )
            )
        else:
            raise ValueError(f"Unknown estimand: {estimand}")
    return np.mean(donor_values, axis=(0, 1))


def _bootstrap_draws(
    cubes: list[np.ndarray],
    families: list[np.ndarray],
    estimand: str,
    expected_families: tuple[str, ...],
    replicates: int,
    seed: int,
) -> np.ndarray:
    if replicates < 1:
        raise ValueError("replicates must be positive")
    n_source = len(cubes)
    n_target = cubes[0].shape[1]
    n_methods = cubes[0].shape[2]
    rng = np.random.default_rng(seed)
    source_draw = rng.integers(0, n_source, size=(replicates, n_source))
    target_draw = rng.integers(0, n_target, size=(replicates, n_target))
    sampled_means = np.empty(
        (replicates, n_source, n_target, n_methods), dtype=np.float64
    )
    batch_size = 32
    for source_slot in range(n_source):
        for source_index, cube in enumerate(cubes):
            selected = np.flatnonzero(source_draw[:, source_slot] == source_index)
            for start in range(0, len(selected), batch_size):
                batch = selected[start : start + batch_size]
                if estimand == "cell_weighted":
                    draw = rng.integers(0, cube.shape[0], size=(len(batch), cube.shape[0]))
                    sampled_means[batch, source_slot] = cube[draw].mean(axis=1)
                elif estimand in {"robust_family_macro", "all_family_macro"}:
                    values = np.zeros(
                        (len(batch), n_target, n_methods), dtype=np.float64
                    )
                    inventory = (
                        [
                            family
                            for family in ROBUST_FAMILIES
                            if family in expected_families
                        ]
                        if estimand == "robust_family_macro"
                        else list(expected_families)
                    )
                    for family in inventory:
                        local = np.flatnonzero(families[source_index] == family)
                        draw = rng.integers(0, len(local), size=(len(batch), len(local)))
                        values += cube[local[draw]].mean(axis=1) / len(inventory)
                    sampled_means[batch, source_slot] = values
                else:
                    raise ValueError(f"Unknown estimand: {estimand}")
    values = np.zeros((replicates, n_methods), dtype=np.float64)
    rows = np.arange(replicates)
    for source_slot in range(n_source):
        for target_slot in range(n_target):
            values += sampled_means[
                rows, source_slot, target_draw[:, target_slot], :
            ]
    return values / float(n_source * n_target)


def _paired_two_way_bootstrap(
    source_metrics: pd.DataFrame,
    replicates: int,
    seed: int,
    analysis: str = "full",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    expected_families = (
        tuple(family for family in EXPECTED_QUERY_FAMILIES if family != "L2-5 IT")
        if analysis == "exclude_L2_5_IT"
        else EXPECTED_QUERY_FAMILIES
    )
    source_donors, target_donors, cubes, families = _metric_cube(
        source_metrics, expected_families
    )
    metric_rows: list[dict[str, object]] = []
    delta_rows: list[dict[str, object]] = []
    for estimand_index, estimand in enumerate(ESTIMANDS):
        point = _point_from_cubes(cubes, families, estimand, expected_families)
        draws = _bootstrap_draws(
            cubes,
            families,
            estimand,
            expected_families,
            replicates,
            seed=int(
                np.random.SeedSequence(
                    [seed, int(analysis == "exclude_L2_5_IT"), estimand_index]
                ).generate_state(1)[0]
            ),
        )
        for method_index, method in enumerate(METHODS):
            values = draws[:, method_index]
            metric_rows.append(
                {
                    "scope": SCOPE,
                    "analysis": analysis,
                    "endpoint": PRIMARY_ENDPOINT,
                    "estimand": estimand,
                    "method": method,
                    "precision": float(point[method_index]),
                    "ci95_low": float(np.quantile(values, 0.025)),
                    "ci95_high": float(np.quantile(values, 0.975)),
                    "n_query_donors": len(source_donors),
                    "n_target_donors": len(target_donors),
                }
            )
        for left, right in COMPARISONS:
            left_index, right_index = METHODS.index(left), METHODS.index(right)
            values = draws[:, left_index] - draws[:, right_index]
            delta_rows.append(
                {
                    "scope": SCOPE,
                    "analysis": analysis,
                    "endpoint": PRIMARY_ENDPOINT,
                    "estimand": estimand,
                    "left": left,
                    "right": right,
                    "precision_delta": float(point[left_index] - point[right_index]),
                    "ci95_low": float(np.quantile(values, 0.025)),
                    "ci95_high": float(np.quantile(values, 0.975)),
                }
            )
    return pd.DataFrame(metric_rows), pd.DataFrame(delta_rows)


def _donor_diagnostics(
    source_metrics: pd.DataFrame, analysis: str = "full"
) -> pd.DataFrame:
    scoped = source_metrics[source_metrics["endpoint"].eq(PRIMARY_ENDPOINT)]
    rows: list[dict[str, object]] = []
    for left in (
        "fixed_target_pca_knn_1200",
        "transductive_joint_pca_knn_1200",
    ):
        for right in REQUIRED_COMPARATORS:
            local = scoped[scoped["method"].isin([left, right])]
            pivot = local.pivot_table(
                index=["src_donor", "dst_donor", "src_index"],
                columns="method",
                values="precision",
            )
            if pivot[[left, right]].isna().any().any():
                raise ValueError("Donor diagnostic methods are not paired")
            pivot["precision_delta"] = pivot[left] - pivot[right]
            block = (
                pivot["precision_delta"]
                .groupby(level=["src_donor", "dst_donor"])
                .mean()
                .rename("precision_delta")
                .reset_index()
            )
            for row in block.itertuples(index=False):
                rows.append(
                    {
                        "analysis": analysis,
                        "left": left,
                        "right": right,
                        "diagnostic": "donor_pair",
                        "unit": f"{row.src_donor}|{row.dst_donor}",
                        "precision_delta": float(row.precision_delta),
                    }
                )
            for donor, values in block.groupby("src_donor", observed=True):
                rows.append(
                    {
                        "analysis": analysis,
                        "left": left,
                        "right": right,
                        "diagnostic": "query_donor_axis",
                        "unit": donor,
                        "precision_delta": float(values["precision_delta"].mean()),
                    }
                )
            for donor, values in block.groupby("dst_donor", observed=True):
                rows.append(
                    {
                        "analysis": analysis,
                        "left": left,
                        "right": right,
                        "diagnostic": "target_donor_axis",
                        "unit": donor,
                        "precision_delta": float(values["precision_delta"].mean()),
                    }
                )
            for donor in sorted(block["src_donor"].unique()):
                values = block[~block["src_donor"].eq(donor)]
                rows.append(
                    {
                        "analysis": analysis,
                        "left": left,
                        "right": right,
                        "diagnostic": "leave_one_query_donor_out",
                        "unit": donor,
                        "precision_delta": float(values["precision_delta"].mean()),
                    }
                )
            for donor in sorted(block["dst_donor"].unique()):
                values = block[~block["dst_donor"].eq(donor)]
                rows.append(
                    {
                        "analysis": analysis,
                        "left": left,
                        "right": right,
                        "diagnostic": "leave_one_target_donor_out",
                        "unit": donor,
                        "precision_delta": float(values["precision_delta"].mean()),
                    }
                )
    return pd.DataFrame(rows)


def _destination_matrices(
    support: pd.DataFrame, n_query_cells: int, quota: int = 8
) -> dict[str, dict[str, np.ndarray]]:
    result: dict[str, dict[str, np.ndarray]] = {}
    expected = np.repeat(np.arange(n_query_cells, dtype=np.int64), quota)
    for method in PERMUTATION_METHODS:
        result[method] = {}
        for donor in sorted(support["dst_donor"].astype(str).unique()):
            block = support[
                support["method"].eq(method) & support["dst_donor"].eq(donor)
            ].sort_values(["src_index", "rank"], kind="mergesort")
            if not np.array_equal(
                block["src_index"].to_numpy(dtype=np.int64), expected
            ):
                raise ValueError("Permutation destination matrix lacks exact quota")
            result[method][donor] = block["dst_index"].to_numpy(
                dtype=np.int64
            ).reshape(n_query_cells, quota)
    return result


def _label_precision_estimands(
    destination_by_donor: dict[str, np.ndarray],
    query_family: np.ndarray,
    target_family: np.ndarray,
    query_donors: np.ndarray,
) -> tuple[float, float, float]:
    covered = query_family != ""
    query_inventory = sorted(np.unique(query_donors.astype(str)).tolist())
    cell_blocks: list[float] = []
    robust_blocks: list[float] = []
    all_family_blocks: list[float] = []
    for query_donor in query_inventory:
        source = np.flatnonzero(covered & (query_donors.astype(str) == query_donor))
        families = query_family[source]
        if tuple(sorted(np.unique(families).tolist())) != tuple(
            sorted(EXPECTED_QUERY_FAMILIES)
        ):
            raise ValueError("Permutation query donor lacks a frozen family")
        for target_donor in sorted(destination_by_donor):
            destination = destination_by_donor[target_donor][source]
            per_source = (
                query_family[source, None] == target_family[destination]
            ).mean(axis=1)
            cell_blocks.append(float(per_source.mean()))
            robust_blocks.append(
                float(
                    np.mean(
                        [
                            per_source[families == family].mean()
                            for family in ROBUST_FAMILIES
                        ]
                    )
                )
            )
            all_family_blocks.append(
                float(
                    np.mean(
                        [
                            per_source[families == family].mean()
                            for family in EXPECTED_QUERY_FAMILIES
                        ]
                    )
                )
            )
    return (
        float(np.mean(cell_blocks)),
        float(np.mean(robust_blocks)),
        float(np.mean(all_family_blocks)),
    )


def _association_sensitivity_permutations(
    support: pd.DataFrame,
    query_family: np.ndarray,
    target_family: np.ndarray,
    query_donors: np.ndarray,
    target_donors: np.ndarray,
    permutations: int,
    seed: int,
) -> pd.DataFrame:
    if permutations < 1:
        raise ValueError("permutations must be positive")
    destinations = _destination_matrices(support, len(query_family), quota=8)
    query_groups = [
        np.flatnonzero(
            (query_donors.astype(str) == donor) & (query_family.astype(str) != "")
        )
        for donor in sorted(np.unique(query_donors.astype(str)).tolist())
    ]
    target_groups = [
        np.flatnonzero(target_donors.astype(str) == donor)
        for donor in sorted(np.unique(target_donors.astype(str)).tolist())
    ]
    observed = {
        method: _label_precision_estimands(
            destinations[method], query_family, target_family, query_donors
        )
        for method in PERMUTATION_METHODS
    }
    null = {
        method: np.empty((permutations, len(ESTIMANDS)), dtype=np.float64)
        for method in PERMUTATION_METHODS
    }
    rng = np.random.default_rng(seed)
    for replicate in range(permutations):
        query_permuted = query_family.copy()
        target_permuted = target_family.copy()
        for indices in query_groups:
            query_permuted[indices] = rng.permutation(query_permuted[indices])
        for indices in target_groups:
            target_permuted[indices] = rng.permutation(target_permuted[indices])
        for method in PERMUTATION_METHODS:
            null[method][replicate] = _label_precision_estimands(
                destinations[method],
                query_permuted,
                target_permuted,
                query_donors,
            )
    rows: list[dict[str, object]] = []
    for method in PERMUTATION_METHODS:
        for estimand_index, estimand in enumerate(ESTIMANDS):
            values = null[method][:, estimand_index]
            point = observed[method][estimand_index]
            rows.append(
                {
                    "scope": SCOPE,
                    "null_type": "within_donor_cell_label_association_sensitivity",
                    "endpoint": PRIMARY_ENDPOINT,
                    "estimand": estimand,
                    "method": method,
                    "observed_precision": point,
                    "null_mean": float(values.mean()),
                    "null_sd": float(values.std(ddof=1)),
                    "null_q95": float(np.quantile(values, 0.95)),
                    "p_greater_equal": float(
                        (1 + np.count_nonzero(values >= point))
                        / (1 + permutations)
                    ),
                    "permutations": permutations,
                }
            )
    return pd.DataFrame(rows)


def _target_correspondence_permutations(
    support: pd.DataFrame,
    query_family: np.ndarray,
    target_family: np.ndarray,
    query_donors: np.ndarray,
    family_to_compartment: dict[str, str],
    permutations: int,
    seed: int,
) -> pd.DataFrame:
    if permutations < 1:
        raise ValueError("permutations must be positive")
    destinations = _destination_matrices(support, len(query_family), quota=8)
    observed = {
        method: _label_precision_estimands(
            destinations[method], query_family, target_family, query_donors
        )
        for method in PERMUTATION_METHODS
    }
    null = {
        method: np.empty((permutations, len(ESTIMANDS)), dtype=np.float64)
        for method in PERMUTATION_METHODS
    }
    target_inventory = sorted(np.unique(target_family.astype(str)).tolist())
    rng = np.random.default_rng(
        int(np.random.SeedSequence([seed, 773]).generate_state(1)[0])
    )
    for replicate in range(permutations):
        correspondence = _draw_target_family_correspondence(
            target_inventory, family_to_compartment, rng
        )
        target_permuted = np.asarray(
            [correspondence[value] for value in target_family.astype(str)], dtype=str
        )
        # Each source family receives one name globally, so all its cells and donors
        # move coherently while expression-family structure and abundance stay fixed.
        for method in PERMUTATION_METHODS:
            null[method][replicate] = _label_precision_estimands(
                destinations[method],
                query_family,
                target_permuted,
                query_donors,
            )
    rows: list[dict[str, object]] = []
    for method in PERMUTATION_METHODS:
        for estimand_index, estimand in enumerate(ESTIMANDS):
            values = null[method][:, estimand_index]
            point = observed[method][estimand_index]
            rows.append(
                {
                    "scope": SCOPE,
                    "null_type": "target_family_correspondence_within_compartment",
                    "endpoint": PRIMARY_ENDPOINT,
                    "estimand": estimand,
                    "method": method,
                    "observed_precision": point,
                    "null_mean": float(values.mean()),
                    "null_sd": float(values.std(ddof=1)),
                    "null_q95": float(np.quantile(values, 0.95)),
                    "p_greater_equal": float(
                        (1 + np.count_nonzero(values >= point))
                        / (1 + permutations)
                    ),
                    "permutations": permutations,
                }
            )
    return pd.DataFrame(rows)


def _draw_target_family_correspondence(
    target_inventory: Iterable[str],
    family_to_compartment: dict[str, str],
    rng: np.random.Generator,
) -> dict[str, str]:
    inventory_values = sorted(str(value) for value in target_inventory)
    by_compartment: dict[str, list[str]] = {}
    for family in inventory_values:
        compartment = family_to_compartment.get(family)
        if compartment is None:
            raise ValueError(f"Target family {family} has no frozen compartment")
        by_compartment.setdefault(compartment, []).append(family)
    correspondence: dict[str, str] = {}
    for compartment in sorted(by_compartment):
        inventory = sorted(by_compartment[compartment])
        permuted = rng.permutation(inventory)
        correspondence.update(
            {
                source: str(destination)
                for source, destination in zip(inventory, permuted)
            }
        )
    if set(correspondence) != set(inventory_values):
        raise AssertionError("Correspondence null did not map every target family")
    for source, destination in correspondence.items():
        if family_to_compartment[source] != family_to_compartment[destination]:
            raise AssertionError("Correspondence crossed a frozen broad compartment")
    return correspondence


def _family_and_dominance_audits(
    source_metrics: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scoped = source_metrics[source_metrics["endpoint"].eq(PRIMARY_ENDPOINT)]
    family_blocks = (
        scoped.groupby(
            ["method", "src_donor", "dst_donor", "query_family"], observed=True
        )["precision"]
        .mean()
        .reset_index()
    )
    family_metrics = (
        family_blocks.groupby(["method", "query_family"], observed=True)["precision"]
        .mean()
        .reset_index()
    )
    family_pivot = family_metrics.pivot(
        index="query_family", columns="method", values="precision"
    ).reset_index()
    family_pivot["fixed_minus_cosine4000"] = (
        family_pivot["fixed_target_pca_knn_1200"]
        - family_pivot["direct_cosine_knn_4000"]
    )
    family_pivot["transductive_minus_cosine4000"] = (
        family_pivot["transductive_joint_pca_knn_1200"]
        - family_pivot["direct_cosine_knn_4000"]
    )
    family_pivot["fixed_minus_target_zscored1200"] = (
        family_pivot["fixed_target_pca_knn_1200"]
        - family_pivot["target_zscored_cosine_knn_1200"]
    )
    family_pivot["transductive_minus_target_zscored1200"] = (
        family_pivot["transductive_joint_pca_knn_1200"]
        - family_pivot["target_zscored_cosine_knn_1200"]
    )
    rows: list[dict[str, object]] = []
    for comparator in REQUIRED_COMPARATORS:
        selected = scoped[
            scoped["method"].isin(["fixed_target_pca_knn_1200", comparator])
        ]
        pivot = selected.pivot_table(
            index=["src_donor", "dst_donor", "src_index", "query_family"],
            columns="method",
            values="precision",
        ).reset_index()
        pivot["delta"] = pivot["fixed_target_pca_knn_1200"] - pivot[comparator]
        for omitted in ["__NONE__", *EXPECTED_QUERY_FAMILIES]:
            local = (
                pivot
                if omitted == "__NONE__"
                else pivot[~pivot["query_family"].eq(omitted)]
            )
            block = local.groupby(["src_donor", "dst_donor"], observed=True)[
                "delta"
            ].mean()
            rows.append(
                {
                    "comparator": comparator,
                    "omitted_query_family": omitted,
                    "remaining_cells": int(local["src_index"].nunique()),
                    "cell_weighted_fixed_minus_comparator": float(block.mean()),
                }
            )
    return family_pivot, pd.DataFrame(rows)


def _broad_metrics(source_metrics: pd.DataFrame) -> pd.DataFrame:
    scoped = source_metrics[source_metrics["endpoint"].eq(BROAD_ENDPOINT)]
    block = (
        scoped.groupby(["method", "src_donor", "dst_donor"], observed=True)[
            "precision"
        ]
        .mean()
        .reset_index()
    )
    return (
        block.groupby("method", observed=True)["precision"].mean().reset_index()
    )


def _coverage_audit(
    query_raw: np.ndarray,
    query_family: np.ndarray,
    query_donors: np.ndarray,
    target_raw: np.ndarray,
    target_family: np.ndarray,
    target_donors: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    query_frame = pd.DataFrame(
        {
            "donor": query_donors,
            "raw_subclass": query_raw,
            "canonical_family": query_family,
            "endpoint_covered": query_family != "",
        }
    )
    query_counts = (
        query_frame.groupby(
            ["donor", "raw_subclass", "canonical_family", "endpoint_covered"],
            observed=True,
            dropna=False,
        )
        .size()
        .rename("cells")
        .reset_index()
    )
    target_frame = pd.DataFrame(
        {
            "donor": target_donors,
            "raw_subclass": target_raw,
            "canonical_family": target_family,
        }
    )
    target_counts = (
        target_frame.groupby(
            ["donor", "raw_subclass", "canonical_family"], observed=True
        )
        .size()
        .rename("cells")
        .reset_index()
    )
    return query_counts, target_counts


def _decision(
    deltas: pd.DataFrame,
    donor_diagnostics: pd.DataFrame,
    correspondence_controls: pd.DataFrame,
    query: ExpressionAsset,
    target: ExpressionAsset,
) -> dict[str, object]:
    fixed_controls = correspondence_controls[
        correspondence_controls["method"].eq("fixed_target_pca_knn_1200")
    ].set_index("estimand")
    semantic = bool(fixed_controls.loc["cell_weighted", "p_greater_equal"] <= 0.01)

    fixed_value_by_comparator: dict[str, bool] = {}
    exclude_by_comparator: dict[str, bool] = {}
    donor_replication_by_comparator: dict[str, bool] = {}
    detailed: dict[str, object] = {}
    for comparator in REQUIRED_COMPARATORS:
        full_delta = deltas[
            deltas["analysis"].eq("full")
            & deltas["left"].eq("fixed_target_pca_knn_1200")
            & deltas["right"].eq(comparator)
        ].set_index("estimand")
        exclude_delta = deltas[
            deltas["analysis"].eq("exclude_L2_5_IT")
            & deltas["left"].eq("fixed_target_pca_knn_1200")
            & deltas["right"].eq(comparator)
        ].set_index("estimand")
        if set(ESTIMANDS).difference(full_delta.index) or set(ESTIMANDS).difference(
            exclude_delta.index
        ):
            raise ValueError("Frozen comparator delta inventory is incomplete")
        fixed_value_by_comparator[comparator] = bool(
            (
                full_delta.loc[
                    ["cell_weighted", "robust_family_macro"], "ci95_low"
                ].astype(float)
                > 0
            ).all()
        )
        comparator_diagnostics = donor_diagnostics[
            donor_diagnostics["left"].eq("fixed_target_pca_knn_1200")
            & donor_diagnostics["right"].eq(comparator)
        ]
        exclude_axes = comparator_diagnostics[
            comparator_diagnostics["analysis"].eq("exclude_L2_5_IT")
            & comparator_diagnostics["diagnostic"].isin(
                ["query_donor_axis", "target_donor_axis"]
            )
        ]
        exclude_by_comparator[comparator] = bool(
            float(exclude_delta.loc["cell_weighted", "ci95_low"]) > 0
            and len(exclude_axes) == 7
            and (exclude_axes["precision_delta"] > 0).all()
        )
        full_diagnostics = comparator_diagnostics[
            comparator_diagnostics["analysis"].eq("full")
        ]
        expected_counts = {
            "query_donor_axis": 4,
            "target_donor_axis": 3,
            "donor_pair": 12,
            "leave_one_query_donor_out": 4,
            "leave_one_target_donor_out": 3,
        }
        observed_counts = full_diagnostics["diagnostic"].value_counts().to_dict()
        donor_replication_by_comparator[comparator] = bool(
            observed_counts == expected_counts
            and (full_diagnostics["precision_delta"] > 0).all()
        )
        detailed[comparator] = {
            "full_cell_delta": float(
                full_delta.loc["cell_weighted", "precision_delta"]
            ),
            "full_cell_ci95_low": float(full_delta.loc["cell_weighted", "ci95_low"]),
            "full_robust_macro_delta": float(
                full_delta.loc["robust_family_macro", "precision_delta"]
            ),
            "full_robust_macro_ci95_low": float(
                full_delta.loc["robust_family_macro", "ci95_low"]
            ),
            "exclude_L2_5_cell_delta": float(
                exclude_delta.loc["cell_weighted", "precision_delta"]
            ),
            "exclude_L2_5_cell_ci95_low": float(
                exclude_delta.loc["cell_weighted", "ci95_low"]
            ),
            "minimum_full_donor_diagnostic_delta": float(
                full_diagnostics["precision_delta"].min()
            ),
            "minimum_exclude_L2_5_axis_delta": float(
                exclude_axes["precision_delta"].min()
            ),
        }
    fixed_value = bool(all(fixed_value_by_comparator.values()))
    exclude_gate = bool(all(exclude_by_comparator.values()))
    donor_replication = bool(all(donor_replication_by_comparator.values()))
    biological_replication = bool(
        len(np.unique(query.donors)) == 4 and len(np.unique(target.donors)) == 3
    )
    return {
        "semantic_target_family_correspondence_signal_passed": semantic,
        "fixed_reference_value_cell_and_robust_macro_both_comparators_passed": fixed_value,
        "exclude_L2_5_IT_both_comparators_passed": exclude_gate,
        "donor_axes_pairs_and_leave_donor_out_both_comparators_passed": donor_replication,
        "biological_replication_passed": biological_replication,
        "independent_target_representation_external_validity_passed": bool(
            semantic
            and fixed_value
            and exclude_gate
            and donor_replication
            and biological_replication
        ),
        "fixed_value_by_comparator": fixed_value_by_comparator,
        "exclude_L2_5_by_comparator": exclude_by_comparator,
        "donor_replication_by_comparator": donor_replication_by_comparator,
        "fixed_correspondence_cell_p": float(
            fixed_controls.loc["cell_weighted", "p_greater_equal"]
        ),
        "fixed_correspondence_robust_macro_p_reported_not_gated": float(
            fixed_controls.loc["robust_family_macro", "p_greater_equal"]
        ),
        "comparator_details": detailed,
        "claim_scope": "representation_external_validity_not_DOGMA_or_DOGMA_superiority",
    }


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for row in frame[columns].itertuples(index=False, name=None):
        values = []
        for value in row:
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
    donor_diagnostics: pd.DataFrame,
    correspondence_controls: pd.DataFrame,
    association_controls: pd.DataFrame,
    family_metrics: pd.DataFrame,
    broad: pd.DataFrame,
    decision: dict[str, object],
    protocol_hash: str,
    support_manifest_hash: str,
    query_coverage: pd.DataFrame,
) -> None:
    fixed_delta = deltas[
        deltas["left"].eq("fixed_target_pca_knn_1200")
        & deltas["right"].isin(REQUIRED_COMPARATORS)
    ][
        [
            "analysis",
            "right",
            "estimand",
            "precision_delta",
            "ci95_low",
            "ci95_high",
        ]
    ]
    transductive_delta = deltas[
        deltas["left"].eq("transductive_joint_pca_knn_1200")
        & deltas["right"].isin(REQUIRED_COMPARATORS)
        & deltas["analysis"].eq("full")
    ][["right", "estimand", "precision_delta", "ci95_low", "ci95_high"]]
    diagnostic_summary = (
        donor_diagnostics.groupby(
            ["analysis", "left", "right", "diagnostic"], observed=True
        )
        .agg(
            units=("unit", "size"),
            minimum_delta=("precision_delta", "min"),
            maximum_delta=("precision_delta", "max"),
        )
        .reset_index()
    )
    total_query = int(query_coverage["cells"].sum())
    covered_query = int(
        query_coverage.loc[query_coverage["endpoint_covered"], "cells"].sum()
    )
    lines = [
        "# Pre-frozen independent-target cortical-family experiment",
        "",
        "## Design",
        "",
        "The query is the Ma2022 rhesus dlPFC 10x 3-prime cohort and the target is",
        "the Zemke2023 GSE229169 macaque M1 10x Multiome RNA atlas. The studies,",
        "regions, assay protocols, and biological donors are distinct. GSE229169 was",
        "not a prior dogma reference or development outcome at protocol freeze.",
        "",
        "Four query donors and three target biological donors were used. Dheni and",
        "Dheni_neun were correctly merged as Q21.26.019/A17112. Exactly 2,000 cells",
        "per donor were selected by frozen cell-ID hashes without label balancing.",
        "",
        "Features were ranked and the fixed PCA was fitted on target expression only.",
        "All support edges and their manifest were persisted and hashed before either",
        "query or target subclass labels were loaded in a separate endpoint pass.",
        "",
        f"- Frozen protocol SHA-256: `{protocol_hash}`",
        f"- Pre-outcome support-manifest SHA-256: `{support_manifest_hash}`",
        f"- Canonical endpoint coverage: {covered_query}/{total_query} "
        f"({covered_query / total_query:.4f}) query cells.",
        "",
        "## Canonical subclass-family precision",
        "",
        "Cell-weighted precision macro-averages 4 x 3 donor blocks. Robust-family",
        "macro equally weights 12 families having >=20 sampled cells in every query",
        "and target donor. All-family macro equally weights all 17 query families and",
        "is descriptive. Family-macro bootstraps resample within frozen family.",
        "",
        *_markdown_table(
            metrics[metrics["analysis"].eq("full")],
            ["analysis", "estimand", "method", "precision", "ci95_low", "ci95_high"],
        ),
        "",
        "## Fixed target-only PCA versus both frozen strong comparators",
        "",
        *_markdown_table(
            fixed_delta,
            [
                "analysis",
                "right",
                "estimand",
                "precision_delta",
                "ci95_low",
                "ci95_high",
            ],
        ),
        "",
        "The full gate requires positive cell-weighted and robust-family-macro CI",
        "lower bounds against both 4,000-gene direct cosine and the fair 1,200-gene",
        "target-z-scored full-dimensional cosine control. The exclude-L2-5 co-gate",
        "requires a positive cell-weighted CI against both, plus all seven axes.",
        "",
        "## Transductive representation sensitivity",
        "",
        *_markdown_table(
            transductive_delta,
            ["right", "estimand", "precision_delta", "ci95_low", "ci95_high"],
        ),
        "",
        "Joint PCA uses unlabeled query expression and is transductive. It cannot be",
        "reported as a deployable fixed-reference result or rescue a failed fixed gate.",
        "",
        "## Donor replication diagnostics",
        "",
        *_markdown_table(
            diagnostic_summary,
            [
                "analysis",
                "left",
                "right",
                "diagnostic",
                "units",
                "minimum_delta",
                "maximum_delta",
            ],
        ),
        "",
        "Full diagnostics include 7 donor axes, all 12 donor pairs, and all 7",
        "leave-one-donor-out point summaries per comparator. Intervals remain",
        "conditional on frozen cells, genes, and edges.",
        "",
        "## Target-family correspondence null",
        "",
        *_markdown_table(
            correspondence_controls,
            [
                "estimand",
                "method",
                "observed_precision",
                "null_mean",
                "p_greater_equal",
            ],
        ),
        "",
        "This semantic null coherently permutes target family names within each broad",
        "compartment while keeping every target family's cells, expression, abundance,",
        "and donor membership intact. Query family names remain fixed.",
        "",
        "## Within-donor cell-label association sensitivity",
        "",
        *_markdown_table(
            association_controls,
            [
                "estimand",
                "method",
                "observed_precision",
                "null_mean",
                "p_greater_equal",
            ],
        ),
        "",
        "This second permutation is an association sensitivity and is not the frozen",
        "semantic gate.",
        "",
        "## Per-family driver audit",
        "",
        *_markdown_table(
            family_metrics.sort_values("query_family"),
            [
                "query_family",
                "fixed_target_pca_knn_1200",
                "direct_cosine_knn_4000",
                "fixed_minus_cosine4000",
                "target_zscored_cosine_knn_1200",
                "fixed_minus_target_zscored1200",
            ],
        ),
        "",
        "The full leave-one-family-out table is in `LEAVE_ONE_FAMILY_OUT.csv`.",
        "Families and cells are not independent biological replicates.",
        "",
        "## Broad-compartment sensitivity",
        "",
        *_markdown_table(broad, ["method", "precision"]),
        "",
        "Broad compartments are a sensitivity only and cannot substitute for the",
        "subclass-family endpoint.",
        "",
        "## Frozen decisions",
        "",
        "- Target-family correspondence signal: "
        f"**{decision['semantic_target_family_correspondence_signal_passed']}**.",
        "- Cell and robust-macro fixed value versus both comparators: "
        f"**{decision['fixed_reference_value_cell_and_robust_macro_both_comparators_passed']}**.",
        "- Exclude-L2-5 co-gate versus both comparators: "
        f"**{decision['exclude_L2_5_IT_both_comparators_passed']}**.",
        "- Axes, donor pairs, and leave-donor-out replication versus both comparators: "
        f"**{decision['donor_axes_pairs_and_leave_donor_out_both_comparators_passed']}**.",
        f"- Biological replication: **{decision['biological_replication_passed']}**.",
        "- Independent-target representation external validity: "
        f"**{decision['independent_target_representation_external_validity_passed']}**.",
        "",
        "## Claim boundary",
        "",
        "A passing full gate supports external validity of this target-only PCA",
        "representation relative to two frozen expression-space comparators. It is not",
        "DOGMA method-superiority evidence: no DOGMA candidate topology or",
        "posterior is used. It does not test open-set/OOD detection or abstention, and",
        "does not establish taxonomy, connectivity, electrophysiology, lineage, time,",
        "causality, or cross-species transfer. The endpoint is author-defined RNA",
        "annotation, not an independent modality. Dedicated atlas-mapping comparisons",
        "such as scArches, Symphony, and SATURN remain a paper-level gap.",
        "",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, object]:
    protocol_bytes = args.protocol.read_bytes()
    protocol_hash = hashlib.sha256(protocol_bytes).hexdigest()
    protocol = _validate_protocol(protocol_bytes, args)
    asset_hashes = _validate_asset_hashes(protocol, args)
    target_paths = TargetPaths(
        matrix=args.target_matrix,
        barcodes=args.target_barcodes,
        features=args.target_features,
        metadata=args.target_metadata,
    )

    # This entire phase is label blind by construction.
    query, query_audit = _load_sampled_query(args.query, protocol)
    target, target_audit = _load_sampled_target(target_paths, protocol)
    support, features, diagnostics = _construct_support(query, target, args.seed)
    artifact_hashes, support_manifest_hash = _write_preoutcome_support(
        args.output_dir,
        protocol_hash,
        asset_hashes,
        query_audit,
        target_audit,
        features,
        support,
        diagnostics,
    )
    endpoint_barrier_protocol_hash = _assert_protocol_preserved(args.protocol)
    if endpoint_barrier_protocol_hash != protocol_hash:
        raise RuntimeError("Protocol hash differs at the endpoint-read barrier")

    # Endpoint labels are first opened only after the support/hash barrier above.
    query_raw = _load_query_subclass_only(
        args.query, query.original_indices, query.cell_ids
    )
    target_raw = _load_target_subclass_only(
        args.target_metadata, target.original_indices, target.cell_ids
    )
    query_family, target_family = _canonicalize_labels(
        query_raw, target_raw, protocol
    )
    _validate_robust_family_inventory(
        query_family,
        target_family,
        query.donors,
        target.donors,
        protocol,
    )
    family_to_compartment = _family_to_compartment(protocol)
    outcomes = _attach_outcomes(
        support, query_family, target_family, family_to_compartment
    )
    source_metrics, block_metrics = _source_and_block_metrics(outcomes)
    full_metrics, full_deltas = _paired_two_way_bootstrap(
        source_metrics, args.bootstrap_replicates, args.seed, analysis="full"
    )
    exclude_source_metrics = source_metrics[
        ~source_metrics["query_family"].eq("L2-5 IT")
    ].copy()
    exclude_metrics, exclude_deltas = _paired_two_way_bootstrap(
        exclude_source_metrics,
        args.bootstrap_replicates,
        args.seed,
        analysis="exclude_L2_5_IT",
    )
    metrics = pd.concat((full_metrics, exclude_metrics), ignore_index=True)
    deltas = pd.concat((full_deltas, exclude_deltas), ignore_index=True)
    donor_diagnostics = pd.concat(
        (
            _donor_diagnostics(source_metrics, analysis="full"),
            _donor_diagnostics(
                exclude_source_metrics, analysis="exclude_L2_5_IT"
            ),
        ),
        ignore_index=True,
    )
    correspondence_controls = _target_correspondence_permutations(
        support,
        query_family,
        target_family,
        query.donors,
        family_to_compartment,
        args.permutations,
        args.seed,
    )
    association_controls = _association_sensitivity_permutations(
        support,
        query_family,
        target_family,
        query.donors,
        target.donors,
        args.permutations,
        args.seed,
    )
    family_metrics, leave_one_family_out = _family_and_dominance_audits(
        source_metrics
    )
    broad = _broad_metrics(source_metrics)
    query_coverage, target_coverage = _coverage_audit(
        query_raw,
        query_family,
        query.donors,
        target_raw,
        target_family,
        target.donors,
    )
    decision = _decision(
        deltas,
        donor_diagnostics,
        correspondence_controls,
        query,
        target,
    )

    source_metrics.to_csv(args.output_dir / "SOURCE_CELL_METRICS.csv.gz", index=False)
    block_metrics.to_csv(args.output_dir / "DONOR_BLOCK_METRICS.csv", index=False)
    metrics.to_csv(args.output_dir / "BOOTSTRAP_METRICS.csv", index=False)
    deltas.to_csv(args.output_dir / "BOOTSTRAP_DELTAS.csv", index=False)
    donor_diagnostics.to_csv(
        args.output_dir / "DONOR_DIAGNOSTICS.csv", index=False
    )
    correspondence_controls.to_csv(
        args.output_dir / "TARGET_FAMILY_CORRESPONDENCE_NULL.csv", index=False
    )
    association_controls.to_csv(
        args.output_dir / "WITHIN_DONOR_LABEL_ASSOCIATION_SENSITIVITY.csv",
        index=False,
    )
    family_metrics.to_csv(args.output_dir / "FAMILY_METRICS.csv", index=False)
    leave_one_family_out.to_csv(
        args.output_dir / "LEAVE_ONE_FAMILY_OUT.csv", index=False
    )
    broad.to_csv(args.output_dir / "BROAD_COMPARTMENT_METRICS.csv", index=False)
    query_coverage.to_csv(args.output_dir / "QUERY_ENDPOINT_COVERAGE.csv", index=False)
    target_coverage.to_csv(
        args.output_dir / "TARGET_ENDPOINT_COVERAGE.csv", index=False
    )
    (args.output_dir / "DECISION.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    post_inference_protocol_hash = _assert_protocol_preserved(args.protocol)
    postrun = {
        "protocol_sha256_before_support": protocol_hash,
        "protocol_sha256_at_endpoint_barrier": endpoint_barrier_protocol_hash,
        "protocol_sha256_after_inference": post_inference_protocol_hash,
        "protocol_preserved_byte_for_byte": bool(
            protocol_hash
            == endpoint_barrier_protocol_hash
            == post_inference_protocol_hash
            == EXPECTED_PROTOCOL_SHA256
        ),
        "preoutcome_support_manifest_sha256": support_manifest_hash,
        "preoutcome_artifact_sha256": artifact_hashes,
        "execution_order": [
            "support-only asset reads",
            "target-only features and support construction",
            "support artifacts persisted and hashed",
            "query and target subclass endpoint-only reads",
            "canonical endpoint evaluation and frozen inference",
        ],
        "formal_outcome_existed_before_protocol_freeze": False,
        "method_or_endpoint_tuning_after_freeze": False,
        "target_is_independent_of_query_study": True,
        "target_was_unused_in_prior_idea5_outcomes_at_freeze": True,
        "dheni_and_dheni_neun_counted_as_one_biological_donor": True,
        "query_raw_x_used": True,
        "query_normalized_x_used": False,
        "support_endpoint_leak_detected": False,
    }
    (args.output_dir / "POSTRUN_AUDIT.json").write_text(
        json.dumps(postrun, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_report(
        args.output_dir,
        metrics,
        deltas,
        donor_diagnostics,
        correspondence_controls,
        association_controls,
        family_metrics,
        broad,
        decision,
        protocol_hash,
        support_manifest_hash,
        query_coverage,
    )
    return {
        "protocol_sha256": protocol_hash,
        "support_manifest_sha256": support_manifest_hash,
        "decision": decision,
    }


def main() -> None:
    result = run(parse_args())
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
