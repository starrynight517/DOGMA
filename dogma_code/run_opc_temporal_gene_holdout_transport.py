#!/usr/bin/env python3
"""Frozen held-out-gene OPC transport experiment.

Construction, calibration, and outcome genes are assigned by a protocol hash.
Candidate support and metacells are persisted before calibration or outcome
columns are sliced.  The primary comparison is DOGMA against methods with the
same construction representation and candidate support.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.special import expit, logit
from scipy.stats import pearsonr
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, normalize


SCRIPT_PATH = Path(__file__).resolve()
IDEA_ROOT = SCRIPT_PATH.parents[1]
PACKAGE_ROOT = SCRIPT_PATH.parents[2]
DEFAULT_INPUT = PACKAGE_ROOT / "data" / "datasets" / "graph1" / "Mus musculus.h5ad"
DEFAULT_PROTOCOL = IDEA_ROOT / "protocols" / "opc_temporal_gene_holdout_v1.DRAFT.json"
DEFAULT_FREEZE = IDEA_ROOT / "protocols" / "opc_temporal_gene_holdout_v1.freeze.json"
DEFAULT_OUTPUT = IDEA_ROOT / "runs" / "opc_temporal_gene_holdout_frozen_20260727"
DEFAULT_MOUSE_GTF = (
    PACKAGE_ROOT
    / "data"
    / "external_resources"
    / "Mus_musculus.GRCm38.98.chr.gtf.gz"
)

PROTOCOL_ID = "opc-temporal-gene-holdout-v1"
AGES = ("P30", "P180", "P360", "P720")
AGE_MAP = {"1_P30": "P30", "2_P180": "P180", "3_P360": "P360", "4_P720": "P720"}
AGE_PAIRS = (("P30", "P180"), ("P180", "P360"), ("P360", "P720"))
EXCLUDED_MARKERS = {
    "Pdgfra", "Cspg4", "Olig1", "Olig2", "Sox10",
    "Mki67", "Top2a", "Ccnb1", "Cdk1",
    "Gpr17", "Tcf7l2", "Enpp6", "Bcas1", "Mbp", "Plp1",
    "Hes5", "Bmp4",
}
PROGRAMS = {
    "hypoxia": ("Hif1a", "Vegfa", "Slc2a1", "Ldha", "Pdk1"),
    "wnt": ("Ctnnb1", "Axin2", "Lef1", "Tcf7l2", "Wnt7a"),
    "inflammatory": ("Stat1", "Irf7", "Nfkb1", "Ccl2", "Cxcl10"),
    "differentiation": ("Nkx2-2", "Myrf", "Sox10", "Olig1", "Olig2"),
    "myelination": ("Mbp", "Plp1", "Mag", "Mog", "Cnp"),
}
FEATURE_COLUMNS = (
    "expression_score", "block_fraction", "block_score", "rank_score",
    "mutual_fraction", "rank_consistency", "density_match",
)
COUPLING_METHODS = (
    "equal_candidate_union", "mnn", "expression_only", "balanced_ot",
    "fixed_equal_fusion", "same_input_learned_fusion", "dogma_posterior_mean",
    "dogma_posterior_q05",
)


@dataclass
class PreparedData:
    obs: pd.DataFrame
    gene_table: pd.DataFrame
    construction_counts: sparse.csr_matrix
    metacell_assignment: sparse.csr_matrix
    metacells: pd.DataFrame
    union_embedding: np.ndarray
    block_embeddings: tuple[np.ndarray, ...]
    candidates: pd.DataFrame
    raw_counts: sparse.csr_matrix
    raw_gene_positions: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-h5ad", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--freeze-manifest", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--gene-annotation-gtf", type=Path, default=DEFAULT_MOUSE_GTF)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--candidate-k", type=int, default=8)
    parser.add_argument("--block-components", type=int, default=20)
    parser.add_argument("--union-components", type=int, default=50)
    parser.add_argument("--posterior-samples", type=int, default=48)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--max-cells-per-donor", type=int, default=0)
    parser.add_argument("--max-fit-cells-per-donor", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    return parser.parse_args()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_freeze(protocol_path: Path, freeze_path: Path) -> tuple[dict[str, Any], str]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != PROTOCOL_ID or protocol.get("status") != "frozen":
        raise ValueError("The OPC protocol is not frozen")
    if freeze.get("outcome_values_opened_before_freeze") is not False:
        raise ValueError("Outcome firewall declaration is invalid")
    return protocol, ""


def gene_bucket(ensembl_id: str) -> int:
    payload = (str(ensembl_id).split(".")[0] + PROTOCOL_ID).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % 10


def load_protein_coding_ids(gtf_path: Path) -> set[str]:
    import gzip
    import re

    result: set[str] = set()
    opener = gzip.open if gtf_path.suffix == ".gz" else open
    with opener(gtf_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] != "gene" or 'gene_biotype "protein_coding"' not in fields[8]:
                continue
            match = re.search(r'gene_id "([^"]+)"', fields[8])
            if match:
                result.add(match.group(1).split(".")[0])
    if len(result) < 10_000:
        raise ValueError(f"Protein-coding GTF annotation is unexpectedly small: {len(result)}")
    return result


def assign_gene_roles(
    var: pd.DataFrame,
    protein_coding_ids: set[str] | None = None,
) -> pd.DataFrame:
    table = pd.DataFrame({
        "raw_position": np.arange(len(var), dtype=np.int64),
        "ensembl_id": var.index.astype(str).str.split(".").str[0],
        "symbol": var["gene_short_name"].astype(str).to_numpy(),
        "chromosome": var["chromosome_name"].astype(str).to_numpy(),
        "biotype": var["feature_biotype"].astype(str).to_numpy(),
    })
    if protein_coding_ids is None:
        coding = table.biotype.eq("protein_coding")
    else:
        coding = table.ensembl_id.isin(protein_coding_ids)
    eligible = (
        coding
        & ~table.chromosome.isin(["X", "Y", "MT", "M"])
        & ~table.symbol.str.match(r"^(mt-|Mt-|Rpl|Rps)", na=False)
        & ~table.symbol.isin(EXCLUDED_MARKERS)
        & ~table.ensembl_id.duplicated(keep=False)
    )
    table = table.loc[eligible].reset_index(drop=True)
    table["bucket"] = [gene_bucket(value) for value in table.ensembl_id]
    table["role"] = np.select(
        [table.bucket <= 5, table.bucket <= 7],
        ["construction", "calibration"],
        default="outcome",
    )
    table["construction_block"] = np.where(
        table.role.eq("construction"), table.bucket // 2, -1
    ).astype(int)
    counts = table.groupby("role").size().to_dict()
    if any(counts.get(role, 0) < 100 for role in ("construction", "calibration", "outcome")):
        raise ValueError(f"Gene-role partition is unexpectedly small: {counts}")
    return table


def _sample_cells(obs: pd.DataFrame, cap: int, seed: int) -> np.ndarray:
    all_indices = np.arange(len(obs), dtype=np.int64)
    if cap <= 0:
        return all_indices
    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    donor = obs.donor_id.astype(str).to_numpy()
    for name in sorted(np.unique(donor)):
        local = all_indices[donor == name]
        if len(local) > cap:
            local = np.sort(rng.choice(local, size=cap, replace=False))
        selected.append(local)
    return np.sort(np.concatenate(selected))


def _cp10k_log1p(counts: sparse.csr_matrix) -> sparse.csr_matrix:
    library = np.asarray(counts.sum(axis=1)).ravel()
    result = (sparse.diags(1e4 / np.maximum(library, 1.0)) @ counts).tocsr()
    result.data = np.log1p(result.data)
    return result


def _balanced_fit_indices(obs: pd.DataFrame, cap: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    donor = obs.donor_id.astype(str).to_numpy()
    selected: list[np.ndarray] = []
    for name in sorted(np.unique(donor)):
        local = np.flatnonzero(donor == name)
        if len(local) > cap:
            local = np.sort(rng.choice(local, cap, replace=False))
        selected.append(local)
    return np.concatenate(selected)


def _aggregate_mean(assignment: sparse.csr_matrix, values: np.ndarray) -> np.ndarray:
    sizes = np.asarray(assignment.sum(axis=1)).ravel()
    return np.asarray(assignment @ values) / np.maximum(sizes[:, None], 1.0)


def build_metacells(
    obs: pd.DataFrame,
    construction_counts: sparse.csr_matrix,
    block_columns: tuple[np.ndarray, ...],
    *,
    block_components: int,
    union_components: int,
    max_fit_cells_per_donor: int,
    seed: int,
) -> tuple[sparse.csr_matrix, pd.DataFrame, np.ndarray, tuple[np.ndarray, ...]]:
    construction_log = _cp10k_log1p(construction_counts)
    fit_indices = _balanced_fit_indices(obs, max_fit_cells_per_donor, seed)
    cell_blocks: list[np.ndarray] = []
    for block_number, columns in enumerate(block_columns):
        components = min(block_components, len(columns) - 1, len(fit_indices) - 1)
        model = TruncatedSVD(n_components=components, random_state=seed + block_number)
        model.fit(construction_log[fit_indices][:, columns])
        cell_blocks.append(normalize(model.transform(construction_log[:, columns])))
    components = min(union_components, construction_log.shape[1] - 1, len(fit_indices) - 1)
    union_model = TruncatedSVD(n_components=components, random_state=seed + 99)
    union_model.fit(construction_log[fit_indices])
    cell_union = normalize(union_model.transform(construction_log))

    donor_values = obs.donor_id.astype(str).to_numpy()
    rows: list[dict[str, Any]] = []
    row_indices: list[int] = []
    column_indices: list[int] = []
    for donor_number, donor_name in enumerate(sorted(np.unique(donor_values))):
        cells = np.flatnonzero(donor_values == donor_name)
        clusters = min(64, max(16, len(cells) // 50), len(cells))
        labels = MiniBatchKMeans(
            n_clusters=clusters,
            random_state=seed + donor_number,
            n_init=10,
            batch_size=min(1024, len(cells)),
        ).fit_predict(cell_union[cells])
        donor_obs = obs.iloc[cells]
        ages = donor_obs.age.unique()
        if len(ages) != 1:
            raise ValueError(f"Donor {donor_name} spans multiple physical ages")
        for label in range(clusters):
            members = cells[labels == label]
            meta_id = len(rows)
            row_indices.extend([meta_id] * len(members))
            column_indices.extend(members.tolist())
            rows.append({
                "metacell_id": meta_id,
                "donor_id": donor_name,
                "age": str(ages[0]),
                "batch": str(donor_obs.batch.mode().iloc[0]),
                "sex": str(donor_obs.sex.mode().iloc[0]),
                "n_cells": len(members),
            })
    assignment = sparse.csr_matrix(
        (np.ones(len(row_indices), dtype=np.float32), (row_indices, column_indices)),
        shape=(len(rows), len(obs)),
    )
    meta_union = normalize(_aggregate_mean(assignment, cell_union))
    meta_blocks = tuple(normalize(_aggregate_mean(assignment, block)) for block in cell_blocks)
    return assignment, pd.DataFrame(rows), meta_union, meta_blocks


def _density(embedding: np.ndarray, k: int = 5) -> np.ndarray:
    resolved = min(k + 1, len(embedding))
    if resolved <= 1:
        return np.ones(len(embedding), dtype=float)
    distances = NearestNeighbors(n_neighbors=resolved, metric="cosine").fit(embedding).kneighbors(
        embedding, return_distance=True
    )[0][:, 1:]
    return np.maximum(np.median(distances, axis=1), 1e-6)


def build_candidates(
    metacells: pd.DataFrame,
    union_embedding: np.ndarray,
    block_embeddings: tuple[np.ndarray, ...],
    *,
    k: int,
    n_jobs: int,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for source_age, target_age in AGE_PAIRS:
        source_donors = sorted(metacells.loc[metacells.age.eq(source_age), "donor_id"].unique())
        target_donors = sorted(metacells.loc[metacells.age.eq(target_age), "donor_id"].unique())
        for source_donor in source_donors:
            source = metacells.index[metacells.donor_id.eq(source_donor)].to_numpy(dtype=int)
            source_density = _density(union_embedding[source])
            for target_donor in target_donors:
                target = metacells.index[metacells.donor_id.eq(target_donor)].to_numpy(dtype=int)
                target_density = _density(union_embedding[target])
                records: list[pd.DataFrame] = []
                for block_number, embedding in enumerate(block_embeddings):
                    resolved = min(k, len(source))
                    forward = NearestNeighbors(
                        n_neighbors=resolved, metric="cosine", algorithm="brute", n_jobs=n_jobs
                    ).fit(embedding[source])
                    distance, source_local = forward.kneighbors(embedding[target])
                    reverse_k = min(k, len(target))
                    reverse = NearestNeighbors(
                        n_neighbors=reverse_k, metric="cosine", algorithm="brute", n_jobs=n_jobs
                    ).fit(embedding[target])
                    reverse_local = reverse.kneighbors(embedding[source], return_distance=False)
                    reverse_sets = [set(row.tolist()) for row in reverse_local]
                    target_local = np.repeat(np.arange(len(target)), resolved)
                    source_flat = source_local.reshape(-1)
                    flat_distance = distance.reshape(-1)
                    positive = flat_distance[flat_distance > 0]
                    scale = float(np.median(positive)) if len(positive) else 1.0
                    mutual = [int(t in reverse_sets[int(s)]) for t, s in zip(target_local, source_flat)]
                    records.append(pd.DataFrame({
                        "target_metacell": target[target_local],
                        "source_metacell": source[source_flat],
                        "block": block_number,
                        "block_score": np.exp(-flat_distance / max(scale, 1e-6)),
                        "rank": np.tile(np.arange(resolved), len(target)),
                        "mutual": mutual,
                    }))
                evidence = pd.concat(records, ignore_index=True)
                grouped = evidence.groupby(["target_metacell", "source_metacell"], observed=True)
                frame = grouped.agg(
                    block_support=("block", "nunique"),
                    block_score=("block_score", "mean"),
                    rank_mean=("rank", "mean"),
                    rank_std=("rank", "std"),
                    mutual_support=("mutual", "sum"),
                ).reset_index()
                target_lookup = {value: pos for pos, value in enumerate(target)}
                source_lookup = {value: pos for pos, value in enumerate(source)}
                ti = np.asarray([target_lookup[int(v)] for v in frame.target_metacell], dtype=int)
                si = np.asarray([source_lookup[int(v)] for v in frame.source_metacell], dtype=int)
                expression_distance = np.sum(
                    (union_embedding[target[ti]] - union_embedding[source[si]]) ** 2, axis=1
                ) / 2.0
                scale = float(np.median(expression_distance[expression_distance > 0])) or 1.0
                frame["expression_score"] = np.exp(-expression_distance / max(scale, 1e-6))
                frame["block_fraction"] = frame.block_support / len(block_embeddings)
                frame["rank_score"] = 1.0 - frame.rank_mean / max(k, 1)
                frame["mutual_fraction"] = frame.mutual_support / len(block_embeddings)
                frame["rank_consistency"] = np.exp(-frame.rank_std.fillna(float(k)) / max(k, 1))
                frame["density_match"] = np.exp(
                    -np.abs(np.log(source_density[si]) - np.log(target_density[ti]))
                )
                frame["source_donor"] = source_donor
                frame["target_donor"] = target_donor
                frame["source_age"] = source_age
                frame["target_age"] = target_age
                frame["age_pair"] = f"{source_age}->{target_age}"
                rows.append(frame)
    result = pd.concat(rows, ignore_index=True)
    result["candidate_id"] = np.arange(len(result), dtype=np.int64)
    return result


def support_digest(candidates: pd.DataFrame, gene_table: pd.DataFrame, metacells: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    digest.update(candidates[["target_metacell", "source_metacell"]].to_numpy(dtype="<i8").tobytes())
    digest.update("\0".join(gene_table.loc[gene_table.role.eq("construction"), "ensembl_id"]).encode())
    digest.update(metacells[["metacell_id", "donor_id", "n_cells"]].to_csv(index=False).encode())
    return digest.hexdigest()


def prepare_construction(args: argparse.Namespace) -> PreparedData:
    backed = ad.read_h5ad(args.input_h5ad, backed="r")
    selected = _sample_cells(backed.obs, args.max_cells_per_donor, args.seed)
    obs = backed.obs.iloc[selected].copy().reset_index(drop=True)
    obs["age"] = obs.new_age.astype(str).map(AGE_MAP)
    if obs.age.isna().any():
        raise ValueError("Unmapped physical age")
    gene_table = assign_gene_roles(
        backed.raw.var.copy(), load_protein_coding_ids(args.gene_annotation_gtf)
    )
    raw_positions = gene_table.raw_position.to_numpy(dtype=int)
    raw_counts = backed.raw.X[selected][:, raw_positions].tocsr().astype(np.float32)
    construction_local = np.flatnonzero(gene_table.role.eq("construction").to_numpy())
    construction_counts = raw_counts[:, construction_local]
    block_columns = tuple(
        np.flatnonzero(
            gene_table.loc[gene_table.role.eq("construction"), "construction_block"].to_numpy() == block
        ) for block in range(3)
    )
    assignment, metacells, union_embedding, block_embeddings = build_metacells(
        obs,
        construction_counts,
        block_columns,
        block_components=args.block_components,
        union_components=args.union_components,
        max_fit_cells_per_donor=args.max_fit_cells_per_donor,
        seed=args.seed,
    )
    candidates = build_candidates(
        metacells, union_embedding, block_embeddings, k=args.candidate_k, n_jobs=args.n_jobs
    )
    return PreparedData(
        obs=obs,
        gene_table=gene_table,
        construction_counts=construction_counts,
        metacell_assignment=assignment,
        metacells=metacells,
        union_embedding=union_embedding,
        block_embeddings=block_embeddings,
        candidates=candidates,
        raw_counts=raw_counts,
        raw_gene_positions=raw_positions,
    )


def _metacell_log_counts(assignment: sparse.csr_matrix, counts: sparse.csr_matrix) -> np.ndarray:
    aggregated = (assignment @ counts).tocsr()
    return _cp10k_log1p(aggregated).toarray().astype(np.float32)


def add_calibration_targets(data: PreparedData) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    calibration_local = np.flatnonzero(data.gene_table.role.eq("calibration").to_numpy())
    outcome_local = np.flatnonzero(data.gene_table.role.eq("outcome").to_numpy())
    calibration = normalize(_metacell_log_counts(
        data.metacell_assignment, data.raw_counts[:, calibration_local]
    ))
    outcome = _metacell_log_counts(data.metacell_assignment, data.raw_counts[:, outcome_local])
    target = data.candidates.target_metacell.to_numpy(dtype=int)
    source = data.candidates.source_metacell.to_numpy(dtype=int)
    candidates = data.candidates.copy()
    candidates["calibration_coherence"] = np.clip(
        np.sum(calibration[target] * calibration[source], axis=1), 0.0, 1.0
    )
    symbols = data.gene_table.loc[data.gene_table.role.eq("outcome"), "symbol"].astype(str).tolist()
    return candidates, calibration, outcome, symbols


def _block_balanced_weights(frame: pd.DataFrame) -> np.ndarray:
    keys = frame.source_donor.astype(str) + "|" + frame.target_donor.astype(str)
    sizes = keys.value_counts()
    return np.asarray([1.0 / sizes[key] for key in keys], dtype=float)


def fit_reliability(
    candidates: pd.DataFrame,
    held_out_donor: str,
    *,
    posterior_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    train_mask = (
        candidates.target_donor.ne(held_out_donor) & candidates.source_donor.ne(held_out_donor)
    ).to_numpy()
    test_mask = candidates.target_donor.eq(held_out_donor).to_numpy()
    train = candidates.loc[train_mask]
    test = candidates.loc[test_mask]
    scaler = StandardScaler().fit(train.loc[:, FEATURE_COLUMNS])
    train_x = scaler.transform(train.loc[:, FEATURE_COLUMNS])
    test_x = scaler.transform(test.loc[:, FEATURE_COLUMNS])
    train_y = train.calibration_coherence.to_numpy(dtype=float)
    weights = _block_balanced_weights(train)
    model = Ridge(alpha=10.0).fit(train_x, train_y, sample_weight=weights)
    learned = np.clip(model.predict(test_x), 0.01, 0.99)

    block_key = (
        train.source_donor.astype(str) + "|" + train.target_donor.astype(str)
    ).to_numpy()
    blocks, block_inverse, block_sizes = np.unique(
        block_key, return_inverse=True, return_counts=True
    )
    rng = np.random.default_rng(seed)
    predictions = np.empty((posterior_samples, len(test)), dtype=np.float32)
    for draw in range(posterior_samples):
        sampled_indices = rng.integers(0, len(blocks), size=len(blocks))
        multiplicity = np.bincount(sampled_indices, minlength=len(blocks))
        draw_weights = multiplicity[block_inverse] / block_sizes[block_inverse]
        if np.count_nonzero(draw_weights) < len(FEATURE_COLUMNS) + 2:
            predictions[draw] = learned
            continue
        draw_model = Ridge(alpha=10.0).fit(train_x, train_y, sample_weight=draw_weights)
        predictions[draw] = np.clip(draw_model.predict(test_x), 0.01, 0.99)
    mean = np.mean(predictions, axis=0)
    q05 = np.quantile(predictions, 0.05, axis=0)
    diagnostics = {
        "held_out_donor": held_out_donor,
        "training_edges": int(train_mask.sum()),
        "test_edges": int(test_mask.sum()),
        "training_blocks": int(len(blocks)),
        "ridge_coefficients": dict(zip(FEATURE_COLUMNS, model.coef_.tolist())),
        "calibration_target_mean": float(np.mean(train_y)),
        "prediction_mean": float(np.mean(mean)),
        "prediction_q05_mean": float(np.mean(q05)),
    }
    return test_mask, learned, predictions, diagnostics


def _sparse_sinkhorn(
    kernel: np.ndarray,
    support: np.ndarray,
    row_mass: np.ndarray,
    col_mass: np.ndarray,
    iterations: int = 500,
) -> np.ndarray:
    matrix = np.where(support, np.maximum(kernel, 1e-10), 0.0).astype(float)
    active = matrix.sum(axis=0) > 0
    if not active.any():
        raise ValueError("Candidate block has no active source metacells")
    matrix = matrix[:, active]
    b = np.asarray(col_mass[active], dtype=float)
    b /= b.sum()
    a = np.asarray(row_mass, dtype=float)
    a /= a.sum()
    u = np.ones(len(a))
    v = np.ones(len(b))
    for _ in range(iterations):
        u = a / np.maximum(matrix @ v, 1e-15)
        v = b / np.maximum(matrix.T @ u, 1e-15)
    coupling_active = (u[:, None] * matrix) * v[None, :]
    coupling = np.zeros((len(a), len(col_mass)), dtype=float)
    coupling[:, active] = coupling_active
    row_sums = coupling.sum(axis=1)
    coupling *= (a / np.maximum(row_sums, 1e-15))[:, None]
    return coupling


def _method_kernel(frame: pd.DataFrame, method: str, rng: np.random.Generator) -> np.ndarray:
    expression = np.clip(frame.expression_score.to_numpy(dtype=float), 0.01, 0.99)
    evidence = np.clip(
        frame[["block_fraction", "block_score", "rank_score", "mutual_fraction", "rank_consistency", "density_match"]].mean(axis=1).to_numpy(),
        0.01, 0.99,
    )
    if method == "equal_candidate_union":
        return np.ones(len(frame))
    if method == "mnn":
        mutual = frame.mutual_fraction.to_numpy(dtype=float) > 0
        return np.where(mutual, expression, 1e-6 * expression)
    if method in {"expression_only", "balanced_ot"}:
        return np.exp(logit(expression) / 0.7)
    if method == "fixed_equal_fusion":
        return np.exp((logit(expression) + 0.5 * logit(evidence)) / 0.7)
    if method == "same_input_learned_fusion":
        learned = np.clip(frame.learned_reliability.to_numpy(dtype=float), 0.01, 0.99)
        return np.exp(logit(learned) / 0.7)
    if method in {"dogma_posterior_mean", "dogma_posterior_q05"}:
        draw_columns = [column for column in frame if column.startswith("reliability_draw_")]
        reliabilities = frame[draw_columns].to_numpy(dtype=float).T
        logits = (logit(expression)[None, :] + reliabilities * logit(evidence)[None, :]) / 0.7
        logits -= np.max(logits, axis=1, keepdims=True)
        kernels = np.exp(np.clip(logits, -40, 40))
        if method == "dogma_posterior_mean":
            return kernels.mean(axis=0)
        return np.maximum(np.quantile(kernels, 0.05, axis=0), 1e-10)
    raise ValueError(method)


def coupling_for_block(
    frame: pd.DataFrame,
    metacells: pd.DataFrame,
    method: str,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    target_ids = np.asarray(sorted(frame.target_metacell.unique()), dtype=int)
    source_ids = np.asarray(sorted(frame.source_metacell.unique()), dtype=int)
    target_lookup = {value: pos for pos, value in enumerate(target_ids)}
    source_lookup = {value: pos for pos, value in enumerate(source_ids)}
    row = np.asarray([target_lookup[int(v)] for v in frame.target_metacell], dtype=int)
    col = np.asarray([source_lookup[int(v)] for v in frame.source_metacell], dtype=int)
    support = np.zeros((len(target_ids), len(source_ids)), dtype=bool)
    support[row, col] = True
    kernel = np.zeros_like(support, dtype=float)
    kernel[row, col] = _method_kernel(frame, method, np.random.default_rng(seed))
    target_mass = metacells.loc[target_ids, "n_cells"].to_numpy(dtype=float)
    source_mass = metacells.loc[source_ids, "n_cells"].to_numpy(dtype=float)
    coupling = _sparse_sinkhorn(kernel, support, target_mass, source_mass)
    conditional = coupling / np.maximum(coupling.sum(axis=1, keepdims=True), 1e-15)
    return conditional, target_ids, source_ids


def weighted_energy_distance(
    predicted: np.ndarray,
    observed: np.ndarray,
    predicted_mass: np.ndarray,
    observed_mass: np.ndarray,
) -> float:
    px = np.asarray(predicted_mass, dtype=float); px /= px.sum()
    py = np.asarray(observed_mass, dtype=float); py /= py.sum()
    cross = float(np.sum(cdist(predicted, observed) * px[:, None] * py[None, :]))
    within_x = float(np.sum(cdist(predicted, predicted) * px[:, None] * px[None, :]))
    within_y = float(np.sum(cdist(observed, observed) * py[:, None] * py[None, :]))
    return max(0.0, 2.0 * cross - within_x - within_y)


def _finite_pearson(left: np.ndarray, right: np.ndarray) -> float:
    mask = np.isfinite(left) & np.isfinite(right)
    if mask.sum() < 3 or np.ptp(left[mask]) == 0 or np.ptp(right[mask]) == 0:
        return float("nan")
    return float(pearsonr(left[mask], right[mask]).statistic)


def evaluate_donor(
    held_out: str,
    candidates: pd.DataFrame,
    metacells: pd.DataFrame,
    construction_embedding: np.ndarray,
    outcome: np.ndarray,
    outcome_symbols: list[str],
    *,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    target_ids = metacells.index[metacells.donor_id.eq(held_out)].to_numpy(dtype=int)
    target_age = str(metacells.loc[target_ids[0], "age"])
    training_ids = metacells.index[metacells.donor_id.ne(held_out)].to_numpy(dtype=int)
    components = min(20, outcome.shape[1] - 1, len(training_ids) - 1)
    outcome_model = TruncatedSVD(n_components=components, random_state=seed).fit(outcome[training_ids])
    outcome_latent = outcome_model.transform(outcome)
    target_mass = metacells.loc[target_ids, "n_cells"].to_numpy(dtype=float)
    observed = outcome_latent[target_ids]
    observed_mean = np.average(outcome[target_ids], axis=0, weights=target_mass)
    metric_rows: list[dict[str, Any]] = []
    program_rows: list[dict[str, Any]] = []

    incoming = candidates[candidates.target_donor.eq(held_out)]
    for source_donor, block in incoming.groupby("source_donor", sort=True):
        for method in COUPLING_METHODS:
            conditional, ordered_target, source_ids = coupling_for_block(
                block, metacells, method, seed=seed
            )
            predicted_latent = conditional @ outcome_latent[source_ids]
            predicted_profiles = conditional @ outcome[source_ids]
            predicted_mean = np.average(predicted_profiles, axis=0, weights=target_mass)
            metric_rows.append({
                "target_donor": held_out,
                "target_age": target_age,
                "source_donor": source_donor,
                "method": method,
                "energy_distance": weighted_energy_distance(
                    predicted_latent, observed, target_mass, target_mass
                ),
                "pseudobulk_mae": float(np.mean(np.abs(predicted_mean - observed_mean))),
                "pseudobulk_pearson": _finite_pearson(predicted_mean, observed_mean),
                "n_target_metacells": len(target_ids),
                "n_source_metacells": len(source_ids),
            })
            symbol_lookup = {symbol: index for index, symbol in enumerate(outcome_symbols)}
            for program, genes in PROGRAMS.items():
                indices = [symbol_lookup[g] for g in genes if g in symbol_lookup]
                if len(indices) < 2:
                    continue
                program_rows.append({
                    "target_donor": held_out,
                    "target_age": target_age,
                    "source_donor": source_donor,
                    "method": method,
                    "program": program,
                    "n_genes": len(indices),
                    "predicted_mean": float(np.mean(predicted_mean[indices])),
                    "observed_mean": float(np.mean(observed_mean[indices])),
                    "absolute_error": float(abs(np.mean(predicted_mean[indices]) - np.mean(observed_mean[indices]))),
                })

    same_age_train = metacells.index[
        metacells.age.eq(target_age) & metacells.donor_id.ne(held_out)
    ].to_numpy(dtype=int)
    age_mass = metacells.loc[same_age_train, "n_cells"].to_numpy(dtype=float)
    metric_rows.append({
        "target_donor": held_out,
        "target_age": target_age,
        "source_donor": "pooled_same_age",
        "method": "target_age_training_distribution",
        "energy_distance": weighted_energy_distance(
            outcome_latent[same_age_train], observed, age_mass, target_mass
        ),
        "pseudobulk_mae": float(np.mean(np.abs(
            np.average(outcome[same_age_train], axis=0, weights=age_mass) - observed_mean
        ))),
        "pseudobulk_pearson": _finite_pearson(
            np.average(outcome[same_age_train], axis=0, weights=age_mass), observed_mean
        ),
        "n_target_metacells": len(target_ids),
        "n_source_metacells": len(same_age_train),
    })

    ridge = Ridge(alpha=10.0).fit(construction_embedding[training_ids], outcome_latent[training_ids])
    ridge_predicted = ridge.predict(construction_embedding[target_ids])
    ridge_profiles = outcome_model.inverse_transform(ridge_predicted)
    ridge_mean = np.average(ridge_profiles, axis=0, weights=target_mass)
    metric_rows.append({
        "target_donor": held_out,
        "target_age": target_age,
        "source_donor": "outer_training_metacells",
        "method": "outer_donor_ridge",
        "energy_distance": weighted_energy_distance(
            ridge_predicted, observed, target_mass, target_mass
        ),
        "pseudobulk_mae": float(np.mean(np.abs(ridge_mean - observed_mean))),
        "pseudobulk_pearson": _finite_pearson(ridge_mean, observed_mean),
        "n_target_metacells": len(target_ids),
        "n_source_metacells": len(training_ids),
    })
    return metric_rows, program_rows


def stratified_bootstrap(
    donor_metrics: pd.DataFrame,
    baseline: str,
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    pivot = donor_metrics.pivot(index=["target_age", "target_donor"], columns="method", values="energy_distance")
    pivot = pivot.dropna(subset=[baseline, "dogma_posterior_mean"])
    pivot["delta"] = pivot[baseline] - pivot["dogma_posterior_mean"]
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates)
    age_groups = [frame.delta.to_numpy() for _, frame in pivot.reset_index().groupby("target_age")]
    for index in range(replicates):
        draws[index] = np.mean([
            np.mean(rng.choice(values, size=len(values), replace=True)) for values in age_groups
        ])
    return {
        "baseline": baseline,
        "n_target_donors": len(pivot),
        "mean_delta_energy": float(pivot.delta.mean()),
        "median_delta_energy": float(pivot.delta.median()),
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "wins": int((pivot.delta > 0).sum()),
        "losses": int((pivot.delta < 0).sum()),
        "age_deltas": pivot.reset_index().groupby("target_age").delta.mean().to_dict(),
    }


def write_report(output_dir: Path, summary: dict[str, Any], donor_metrics: pd.DataFrame) -> None:
    ranking = donor_metrics.groupby("method", as_index=False).agg(
        energy_distance=("energy_distance", "mean"),
        pseudobulk_mae=("pseudobulk_mae", "mean"),
        pseudobulk_pearson=("pseudobulk_pearson", "mean"),
    ).sort_values("energy_distance")
    table_lines = [
        "| method | energy_distance | pseudobulk_mae | pseudobulk_pearson |",
        "|---|---:|---:|---:|",
    ]
    for row in ranking.itertuples(index=False):
        table_lines.append(
            f"| {row.method} | {row.energy_distance:.5f} | {row.pseudobulk_mae:.5f} | {row.pseudobulk_pearson:.5f} |"
        )
    lines = [
        "# Frozen OPC temporal held-out-gene transport",
        "",
        f"- Status: **{summary['decision']}**",
        f"- Cells: {summary['data']['cells']:,}; donors: {summary['data']['donors']}; metacells: {summary['data']['metacells']:,}",
        f"- Construction/calibration/outcome genes: {summary['data']['gene_roles']}",
        f"- Frozen support hash: `{summary['support_hash']}`",
        "",
        "## Method ranking",
        "",
        *table_lines,
        "",
        "## Framework attribution",
        "",
    ]
    for item in summary["paired_comparisons"]:
        lines.append(
            f"- `{item['baseline']}` minus DOGMA: {item['mean_delta_energy']:.5f}, "
            f"95% CI [{item['ci95'][0]:.5f}, {item['ci95'][1]:.5f}], "
            f"wins {item['wins']}/{item['n_target_donors']}."
        )
    lines.extend([
        "",
        "## Claim boundary",
        "",
        "This is a cross-sectional, same-RNA-assay held-out-gene audit. It is not lineage tracing, longitudinal forecasting, causal aging inference, or independent-modality validation.",
        "",
    ])
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol, protocol_hash = verify_freeze(args.protocol, args.freeze_manifest)
    prepared = prepare_construction(args)
    gene_roles = prepared.gene_table.groupby("role").size().to_dict()
    support_hash = support_digest(prepared.candidates, prepared.gene_table, prepared.metacells)
    prepared.gene_table.to_csv(args.output_dir / "gene_roles.csv.gz", index=False)
    prepared.metacells.to_csv(args.output_dir / "metacells.csv", index=False)
    prepared.candidates.drop(columns=[], errors="ignore").to_csv(
        args.output_dir / "candidate_support.csv.gz", index=False
    )
    support_manifest = {
        "protocol_sha256": protocol_hash,
        "support_sha256": support_hash,
        "outcome_opened": False,
        "cells": len(prepared.obs),
        "metacells": len(prepared.metacells),
        "candidate_edges": len(prepared.candidates),
        "gene_roles": gene_roles,
        "max_cells_per_donor": args.max_cells_per_donor,
        "gene_annotation_gtf": str(args.gene_annotation_gtf.resolve()),
        "gene_annotation_gtf_sha256": _sha256(args.gene_annotation_gtf),
    }
    (args.output_dir / "support_preoutcome_manifest.json").write_text(
        json.dumps(_json_safe(support_manifest), indent=2), encoding="utf-8"
    )

    candidates, calibration, outcome, outcome_symbols = add_calibration_targets(prepared)
    target_donors = sorted(
        prepared.metacells.loc[prepared.metacells.age.ne("P30"), "donor_id"].unique()
    )
    reliability_rows: list[dict[str, Any]] = []
    scored_blocks: list[pd.DataFrame] = []
    for donor_index, donor in enumerate(target_donors):
        mask, learned, draws, diagnostics = fit_reliability(
            candidates,
            donor,
            posterior_samples=args.posterior_samples,
            seed=args.seed + donor_index,
        )
        block = candidates.loc[mask].copy()
        block["learned_reliability"] = learned
        for draw in range(args.posterior_samples):
            block[f"reliability_draw_{draw}"] = draws[draw]
        scored_blocks.append(block)
        reliability_rows.append(diagnostics)
    scored = pd.concat(scored_blocks, ignore_index=True)
    scored.to_csv(args.output_dir / "candidate_calibration_scores.csv.gz", index=False)
    pd.DataFrame(reliability_rows).to_json(
        args.output_dir / "reliability_diagnostics.json", orient="records", indent=2
    )

    metric_rows: list[dict[str, Any]] = []
    program_rows: list[dict[str, Any]] = []
    for donor_index, donor in enumerate(target_donors):
        donor_metrics, donor_programs = evaluate_donor(
            donor,
            scored,
            prepared.metacells,
            prepared.union_embedding,
            outcome,
            outcome_symbols,
            seed=args.seed + donor_index,
        )
        metric_rows.extend(donor_metrics)
        program_rows.extend(donor_programs)
    metrics = pd.DataFrame(metric_rows)
    programs = pd.DataFrame(program_rows)
    metrics.to_csv(args.output_dir / "source_task_metrics.csv", index=False)
    programs.to_csv(args.output_dir / "program_metrics.csv", index=False)
    donor_metrics = metrics.groupby(["target_age", "target_donor", "method"], as_index=False).agg(
        energy_distance=("energy_distance", "mean"),
        pseudobulk_mae=("pseudobulk_mae", "mean"),
        pseudobulk_pearson=("pseudobulk_pearson", "mean"),
    )
    donor_metrics.to_csv(args.output_dir / "donor_metrics.csv", index=False)
    baselines = [method for method in donor_metrics.method.unique() if method != "dogma_posterior_mean"]
    comparisons = [
        stratified_bootstrap(
            donor_metrics, baseline, replicates=args.bootstrap_replicates, seed=args.seed + index
        )
        for index, baseline in enumerate(sorted(baselines))
    ]
    comparison_by_name = {item["baseline"]: item for item in comparisons}
    attribution_names = (
        "expression_only", "equal_candidate_union", "fixed_equal_fusion",
        "same_input_learned_fusion", "mnn", "balanced_ot", "outer_donor_ridge",
        "target_age_training_distribution",
    )
    primary_pass = all(
        comparison_by_name[name]["ci95"][0] > 0
        for name in attribution_names if name in comparison_by_name
    )
    age_pass = all(
        all(value > 0 for value in comparison_by_name[name]["age_deltas"].values())
        for name in ("expression_only", "same_input_learned_fusion", "mnn")
    )
    decision = "PASS_PRIMARY_FRAMEWORK_INCREMENT" if primary_pass and age_pass else "NO_FRAMEWORK_INCREMENT"
    summary = {
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_hash,
        "support_hash": support_hash,
        "decision": decision,
        "data": {
            "cells": len(prepared.obs),
            "donors": prepared.obs.donor_id.nunique(),
            "metacells": len(prepared.metacells),
            "candidate_edges": len(prepared.candidates),
            "gene_roles": gene_roles,
        },
        "gates": {
            "primary_method_value": primary_pass,
            "age_replication": age_pass,
            "direction_null": "not_evaluated_in_first_locked_run",
            "uncertainty_coverage": "not_evaluated_in_first_locked_run",
            "full_biological_value": False,
        },
        "paired_comparisons": comparisons,
        "claim_boundary": protocol["claim_boundary"],
        "arguments": vars(args),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2), encoding="utf-8"
    )
    write_report(args.output_dir, summary, donor_metrics)
    print(json.dumps(_json_safe(summary), indent=2))


if __name__ == "__main__":
    main()
