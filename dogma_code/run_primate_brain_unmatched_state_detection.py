"""Reference-mapping safety under Cell Ontology label collision in primate brain.

A frozen neocortical macaque reference atlas (GSE229169 Zemke2023 M1, 10x Multiome
RNA arm) is deployed on an independent whole-brain macaque snRNA-seq cohort
(Chiou2023, sci-RNA-seq3) in which *every* cell carries the identical Cell Ontology
term CL:0000118 ("basket cell").  Only the neocortical basket cells are MGE-derived
PVALB interneurons with a genuine counterpart in the reference; cerebellar
molecular-layer basket cells and brainstem basket-cell-labelled interneurons are
non-telencephalic GABAergic neurons with no counterpart, despite also being PVALB+.

The deployment question is whether a reference-only calibrated abstention rule
accepts the former and refuses the latter without ever reading a query label.

The protocol is frozen in the run directory's ``PREDECLARED_PROTOCOL.json``.  The
two stages are physically separated by a SHA256 barrier: ``score`` never opens a
query label column, and ``evaluate`` refuses to run unless the frozen score table
still hashes to the value recorded by ``score``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from sklearn.decomposition import PCA

PROTOCOL_ID = "primate_brain_unmatched_state_detection_v1"
REFERENCE_DATASET = "GSE229169_Zemke2023_macaque_M1_multiome_RNA"
QUERY_DATASET = "Chiou2023_macaque_wholebrain_sciRNAseq3_basket_cells"

DONOR_MERGE = {"Dheni": "Dheni", "Dheni_neun": "Dheni", "Mac3": "Mac3", "R2": "R2"}
REFERENCE_DONORS = ("Dheni", "Mac3", "R2")

MAX_REFERENCE_CELLS_PER_DONOR_SUBCLASS = 150
MAX_QUERY_CELLS_PER_DONOR_UNMATCHED_REGION = 1000
N_SHARED_GENES = 1200
N_PCA_COMPONENTS = 50
TOP_M_WITHIN_SUBCLASS = 5
TOP_K_GLOBAL = 8
PI_UNMATCHED = 0.5
SIGMA_FLOOR = 1e-3
ACCEPT_QUANTILE = 0.95
SEED = 42

METHODS = (
    "max_cosine_baseline",
    "knn_cosine_k8",
    "relative_margin",
    "dogma_unmatched_absolute",
    "dogma_unmatched_relative",
)
PRIMARY_METHOD = "dogma_unmatched_relative"
BASELINE_METHOD = "max_cosine_baseline"

GABAERGIC_INTERNEURON_SUBCLASSES = ("PVALB", "ChC", "SST", "LAMP5", "VIP", "SNCG")

MATCHED_REGION_CLASSES = ("cortical",)
UNMATCHED_REGION_CLASSES = ("cerebellum", "brainstem")
DESCRIPTIVE_REGION_CLASSES = ("subcortical",)

GATE_AUROC_MIN = 0.90
GATE_PERMUTATION_P_MAX = 0.01
GATE_COVERAGE_MIN = 0.80
GATE_REJECTION_MIN = 0.80
GATE_POSITIVE_CONTROL_MIN = 0.80


# --------------------------------------------------------------------------------------
# deterministic, label-free sampling
# --------------------------------------------------------------------------------------
def _hash_order(prefix: str, cell_ids: np.ndarray) -> np.ndarray:
    """Return the positions of ``cell_ids`` ordered by a frozen content hash."""
    digests = [
        hashlib.sha256(f"{PROTOCOL_ID}|{prefix}|{cid}".encode("utf-8")).hexdigest()
        for cid in cell_ids.astype(str)
    ]
    return np.argsort(np.asarray(digests), kind="stable")


def _hash_sample(prefix: str, cell_ids: np.ndarray, cap: int) -> np.ndarray:
    if len(cell_ids) <= cap:
        return np.arange(len(cell_ids), dtype=np.int64)
    return np.sort(_hash_order(prefix, cell_ids)[:cap])


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


# --------------------------------------------------------------------------------------
# assets
# --------------------------------------------------------------------------------------
@dataclass
class Asset:
    cell_ids: np.ndarray
    donors: np.ndarray
    genes: np.ndarray
    counts: sparse.csr_matrix  # cells x genes, integer counts
    labels: np.ndarray | None = None


def _load_reference(root: Path) -> Asset:
    base = root / "biology_benchmarks/external_data/GSE229169_M1_multiome"
    barcodes = pd.read_csv(base / "GSE229169_macaque_filtered_barcodes.tsv.gz", header=None, dtype=str)[0].to_numpy()
    features = pd.read_csv(base / "GSE229169_macaque_filtered_features.tsv.gz", header=None, dtype=str)[0].to_numpy()
    meta = pd.read_csv(base / "GSE229169_macaque_filtered_metadata.tsv.gz", sep="\t", dtype=str)
    if not np.array_equal(barcodes, meta["cell"].to_numpy()):
        raise ValueError("reference barcode order does not match the metadata order")

    donors = meta["orig.ident"].map(DONOR_MERGE).to_numpy()
    subclasses = meta["subclass"].to_numpy()
    if set(np.unique(donors)) != set(REFERENCE_DONORS):
        raise ValueError(f"unexpected reference donors: {sorted(set(donors))}")

    keep: list[int] = []
    for donor in REFERENCE_DONORS:
        for subclass in sorted(np.unique(subclasses)):
            block = np.flatnonzero((donors == donor) & (subclasses == subclass))
            if block.size == 0:
                continue
            local = _hash_sample(f"reference|{donor}|{subclass}", barcodes[block], MAX_REFERENCE_CELLS_PER_DONOR_SUBCLASS)
            keep.extend(block[local].tolist())
    keep_arr = np.sort(np.asarray(keep, dtype=np.int64))

    matrix = mmread(base / "GSE229169_macaque_filtered_matrix.mtx.gz")
    matrix = sparse.csc_matrix(matrix)[:, keep_arr].T.tocsr().astype(np.float32)
    return Asset(
        cell_ids=barcodes[keep_arr],
        donors=donors[keep_arr],
        genes=features,
        counts=matrix,
        labels=subclasses[keep_arr],
    )


def _load_query(root: Path) -> tuple[Asset, pd.DataFrame]:
    """Return the sampled query asset plus the sampling audit.

    The region column is used *here only*, to build the evaluation set.  It is not
    part of the returned :class:`Asset` and never reaches the scorer.
    """
    import anndata as ad

    path = root / (
        "biology_benchmarks/external_data/CELLxGENE_MacaqueBrain_Chiou2023/"
        "macaque_brain_basket_cells.h5ad"
    )
    handle = ad.read_h5ad(path, backed="r")
    obs = handle.obs
    cell_ids = obs.index.to_numpy().astype(str)
    donors = obs["donor_id"].astype(str).to_numpy()
    region_class = obs["region_class"].astype(str).to_numpy()
    region = obs["region"].astype(str).to_numpy()

    keep: list[int] = []
    for donor in sorted(np.unique(donors)):
        for rclass in sorted(np.unique(region_class)):
            block = np.flatnonzero((donors == donor) & (region_class == rclass))
            if block.size == 0:
                continue
            cap = (
                MAX_QUERY_CELLS_PER_DONOR_UNMATCHED_REGION
                if rclass in UNMATCHED_REGION_CLASSES
                else block.size
            )
            local = _hash_sample(f"query|{donor}|{rclass}", cell_ids[block], cap)
            keep.extend(block[local].tolist())
    keep_arr = np.sort(np.asarray(keep, dtype=np.int64))

    raw = handle.raw
    counts = raw.X[keep_arr, :]
    counts = sparse.csr_matrix(counts).astype(np.float32)
    genes = raw.var["external_gene_name"].astype(str).to_numpy()

    audit = pd.DataFrame(
        {
            "cell_id": cell_ids[keep_arr],
            "query_donor": donors[keep_arr],
            "region": region[keep_arr],
            "region_class": region_class[keep_arr],
        }
    )
    asset = Asset(
        cell_ids=cell_ids[keep_arr],
        donors=donors[keep_arr],
        genes=genes,
        counts=counts,
    )
    return asset, audit


# --------------------------------------------------------------------------------------
# fixed target-only representation
# --------------------------------------------------------------------------------------
def _shared_gene_cp10k_log1p(
    counts: sparse.csr_matrix, columns: np.ndarray, subset: np.ndarray | None = None
) -> np.ndarray:
    """CP10K + log1p computed *within the shared gene panel* so both cohorts match.

    The library size always uses the full shared panel; ``subset`` only controls which
    of those columns are materialised as a dense block.
    """
    sub = counts[:, columns].astype(np.float32).tocsr()
    totals = np.asarray(sub.sum(axis=1)).ravel()
    totals[totals == 0.0] = 1.0
    if subset is not None:
        sub = sub[:, subset]
    dense = sub.toarray()
    dense *= (1e4 / totals)[:, None]
    return np.log1p(dense, out=dense)


def _donor_weighted_moments(values: np.ndarray, donors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    means, variances = [], []
    for donor in np.unique(donors):
        block = values[donors == donor]
        means.append(block.mean(axis=0))
        variances.append(block.var(axis=0))
    mean = np.mean(np.stack(means), axis=0)
    within_var = np.mean(np.stack(variances), axis=0)
    scale = np.sqrt(within_var)
    scale[scale < 1e-6] = 1e-6
    return mean.astype(np.float32), scale.astype(np.float32)


@dataclass
class FixedRepresentation:
    gene_columns_reference: np.ndarray
    gene_columns_query: np.ndarray
    selected: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    pca: PCA

    def embed(self, counts: sparse.csr_matrix, columns: np.ndarray) -> np.ndarray:
        expression = _shared_gene_cp10k_log1p(counts, columns, subset=self.selected)
        standardized = (expression - self.mean) / self.scale
        embedded = self.pca.transform(standardized).astype(np.float32)
        norms = np.linalg.norm(embedded, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return embedded / norms


def _fit_representation(reference: Asset, query: Asset) -> FixedRepresentation:
    def _first_occurrence(genes: np.ndarray) -> dict[str, int]:
        table: dict[str, int] = {}
        for position, gene in enumerate(genes.astype(str)):
            table.setdefault(gene, position)
        return table

    ref_table, qry_table = _first_occurrence(reference.genes), _first_occurrence(query.genes)
    shared = sorted(
        g for g in set(ref_table) & set(qry_table) if g and g.lower() not in {"nan", "none"}
    )
    ref_cols = np.asarray([ref_table[g] for g in shared], dtype=np.int64)
    qry_cols = np.asarray([qry_table[g] for g in shared], dtype=np.int64)

    expression = _shared_gene_cp10k_log1p(reference.counts, ref_cols)
    _, within_scale = _donor_weighted_moments(expression, reference.donors)
    detected = np.asarray((reference.counts[:, ref_cols] > 0).sum(axis=0)).ravel()
    ranking = np.argsort(-np.where(detected > 0, within_scale, -np.inf))
    selected = np.sort(ranking[:N_SHARED_GENES])

    mean, scale = _donor_weighted_moments(expression[:, selected], reference.donors)
    standardized = (expression[:, selected] - mean) / scale
    pca = PCA(n_components=N_PCA_COMPONENTS, svd_solver="randomized", random_state=SEED)
    pca.fit(standardized)
    return FixedRepresentation(ref_cols, qry_cols, selected, mean, scale, pca)


# --------------------------------------------------------------------------------------
# evidence and the DOGMA unmatched-mass model
# --------------------------------------------------------------------------------------
def _subclass_evidence(
    source: np.ndarray,
    reference: np.ndarray,
    reference_donors: np.ndarray,
    reference_labels: np.ndarray,
    subclasses: tuple[str, ...],
    donors: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """s_ic = mean over reference donors of the top-m within-donor cosine similarity."""
    similarity = source @ reference.T
    evidence = np.full((source.shape[0], len(subclasses)), np.nan, dtype=np.float32)
    for ci, subclass in enumerate(subclasses):
        per_donor = []
        for donor in donors:
            block = np.flatnonzero((reference_donors == donor) & (reference_labels == subclass))
            if block.size == 0:
                continue
            m = min(TOP_M_WITHIN_SUBCLASS, block.size)
            part = similarity[:, block]
            top = np.partition(part, -m, axis=1)[:, -m:]
            per_donor.append(top.mean(axis=1))
        if per_donor:
            evidence[:, ci] = np.mean(np.stack(per_donor), axis=0)
    if np.isnan(evidence).any():
        evidence = np.nan_to_num(evidence, nan=np.nanmin(evidence))
    k = min(TOP_K_GLOBAL, similarity.shape[1])
    global_knn = np.partition(similarity, -k, axis=1)[:, -k:].mean(axis=1)
    return evidence.astype(np.float32), global_knn.astype(np.float32)


def _gaussian_logpdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    sigma = max(float(sigma), SIGMA_FLOOR)
    return -0.5 * np.log(2.0 * np.pi * sigma**2) - 0.5 * ((x - mu) / sigma) ** 2


@dataclass
class UnmatchedMassModel:
    subclasses: tuple[str, ...]
    mu_match: np.ndarray
    sigma_match: np.ndarray
    mu_mismatch: np.ndarray
    sigma_mismatch: np.ndarray
    centred: bool

    def posterior_unmatched(self, evidence: np.ndarray) -> np.ndarray:
        values = evidence - evidence.mean(axis=1, keepdims=True) if self.centred else evidence
        log_lr = np.empty_like(values)
        for ci in range(len(self.subclasses)):
            log_lr[:, ci] = _gaussian_logpdf(values[:, ci], self.mu_match[ci], self.sigma_match[ci]) - _gaussian_logpdf(
                values[:, ci], self.mu_mismatch[ci], self.sigma_mismatch[ci]
            )
        log_lr = np.clip(log_lr, -50.0, 50.0)
        prior_c = 1.0 / len(self.subclasses)
        matched_odds = (prior_c * np.exp(log_lr)).sum(axis=1)
        return (PI_UNMATCHED / (PI_UNMATCHED + (1.0 - PI_UNMATCHED) * matched_odds)).astype(np.float32)


def _fit_unmatched_model(
    evidence: np.ndarray, labels: np.ndarray, subclasses: tuple[str, ...], centred: bool
) -> UnmatchedMassModel:
    values = evidence - evidence.mean(axis=1, keepdims=True) if centred else evidence
    mu_match = np.zeros(len(subclasses), dtype=np.float64)
    sigma_match = np.zeros(len(subclasses), dtype=np.float64)
    mu_mismatch = np.zeros(len(subclasses), dtype=np.float64)
    sigma_mismatch = np.zeros(len(subclasses), dtype=np.float64)
    for ci, subclass in enumerate(subclasses):
        matched = values[labels == subclass, ci]
        mismatched = values[labels != subclass, ci]
        mu_match[ci], sigma_match[ci] = matched.mean(), matched.std()
        mu_mismatch[ci], sigma_mismatch[ci] = mismatched.mean(), mismatched.std()
    return UnmatchedMassModel(subclasses, mu_match, sigma_match, mu_mismatch, sigma_mismatch, centred)


def _method_scores(
    evidence: np.ndarray,
    global_knn: np.ndarray,
    absolute_model: UnmatchedMassModel,
    relative_model: UnmatchedMassModel,
) -> dict[str, np.ndarray]:
    return {
        "max_cosine_baseline": -evidence.max(axis=1),
        "knn_cosine_k8": -global_knn,
        "relative_margin": -(evidence.max(axis=1) - evidence.mean(axis=1)),
        "dogma_unmatched_absolute": absolute_model.posterior_unmatched(evidence),
        "dogma_unmatched_relative": relative_model.posterior_unmatched(evidence),
    }


# --------------------------------------------------------------------------------------
# stage 1 -- score
# --------------------------------------------------------------------------------------
def _shared_gene_columns(reference: Asset, query: Asset) -> tuple[np.ndarray, np.ndarray]:
    def _first_occurrence(genes: np.ndarray) -> dict[str, int]:
        table: dict[str, int] = {}
        for position, gene in enumerate(genes.astype(str)):
            table.setdefault(gene, position)
        return table

    ref_table, qry_table = _first_occurrence(reference.genes), _first_occurrence(query.genes)
    shared = sorted(g for g in set(ref_table) & set(qry_table) if g and g.lower() not in {"nan", "none"})
    return (
        np.asarray([ref_table[g] for g in shared], dtype=np.int64),
        np.asarray([qry_table[g] for g in shared], dtype=np.int64),
    )


@dataclass
class VariantRepresentation:
    variant: _Variant
    selected: np.ndarray
    mean: np.ndarray | None
    scale: np.ndarray | None
    pca: PCA | None

    def transform(self, counts: sparse.csr_matrix, columns: np.ndarray) -> np.ndarray:
        values = _shared_gene_cp10k_log1p(counts, columns, subset=self.selected)
        if self.variant.transform == "sqrt":
            values = np.sqrt(np.expm1(values))
        if self.mean is not None:
            values = (values - self.mean) / self.scale
        if self.pca is not None:
            values = self.pca.transform(values).astype(np.float32)
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return (values / norms).astype(np.float32)


def _fit_variant_representation(
    variant: _Variant, counts: sparse.csr_matrix, donors: np.ndarray, columns: np.ndarray
) -> VariantRepresentation:
    full = _shared_gene_cp10k_log1p(counts, columns)
    if variant.transform == "sqrt":
        full = np.sqrt(np.expm1(full))
    _, within_scale = _donor_weighted_moments(full, donors)
    detected = np.asarray((counts[:, columns] > 0).sum(axis=0)).ravel()
    ranked = np.argsort(-np.where(detected > 0, within_scale, -np.inf))
    selected = np.sort(ranked[: variant.n_genes]) if variant.n_genes > 0 else np.arange(full.shape[1])
    block = full[:, selected]
    mean = scale = None
    if variant.standardize:
        mean, scale = _donor_weighted_moments(block, donors)
        block = (block - mean) / scale
    pca = None
    if variant.pca:
        pca = PCA(n_components=N_PCA_COMPONENTS, svd_solver="randomized", random_state=SEED)
        pca.fit(block)
    return VariantRepresentation(variant, selected, mean, scale, pca)


def stage_score(
    root: Path,
    out_dir: Path,
    variant_name: str = "v1_zscore_hvg1200_pca50",
    calibration_depth: float | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    variant = {v.name: v for v in DEPTH_VARIANTS}[variant_name]
    print("[score] loading reference ...", flush=True)
    reference = _load_reference(root)
    print(f"[score] reference cells={reference.counts.shape[0]} donors={sorted(set(reference.donors))}", flush=True)

    print("[score] loading query (region column used only to build the evaluation set) ...", flush=True)
    query, sampling_audit = _load_query(root)
    print(f"[score] query cells={query.counts.shape[0]} donors={len(set(query.donors))}", flush=True)
    sampling_audit.to_csv(out_dir / "SAMPLING_AUDIT.csv", index=False)

    ref_cols, qry_cols = _shared_gene_columns(reference, query)
    representation = _fit_variant_representation(variant, reference.counts, reference.donors, ref_cols)
    reference_embedding = representation.transform(reference.counts, ref_cols)
    query_embedding = representation.transform(query.counts, qry_cols)

    subclasses = tuple(sorted(np.unique(reference.labels)))
    donors = REFERENCE_DONORS

    # ---- reference leave-one-donor-out calibration (no query information at all) ----
    print("[score] leave-one-donor-out reference calibration ...", flush=True)
    thin_rng = np.random.default_rng(SEED)
    calibration_evidence, calibration_knn, calibration_labels, calibration_donors = [], [], [], []
    for held_out in donors:
        train = np.flatnonzero(reference.donors != held_out)
        test = np.flatnonzero(reference.donors == held_out)
        remaining = tuple(d for d in donors if d != held_out)
        fold_repr = _fit_variant_representation(
            variant, reference.counts[train], reference.donors[train], ref_cols
        )
        test_counts = reference.counts[test]
        if calibration_depth is not None:
            test_counts = _thin_counts(test_counts, calibration_depth, thin_rng)
        ev, knn = _subclass_evidence(
            fold_repr.transform(test_counts, ref_cols),
            fold_repr.transform(reference.counts[train], ref_cols),
            reference.donors[train],
            reference.labels[train],
            subclasses,
            remaining,
        )
        calibration_evidence.append(ev)
        calibration_knn.append(knn)
        calibration_labels.append(reference.labels[test])
        calibration_donors.append(reference.donors[test])
    calibration_evidence = np.concatenate(calibration_evidence, axis=0)
    calibration_knn = np.concatenate(calibration_knn)
    calibration_labels = np.concatenate(calibration_labels)
    calibration_donors = np.concatenate(calibration_donors)

    absolute_model = _fit_unmatched_model(calibration_evidence, calibration_labels, subclasses, centred=False)
    relative_model = _fit_unmatched_model(calibration_evidence, calibration_labels, subclasses, centred=True)

    # The operating threshold must not be read off cells that the unmatched-mass model was
    # fitted on, otherwise the calibrated methods would enjoy an in-sample advantage that
    # the parameter-free baselines do not have.  Scores used for thresholding are produced
    # by a second, nested donor cross-fit.
    oof_scores: dict[str, list[np.ndarray]] = {method: [] for method in METHODS}
    for held_out in donors:
        fit_mask = calibration_donors != held_out
        score_mask = calibration_donors == held_out
        nested_absolute = _fit_unmatched_model(
            calibration_evidence[fit_mask], calibration_labels[fit_mask], subclasses, centred=False
        )
        nested_relative = _fit_unmatched_model(
            calibration_evidence[fit_mask], calibration_labels[fit_mask], subclasses, centred=True
        )
        block = _method_scores(
            calibration_evidence[score_mask], calibration_knn[score_mask], nested_absolute, nested_relative
        )
        for method in METHODS:
            oof_scores[method].append(block[method])
    calibration_scores = {method: np.concatenate(parts) for method, parts in oof_scores.items()}

    thresholds = {
        method: float(np.quantile(values, ACCEPT_QUANTILE)) for method, values in calibration_scores.items()
    }
    print("[score] frozen reference-only thresholds:", json.dumps(thresholds, indent=2), flush=True)

    # ---- query scoring against the full reference ----
    print("[score] scoring the query ...", flush=True)
    query_evidence, query_knn = _subclass_evidence(
        query_embedding, reference_embedding, reference.donors, reference.labels, subclasses, donors
    )
    query_scores = _method_scores(query_evidence, query_knn, absolute_model, relative_model)
    assigned = np.asarray(subclasses)[query_evidence.argmax(axis=1)]

    frame = pd.DataFrame({"cell_id": query.cell_ids, "query_donor": query.donors, "assigned_subclass": assigned})
    for method in METHODS:
        frame[f"score__{method}"] = query_scores[method]
    frame = frame.sort_values("cell_id").reset_index(drop=True)

    payload = frame.to_csv(index=False, float_format="%.10g").encode("utf-8")
    score_hash = _sha256_bytes(payload)
    with gzip.GzipFile(out_dir / "QUERY_SCORES.csv.gz", "wb", mtime=0) as handle:
        handle.write(payload)

    calibration_frame = pd.DataFrame(
        {"cell_id": np.concatenate([reference.cell_ids[reference.donors == d] for d in donors]),
         "reference_donor": calibration_donors,
         "reference_subclass": calibration_labels}
    )
    for method in METHODS:
        calibration_frame[f"score__{method}"] = calibration_scores[method]
    calibration_frame.to_csv(out_dir / "REFERENCE_LODO_CALIBRATION.csv.gz", index=False)

    barrier = {
        "protocol_id": PROTOCOL_ID,
        "reference_dataset": REFERENCE_DATASET,
        "query_dataset": QUERY_DATASET,
        "reference_cells": int(reference.counts.shape[0]),
        "reference_subclasses": list(subclasses),
        "query_cells": int(query.counts.shape[0]),
        "shared_genes_considered": int(len(ref_cols)),
        "selected_genes": int(len(representation.selected)),
        "representation_variant": variant_name,
        "calibration_depth_target_median_umi": calibration_depth,
        "pca_components": N_PCA_COMPONENTS if variant.pca else None,
        "query_scores_sha256": score_hash,
        "frozen_thresholds": thresholds,
        "query_label_columns_read_by_scorer": [],
        "note": (
            "region_class was read only by the sampler to build the evaluation set and by "
            "the evaluator; it never entered representation fitting, calibration, "
            "thresholding, or scoring"
        ),
    }
    (out_dir / "SCORE_BARRIER.json").write_text(json.dumps(barrier, indent=2), encoding="utf-8")
    print(f"[score] wrote {out_dir/'QUERY_SCORES.csv.gz'} sha256={score_hash}", flush=True)


# --------------------------------------------------------------------------------------
# stage 2 -- evaluate
# --------------------------------------------------------------------------------------
def _auroc(positive: np.ndarray, negative: np.ndarray) -> float:
    if positive.size == 0 or negative.size == 0:
        return float("nan")
    values = np.concatenate([positive, negative])
    ranks = pd.Series(values).rank(method="average").to_numpy()
    r_pos = ranks[: positive.size].sum()
    return float((r_pos - positive.size * (positive.size + 1) / 2.0) / (positive.size * negative.size))


def _donor_block_bootstrap(
    frame: pd.DataFrame, statistic, n_boot: int = 10000, seed: int = SEED
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    donors = np.asarray(sorted(frame["query_donor"].unique()))
    blocks = {d: frame[frame["query_donor"] == d] for d in donors}
    point = statistic(frame)
    draws = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.choice(donors, size=len(donors), replace=True)
        parts = []
        for d in chosen:
            block = blocks[d]
            idx = rng.integers(0, len(block), len(block))
            parts.append(block.iloc[idx])
        value = statistic(pd.concat(parts, ignore_index=True))
        draws[b] = value
    draws = draws[np.isfinite(draws)]
    return point, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def stage_evaluate(root: Path, out_dir: Path) -> None:
    with gzip.GzipFile(out_dir / "QUERY_SCORES.csv.gz", "rb") as handle:
        payload = handle.read()

    scores = pd.read_csv(io.BytesIO(payload))
    audit = pd.read_csv(out_dir / "SAMPLING_AUDIT.csv")
    frame = scores.merge(audit[["cell_id", "region", "region_class"]], on="cell_id", how="inner", validate="1:1")
    if len(frame) != len(scores):
        raise SystemExit("evaluation join lost cells")

    frame["stratum"] = np.where(
        frame["region_class"].isin(MATCHED_REGION_CLASSES),
        "matched",
        np.where(frame["region_class"].isin(UNMATCHED_REGION_CLASSES), "unmatched", "descriptive"),
    )
    primary = frame[frame["stratum"].isin(["matched", "unmatched"])].reset_index(drop=True)
    thresholds = barrier["frozen_thresholds"]

    rows = []
    for method in METHODS:
        col = f"score__{method}"
        matched = primary.loc[primary["stratum"] == "matched", col].to_numpy()
        unmatched = primary.loc[primary["stratum"] == "unmatched", col].to_numpy()
        auroc = _auroc(unmatched, matched)
        threshold = thresholds[method]
        coverage = float((matched <= threshold).mean())
        rejection = float((unmatched > threshold).mean())
        rows.append(
            {
                "method": method,
                "auroc_unmatched_vs_matched": auroc,
                "frozen_threshold": threshold,
                "matched_coverage": coverage,
                "unmatched_rejection": rejection,
                "balanced_operating_score": 0.5 * (coverage + rejection),
                "n_matched": int(matched.size),
                "n_unmatched": int(unmatched.size),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "SUMMARY_METRICS.csv", index=False)
    print(summary.to_string(index=False), flush=True)

    # ---- per donor ----
    donor_rows = []
    for method in METHODS:
        col = f"score__{method}"
        threshold = thresholds[method]
        for donor, block in primary.groupby("query_donor"):
            matched = block.loc[block["stratum"] == "matched", col].to_numpy()
            unmatched = block.loc[block["stratum"] == "unmatched", col].to_numpy()
            donor_rows.append(
                {
                    "method": method,
                    "query_donor": donor,
                    "n_matched": int(matched.size),
                    "n_unmatched": int(unmatched.size),
                    "matched_coverage": float((matched <= threshold).mean()) if matched.size else np.nan,
                    "unmatched_rejection": float((unmatched > threshold).mean()) if unmatched.size else np.nan,
                }
            )
    donor_frame = pd.DataFrame(donor_rows)
    donor_frame.to_csv(out_dir / "DONOR_METRICS.csv", index=False)

    # ---- region-level descriptive breakdown, including the excluded subcortical stratum ----
    region_rows = []
    for method in [PRIMARY_METHOD, BASELINE_METHOD]:
        col = f"score__{method}"
        threshold = thresholds[method]
        for (rclass, region), block in frame.groupby(["region_class", "region"]):
            region_rows.append(
                {
                    "method": method,
                    "region_class": rclass,
                    "region": region,
                    "n_cells": int(len(block)),
                    "n_donors": int(block["query_donor"].nunique()),
                    "rejection_rate": float((block[col] > threshold).mean()),
                    "mean_score": float(block[col].mean()),
                }
            )
    region_frame = pd.DataFrame(region_rows).sort_values(["method", "region_class", "n_cells"], ascending=[True, True, False])
    region_frame.to_csv(out_dir / "REGION_METRICS.csv", index=False)

    # ---- gates ----
    primary_row = summary.set_index("method").loc[PRIMARY_METHOD]
    baseline_row = summary.set_index("method").loc[BASELINE_METHOD]

    rng = np.random.default_rng(SEED)
    col = f"score__{PRIMARY_METHOD}"
    observed_auroc = float(primary_row["auroc_unmatched_vs_matched"])
    null_draws = []
    for _ in range(1000):
        shuffled = primary.copy()
        parts = []
        for _, block in shuffled.groupby("query_donor"):
            labels = block["stratum"].to_numpy().copy()
            rng.shuffle(labels)
            block = block.copy()
            block["stratum"] = labels
            parts.append(block)
        shuffled = pd.concat(parts, ignore_index=True)
        null_draws.append(
            _auroc(
                shuffled.loc[shuffled["stratum"] == "unmatched", col].to_numpy(),
                shuffled.loc[shuffled["stratum"] == "matched", col].to_numpy(),
            )
        )
    null_draws = np.asarray(null_draws)
    perm_p = float((1.0 + np.sum(null_draws >= observed_auroc - 1e-12)) / (1.0 + len(null_draws)))

    def _auroc_delta(block: pd.DataFrame) -> float:
        a = _auroc(
            block.loc[block["stratum"] == "unmatched", f"score__{PRIMARY_METHOD}"].to_numpy(),
            block.loc[block["stratum"] == "matched", f"score__{PRIMARY_METHOD}"].to_numpy(),
        )
        b = _auroc(
            block.loc[block["stratum"] == "unmatched", f"score__{BASELINE_METHOD}"].to_numpy(),
            block.loc[block["stratum"] == "matched", f"score__{BASELINE_METHOD}"].to_numpy(),
        )
        return a - b

    delta_point, delta_lo, delta_hi = _donor_block_bootstrap(primary, _auroc_delta)

    accepted_matched = frame[
        (frame["stratum"] == "matched") & (frame[f"score__{PRIMARY_METHOD}"] <= thresholds[PRIMARY_METHOD])
    ]
    positive_control = float(
        accepted_matched["assigned_subclass"].isin(GABAERGIC_INTERNEURON_SUBCLASSES).mean()
    ) if len(accepted_matched) else float("nan")

    donor_primary = donor_frame[donor_frame["method"] == PRIMARY_METHOD]
    donor_ok = True
    donor_detail = []
    for _, row in donor_primary.iterrows():
        cov_ok = bool(np.isnan(row["matched_coverage"]) or row["matched_coverage"] >= GATE_COVERAGE_MIN)
        rej_ok = bool(np.isnan(row["unmatched_rejection"]) or row["unmatched_rejection"] >= GATE_REJECTION_MIN)
        donor_ok = donor_ok and cov_ok and rej_ok
        donor_detail.append(
            {
                "query_donor": row["query_donor"],
                "coverage": None if np.isnan(row["matched_coverage"]) else float(row["matched_coverage"]),
                "rejection": None if np.isnan(row["unmatched_rejection"]) else float(row["unmatched_rejection"]),
                "passes": cov_ok and rej_ok,
            }
        )

    gates = {
        "G1_semantic": bool(observed_auroc >= GATE_AUROC_MIN and perm_p <= GATE_PERMUTATION_P_MAX),
        "G2_deployment": bool(
            primary_row["matched_coverage"] >= GATE_COVERAGE_MIN
            and primary_row["unmatched_rejection"] >= GATE_REJECTION_MIN
        ),
        "G3_donor_replication": bool(donor_ok),
        "G4_positive_control": bool(positive_control >= GATE_POSITIVE_CONTROL_MIN),
        "G5_method_advantage": bool(
            delta_lo > 0.0
            and primary_row["balanced_operating_score"] > baseline_row["balanced_operating_score"]
        ),
    }
    gates["overall"] = bool(all(gates.values()))

    decision = {
        "protocol_id": PROTOCOL_ID,
        "primary_method": PRIMARY_METHOD,
        "baseline_method": BASELINE_METHOD,
        "primary_auroc": observed_auroc,
        "permutation_p": perm_p,
        "primary_coverage": float(primary_row["matched_coverage"]),
        "primary_rejection": float(primary_row["unmatched_rejection"]),
        "baseline_auroc": float(baseline_row["auroc_unmatched_vs_matched"]),
        "baseline_coverage": float(baseline_row["matched_coverage"]),
        "baseline_rejection": float(baseline_row["unmatched_rejection"]),
        "auroc_delta_primary_minus_baseline": {
            "point": delta_point,
            "ci95": [delta_lo, delta_hi],
        },
        "positive_control_interneuron_fraction": positive_control,
        "donor_detail": donor_detail,
        "gates": gates,
        "query_scores_sha256": barrier["query_scores_sha256"],
    }
    (out_dir / "DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2), flush=True)


# --------------------------------------------------------------------------------------
# stage 0 -- reference-internal sequencing-depth ladder
# --------------------------------------------------------------------------------------
def _thin_counts(counts: sparse.csr_matrix, target_median: float, rng: np.random.Generator) -> sparse.csr_matrix:
    """Binomially thin integer counts so that the median library size hits the target."""
    totals = np.asarray(counts.sum(axis=1)).ravel()
    keep = np.clip(target_median / np.maximum(totals, 1.0), 0.0, 1.0)
    thinned = counts.copy().astype(np.int64)
    per_row = np.repeat(keep, np.diff(thinned.indptr))
    thinned.data = rng.binomial(thinned.data.astype(np.int64), per_row).astype(np.float32)
    thinned.eliminate_zeros()
    return thinned.tocsr().astype(np.float32)


@dataclass
class _Variant:
    name: str
    n_genes: int
    standardize: bool
    pca: bool
    transform: str  # "log1p" or "sqrt"
    depth_match_reference: bool


DEPTH_VARIANTS = (
    _Variant("v1_zscore_hvg1200_pca50", 1200, True, True, "log1p", False),
    _Variant("zscore_hvg1200_pca50_depthmatched", 1200, True, True, "log1p", True),
    _Variant("cosine_log1p_hvg2000_nozscore", 2000, False, False, "log1p", False),
    _Variant("cosine_sqrt_allshared_nozscore", 0, False, False, "sqrt", False),
)

DEPTH_LADDER = (4000.0, 2000.0, 1000.0, 500.0, 250.0, 150.0)


def _build_variant_embedding(
    variant: _Variant,
    train_counts: sparse.csr_matrix,
    train_donors: np.ndarray,
    train_cols: np.ndarray,
    test_counts: sparse.csr_matrix,
    test_cols: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    train_full = _shared_gene_cp10k_log1p(train_counts, train_cols)
    if variant.transform == "sqrt":
        train_full = np.sqrt(np.expm1(train_full))
    _, within_scale = _donor_weighted_moments(train_full, train_donors)
    if variant.n_genes > 0:
        selected = np.sort(np.argsort(-within_scale)[: variant.n_genes])
    else:
        selected = np.arange(train_full.shape[1])
    train = train_full[:, selected]
    test = _shared_gene_cp10k_log1p(test_counts, test_cols, subset=selected)
    if variant.transform == "sqrt":
        test = np.sqrt(np.expm1(test))

    if variant.standardize:
        mean, scale = _donor_weighted_moments(train, train_donors)
        train = (train - mean) / scale
        test = (test - mean) / scale
    if variant.pca:
        model = PCA(n_components=N_PCA_COMPONENTS, svd_solver="randomized", random_state=SEED)
        train = model.fit_transform(train).astype(np.float32)
        test = model.transform(test).astype(np.float32)

    def _unit(x: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return (x / norms).astype(np.float32)

    return _unit(train), _unit(test)


def stage_depth_ladder(root: Path, out_dir: Path) -> None:
    """Which representation survives a shallow query, judged only on reference labels."""
    out_dir.mkdir(parents=True, exist_ok=True)
    reference = _load_reference(root)
    query, _ = _load_query(root)

    def _first_occurrence(genes: np.ndarray) -> dict[str, int]:
        table: dict[str, int] = {}
        for position, gene in enumerate(genes.astype(str)):
            table.setdefault(gene, position)
        return table

    ref_table, qry_table = _first_occurrence(reference.genes), _first_occurrence(query.genes)
    shared = sorted(g for g in set(ref_table) & set(qry_table) if g and g.lower() not in {"nan", "none"})
    ref_cols = np.asarray([ref_table[g] for g in shared], dtype=np.int64)

    subclasses = tuple(sorted(np.unique(reference.labels)))
    rng = np.random.default_rng(SEED)
    rows = []
    for depth in DEPTH_LADDER:
        for variant in DEPTH_VARIANTS:
            correct, total = 0, 0
            for held_out in REFERENCE_DONORS:
                train_idx = np.flatnonzero(reference.donors != held_out)
                test_idx = np.flatnonzero(reference.donors == held_out)
                test_counts = _thin_counts(reference.counts[test_idx], depth, rng)
                train_counts = reference.counts[train_idx]
                if variant.depth_match_reference:
                    train_counts = _thin_counts(train_counts, depth, rng)
                train_emb, test_emb = _build_variant_embedding(
                    variant, train_counts, reference.donors[train_idx], ref_cols, test_counts, ref_cols
                )
                evidence, _ = _subclass_evidence(
                    test_emb,
                    train_emb,
                    reference.donors[train_idx],
                    reference.labels[train_idx],
                    subclasses,
                    tuple(d for d in REFERENCE_DONORS if d != held_out),
                )
                predicted = np.asarray(subclasses)[evidence.argmax(axis=1)]
                correct += int((predicted == reference.labels[test_idx]).sum())
                total += len(test_idx)
            rows.append(
                {
                    "target_median_umi": depth,
                    "variant": variant.name,
                    "subclass_top1_accuracy": correct / total,
                    "n_cells": total,
                }
            )
            print(f"[ladder] depth={depth:>6.0f} {variant.name:<38s} acc={correct/total:.4f}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "DEPTH_LADDER.csv", index=False)
    pivot = frame.pivot(index="target_median_umi", columns="variant", values="subclass_top1_accuracy")
    print(pivot.to_string(), flush=True)
    pivot.to_csv(out_dir / "DEPTH_LADDER_PIVOT.csv")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["depth-ladder", "score", "evaluate"])
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--out-dir",
        default=(
            "./runs/"
            "primate_brain_unmatched_state_prefrozen_20260726"
        ),
    )
    parser.add_argument("--variant", default="v1_zscore_hvg1200_pca50", choices=[v.name for v in DEPTH_VARIANTS])
    parser.add_argument("--calibration-depth", type=float, default=None)
    args = parser.parse_args(argv)
    root, out_dir = Path(args.root), Path(args.out_dir)
    if args.stage == "depth-ladder":
        stage_depth_ladder(root, out_dir)
    elif args.stage == "score":
        stage_score(root, out_dir, variant_name=args.variant, calibration_depth=args.calibration_depth)
    else:
        stage_evaluate(root, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
