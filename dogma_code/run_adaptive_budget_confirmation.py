"""Pre-registered confirmation: does the adaptive posterior-mass budget improve
balanced accuracy across independent cohorts?

Experiment 7 (`run_rare_state_adaptive_budget.py`) failed its pre-declared gate - the
adaptive budget did not beat an inverse-frequency kNN on *rare-class recall* - but a
non-gated secondary readout was significantly positive on *balanced accuracy over all
classes* (`+0.0120 [+0.0030, +0.0220]`).  That was a hypothesis, not a confirmation.

This experiment is the confirmation, and it is set up so it can only be one:

* the primary endpoint is **balanced accuracy**, declared before any number was computed;
* **every hyperparameter is copied verbatim from experiment 7** - mass fraction 0.5,
  temperature 0.05, k 15, candidate pool 200.  Nothing is retuned.  If the effect is real
  it must survive the settings that generated it;
* the effect must **replicate across independent cohorts** spanning different species,
  tissues, class counts and donor counts, not merely gain folds in one cohort;
* rare-class recall carries a non-inferiority constraint, so the method cannot buy
  balanced accuracy by abandoning the rare classes it was originally meant to help.

The hypothesis-generating cohort (mouse thymus) is run too, but is reported separately and
excluded from every gate.

Biological application: annotating a new donor against a reference atlas with naturally
imbalanced cell type abundances, which is the ordinary case rather than a constructed one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "8")

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from run_post_transcriptional_surface_program import SEED, _log1p_cp10k
from run_rare_state_adaptive_budget import (
    CANDIDATE_POOL,
    FIXED_K,
    MASS_FRACTION,
    METHODS,
    N_COMPONENTS,
    N_GENES,
    PRIMARY,
    TEMPERATURE,
    _predict,
)

PROTOCOL_ID = "adaptive_budget_confirmation_v1"

MAX_CELLS_PER_DONOR = 3000
MIN_REFERENCE_CELLS_PER_CLASS = 10
MIN_QUERY_CELLS_PER_CLASS = 5
RARE_QUANTILE = 0.25  # classes in the bottom quartile of reference abundance
RARE_NON_INFERIORITY_MARGIN = 0.02
N_BOOTSTRAP = 4000
BASELINE = "inverse_frequency_knn"


@dataclass
class Cohort:
    name: str
    counts: sparse.csr_matrix
    labels: np.ndarray
    donors: np.ndarray
    independent: bool


CELLXGENE_COHORTS = (
    ("human_blood", "data/datasets/graph3/Human_blood.h5ad", "cell_type", "donor_id", True),
    ("human_lung", "data/datasets/graph2/Lung.h5ad", "cell_type", "donor_id", True),
    ("macaque_mtg", "data/datasets/graph3/Macaque.h5ad", "cell_type", "donor_id", True),
    ("marmoset_mtg", "data/datasets/graph3/Marmoset.h5ad", "cell_type", "donor_id", True),
    ("mouse_thymus_hypothesis_generating", "data/datasets/graph3/Mouse_thymus.h5ad", "annotations_clean", "donor_id", False),
)
GSE229169_COHORTS = (("macaque_m1", "macaque"), ("marmoset_m1", "marmoset"))
GSE229169_MERGE = {
    "Dheni": "Dheni", "Dheni_neun": "Dheni", "Mac3": "Mac3", "R2": "R2",
    "Meadow": "Meadow", "Peregrine_rep1": "Peregrine", "Peregrine_rep2": "Peregrine", "Webster": "Webster",
}


def _hash_cap(cell_ids: np.ndarray, cap: int, prefix: str) -> np.ndarray:
    """Cap cells per donor without regard to class, so natural imbalance is preserved."""
    if len(cell_ids) <= cap:
        return np.arange(len(cell_ids))
    digests = [
        hashlib.sha256(f"{PROTOCOL_ID}|{prefix}|{c}".encode("utf-8")).hexdigest()
        for c in cell_ids.astype(str)
    ]
    return np.sort(np.argsort(np.asarray(digests), kind="stable")[:cap])


def _load_cellxgene(root: Path, name: str, path: str, label_col: str, donor_col: str, independent: bool) -> Cohort:
    import anndata as ad

    handle = ad.read_h5ad(root / path)
    source = handle.raw.X if handle.raw is not None else handle.X
    counts = sparse.csr_matrix(source).astype(np.float32)
    labels = handle.obs[label_col].astype(str).to_numpy()
    donors = handle.obs[donor_col].astype(str).to_numpy()
    cell_ids = handle.obs.index.to_numpy().astype(str)
    ok = (labels != "nan") & (labels != "")
    counts, labels, donors, cell_ids = counts[ok], labels[ok], donors[ok], cell_ids[ok]

    keep: list[int] = []
    for donor in sorted(set(donors.tolist())):
        index = np.flatnonzero(donors == donor)
        keep.extend(index[_hash_cap(cell_ids[index], MAX_CELLS_PER_DONOR, f"{name}|{donor}")].tolist())
    keep_arr = np.sort(np.asarray(keep, dtype=np.int64))
    return Cohort(name, counts[keep_arr], labels[keep_arr], donors[keep_arr], independent)


def _load_gse229169(root: Path, name: str, species: str) -> Cohort:
    from scipy.io import mmread

    base = root / "biology_benchmarks/external_data/GSE229169_M1_multiome"
    barcodes = pd.read_csv(base / f"GSE229169_{species}_filtered_barcodes.tsv.gz", header=None, dtype=str)[0].to_numpy()
    meta = pd.read_csv(base / f"GSE229169_{species}_filtered_metadata.tsv.gz", sep="\t", dtype=str)
    donors = meta["orig.ident"].map(GSE229169_MERGE).to_numpy()
    labels = meta["subclass"].to_numpy()
    keep: list[int] = []
    for donor in sorted(set(donors.tolist())):
        index = np.flatnonzero(donors == donor)
        keep.extend(index[_hash_cap(barcodes[index], MAX_CELLS_PER_DONOR, f"{name}|{donor}")].tolist())
    keep_arr = np.sort(np.asarray(keep, dtype=np.int64))
    matrix = mmread(base / f"GSE229169_{species}_filtered_matrix.mtx.gz")
    matrix = sparse.csc_matrix(matrix)[:, keep_arr].T.tocsr().astype(np.float32)
    return Cohort(name, matrix, labels[keep_arr], donors[keep_arr], True)


def _run_cohort(cohort: Cohort) -> list[dict]:
    normalized, _ = _log1p_cp10k(cohort.counts)
    rows = []
    for fold in sorted(set(cohort.donors.tolist())):
        train = np.flatnonzero(cohort.donors != fold)
        test = np.flatnonzero(cohort.donors == fold)
        if len(test) < 100 or len(set(cohort.donors[train].tolist())) < 2:
            continue

        train_matrix = normalized[train].tocsr()
        variance = np.asarray(train_matrix.power(2).mean(axis=0)).ravel() - np.asarray(
            train_matrix.mean(axis=0)
        ).ravel() ** 2
        genes = np.argsort(-variance)[:N_GENES]
        dense_train = train_matrix[:, genes].toarray()
        dense_test = normalized[test].tocsr()[:, genes].toarray()
        mean, scale = dense_train.mean(axis=0), dense_train.std(axis=0)
        scale[scale < 1e-8] = 1e-8
        pca = PCA(n_components=N_COMPONENTS, svd_solver="randomized", random_state=SEED)
        emb_train = pca.fit_transform((dense_train - mean) / scale).astype(np.float32)
        emb_test = pca.transform((dense_test - mean) / scale).astype(np.float32)
        emb_train /= np.maximum(np.linalg.norm(emb_train, axis=1, keepdims=True), 1e-8)
        emb_test /= np.maximum(np.linalg.norm(emb_test, axis=1, keepdims=True), 1e-8)

        ref_labels, query_labels = cohort.labels[train], cohort.labels[test]
        reference_counts = pd.Series(ref_labels).value_counts()
        evaluable = sorted(
            c
            for c in set(ref_labels.tolist())
            if reference_counts.get(c, 0) >= MIN_REFERENCE_CELLS_PER_CLASS
            and (query_labels == c).sum() >= MIN_QUERY_CELLS_PER_CLASS
        )
        if len(evaluable) < 3:
            continue
        classes = np.asarray(evaluable)
        code_of = {c: i for i, c in enumerate(classes)}
        ref_ok = np.isin(ref_labels, classes)
        ref_codes = np.asarray([code_of[v] for v in ref_labels[ref_ok]])
        class_mass = np.bincount(ref_codes, minlength=len(classes)).astype(np.float64)
        rare_threshold = np.quantile(class_mass, RARE_QUANTILE)
        rare_codes = set(np.flatnonzero(class_mass <= rare_threshold).tolist())

        emb_ref = emb_train[ref_ok]
        pool = min(CANDIDATE_POOL, len(emb_ref))
        engine = NearestNeighbors(n_neighbors=pool).fit(emb_ref)
        distance, neighbours = engine.kneighbors(emb_test)
        similarity = 1.0 - distance**2 / 2.0

        predictions = _predict(similarity, neighbours, ref_codes, len(classes), class_mass)
        query_ok = np.isin(query_labels, classes)
        truth = np.asarray([code_of[v] for v in query_labels[query_ok]])

        record = {
            "cohort": cohort.name,
            "independent": cohort.independent,
            "fold": fold,
            "n_classes": int(len(classes)),
            "n_query": int(query_ok.sum()),
            "abundance_ratio": float(class_mass.max() / max(1.0, class_mass.min())),
            "mean_adaptive_edges": float(predictions["_adaptive_edges"].mean()),
        }
        for method in METHODS:
            prediction = predictions[method][query_ok]
            per_class = {c: float((prediction[truth == c] == c).mean()) for c in range(len(classes)) if (truth == c).sum() > 0}
            record[f"balanced_accuracy__{method}"] = float(np.mean(list(per_class.values())))
            rare_present = [v for c, v in per_class.items() if c in rare_codes]
            record[f"rare_recall__{method}"] = float(np.mean(rare_present)) if rare_present else np.nan
        rows.append(record)
        print(
            f"[confirm] {cohort.name:34s} fold={fold:12s} classes={len(classes):3d} "
            + " ".join(f"{m.split('_')[0]}={record[f'balanced_accuracy__{m}']:.4f}" for m in METHODS),
            flush=True,
        )
    return rows


def _hierarchical_bootstrap(frame: pd.DataFrame, metric: str, seed: int = SEED):
    """Resample cohorts, then folds within the drawn cohort."""
    cohorts = np.asarray(sorted(frame["cohort"].unique()))
    blocks = {c: frame[frame["cohort"] == c] for c in cohorts}

    def statistic(parts: list[pd.DataFrame]) -> float:
        per_cohort = [
            float((p[f"{metric}__{PRIMARY}"] - p[f"{metric}__{BASELINE}"]).mean()) for p in parts
        ]
        per_cohort = [v for v in per_cohort if np.isfinite(v)]
        return float(np.mean(per_cohort)) if per_cohort else np.nan

    point = statistic([blocks[c] for c in cohorts])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(N_BOOTSTRAP):
        picked = rng.choice(cohorts, size=len(cohorts), replace=True)
        parts = []
        for c in picked:
            block = blocks[c]
            idx = rng.integers(0, len(block), len(block))
            parts.append(block.iloc[idx])
        draws.append(statistic(parts))
    draws = np.asarray([d for d in draws if np.isfinite(d)])
    return point, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--out-dir",
        default=(
            "./runs/"
            "adaptive_budget_confirmation_prefrozen_20260727"
        ),
    )
    args = parser.parse_args(argv)
    root, out_dir = Path(args.root), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    path = out_dir / "CONFIRMATION_METRICS.csv"
    if path.exists():
        frame = pd.read_csv(path)
    else:
        rows: list[dict] = []
        for name, relative, label_col, donor_col, independent in CELLXGENE_COHORTS:
            print(f"[confirm] loading {name} ...", flush=True)
            rows.extend(_run_cohort(_load_cellxgene(root, name, relative, label_col, donor_col, independent)))
        for name, species in GSE229169_COHORTS:
            print(f"[confirm] loading {name} ...", flush=True)
            rows.extend(_run_cohort(_load_gse229169(root, name, species)))
        frame = pd.DataFrame(rows)
        frame.to_csv(path, index=False)

    independent = frame[frame["independent"]].copy()
    per_cohort = independent.groupby("cohort").apply(
        lambda b: pd.Series(
            {
                "n_folds": len(b),
                "n_classes": b["n_classes"].mean(),
                "abundance_ratio": b["abundance_ratio"].mean(),
                "adaptive_edges": b["mean_adaptive_edges"].mean(),
                "ba_fixed_k": b["balanced_accuracy__fixed_k_knn"].mean(),
                "ba_inverse_frequency": b[f"balanced_accuracy__{BASELINE}"].mean(),
                "ba_dogma": b[f"balanced_accuracy__{PRIMARY}"].mean(),
                "ba_delta": (b[f"balanced_accuracy__{PRIMARY}"] - b[f"balanced_accuracy__{BASELINE}"]).mean(),
                "rare_delta": (b[f"rare_recall__{PRIMARY}"] - b[f"rare_recall__{BASELINE}"]).mean(),
            }
        ),
        include_groups=False,
    )
    print(per_cohort.round(4).to_string(), flush=True)

    ba = _hierarchical_bootstrap(independent, "balanced_accuracy")
    rare = _hierarchical_bootstrap(independent.dropna(subset=[f"rare_recall__{PRIMARY}", f"rare_recall__{BASELINE}"]), "rare_recall")
    positive = int((per_cohort["ba_delta"] > 0).sum())
    total = int(len(per_cohort))

    gates = {
        "B1_pooled_balanced_accuracy": bool(ba[1] > 0.0),
        "B2_replicates_in_majority_of_cohorts": bool(positive > total / 2.0),
        "B3_rare_recall_non_inferior": bool(rare[1] > -RARE_NON_INFERIORITY_MARGIN),
    }
    gates["overall"] = bool(all(gates.values()))

    hypothesis_cohort = frame[~frame["independent"]]
    decision = {
        "protocol_id": PROTOCOL_ID,
        "hyperparameters_copied_verbatim_from_experiment_7": {
            "MASS_FRACTION": MASS_FRACTION,
            "TEMPERATURE": TEMPERATURE,
            "FIXED_K": FIXED_K,
            "CANDIDATE_POOL": CANDIDATE_POOL,
            "N_GENES": N_GENES,
            "N_COMPONENTS": N_COMPONENTS,
        },
        "independent_cohorts": list(per_cohort.index),
        "per_cohort": json.loads(per_cohort.to_json(orient="index")),
        "cohorts_with_positive_delta": f"{positive}/{total}",
        "B1_pooled_balanced_accuracy_delta": {"point": ba[0], "ci95": [ba[1], ba[2]]},
        "B3_pooled_rare_recall_delta": {"point": rare[0], "ci95": [rare[1], rare[2]]},
        "hypothesis_generating_cohort_delta": float(
            (
                hypothesis_cohort[f"balanced_accuracy__{PRIMARY}"]
                - hypothesis_cohort[f"balanced_accuracy__{BASELINE}"]
            ).mean()
        )
        if len(hypothesis_cohort)
        else None,
        "gates": gates,
    }
    (out_dir / "DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps({k: decision[k] for k in ("cohorts_with_positive_delta", "B1_pooled_balanced_accuracy_delta", "B3_pooled_rare_recall_delta", "hypothesis_generating_cohort_delta", "gates")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
