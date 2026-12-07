"""Does the adaptive budget help on an endpoint the RNA cannot generate?

Experiment 8 confirmed the adaptive posterior-mass budget, but on cell-type label
recovery - labels derived from the very RNA matrix used to predict them.  By the
project's own criteria that is training-label recovery, not a biological endpoint, so the
confirmation supports a component-level methods claim and nothing more.

This experiment moves the same frozen rule onto an endpoint that is **physically
independent of the predictor**: antibody-derived tag counts from a separate oligo library.

The deployment scenario is ordinary and real: a CITE-seq reference carries RNA and
measured surface protein; a new sample is RNA-only; the surface protein must be imputed.
Neighbours are found with RNA, the prediction is the neighbours' *measured* protein, and
the score is against the query's own *measured* protein.

Two properties make the attribution cleaner than in experiment 8:

* regression has no class-abundance correction, so the 84.6 percent of experiment 8's gain
  that belonged to abundance correction simply does not exist here.  Any difference is
  attributable to the budget itself.
* the mechanism makes a directional prediction: an adaptive neighbourhood should help most
  where the reference is locally sparse.  That is gated, so a uniform improvement - which
  would indicate something other than the claimed mechanism - does not count as support.

Every hyperparameter is copied verbatim from experiments 7 and 8.  Nothing is retuned.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "8")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors

from run_post_transcriptional_surface_program import (
    SEED,
    _canonical_protein,
    _clr,
    _load_human,
    _load_mouse,
    _log1p_cp10k,
)
from run_rare_state_adaptive_budget import (
    CANDIDATE_POOL,
    FIXED_K,
    MASS_FRACTION,
    N_COMPONENTS,
    N_GENES,
    TEMPERATURE,
)

PROTOCOL_ID = "adaptive_budget_protein_endpoint_v1"

MIN_PROTEIN_DETECTION = 0.05
RIDGE_ALPHA = 10.0
SPARSE_QUANTILE = 0.25  # bottom quartile of local reference density
N_BOOTSTRAP = 4000

METHODS = ("fixed_k_knn", "distance_weighted_knn", "pca_ridge", "dogma_adaptive_mass")
PRIMARY = "dogma_adaptive_mass"
NEIGHBOUR_BASELINE = "distance_weighted_knn"

# The human cohort has never been used to generate any adaptive-budget hypothesis.
# The mouse cohort supplied the original rare-state hypothesis on a *different* endpoint,
# so it is reported as a secondary, previously-viewed cohort and excluded from E1-E3.
PRIMARY_COHORT = "human_thymus"


def _predict_protein(
    similarity: np.ndarray, neighbours: np.ndarray, reference_adt: np.ndarray
) -> dict[str, np.ndarray]:
    """All rules read the same candidate list; only the budget and the weights differ."""
    n = similarity.shape[0]

    top_sim = similarity[:, :FIXED_K]
    top_idx = neighbours[:, :FIXED_K]
    fixed = reference_adt[top_idx].mean(axis=1)

    w = np.exp(top_sim / TEMPERATURE)
    w /= w.sum(axis=1, keepdims=True)
    weighted = np.einsum("nk,nkp->np", w, reference_adt[top_idx])

    # adaptive: soft evidence over the whole candidate pool, truncated where the
    # cumulative posterior mass reaches the frozen fraction
    full = np.exp(similarity / TEMPERATURE)
    full /= full.sum(axis=1, keepdims=True)
    cumulative = np.cumsum(full, axis=1)
    keep = cumulative <= MASS_FRACTION
    keep[:, 0] = True
    kept = full * keep
    kept /= kept.sum(axis=1, keepdims=True)
    adaptive = np.einsum("nk,nkp->np", kept, reference_adt[neighbours])

    return {
        "fixed_k_knn": fixed,
        "distance_weighted_knn": weighted,
        "dogma_adaptive_mass": adaptive,
        "_edges": keep.sum(axis=1),
    }


def _run_cohort(cohort, name: str) -> list[dict]:
    adt = _clr(cohort.adt)
    detection = (cohort.adt > 0).mean(axis=0)
    proteins = np.flatnonzero(detection >= MIN_PROTEIN_DETECTION)
    adt = adt[:, proteins]
    print(f"[protein] {name}: cells={cohort.rna.shape[0]} proteins={len(proteins)}", flush=True)

    normalized, _ = _log1p_cp10k(cohort.rna)
    rows = []
    for fold in sorted(set(cohort.units.tolist())):
        train = np.flatnonzero(cohort.units != fold)
        test = np.flatnonzero(cohort.units == fold)
        if len(test) < 100 or len(set(cohort.units[train].tolist())) < 2:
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
        ridge_train, ridge_test = emb_train.copy(), emb_test.copy()
        emb_train /= np.maximum(np.linalg.norm(emb_train, axis=1, keepdims=True), 1e-8)
        emb_test /= np.maximum(np.linalg.norm(emb_test, axis=1, keepdims=True), 1e-8)

        pool = min(CANDIDATE_POOL, len(emb_train))
        engine = NearestNeighbors(n_neighbors=pool).fit(emb_train)
        distance, neighbours = engine.kneighbors(emb_test)
        similarity = 1.0 - distance**2 / 2.0

        predictions = _predict_protein(similarity, neighbours, adt[train])
        predictions["pca_ridge"] = Ridge(alpha=RIDGE_ALPHA).fit(ridge_train, adt[train]).predict(ridge_test)

        # local reference density: distance to the k-th neighbour. Larger = sparser.
        sparsity = distance[:, FIXED_K - 1]
        sparse_cut = np.quantile(sparsity, 1.0 - SPARSE_QUANTILE)
        dense_cut = np.quantile(sparsity, SPARSE_QUANTILE)
        strata = {
            "all": np.ones(len(test), dtype=bool),
            "sparse": sparsity >= sparse_cut,
            "dense": sparsity <= dense_cut,
        }

        truth = adt[test]
        record = {
            "cohort": name,
            "fold": fold,
            "n_query": int(len(test)),
            "n_proteins": int(len(proteins)),
            "mean_adaptive_edges": float(predictions["_edges"].mean()),
        }
        for stratum, mask in strata.items():
            if mask.sum() < 50:
                continue
            for method in METHODS:
                values = []
                for p in range(truth.shape[1]):
                    y = truth[mask, p]
                    if np.std(y) < 1e-8:
                        continue
                    r = spearmanr(predictions[method][mask, p], y).statistic
                    if np.isfinite(r):
                        values.append(r)
                record[f"{stratum}__rho__{method}"] = float(np.mean(values)) if values else np.nan
                record[f"{stratum}__mae__{method}"] = float(
                    np.mean(np.abs(predictions[method][mask] - truth[mask]))
                )
        rows.append(record)
        print(
            f"[protein] {name} fold={fold:12s} edges={record['mean_adaptive_edges']:.1f} "
            + " ".join(f"{m.split('_')[0]}={record.get(f'all__rho__{m}', float('nan')):.4f}" for m in METHODS),
            flush=True,
        )
    return rows


def _fold_contrast(frame: pd.DataFrame, better: str, worse: str, column: str, seed: int = SEED):
    columns = [f"{column}__{better}", f"{column}__{worse}"]
    frame = frame.dropna(subset=columns)
    folds = np.asarray(sorted(frame["fold"].unique()))
    blocks = {f: frame[frame["fold"] == f] for f in folds}

    def statistic(block: pd.DataFrame) -> float:
        per_fold = block.groupby("fold")[columns].mean()
        return float((per_fold[columns[0]] - per_fold[columns[1]]).mean())

    point = statistic(frame)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(N_BOOTSTRAP):
        picked = rng.choice(folds, size=len(folds), replace=True)
        draws.append(statistic(pd.concat([blocks[f] for f in picked], ignore_index=True)))
    draws = np.asarray([d for d in draws if np.isfinite(d)])
    return point, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--out-dir",
        default=(
            "./runs/"
            "adaptive_budget_protein_endpoint_prefrozen_20260727"
        ),
    )
    args = parser.parse_args(argv)
    root, out_dir = Path(args.root), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    path = out_dir / "PROTEIN_ENDPOINT_METRICS.csv"
    if path.exists():
        frame = pd.read_csv(path)
    else:
        mouse_map = pd.read_csv(
            root / "biology_benchmarks/resources/mouse_thymus_adt_gene_map.tsv", sep="\t"
        )
        cognate = {_canonical_protein(r.protein): str(r.gene) for r in mouse_map.itertuples()}
        rows: list[dict] = []
        rows.extend(_run_cohort(_load_human(root, cognate), "human_thymus"))
        rows.extend(_run_cohort(_load_mouse(root), "mouse_thymus_previously_viewed"))
        frame = pd.DataFrame(rows)
        frame.to_csv(path, index=False)

    primary = frame[frame["cohort"] == PRIMARY_COHORT]
    secondary = frame[frame["cohort"] != PRIMARY_COHORT]

    summary = frame.groupby("cohort")[
        [f"all__rho__{m}" for m in METHODS] + ["mean_adaptive_edges"]
    ].mean()
    print(summary.round(4).to_string(), flush=True)

    e1 = _fold_contrast(primary, PRIMARY, NEIGHBOUR_BASELINE, "all__rho")
    e2 = _fold_contrast(primary, PRIMARY, "fixed_k_knn", "all__rho")
    ridge = _fold_contrast(primary, PRIMARY, "pca_ridge", "all__rho")
    sparse = _fold_contrast(primary, PRIMARY, NEIGHBOUR_BASELINE, "sparse__rho")
    dense = _fold_contrast(primary, PRIMARY, NEIGHBOUR_BASELINE, "dense__rho")
    replication = _fold_contrast(secondary, PRIMARY, NEIGHBOUR_BASELINE, "all__rho")

    gates = {
        "E1_beats_distance_weighted_knn": bool(e1[1] > 0.0),
        "E2_beats_fixed_k_knn": bool(e2[1] > 0.0),
        "E3_mechanism_gain_concentrates_where_reference_is_sparse": bool(sparse[0] > dense[0]),
        "E4_sign_replicates_in_previously_viewed_cohort": bool(replication[0] > 0.0),
    }
    gates["overall"] = bool(all(gates.values()))

    decision = {
        "protocol_id": PROTOCOL_ID,
        "endpoint": "CLR antibody-derived tag counts from a physically separate oligo library",
        "hyperparameters_copied_verbatim": {
            "MASS_FRACTION": MASS_FRACTION,
            "TEMPERATURE": TEMPERATURE,
            "FIXED_K": FIXED_K,
            "CANDIDATE_POOL": CANDIDATE_POOL,
            "N_GENES": N_GENES,
            "N_COMPONENTS": N_COMPONENTS,
        },
        "primary_cohort": PRIMARY_COHORT,
        "cohort_summary": json.loads(summary.to_json(orient="index")),
        "E1_vs_distance_weighted": {"point": e1[0], "ci95": [e1[1], e1[2]]},
        "E2_vs_fixed_k": {"point": e2[0], "ci95": [e2[1], e2[2]]},
        "vs_pca_ridge": {"point": ridge[0], "ci95": [ridge[1], ridge[2]]},
        "E3_sparse_stratum_delta": {"point": sparse[0], "ci95": [sparse[1], sparse[2]]},
        "E3_dense_stratum_delta": {"point": dense[0], "ci95": [dense[1], dense[2]]},
        "E4_previously_viewed_cohort_delta": {"point": replication[0], "ci95": [replication[1], replication[2]]},
        "gates": gates,
    }
    (out_dir / "DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps({k: decision[k] for k in ("E1_vs_distance_weighted", "E2_vs_fixed_k", "vs_pca_ridge", "E3_sparse_stratum_delta", "E3_dense_stratum_delta", "E4_previously_viewed_cohort_delta", "gates")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
