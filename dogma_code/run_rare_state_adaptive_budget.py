"""Path C: does an adaptive posterior-mass budget recover rare cell states?

Every earlier Graph3 comparison forced an identical per-source edge quota, and then
reported that DOGMA's edges were byte-identical to a matched joint-PCA kNN (Jaccard 1.0).
That was an artefact of the design: under a fixed top-k quota, *any* method that ranks the
same similarities produces the same edges, so DOGMA's distinctive behaviour - pruning by
posterior mass rather than by a global top-k, and separating mass flux from transition
probability - was removed by construction before it could act.

This experiment lets the budget be adaptive, in the setting where a fixed top-k is exactly
the wrong thing: **rare cell state retrieval**.  A rare state is surrounded in expression
space by abundant neighbours, so a fixed-k majority vote is biased against it.

Biological application: recovering rare thymocyte states from a reference atlas in which
they are underrepresented - the regression-to-the-abundant failure that makes automated
annotation miss exactly the populations an immunologist cares about.

Rarity is *imposed* rather than merely observed: for each target state the reference is
subsampled so that state occupies a controlled fraction, which gives an exact ground truth
and a sweep instead of a single point.

The decisive comparison is not against a naive kNN - beating that on rare classes is
trivial - but against an inverse-frequency-weighted kNN, which corrects abundance bias
directly.  Only a win there shows the *adaptive budget* adds something beyond abundance
correction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "8")

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from run_post_transcriptional_surface_program import SEED, _log1p_cp10k

PROTOCOL_ID = "rare_state_adaptive_budget_v1"

N_GENES = 2000
N_COMPONENTS = 50
FIXED_K = 15
CANDIDATE_POOL = 200  # candidates the adaptive budget may draw from
RARITY_LEVELS = (0.01, 0.02, 0.05)
MASS_FRACTION = 0.5  # keep neighbours until this share of posterior mass is covered
TEMPERATURE = 0.05
N_BOOTSTRAP = 4000

METHODS = ("fixed_k_knn", "inverse_frequency_knn", "dogma_adaptive_mass")
PRIMARY = "dogma_adaptive_mass"


def _subsample_to_rarity(
    labels: np.ndarray, target: str, rarity: float, fold: str
) -> np.ndarray:
    """Keep every non-target cell and thin the target state to the requested share."""
    other = np.flatnonzero(labels != target)
    target_index = np.flatnonzero(labels == target)
    if target_index.size == 0:
        return np.arange(len(labels))
    wanted = int(round(rarity * other.size / max(1e-9, 1.0 - rarity)))
    wanted = max(5, min(wanted, target_index.size))
    seed = int.from_bytes(
        hashlib.sha256(f"{PROTOCOL_ID}|{fold}|{target}|{rarity}".encode("utf-8")).digest()[:8],
        "little",
    )
    rng = np.random.default_rng(seed)
    chosen = rng.choice(target_index, size=wanted, replace=False)
    return np.sort(np.concatenate([other, chosen]))


def _predict(
    similarity: np.ndarray,
    neighbours: np.ndarray,
    ref_codes: np.ndarray,
    n_classes: int,
    class_mass: np.ndarray,
) -> dict[str, np.ndarray]:
    """All three methods read the same candidate list; only the budget and weights differ."""
    n = similarity.shape[0]
    rows = np.repeat(np.arange(n), FIXED_K)
    top_codes = ref_codes[neighbours[:, :FIXED_K]]

    fixed = np.zeros((n, n_classes), dtype=np.float64)
    np.add.at(fixed, (rows, top_codes.ravel()), 1.0)

    inverse = fixed / np.maximum(class_mass, 1.0)[None, :]

    # DOGMA: soft evidence weights, an adaptive number of edges per source chosen by
    # cumulative posterior mass, and division by class mass so that the score is a
    # transition probability rather than a mass flux dominated by abundance.
    weights = np.exp(similarity / TEMPERATURE)
    weights /= weights.sum(axis=1, keepdims=True)
    cumulative = np.cumsum(weights, axis=1)
    keep = cumulative <= MASS_FRACTION
    keep[:, 0] = True  # always keep the closest edge
    kept = weights * keep
    adaptive = np.zeros((n, n_classes), dtype=np.float64)
    codes_all = ref_codes[neighbours]
    np.add.at(
        adaptive,
        (np.repeat(np.arange(n), neighbours.shape[1]), codes_all.ravel()),
        kept.ravel(),
    )
    adaptive = adaptive / np.maximum(class_mass, 1.0)[None, :]

    return {
        "fixed_k_knn": fixed.argmax(axis=1),
        "inverse_frequency_knn": inverse.argmax(axis=1),
        "dogma_adaptive_mass": adaptive.argmax(axis=1),
        "_adaptive_edges": keep.sum(axis=1),
    }


def _run(root: Path, out_dir: Path) -> pd.DataFrame:
    import anndata as ad

    handle = ad.read_h5ad(root / "data/datasets/graph3/Mouse_thymus.h5ad")
    counts = sparse.csr_matrix(handle.raw.X if handle.raw is not None else handle.X).astype(np.float32)
    labels_all = handle.obs["annotations_clean"].astype(str).to_numpy()
    genotypes = handle.obs["genotype"].astype(str).to_numpy()
    keep = labels_all != "nan"
    counts, labels_all, genotypes = counts[keep], labels_all[keep], genotypes[keep]
    classes = np.asarray(sorted(set(labels_all.tolist())))
    code_of = {c: i for i, c in enumerate(classes)}
    print(f"[rare] cells={counts.shape[0]} classes={len(classes)}", flush=True)

    normalized, _ = _log1p_cp10k(counts)
    rows = []
    for fold in sorted(set(genotypes.tolist())):
        train_all = np.flatnonzero(genotypes != fold)
        test = np.flatnonzero(genotypes == fold)
        if len(test) < 100:
            continue
        train_matrix = normalized[train_all].tocsr()
        variance = np.asarray(train_matrix.power(2).mean(axis=0)).ravel() - np.asarray(
            train_matrix.mean(axis=0)
        ).ravel() ** 2
        chosen_genes = np.argsort(-variance)[:N_GENES]
        dense_train = train_matrix[:, chosen_genes].toarray()
        dense_test = normalized[test].tocsr()[:, chosen_genes].toarray()
        mean, scale = dense_train.mean(axis=0), dense_train.std(axis=0)
        scale[scale < 1e-8] = 1e-8
        pca = PCA(n_components=N_COMPONENTS, svd_solver="randomized", random_state=SEED)
        emb_train_all = pca.fit_transform((dense_train - mean) / scale).astype(np.float32)
        emb_test = pca.transform((dense_test - mean) / scale).astype(np.float32)
        emb_train_all /= np.maximum(np.linalg.norm(emb_train_all, axis=1, keepdims=True), 1e-8)
        emb_test /= np.maximum(np.linalg.norm(emb_test, axis=1, keepdims=True), 1e-8)
        y_test = labels_all[test]

        for target in classes:
            if (y_test == target).sum() < 30:
                continue
            for rarity in RARITY_LEVELS:
                local = _subsample_to_rarity(labels_all[train_all], target, rarity, fold)
                ref_labels = labels_all[train_all][local]
                ref_codes = np.asarray([code_of[v] for v in ref_labels])
                class_mass = np.bincount(ref_codes, minlength=len(classes)).astype(np.float64)
                emb_ref = emb_train_all[local]

                pool = min(CANDIDATE_POOL, len(emb_ref))
                engine = NearestNeighbors(n_neighbors=pool).fit(emb_ref)
                distance, neighbours = engine.kneighbors(emb_test)
                similarity = 1.0 - distance**2 / 2.0  # unit vectors -> cosine

                predictions = _predict(similarity, neighbours, ref_codes, len(classes), class_mass)
                truth = np.asarray([code_of[v] for v in y_test])
                is_target = truth == code_of[target]
                record = {
                    "fold": fold,
                    "target_state": target,
                    "rarity": rarity,
                    "reference_target_cells": int((ref_labels == target).sum()),
                    "reference_cells": int(len(ref_labels)),
                    "query_target_cells": int(is_target.sum()),
                    "mean_adaptive_edges": float(predictions["_adaptive_edges"].mean()),
                }
                for method in METHODS:
                    prediction = predictions[method]
                    record[f"rare_recall__{method}"] = float((prediction[is_target] == code_of[target]).mean())
                    per_class = [
                        float((prediction[truth == c] == c).mean())
                        for c in range(len(classes))
                        if (truth == c).sum() > 0
                    ]
                    record[f"balanced_accuracy__{method}"] = float(np.mean(per_class))
                rows.append(record)
            print(
                f"[rare] fold={fold} target={target:16s} "
                + " ".join(
                    f"{m.split('_')[0]}={np.mean([r[f'rare_recall__{m}'] for r in rows if r['fold']==fold and r['target_state']==target]):.3f}"
                    for m in METHODS
                ),
                flush=True,
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "RARE_STATE_METRICS.csv", index=False)
    return frame


def _fold_contrast(frame: pd.DataFrame, better: str, worse: str, metric: str, seed: int = SEED):
    folds = np.asarray(sorted(frame["fold"].unique()))
    blocks = {f: frame[frame["fold"] == f] for f in folds}

    def statistic(block: pd.DataFrame) -> float:
        per_fold = block.groupby("fold")[[f"{metric}__{better}", f"{metric}__{worse}"]].mean()
        return float((per_fold[f"{metric}__{better}"] - per_fold[f"{metric}__{worse}"]).mean())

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
            "rare_state_adaptive_budget_prefrozen_20260727"
        ),
    )
    args = parser.parse_args(argv)
    root, out_dir = Path(args.root), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    path = out_dir / "RARE_STATE_METRICS.csv"
    frame = pd.read_csv(path) if path.exists() else _run(root, out_dir)

    curve = frame.groupby("rarity")[
        [f"rare_recall__{m}" for m in METHODS] + [f"balanced_accuracy__{m}" for m in METHODS]
    ].mean()
    print(curve.round(4).to_string(), flush=True)

    c1 = _fold_contrast(frame, PRIMARY, "fixed_k_knn", "rare_recall")
    c2 = _fold_contrast(frame, PRIMARY, "inverse_frequency_knn", "rare_recall")
    c3 = _fold_contrast(frame, PRIMARY, "fixed_k_knn", "balanced_accuracy")
    c4 = _fold_contrast(frame, PRIMARY, "inverse_frequency_knn", "balanced_accuracy")

    gates = {
        "C1_beats_fixed_k_on_rare_recall": bool(c1[1] > 0.0),
        "C2_beats_inverse_frequency_on_rare_recall": bool(c2[1] > 0.0),
        "C3_no_harm_on_balanced_accuracy": bool(c3[1] > -0.02),
    }
    gates["overall"] = bool(all(gates.values()))

    decision = {
        "protocol_id": PROTOCOL_ID,
        "recall_and_balanced_accuracy_by_rarity": json.loads(curve.to_json(orient="index")),
        "mean_adaptive_edges": float(frame["mean_adaptive_edges"].mean()),
        "C1_rare_recall_vs_fixed_k": {"point": c1[0], "ci95": [c1[1], c1[2]]},
        "C2_rare_recall_vs_inverse_frequency": {"point": c2[0], "ci95": [c2[1], c2[2]]},
        "C3_balanced_accuracy_vs_fixed_k": {"point": c3[0], "ci95": [c3[1], c3[2]]},
        "balanced_accuracy_vs_inverse_frequency": {"point": c4[0], "ci95": [c4[1], c4[2]]},
        "gates": gates,
    }
    (out_dir / "DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
