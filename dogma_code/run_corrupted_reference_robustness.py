"""Does contamination-aware reliability protect annotation transfer from a bad reference?

Four previous attempts to show an DOGMA contribution failed, and they share a premise that
was never checked: **on clean data, calibration is useless by construction.**  If every
reference donor is equally trustworthy, an unweighted baseline is already optimal and any
weighting can only add variance.  That explains every prior failure and yields a
falsifiable prediction: reliability calibration can only pay when evidence sources differ
in quality.

This experiment creates exactly that condition.  Public reference atlases contain
misannotated cells, and the errors cluster by sample or batch rather than being spread
uniformly.  So a fixed, hash-chosen subset of reference donors has its labels corrupted at
a controlled rate, and the question is whether DOGMA-style per-donor reliability - fitted
from cross-donor agreement, never from query labels and never from knowledge of which
donor was corrupted - degrades more gracefully than the alternatives.

The scenario is a real one: annotating a new sample against a public reference atlas whose
quality you cannot audit.

Gates (literals below, written before any accuracy was computed):

``R1`` no harm when the reference is clean: at corruption 0 the DOGMA weighting is
    non-inferior to pooled kNN within a 0.01 margin.
``R2`` protection when it is dirty: at full corruption DOGMA beats pooled kNN.
``R3`` it must also beat a standard robust heuristic, trimmed donor voting, at full
    corruption. Without R3 the result would only say "some robustness helps", not that
    calibrated reliability helps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

# NearestNeighbors fans out across every core; on a many-core host that exhausts
# OpenBLAS's thread-region pool and terminates the process mid-run.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "8")

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from run_post_transcriptional_surface_program import SEED, _log1p_cp10k

PROTOCOL_ID = "corrupted_reference_robustness_v1"

N_GENES = 2000
N_COMPONENTS = 50
K_NEIGHBOURS = 15
CORRUPTION_RATES = (0.0, 0.25, 0.5, 0.75, 1.0)
N_CORRUPTED_DONORS = 2
NON_INFERIORITY_MARGIN = 0.01
CONTAMINATION_KAPPA = 50.0
N_BOOTSTRAP = 4000

METHODS = ("pooled_knn", "equal_donor_vote", "trimmed_donor_vote", "dogma_reliability_weighted")
PRIMARY = "dogma_reliability_weighted"


def _majority(codes: np.ndarray, n_classes: int) -> np.ndarray:
    """Row-wise majority over integer label codes, without a Python loop per cell."""
    n, k = codes.shape
    counts = np.zeros((n, n_classes), dtype=np.int32)
    np.add.at(counts, (np.repeat(np.arange(n), k), codes.ravel()), 1)
    return counts.argmax(axis=1)


def _frozen_corrupted_donors(donors: np.ndarray, fold: str) -> list[str]:
    """Pick which donors are dirty by content hash, before any accuracy is seen."""
    ordered = sorted(set(donors.tolist()))
    scored = sorted(
        ordered,
        key=lambda d: hashlib.sha256(f"{PROTOCOL_ID}|{fold}|{d}".encode("utf-8")).hexdigest(),
    )
    return scored[:N_CORRUPTED_DONORS]


def _corrupt_labels(
    labels: np.ndarray, donors: np.ndarray, dirty: list[str], rate: float, fold: str
) -> np.ndarray:
    out = labels.copy()
    classes = np.asarray(sorted(set(labels.tolist())))
    for donor in dirty:
        index = np.flatnonzero(donors == donor)
        if index.size == 0 or rate <= 0.0:
            continue
        seed = int.from_bytes(
            hashlib.sha256(f"{PROTOCOL_ID}|{fold}|{donor}|{rate}".encode("utf-8")).digest()[:8],
            "little",
        )
        rng = np.random.default_rng(seed)
        chosen = rng.choice(index, size=int(round(rate * index.size)), replace=False)
        out[chosen] = rng.choice(classes, size=len(chosen))
    return out


def _donor_votes(
    embedding_ref: np.ndarray,
    donors_ref: np.ndarray,
    labels_ref: np.ndarray,
    embedding_query: np.ndarray,
    classes: np.ndarray,
) -> dict[str, np.ndarray]:
    """Per-donor class-probability vote for every query cell."""
    votes = {}
    class_position = {c: i for i, c in enumerate(classes)}
    for donor in sorted(set(donors_ref.tolist())):
        index = np.flatnonzero(donors_ref == donor)
        if index.size < K_NEIGHBOURS:
            continue
        engine = NearestNeighbors(n_neighbors=K_NEIGHBOURS).fit(embedding_ref[index])
        _, neighbours = engine.kneighbors(embedding_query)
        counts = np.zeros((len(embedding_query), len(classes)), dtype=np.float32)
        neighbour_labels = labels_ref[index][neighbours]
        for c, position in class_position.items():
            counts[:, position] = (neighbour_labels == c).sum(axis=1)
        votes[donor] = counts / K_NEIGHBOURS
    return votes


def _reference_only_reliability(
    embedding_ref: np.ndarray,
    donors_ref: np.ndarray,
    labels_ref: np.ndarray,
    classes: np.ndarray,
) -> dict[str, float]:
    """Contamination-aware reliability from cross-donor agreement.

    For donor d, its own cells are re-annotated by the *other* donors and compared with
    the labels d claims.  A donor whose labels were corrupted disagrees with the
    consensus.  Nothing here uses query data, query labels, or knowledge of which donor
    was actually corrupted.
    """
    reliabilities = {}
    chance = 1.0 / len(classes)
    for donor in sorted(set(donors_ref.tolist())):
        own = np.flatnonzero(donors_ref == donor)
        others = np.flatnonzero(donors_ref != donor)
        if own.size == 0 or others.size < K_NEIGHBOURS:
            reliabilities[donor] = 0.0
            continue
        engine = NearestNeighbors(n_neighbors=K_NEIGHBOURS).fit(embedding_ref[others])
        _, neighbours = engine.kneighbors(embedding_ref[own])
        position = {c: i for i, c in enumerate(classes)}
        codes = np.asarray([position[v] for v in labels_ref[others]])[neighbours]
        consensus = classes[_majority(codes, len(classes))]
        agreement = float((consensus == labels_ref[own]).mean())
        raw = max(0.0, (agreement - chance) / (1.0 - chance))
        n = float(own.size)
        reliabilities[donor] = (n * raw) / (n + CONTAMINATION_KAPPA)
    return reliabilities


def _predict(votes: dict[str, np.ndarray], classes: np.ndarray, weights: dict[str, float]):
    total = np.zeros_like(next(iter(votes.values())))
    denominator = 0.0
    for donor, block in votes.items():
        w = weights.get(donor, 0.0)
        total += w * block
        denominator += w
    if denominator <= 0.0:
        total = sum(votes.values()) / max(1, len(votes))
    return classes[total.argmax(axis=1)]


def _trimmed_vote(votes: dict[str, np.ndarray], classes: np.ndarray):
    """Standard robust heuristic: drop the donors that disagree most with the consensus."""
    donors = sorted(votes)
    stacked = np.stack([votes[d] for d in donors])
    consensus = stacked.mean(axis=0)
    distance = {d: float(np.mean(np.abs(votes[d] - consensus))) for d in donors}
    keep = sorted(donors, key=lambda d: distance[d])[: max(1, len(donors) - N_CORRUPTED_DONORS)]
    return _predict({d: votes[d] for d in keep}, classes, {d: 1.0 for d in keep})


def _run(root: Path, out_dir: Path) -> pd.DataFrame:
    import anndata as ad

    handle = ad.read_h5ad(root / "data/datasets/graph3/Mouse_thymus.h5ad")
    counts = handle.raw.X if handle.raw is not None else handle.X
    from scipy import sparse

    counts = sparse.csr_matrix(counts).astype(np.float32)
    labels_all = handle.obs["annotations_clean"].astype(str).to_numpy()
    donors_all = handle.obs["donor_id"].astype(str).to_numpy()
    genotypes_all = handle.obs["genotype"].astype(str).to_numpy()
    keep = labels_all != "nan"
    counts, labels_all, donors_all, genotypes_all = (
        counts[keep],
        labels_all[keep],
        donors_all[keep],
        genotypes_all[keep],
    )
    classes = np.asarray(sorted(set(labels_all.tolist())))
    print(f"[corrupt] cells={counts.shape[0]} classes={list(classes)}", flush=True)

    normalized, _ = _log1p_cp10k(counts)
    rows = []
    for fold in sorted(set(genotypes_all.tolist())):
        train = np.flatnonzero(genotypes_all != fold)
        test = np.flatnonzero(genotypes_all == fold)
        if len(test) < 100:
            continue
        train_matrix = normalized[train].tocsr()
        variance = np.asarray(train_matrix.power(2).mean(axis=0)).ravel() - np.asarray(
            train_matrix.mean(axis=0)
        ).ravel() ** 2
        chosen = np.argsort(-variance)[:N_GENES]
        dense_train = train_matrix[:, chosen].toarray()
        dense_test = normalized[test].tocsr()[:, chosen].toarray()
        mean, scale = dense_train.mean(axis=0), dense_train.std(axis=0)
        scale[scale < 1e-8] = 1e-8
        pca = PCA(n_components=N_COMPONENTS, svd_solver="randomized", random_state=SEED)
        emb_train = pca.fit_transform((dense_train - mean) / scale).astype(np.float32)
        emb_test = pca.transform((dense_test - mean) / scale).astype(np.float32)

        donors_train, labels_train = donors_all[train], labels_all[train]
        dirty = _frozen_corrupted_donors(donors_train, fold)
        y_test = labels_all[test]

        for rate in CORRUPTION_RATES:
            corrupted = _corrupt_labels(labels_train, donors_train, dirty, rate, fold)
            votes = _donor_votes(emb_train, donors_train, corrupted, emb_test, classes)
            if len(votes) < 3:
                continue
            reliability = _reference_only_reliability(emb_train, donors_train, corrupted, classes)

            engine = NearestNeighbors(n_neighbors=K_NEIGHBOURS).fit(emb_train)
            _, neighbours = engine.kneighbors(emb_test)
            position = {c: i for i, c in enumerate(classes)}
            pooled_codes = np.asarray([position[v] for v in corrupted])[neighbours]
            pooled = classes[_majority(pooled_codes, len(classes))]

            predictions = {
                "pooled_knn": pooled,
                "equal_donor_vote": _predict(votes, classes, {d: 1.0 for d in votes}),
                "trimmed_donor_vote": _trimmed_vote(votes, classes),
                "dogma_reliability_weighted": _predict(
                    votes,
                    classes,
                    {d: reliability.get(d, 0.0) / (1.0 - reliability.get(d, 0.0) + 1e-3) for d in votes},
                ),
            }
            record = {
                "fold": fold,
                "corruption_rate": rate,
                "n_test": int(len(test)),
                "n_reference_donors": int(len(votes)),
                "dirty_donors": ";".join(dirty),
                "mean_reliability_dirty": float(
                    np.mean([reliability.get(d, np.nan) for d in dirty if d in reliability])
                ),
                "mean_reliability_clean": float(
                    np.mean([r for d, r in reliability.items() if d not in dirty])
                ),
            }
            for method, prediction in predictions.items():
                record[f"accuracy__{method}"] = float((prediction == y_test).mean())
            rows.append(record)
            print(
                f"[corrupt] fold={fold} rate={rate:.2f} "
                + " ".join(f"{m}={record[f'accuracy__{m}']:.4f}" for m in METHODS),
                flush=True,
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "ROBUSTNESS_METRICS.csv", index=False)
    return frame


def _fold_contrast(frame: pd.DataFrame, better: str, worse: str, seed: int = SEED):
    folds = np.asarray(sorted(frame["fold"].unique()))
    blocks = {f: frame[frame["fold"] == f] for f in folds}

    def statistic(block: pd.DataFrame) -> float:
        per_fold = block.groupby("fold")[[f"accuracy__{better}", f"accuracy__{worse}"]].mean()
        return float((per_fold[f"accuracy__{better}"] - per_fold[f"accuracy__{worse}"]).mean())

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
            "corrupted_reference_robustness_prefrozen_20260727"
        ),
    )
    args = parser.parse_args(argv)
    root, out_dir = Path(args.root), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    path = out_dir / "ROBUSTNESS_METRICS.csv"
    frame = pd.read_csv(path) if path.exists() else _run(root, out_dir)

    clean = frame[frame["corruption_rate"] == 0.0]
    dirty = frame[frame["corruption_rate"] == 1.0]

    r1 = _fold_contrast(clean, PRIMARY, "pooled_knn")
    r2 = _fold_contrast(dirty, PRIMARY, "pooled_knn")
    r3 = _fold_contrast(dirty, PRIMARY, "trimmed_donor_vote")
    r4 = _fold_contrast(dirty, PRIMARY, "equal_donor_vote")

    gates = {
        "R1_no_harm_on_clean_reference": bool(r1[1] > -NON_INFERIORITY_MARGIN),
        "R2_protects_against_pooled_knn": bool(r2[1] > 0.0),
        "R3_beats_trimmed_robust_baseline": bool(r3[1] > 0.0),
    }
    gates["overall"] = bool(all(gates.values()))

    curve = frame.groupby("corruption_rate")[[f"accuracy__{m}" for m in METHODS]].mean()
    decision = {
        "protocol_id": PROTOCOL_ID,
        "accuracy_by_corruption_rate": json.loads(curve.to_json(orient="index")),
        "mean_reliability_dirty_vs_clean": json.loads(
            frame.groupby("corruption_rate")[
                ["mean_reliability_dirty", "mean_reliability_clean"]
            ].mean().to_json(orient="index")
        ),
        "R1_clean_dogma_minus_pooled": {"point": r1[0], "ci95": [r1[1], r1[2]]},
        "R2_dirty_dogma_minus_pooled": {"point": r2[0], "ci95": [r2[1], r2[2]]},
        "R3_dirty_dogma_minus_trimmed": {"point": r3[0], "ci95": [r3[1], r3[2]]},
        "dirty_dogma_minus_equal_donor": {"point": r4[0], "ci95": [r4[1], r4[2]]},
        "gates": gates,
    }
    (out_dir / "DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
