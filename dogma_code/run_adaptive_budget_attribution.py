"""Post-hoc attribution: is the adaptive budget's gain just "average more neighbours"?

The protein-endpoint experiment showed the adaptive budget beating both kNN baselines,
but its mechanism gate failed: the gain was *larger* where the reference is dense
(+0.0252) than where it is sparse (+0.0188), which is the opposite of what an adaptive
neighbourhood is supposed to do.

The adaptive rule keeps ~60 neighbours on average instead of 15.  If simply averaging
over more neighbours reproduces the gain, then the "adaptive" part contributes nothing and
the correct description is a larger fixed k.

This script is explicitly post-hoc and is reported as such.  It sweeps a distance-weighted
kNN over a fixed-k ladder and asks whether any fixed k matches the adaptive rule.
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
from sklearn.neighbors import NearestNeighbors

from run_adaptive_budget_protein_endpoint import MIN_PROTEIN_DETECTION
from run_post_transcriptional_surface_program import (
    SEED,
    _canonical_protein,
    _clr,
    _load_human,
    _log1p_cp10k,
)
from run_rare_state_adaptive_budget import (
    CANDIDATE_POOL,
    MASS_FRACTION,
    N_COMPONENTS,
    N_GENES,
    TEMPERATURE,
)

K_LADDER = (15, 30, 60, 100, 200)
N_BOOTSTRAP = 4000


def _run(root: Path) -> pd.DataFrame:
    mouse_map = pd.read_csv(
        root / "biology_benchmarks/resources/mouse_thymus_adt_gene_map.tsv", sep="\t"
    )
    cognate = {_canonical_protein(r.protein): str(r.gene) for r in mouse_map.itertuples()}
    cohort = _load_human(root, cognate)

    adt = _clr(cohort.adt)
    detection = (cohort.adt > 0).mean(axis=0)
    adt = adt[:, np.flatnonzero(detection >= MIN_PROTEIN_DETECTION)]
    normalized, _ = _log1p_cp10k(cohort.rna)

    rows = []
    for fold in sorted(set(cohort.units.tolist())):
        train = np.flatnonzero(cohort.units != fold)
        test = np.flatnonzero(cohort.units == fold)
        if len(test) < 100:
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

        pool = min(CANDIDATE_POOL, len(emb_train))
        engine = NearestNeighbors(n_neighbors=pool).fit(emb_train)
        distance, neighbours = engine.kneighbors(emb_test)
        similarity = 1.0 - distance**2 / 2.0
        reference = adt[train]
        truth = adt[test]

        predictions: dict[str, np.ndarray] = {}
        for k in K_LADDER:
            k = min(k, pool)
            w = np.exp(similarity[:, :k] / TEMPERATURE)
            w /= w.sum(axis=1, keepdims=True)
            predictions[f"weighted_k{k}"] = np.einsum("nk,nkp->np", w, reference[neighbours[:, :k]])

        full = np.exp(similarity / TEMPERATURE)
        full /= full.sum(axis=1, keepdims=True)
        keep = np.cumsum(full, axis=1) <= MASS_FRACTION
        keep[:, 0] = True
        kept = full * keep
        kept /= kept.sum(axis=1, keepdims=True)
        predictions["dogma_adaptive_mass"] = np.einsum("nk,nkp->np", kept, reference[neighbours])

        record = {"fold": fold, "mean_adaptive_edges": float(keep.sum(axis=1).mean())}
        for name, prediction in predictions.items():
            values = [
                spearmanr(prediction[:, p], truth[:, p]).statistic
                for p in range(truth.shape[1])
                if np.std(truth[:, p]) > 1e-8
            ]
            values = [v for v in values if np.isfinite(v)]
            record[f"rho__{name}"] = float(np.mean(values))
        rows.append(record)
        print(f"[attrib] fold={fold} " + " ".join(f"{k}={record[f'rho__{k}']:.4f}" for k in predictions), flush=True)
    return pd.DataFrame(rows)


def _contrast(frame: pd.DataFrame, better: str, worse: str, seed: int = SEED):
    folds = np.asarray(sorted(frame["fold"].unique()))
    blocks = {f: frame[frame["fold"] == f] for f in folds}

    def statistic(block: pd.DataFrame) -> float:
        per_fold = block.groupby("fold")[[f"rho__{better}", f"rho__{worse}"]].mean()
        return float((per_fold[f"rho__{better}"] - per_fold[f"rho__{worse}"]).mean())

    point = statistic(frame)
    rng = np.random.default_rng(seed)
    draws = [
        statistic(pd.concat([blocks[f] for f in rng.choice(folds, len(folds), replace=True)], ignore_index=True))
        for _ in range(N_BOOTSTRAP)
    ]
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
    path = out_dir / "ATTRIBUTION_K_LADDER.csv"
    frame = pd.read_csv(path) if path.exists() else _run(root)
    frame.to_csv(path, index=False)

    columns = [c for c in frame.columns if c.startswith("rho__")]
    print(frame[columns].mean().round(4).to_string(), flush=True)
    print(f"mean adaptive edges: {frame['mean_adaptive_edges'].mean():.1f}", flush=True)

    contrasts = {}
    for k in K_LADDER:
        name = f"weighted_k{k}"
        if f"rho__{name}" not in frame.columns:
            continue
        point, low, high = _contrast(frame, "dogma_adaptive_mass", name)
        contrasts[f"dogma_minus_{name}"] = {"point": point, "ci95": [low, high]}
        print(f"  dogma - {name:14s} {point:+.5f} [{low:+.5f},{high:+.5f}]", flush=True)

    best_fixed = max(
        (c for c in columns if c != "rho__dogma_adaptive_mass"), key=lambda c: frame[c].mean()
    )
    verdict = {
        "status": "post-hoc attribution, not a pre-registered gate",
        "mean_adaptive_edges": float(frame["mean_adaptive_edges"].mean()),
        "mean_rho": {c.replace("rho__", ""): float(frame[c].mean()) for c in columns},
        "contrasts_vs_fixed_k_ladder": contrasts,
        "best_fixed_k": best_fixed.replace("rho__", ""),
        "adaptive_beats_best_fixed_k": bool(
            frame["rho__dogma_adaptive_mass"].mean() > frame[best_fixed].mean()
        ),
    }
    (out_dir / "ATTRIBUTION_VERDICT.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(json.dumps({k: verdict[k] for k in ("best_fixed_k", "adaptive_beats_best_fixed_k")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
