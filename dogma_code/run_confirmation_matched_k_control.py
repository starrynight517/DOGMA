"""Does experiment 8's confirmation survive a matched-k control?

The protein-endpoint attribution showed that the adaptive budget's advantage is entirely
reproduced by setting the fixed k to the number of edges the adaptive rule happens to
select, and that at matched k the adaptive rule is slightly *worse*.

Experiment 8 confirmed the same rule on balanced accuracy, but its baselines used k = 15
while the adaptive rule selected 34-74 edges.  That comparison therefore confounds "the
budget adapts" with "the budget is bigger".  This script adds the missing control: an
inverse-frequency kNN swept over a fixed-k ladder on the same six independent cohorts.

If a fixed k matches or beats the adaptive rule, experiment 8's confirmation does not
survive and must be withdrawn.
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
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from run_adaptive_budget_confirmation import (
    CELLXGENE_COHORTS,
    GSE229169_COHORTS,
    MIN_QUERY_CELLS_PER_CLASS,
    MIN_REFERENCE_CELLS_PER_CLASS,
    _load_cellxgene,
    _load_gse229169,
)
from run_post_transcriptional_surface_program import SEED, _log1p_cp10k
from run_rare_state_adaptive_budget import (
    CANDIDATE_POOL,
    MASS_FRACTION,
    N_COMPONENTS,
    N_GENES,
    TEMPERATURE,
)

K_LADDER = (15, 30, 60, 120, 200)
N_BOOTSTRAP = 4000


def _majority_scores(codes: np.ndarray, n_classes: int, weights: np.ndarray | None = None) -> np.ndarray:
    n, k = codes.shape
    out = np.zeros((n, n_classes), dtype=np.float64)
    values = np.ones(n * k) if weights is None else weights.ravel()
    np.add.at(out, (np.repeat(np.arange(n), k), codes.ravel()), values)
    return out


def _run_cohort(cohort, name: str) -> list[dict]:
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

        emb_ref = emb_train[ref_ok]
        pool = min(CANDIDATE_POOL, len(emb_ref))
        engine = NearestNeighbors(n_neighbors=pool).fit(emb_ref)
        distance, neighbours = engine.kneighbors(emb_test)
        similarity = 1.0 - distance**2 / 2.0
        codes_all = ref_codes[neighbours]

        predictions = {}
        for k in K_LADDER:
            k = min(k, pool)
            counts = _majority_scores(codes_all[:, :k], len(classes))
            predictions[f"inverse_frequency_k{k}"] = (counts / np.maximum(class_mass, 1.0)).argmax(axis=1)

        weights = np.exp(similarity / TEMPERATURE)
        weights /= weights.sum(axis=1, keepdims=True)
        keep = np.cumsum(weights, axis=1) <= MASS_FRACTION
        keep[:, 0] = True
        kept = weights * keep
        adaptive = _majority_scores(codes_all, len(classes), kept)
        predictions["dogma_adaptive_mass"] = (adaptive / np.maximum(class_mass, 1.0)).argmax(axis=1)

        query_ok = np.isin(query_labels, classes)
        truth = np.asarray([code_of[v] for v in query_labels[query_ok]])
        record = {"cohort": name, "fold": fold, "mean_adaptive_edges": float(keep.sum(axis=1).mean())}
        for method, prediction in predictions.items():
            prediction = prediction[query_ok]
            per_class = [
                float((prediction[truth == c] == c).mean())
                for c in range(len(classes))
                if (truth == c).sum() > 0
            ]
            record[f"ba__{method}"] = float(np.mean(per_class))
        rows.append(record)
        print(
            f"[matched-k] {name:14s} fold={fold:12s} edges={record['mean_adaptive_edges']:.1f} "
            + " ".join(f"{m.replace('inverse_frequency_','if')}={record[f'ba__{m}']:.4f}" for m in predictions),
            flush=True,
        )
    return rows


def _hierarchical(frame: pd.DataFrame, better: str, worse: str, seed: int = SEED):
    cohorts = np.asarray(sorted(frame["cohort"].unique()))
    blocks = {c: frame[frame["cohort"] == c] for c in cohorts}

    def statistic(parts: list[pd.DataFrame]) -> float:
        values = [float((p[f"ba__{better}"] - p[f"ba__{worse}"]).mean()) for p in parts]
        values = [v for v in values if np.isfinite(v)]
        return float(np.mean(values)) if values else np.nan

    point = statistic([blocks[c] for c in cohorts])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(N_BOOTSTRAP):
        parts = []
        for c in rng.choice(cohorts, len(cohorts), replace=True):
            block = blocks[c]
            parts.append(block.iloc[rng.integers(0, len(block), len(block))])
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
    path = out_dir / "MATCHED_K_CONTROL.csv"

    if path.exists():
        frame = pd.read_csv(path)
    else:
        rows: list[dict] = []
        for name, relative, label_col, donor_col, independent in CELLXGENE_COHORTS:
            if not independent:
                continue
            rows.extend(_run_cohort(_load_cellxgene(root, name, relative, label_col, donor_col, independent), name))
        for name, species in GSE229169_COHORTS:
            rows.extend(_run_cohort(_load_gse229169(root, name, species), name))
        frame = pd.DataFrame(rows)
        frame.to_csv(path, index=False)

    methods = [c.replace("ba__", "") for c in frame.columns if c.startswith("ba__")]
    print(frame[[f"ba__{m}" for m in methods]].mean().round(4).to_string(), flush=True)
    print(f"mean adaptive edges: {frame['mean_adaptive_edges'].mean():.1f}", flush=True)

    contrasts = {}
    for k in K_LADDER:
        name = f"inverse_frequency_k{k}"
        if f"ba__{name}" not in frame.columns:
            continue
        point, low, high = _hierarchical(frame, "dogma_adaptive_mass", name)
        contrasts[f"dogma_minus_{name}"] = {"point": point, "ci95": [low, high]}
        print(f"  dogma - {name:24s} {point:+.5f} [{low:+.5f},{high:+.5f}]", flush=True)

    best = max((m for m in methods if m != "dogma_adaptive_mass"), key=lambda m: frame[f"ba__{m}"].mean())
    survives = bool(contrasts.get(f"dogma_minus_{best}", {}).get("ci95", [-1])[0] > 0)
    verdict = {
        "status": "post-hoc control added after the protein-endpoint attribution; not pre-registered",
        "mean_adaptive_edges": float(frame["mean_adaptive_edges"].mean()),
        "mean_balanced_accuracy": {m: float(frame[f"ba__{m}"].mean()) for m in methods},
        "contrasts": contrasts,
        "best_fixed_k_baseline": best,
        "experiment_8_confirmation_survives_matched_k": survives,
    }
    (out_dir / "MATCHED_K_VERDICT.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(json.dumps({k: verdict[k] for k in ("best_fixed_k_baseline", "experiment_8_confirmation_survives_matched_k")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
