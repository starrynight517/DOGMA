"""Does DOGMA uncertainty identify where its own protein imputation is wrong?

This is the decisive test for the one claim DOGMA is actually built to make - calibrated
uncertainty from multiple evidence channels - on an endpoint measured by a physically
separate antibody library, with biological-unit outer splits.

The design deliberately isolates uncertainty from prediction: **every method shares the
identical point prediction**, so full-coverage error is equal by construction and no
method can win the selective-risk comparison by predicting better.  The project's earlier
perturbation experiments confounded exactly those two things.

Three uncertainty rankings are compared:

``global_residual_sd``
    one constant per protein.  Carries no per-cell information; the floor a per-cell
    method must clear.
``heteroscedastic_ridge``
    a second ridge predicting the absolute inner out-of-fold residual from the same
    features.  The strong standard baseline.
``dogma_calibrated_conflict`` (primary)
    DOGMA fusion with three distinctive ingredients: per-channel reliability fitted
    with a contamination prior, explicit
    channel conflict, and **missing evidence represented as missing** - a cell whose
    cognate transcript is undetected contributes no cognate evidence rather than
    contributing an observed zero.

Everything below the gate definitions is frozen before any selective-risk number is
computed; the gates are literals in this file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, RidgeCV

from run_post_transcriptional_surface_program import (
    N_CONTEXT_COMPONENTS,
    N_CONTEXT_GENES,
    RIDGE_ALPHAS,
    SEED,
    _clr,
    _eligible_proteins,
    _load_human,
    _load_mouse,
    _log1p_cp10k,
    _canonical_protein,
)

PROTOCOL_ID = "calibrated_protein_imputation_abstention_v1"
INNER_ALPHA = 10.0
CONTAMINATION_KAPPA = 200.0
COVERAGE_GRID = np.arange(0.1, 1.01, 0.1)
METHODS = ("global_residual_sd", "heteroscedastic_ridge", "dogma_calibrated_conflict")
PRIMARY = "dogma_calibrated_conflict"
N_BOOTSTRAP = 4000


def _selective_mae(error: np.ndarray, uncertainty: np.ndarray) -> np.ndarray:
    """Mean absolute error on the retained fraction after discarding least-certain cells."""
    order = np.argsort(uncertainty, kind="stable")
    ordered = error[order]
    out = np.empty(len(COVERAGE_GRID))
    for i, coverage in enumerate(COVERAGE_GRID):
        keep = max(1, int(round(coverage * len(ordered))))
        out[i] = ordered[:keep].mean()
    return out


def _shrunk_reliability(residual: np.ndarray, target: np.ndarray) -> float:
    variance = float(np.var(target))
    if variance <= 1e-12:
        return 0.0
    raw = max(0.0, 1.0 - float(np.var(residual)) / variance)
    n = float(len(target))
    return (n * raw) / (n + CONTAMINATION_KAPPA)


def _fold_rows(cohort, eligible: pd.DataFrame) -> pd.DataFrame:
    targets = _clr(cohort.adt)
    normalized, totals = _log1p_cp10k(cohort.rna)
    depth = np.log10(np.maximum(totals, 1.0)).astype(np.float32)[:, None]
    cognate_columns = np.asarray(sorted(set(eligible["gene_column"].tolist())), dtype=np.int64)

    rows = []
    for unit in sorted(np.unique(cohort.units)):
        train = np.flatnonzero(cohort.units != unit)
        test = np.flatnonzero(cohort.units == unit)
        if len(test) < 50:
            continue
        inner_units = np.asarray(sorted(set(cohort.units[train].tolist())))
        if len(inner_units) < 2:
            continue

        # slice the sparse matrix once per fold; the protein loop then only indexes
        # small dense blocks, which keeps the nested cross-fit affordable
        normalized_train = normalized[train].tocsr()
        normalized_test = normalized[test].tocsr()
        cognate_train_dense = normalized_train[:, cognate_columns].toarray()
        cognate_test_dense = normalized_test[:, cognate_columns].toarray()
        cognate_position = {int(c): i for i, c in enumerate(cognate_columns)}

        # context block, fit on the outer-training cells only
        mask = np.ones(normalized.shape[1], dtype=bool)
        mask[cognate_columns] = False
        pool = np.flatnonzero(mask)
        train_block = normalized_train[:, pool]
        variance = np.asarray(train_block.power(2).mean(axis=0)).ravel() - np.asarray(
            train_block.mean(axis=0)
        ).ravel() ** 2
        chosen = pool[np.argsort(-variance)[:N_CONTEXT_GENES]]
        dense_train = normalized_train[:, chosen].toarray()
        dense_test = normalized_test[:, chosen].toarray()
        mean, scale = dense_train.mean(axis=0), dense_train.std(axis=0)
        scale[scale < 1e-8] = 1e-8
        pca = PCA(n_components=N_CONTEXT_COMPONENTS, svd_solver="randomized", random_state=SEED)
        ctx_train = np.hstack([pca.fit_transform((dense_train - mean) / scale), depth[train]])
        ctx_test = np.hstack([pca.transform((dense_test - mean) / scale), depth[test]])

        inner_assignment = cohort.units[train]
        for row in eligible.itertuples():
            gene = int(row.gene_column)
            gene_train = cognate_train_dense[:, [cognate_position[gene]]]
            gene_test = cognate_test_dense[:, [cognate_position[gene]]]
            cog_train = np.hstack([gene_train, depth[train]])
            cog_test = np.hstack([gene_test, depth[test]])
            both_train = np.hstack([cog_train, ctx_train])
            both_test = np.hstack([cog_test, ctx_test])
            y_train, y_test = targets[train, row.adt_column], targets[test, row.adt_column]
            if np.std(y_test) < 1e-8 or np.std(y_train) < 1e-8:
                continue

            # ---- nested cross-fit inside the training units only ----
            oof = {k: np.zeros(len(train), dtype=np.float32) for k in ("cog", "ctx", "both")}
            for inner in inner_units:
                itr = np.flatnonzero(inner_assignment != inner)
                ite = np.flatnonzero(inner_assignment == inner)
                if len(ite) < 30 or len(itr) < 30:
                    continue
                for key, block in (("cog", cog_train), ("ctx", ctx_train), ("both", both_train)):
                    model = Ridge(alpha=INNER_ALPHA).fit(block[itr], y_train[itr])
                    oof[key][ite] = model.predict(block[ite])

            sigma_base = float(np.std(y_train - oof["both"]))
            r_cog = _shrunk_reliability(y_train - oof["cog"], y_train)
            r_ctx = _shrunk_reliability(y_train - oof["ctx"], y_train)
            w_cog = r_cog / (1.0 - r_cog + 1e-3)
            w_ctx = r_ctx / (1.0 - r_ctx + 1e-3)

            # missing evidence is missing, not an observed zero
            detected_train = gene_train.ravel() > 0.0
            detected_test = gene_test.ravel() > 0.0

            conflict_train = (oof["cog"] - oof["ctx"]) ** 2
            base_train = sigma_base**2 / (1.0 + w_cog * detected_train + w_ctx)
            residual_sq = (y_train - oof["both"]) ** 2
            denominator = float(np.sum(conflict_train**2))
            lam = (
                max(0.0, float(np.sum((residual_sq - base_train) * conflict_train)) / denominator)
                if denominator > 1e-12
                else 0.0
            )

            # ---- shared point prediction ----
            final_both = RidgeCV(alphas=RIDGE_ALPHAS).fit(both_train, y_train)
            prediction = final_both.predict(both_test)
            error = np.abs(y_test - prediction)

            final_cog = Ridge(alpha=INNER_ALPHA).fit(cog_train, y_train).predict(cog_test)
            final_ctx = Ridge(alpha=INNER_ALPHA).fit(ctx_train, y_train).predict(ctx_test)

            hetero = Ridge(alpha=INNER_ALPHA).fit(both_train, np.abs(y_train - oof["both"]))
            uncertainty = {
                "global_residual_sd": np.full(len(test), sigma_base, dtype=np.float64),
                "heteroscedastic_ridge": hetero.predict(both_test),
                "dogma_calibrated_conflict": np.sqrt(
                    sigma_base**2 / (1.0 + w_cog * detected_test + w_ctx)
                    + lam * (final_cog - final_ctx) ** 2
                ),
            }

            record = {
                "unit": unit,
                "protein": row.protein,
                "n_test": int(len(test)),
                "full_coverage_mae": float(error.mean()),
                "reliability_cognate": r_cog,
                "reliability_context": r_ctx,
                "conflict_weight_lambda": lam,
                "cognate_missing_fraction": float(1.0 - detected_test.mean()),
            }
            for method in METHODS:
                curve = _selective_mae(error, uncertainty[method])
                record[f"aurc__{method}"] = float(curve.mean())
                record[f"sel50__{method}"] = float(curve[4])
            rows.append(record)
        print(f"[{cohort.name}] fold {unit} done ({len(test)} held-out cells)", flush=True)
    return pd.DataFrame(rows)


def _fold_block_contrast(frame: pd.DataFrame, better: str, worse: str, seed: int = SEED):
    units = np.asarray(sorted(frame["unit"].unique()))
    blocks = {u: frame[frame["unit"] == u] for u in units}

    def statistic(block: pd.DataFrame) -> float:
        per_unit = block.groupby("unit")[[f"aurc__{worse}", f"aurc__{better}"]].mean()
        return float((per_unit[f"aurc__{worse}"] - per_unit[f"aurc__{better}"]).mean())

    point = statistic(frame)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(N_BOOTSTRAP):
        picked = rng.choice(units, size=len(units), replace=True)
        draws.append(statistic(pd.concat([blocks[u] for u in picked], ignore_index=True)))
    draws = np.asarray([d for d in draws if np.isfinite(d)])
    return point, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--out-dir",
        default=(
            "./runs/"
            "calibrated_protein_imputation_abstention_prefrozen_20260726"
        ),
    )
    parser.add_argument("--stage", choices=["mouse", "human", "decide"], required=True)
    args = parser.parse_args(argv)
    root, out_dir = Path(args.root), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage in {"mouse", "human"}:
        mouse_map = pd.read_csv(
            root / "biology_benchmarks/resources/mouse_thymus_adt_gene_map.tsv", sep="\t"
        )
        cognate = {_canonical_protein(r.protein): str(r.gene) for r in mouse_map.itertuples()}
        cohort = _load_mouse(root) if args.stage == "mouse" else _load_human(root, cognate)
        eligible = _eligible_proteins(cohort)
        kept = eligible[eligible["passes_filter"]].reset_index(drop=True)
        print(f"[{cohort.name}] cells={cohort.rna.shape[0]} proteins={len(kept)}", flush=True)
        frame = _fold_rows(cohort, kept)
        frame.to_csv(out_dir / f"{cohort.name}_SELECTIVE_METRICS.csv", index=False)
        summary = frame[[f"aurc__{m}" for m in METHODS]].mean()
        print(summary.to_string(), flush=True)
        return 0

    mouse = pd.read_csv(out_dir / "mouse_thymus_SELECTIVE_METRICS.csv")
    human = pd.read_csv(out_dir / "human_thymus_SELECTIVE_METRICS.csv")

    e1 = _fold_block_contrast(mouse, PRIMARY, "global_residual_sd")
    e2 = _fold_block_contrast(mouse, PRIMARY, "heteroscedastic_ridge")
    h1 = _fold_block_contrast(human, PRIMARY, "global_residual_sd")
    h2 = _fold_block_contrast(human, PRIMARY, "heteroscedastic_ridge")

    gates = {
        "E1_beats_constant_uncertainty": bool(e1[1] > 0.0),
        "E2_beats_heteroscedastic_ridge": bool(e2[1] > 0.0),
        "E3_human_sign_replication": bool(h2[0] > 0.0),
    }
    gates["overall"] = bool(all(gates.values()))

    decision = {
        "protocol_id": PROTOCOL_ID,
        "design_note": "all methods share one point prediction, so full-coverage error is identical by construction",
        "mouse_full_coverage_mae": float(mouse["full_coverage_mae"].mean()),
        "human_full_coverage_mae": float(human["full_coverage_mae"].mean()),
        "mouse_aurc": {m: float(mouse[f"aurc__{m}"].mean()) for m in METHODS},
        "human_aurc": {m: float(human[f"aurc__{m}"].mean()) for m in METHODS},
        "E1_mouse_vs_constant": {"point": e1[0], "ci95": [e1[1], e1[2]]},
        "E2_mouse_vs_heteroscedastic": {"point": e2[0], "ci95": [e2[1], e2[2]]},
        "human_vs_constant": {"point": h1[0], "ci95": [h1[1], h1[2]]},
        "human_vs_heteroscedastic": {"point": h2[0], "ci95": [h2[1], h2[2]]},
        "gates": gates,
    }
    (out_dir / "DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
