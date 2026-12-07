"""Does DOGMA fusion contribute when two real evidence channels exist?

The previous decisive test (``run_calibrated_protein_imputation_abstention.py``) failed,
and the fitted parameters said why: the second evidence channel had a median shrunk
reliability of 0.0005.  DOGMA was nominally fusing two channels while only one carried
information, so there was nothing to fuse.

This experiment puts DOGMA in the setting its design actually requires.  The scenario is
minimal-panel CITE-seq deployment: an immunologist runs the canonical ten-marker
thymocyte panel plus scRNA-seq and wants the remaining surface proteins.  That gives two
*physically distinct* assays with different failure modes - RNA dropout versus antibody
ambient background:

``channel_rna``
    PCA of the transcriptome, with the cognate gene of every target protein removed.
``channel_panel``
    CLR of the ten canonical thymocyte markers, declared a priori from immunology, not
    selected from data.

**A precondition gate runs first.**  Unless both channels have held-out reliability
significantly above zero for a majority of targets, fusion is meaningless and the fusion
comparison is not interpreted.  That check is the one thing every previous DOGMA fusion
attempt in this project omitted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from run_post_transcriptional_surface_program import (
    N_CONTEXT_COMPONENTS,
    N_CONTEXT_GENES,
    SEED,
    _canonical_protein,
    _clr,
    _eligible_proteins,
    _load_human,
    _load_mouse,
    _log1p_cp10k,
)

PROTOCOL_ID = "two_channel_panel_fusion_v1"

# Declared a priori from immunology: the markers a thymocyte flow panel actually carries.
CANONICAL_PANEL = ("CD4", "CD8a", "CD8b", "CD24", "CD25", "CD5", "CD62L", "CD69", "CD127", "TCRbchain")

ALPHA_GRID = (1.0, 10.0, 100.0, 1000.0)
CONTAMINATION_KAPPA = 200.0
MIN_TARGET_DETECTION = 0.05
N_BOOTSTRAP = 4000

METHODS = ("rna_only", "panel_only", "concat_ridge", "equal_average", "dogma_calibrated_fusion")
PRIMARY = "dogma_calibrated_fusion"

PRECONDITION_MIN_FRACTION = 0.50


def _multi_ridge_oof(
    X: np.ndarray, Y: np.ndarray, units: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-unit-out OOF predictions with a per-target alpha chosen on OOF error."""
    n_targets = Y.shape[1]
    per_alpha = np.empty((len(ALPHA_GRID), X.shape[0], n_targets), dtype=np.float32)
    for a_index, alpha in enumerate(ALPHA_GRID):
        for unit in np.unique(units):
            tr = np.flatnonzero(units != unit)
            te = np.flatnonzero(units == unit)
            if len(te) < 30 or len(tr) < 30:
                per_alpha[a_index, te, :] = Y[tr].mean(axis=0)
                continue
            model = Ridge(alpha=alpha).fit(X[tr], Y[tr])
            per_alpha[a_index, te, :] = model.predict(X[te])
    errors = ((per_alpha - Y[None, :, :]) ** 2).mean(axis=1)  # alpha x target
    best = errors.argmin(axis=0)
    oof = np.stack([per_alpha[best[t], :, t] for t in range(n_targets)], axis=1)
    return oof, np.asarray([ALPHA_GRID[b] for b in best])


def _multi_ridge_fit_predict(
    X_train: np.ndarray, Y_train: np.ndarray, X_test: np.ndarray, alphas: np.ndarray
) -> np.ndarray:
    out = np.empty((X_test.shape[0], Y_train.shape[1]), dtype=np.float32)
    for alpha in np.unique(alphas):
        columns = np.flatnonzero(alphas == alpha)
        model = Ridge(alpha=float(alpha)).fit(X_train, Y_train[:, columns])
        # a single-column Y makes sklearn return shape (n,) rather than (n, 1)
        out[:, columns] = np.asarray(model.predict(X_test)).reshape(len(X_test), len(columns))
    return out


def _shrunk_reliability(prediction: np.ndarray, target: np.ndarray) -> float:
    variance = float(np.var(target))
    if variance <= 1e-12:
        return 0.0
    raw = max(0.0, 1.0 - float(np.var(target - prediction)) / variance)
    n = float(len(target))
    return (n * raw) / (n + CONTAMINATION_KAPPA)


def _run_cohort(cohort, out_dir: Path) -> pd.DataFrame:
    proteins = np.asarray([str(p) for p in cohort.proteins])
    panel_index = [int(np.flatnonzero(proteins == m)[0]) for m in CANONICAL_PANEL if (proteins == m).any()]
    missing = [m for m in CANONICAL_PANEL if not (proteins == m).any()]
    if missing:
        print(f"[{cohort.name}] panel markers absent and dropped: {missing}", flush=True)

    eligible = _eligible_proteins(cohort)
    detection = dict(zip(eligible["protein"], eligible["protein_detection"]))
    target_index = [
        int(i)
        for i, p in enumerate(proteins)
        if i not in panel_index and detection.get(p, 0.0) >= MIN_TARGET_DETECTION
    ]
    print(f"[{cohort.name}] panel={len(panel_index)} targets={len(target_index)}", flush=True)

    clr_all = _clr(cohort.adt)
    panel_block_full = clr_all[:, panel_index]
    panel_counts = cohort.adt[:, panel_index].sum(axis=1)
    Y_full = clr_all[:, target_index]

    normalized, totals = _log1p_cp10k(cohort.rna)
    depth = np.log10(np.maximum(totals, 1.0)).astype(np.float32)[:, None]
    cognate_columns = np.asarray(sorted(set(eligible["gene_column"].tolist())), dtype=np.int64)

    rows = []
    for unit in sorted(np.unique(cohort.units)):
        train = np.flatnonzero(cohort.units != unit)
        test = np.flatnonzero(cohort.units == unit)
        if len(test) < 50 or len(np.unique(cohort.units[train])) < 2:
            continue

        normalized_train = normalized[train].tocsr()
        normalized_test = normalized[test].tocsr()
        mask = np.ones(normalized.shape[1], dtype=bool)
        mask[cognate_columns] = False
        pool = np.flatnonzero(mask)
        block = normalized_train[:, pool]
        variance = np.asarray(block.power(2).mean(axis=0)).ravel() - np.asarray(
            block.mean(axis=0)
        ).ravel() ** 2
        chosen = pool[np.argsort(-variance)[:N_CONTEXT_GENES]]
        dense_train = normalized_train[:, chosen].toarray()
        dense_test = normalized_test[:, chosen].toarray()
        mean, scale = dense_train.mean(axis=0), dense_train.std(axis=0)
        scale[scale < 1e-8] = 1e-8
        pca = PCA(n_components=N_CONTEXT_COMPONENTS, svd_solver="randomized", random_state=SEED)
        Xr_train = np.hstack([pca.fit_transform((dense_train - mean) / scale), depth[train]]).astype(np.float32)
        Xr_test = np.hstack([pca.transform((dense_test - mean) / scale), depth[test]]).astype(np.float32)
        Xp_train = panel_block_full[train].astype(np.float32)
        Xp_test = panel_block_full[test].astype(np.float32)
        Xc_train = np.hstack([Xr_train, Xp_train])
        Xc_test = np.hstack([Xr_test, Xp_test])
        Y_train, Y_test = Y_full[train], Y_full[test]
        inner = cohort.units[train]

        oof_r, alpha_r = _multi_ridge_oof(Xr_train, Y_train, inner)
        oof_p, alpha_p = _multi_ridge_oof(Xp_train, Y_train, inner)
        oof_c, alpha_c = _multi_ridge_oof(Xc_train, Y_train, inner)

        pred = {
            "rna_only": _multi_ridge_fit_predict(Xr_train, Y_train, Xr_test, alpha_r),
            "panel_only": _multi_ridge_fit_predict(Xp_train, Y_train, Xp_test, alpha_p),
            "concat_ridge": _multi_ridge_fit_predict(Xc_train, Y_train, Xc_test, alpha_c),
        }
        pred["equal_average"] = 0.5 * (pred["rna_only"] + pred["panel_only"])

        # ---- DOGMA: contamination-shrunk per-channel reliability, per-cell evidence
        # availability, and affine recalibration, all fitted on the inner OOF only ----
        panel_available_train = (panel_counts[train] > 0).astype(np.float32)
        panel_available_test = (panel_counts[test] > 0).astype(np.float32)
        fused = np.empty_like(pred["rna_only"])
        reliabilities = []
        for t in range(Y_train.shape[1]):
            r_rna = _shrunk_reliability(oof_r[:, t], Y_train[:, t])
            r_panel = _shrunk_reliability(oof_p[:, t], Y_train[:, t])
            w_rna = r_rna / (1.0 - r_rna + 1e-3)
            w_panel = r_panel / (1.0 - r_panel + 1e-3)

            def combine(pr, pp, avail):
                wp = w_panel * avail
                total = w_rna + wp + 1e-8
                return (w_rna * pr + wp * pp) / total

            oof_fused = combine(oof_r[:, t], oof_p[:, t], panel_available_train)
            design = np.vstack([np.ones(len(oof_fused)), oof_fused]).T
            coefficients, *_ = np.linalg.lstsq(design, Y_train[:, t], rcond=None)
            raw = combine(pred["rna_only"][:, t], pred["panel_only"][:, t], panel_available_test)
            fused[:, t] = coefficients[0] + coefficients[1] * raw
            reliabilities.append((r_rna, r_panel))
        pred["dogma_calibrated_fusion"] = fused

        for position, t in enumerate(target_index):
            y = Y_test[:, position]
            if np.std(y) < 1e-8:
                continue
            r_rna, r_panel = reliabilities[position]
            record = {
                "unit": unit,
                "protein": proteins[t],
                "n_test": int(len(test)),
                "reliability_rna": r_rna,
                "reliability_panel": r_panel,
            }
            for method in METHODS:
                value = spearmanr(pred[method][:, position], y).statistic
                record[f"rho__{method}"] = float(value) if np.isfinite(value) else np.nan
                record[f"mae__{method}"] = float(np.mean(np.abs(pred[method][:, position] - y)))
            rows.append(record)
        print(f"[{cohort.name}] fold {unit} done ({len(test)} held-out cells)", flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / f"{cohort.name}_FUSION_METRICS.csv", index=False)
    return frame


def _fold_contrast(frame: pd.DataFrame, better: str, worse: str, metric: str, seed: int = SEED):
    """Paired contrast on rows where BOTH methods are defined.

    A degenerate (constant) prediction makes Spearman undefined, and a per-column mean
    would then silently compare the two methods on different subsets of targets - which
    flatters whichever method fails more often.  Restricting to complete pairs first is
    the only comparison that means anything here.
    """
    columns = [f"{metric}__{better}", f"{metric}__{worse}"]
    frame = frame.dropna(subset=columns)
    units = np.asarray(sorted(frame["unit"].unique()))
    blocks = {u: frame[frame["unit"] == u] for u in units}
    sign = 1.0 if metric == "rho" else -1.0

    def statistic(block: pd.DataFrame) -> float:
        per_unit = block.groupby("unit")[columns].mean()
        return float(sign * (per_unit[columns[0]] - per_unit[columns[1]]).mean())

    point = statistic(frame)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(N_BOOTSTRAP):
        picked = rng.choice(units, size=len(units), replace=True)
        draws.append(statistic(pd.concat([blocks[u] for u in picked], ignore_index=True)))
    draws = np.asarray([d for d in draws if np.isfinite(d)])
    return point, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def _precondition(frame: pd.DataFrame) -> dict:
    """Both channels must carry held-out signal, or fusion is meaningless."""
    units = np.asarray(sorted(frame["unit"].unique()))
    rng = np.random.default_rng(SEED)
    verdicts = {}
    for channel in ("rna_only", "panel_only"):
        positive = 0
        per_protein = []
        for protein, block in frame.groupby("protein"):
            values = block.groupby("unit")[f"rho__{channel}"].mean().to_numpy()
            values = values[np.isfinite(values)]
            if len(values) < 2:
                continue
            draws = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(1000)]
            low = float(np.quantile(draws, 0.025))
            per_protein.append({"protein": protein, "mean_rho": float(values.mean()), "ci_low": low})
            positive += int(low > 0.0)
        verdicts[channel] = {
            "n_targets": len(per_protein),
            "n_significantly_positive": positive,
            "fraction": positive / max(1, len(per_protein)),
            "mean_rho": float(np.mean([p["mean_rho"] for p in per_protein])),
        }
    both = 0
    total = 0
    for protein, block in frame.groupby("protein"):
        total += 1
        ok = True
        for channel in ("rna_only", "panel_only"):
            values = block.groupby("unit")[f"rho__{channel}"].mean().to_numpy()
            values = values[np.isfinite(values)]
            draws = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(1000)]
            ok = ok and float(np.quantile(draws, 0.025)) > 0.0
        both += int(ok)
    verdicts["both_channels"] = {
        "n_targets": total,
        "n_both_positive": both,
        "fraction": both / max(1, total),
        "passes": bool(both / max(1, total) >= PRECONDITION_MIN_FRACTION),
    }
    return verdicts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--out-dir",
        default=(
            "./runs/"
            "two_channel_panel_fusion_prefrozen_20260727"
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
        frame = _run_cohort(cohort, out_dir)
        print(frame[[f"rho__{m}" for m in METHODS]].mean().to_string(), flush=True)
        return 0

    mouse = pd.read_csv(out_dir / "mouse_thymus_FUSION_METRICS.csv")
    precondition = _precondition(mouse)
    print(json.dumps(precondition, indent=2), flush=True)

    contrasts = {}
    for rival in ("concat_ridge", "equal_average", "rna_only", "panel_only"):
        for metric in ("rho", "mae"):
            point, low, high = _fold_contrast(mouse, PRIMARY, rival, metric)
            contrasts[f"{metric}__dogma_minus_{rival}"] = {"point": point, "ci95": [low, high]}

    gates = {
        "P0_precondition_both_channels_informative": precondition["both_channels"]["passes"],
        "F1_beats_concat_ridge_rho": bool(contrasts["rho__dogma_minus_concat_ridge"]["ci95"][0] > 0),
        "F2_beats_equal_average_rho": bool(contrasts["rho__dogma_minus_equal_average"]["ci95"][0] > 0),
        "F3_beats_best_single_channel_rho": bool(
            contrasts["rho__dogma_minus_rna_only"]["ci95"][0] > 0
            and contrasts["rho__dogma_minus_panel_only"]["ci95"][0] > 0
        ),
    }
    gates["overall"] = bool(all(gates.values()))

    complete = mouse.dropna(subset=[f"rho__{m}" for m in METHODS])
    decision = {
        "protocol_id": PROTOCOL_ID,
        "canonical_panel": list(CANONICAL_PANEL),
        "precondition": precondition,
        "n_target_folds": int(len(mouse)),
        "n_target_folds_all_methods_defined": int(len(complete)),
        "undefined_rho_per_method": {
            m: int(mouse[f"rho__{m}"].isna().sum()) for m in METHODS
        },
        "mean_rho_common_rows": {m: float(complete[f"rho__{m}"].mean()) for m in METHODS},
        "mean_mae_common_rows": {m: float(complete[f"mae__{m}"].mean()) for m in METHODS},
        "mean_rho_per_column_skipna_DO_NOT_COMPARE": {
            m: float(mouse[f"rho__{m}"].mean()) for m in METHODS
        },
        "contrasts": contrasts,
        "gates": gates,
    }
    (out_dir / "DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
