from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .protein_transfer import _finite_spearman


ARRAYED_TABLE = (
    "data_tables/"
    "S4_all_arrayed_validation_Mediator_stimulation_timecourse_flow_stats_summary.xlsx"
)
STATE_BY_CONDITION = {
    ("Teff", 0): "Resting-Teff",
    ("Treg", 0): "Resting-Treg",
    ("Teff", 48): "Stimulated-Teff",
    ("Treg", 48): "Stimulated-Treg",
}
PROTEIN = "Hu.CD25"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate GSE278572 held-out CD25 predictions against separately measured "
            "arrayed flow-cytometry MFI"
        )
    )
    parser.add_argument("--data-tables-zip", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--causal-consensus", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _arrayed_effects(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {
        "Donor",
        "Cell Type",
        "Time",
        "experiment",
        "Gene",
        "sgrna",
        "CD4+ CD25 MFI",
    }
    if not required.issubset(frame.columns):
        raise ValueError(f"Arrayed table is missing columns: {sorted(required - set(frame))}")
    frame = frame[frame.experiment.astype(str) == "Arrayed_Validation"].copy()
    frame = frame[frame.Time.isin([0, 48])].copy()
    if frame.empty or set(frame["Gene"].astype(str)) <= {"AAVS1"}:
        raise ValueError("Arrayed validation contains no target rows")
    mfi = pd.to_numeric(frame["CD4+ CD25 MFI"], errors="raise").to_numpy()
    if np.any(~np.isfinite(mfi)) or np.any(mfi < 0):
        raise ValueError("Arrayed CD25 MFI contains invalid values")
    frame["log1p_cd25_mfi"] = np.log1p(mfi)
    group_columns = ["Donor", "Cell Type", "Time"]
    controls = (
        frame[frame.Gene.astype(str) == "AAVS1"]
        .groupby(group_columns, as_index=False)
        .log1p_cd25_mfi.mean()
        .rename(columns={"log1p_cd25_mfi": "aavs1_mean_log1p_mfi"})
    )
    targets = frame[frame.Gene.astype(str) != "AAVS1"].merge(
        controls,
        on=group_columns,
        how="left",
        validate="many_to_one",
    )
    if targets.aavs1_mean_log1p_mfi.isna().any():
        raise ValueError("A target arrayed condition has no matched AAVS1 control")
    targets["arrayed_log1p_mfi_effect"] = (
        targets.log1p_cd25_mfi - targets.aavs1_mean_log1p_mfi
    )
    donor_effects = targets.rename(
        columns={"Gene": "target", "Donor": "arrayed_donor", "sgrna": "arrayed_sgrna"}
    )[
        [
            "target",
            "arrayed_donor",
            "arrayed_sgrna",
            "Cell Type",
            "Time",
            "arrayed_log1p_mfi_effect",
        ]
    ].copy()
    donor_effects["state"] = [
        STATE_BY_CONDITION[(str(cell_type), int(time))]
        for cell_type, time in zip(
            donor_effects["Cell Type"], donor_effects.Time, strict=True
        )
    ]
    effects = donor_effects.groupby(
        ["target", "state"], as_index=False
    ).agg(
        arrayed_log1p_mfi_effect=("arrayed_log1p_mfi_effect", "mean"),
        n_arrayed_donors=("arrayed_donor", "nunique"),
        n_arrayed_guides=("arrayed_sgrna", "nunique"),
    )
    return donor_effects, effects


def load_arrayed_effects(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    with ZipFile(path) as archive:
        if ARRAYED_TABLE not in archive.namelist():
            raise FileNotFoundError(f"{ARRAYED_TABLE} is not present in {path}")
        table = pd.read_excel(BytesIO(archive.read(ARRAYED_TABLE)), engine="openpyxl")
    return _arrayed_effects(table)


def _comparison_frame(
    arrayed_effects: pd.DataFrame,
    predictions_path: Path,
    causal_consensus_path: Path,
) -> pd.DataFrame:
    predictions = pd.read_csv(predictions_path)
    predictions = predictions[predictions.protein.astype(str) == PROTEIN]
    predictions = predictions.groupby(
        ["method", "target", "state"], as_index=False
    ).predicted_effect.mean()
    measured = pd.read_csv(causal_consensus_path)
    measured = measured[measured.protein.astype(str) == PROTEIN][
        ["target", "state", "mean_effect"]
    ].rename(columns={"mean_effect": "predicted_effect"})
    measured["method"] = "gse278572_measured_adt"
    methods = pd.concat([predictions, measured], ignore_index=True)
    comparison = arrayed_effects.merge(
        methods,
        on=["target", "state"],
        how="inner",
        validate="one_to_many",
    )
    counts = comparison.groupby("method").size()
    if counts.nunique() != 1:
        raise ValueError(f"Methods do not share the same arrayed endpoints: {counts.to_dict()}")
    if comparison.target.nunique() < 10:
        raise ValueError("Fewer than ten targets overlap the arrayed validation")
    return comparison


def _bootstrap_indices(
    frame: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> np.ndarray:
    ordered = frame.sort_values(["target", "state"]).reset_index(drop=True)
    target_blocks = [indices for _, indices in ordered.groupby("target").indices.items()]
    block_sizes = {len(indices) for indices in target_blocks}
    if len(block_sizes) != 1:
        raise ValueError(f"Targets do not have equal state counts: {block_sizes}")
    blocks = np.asarray(target_blocks, dtype=np.int64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(blocks), size=(replicates, len(blocks)))
    return blocks[draws].reshape(replicates, -1)


def _rowwise_spearman(
    truth: np.ndarray,
    prediction: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    truth_rank = rankdata(truth[indices], axis=1)
    prediction_rank = rankdata(prediction[indices], axis=1)
    truth_rank -= truth_rank.mean(axis=1, keepdims=True)
    prediction_rank -= prediction_rank.mean(axis=1, keepdims=True)
    numerator = np.sum(truth_rank * prediction_rank, axis=1)
    denominator = np.sqrt(
        np.sum(truth_rank**2, axis=1) * np.sum(prediction_rank**2, axis=1)
    )
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan),
        where=denominator > 0,
    )


def summarize_comparison(
    comparison: pd.DataFrame,
    *,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, object]:
    scopes = {
        "all_targets": comparison,
        "excluding_on_target_il2ra": comparison[comparison.target != "IL2RA"],
    }
    result: dict[str, object] = {}
    bootstrap_values: dict[tuple[str, str], np.ndarray] = {}
    for scope_index, (scope, scope_frame) in enumerate(scopes.items()):
        reference = scope_frame[
            scope_frame.method == "gse278572_measured_adt"
        ].sort_values(["target", "state"])
        indices = _bootstrap_indices(
            reference,
            replicates=bootstrap_replicates,
            seed=seed + scope_index,
        )
        methods: dict[str, object] = {}
        for method, frame in scope_frame.groupby("method", sort=True):
            frame = frame.sort_values(["target", "state"])
            truth = frame.arrayed_log1p_mfi_effect.to_numpy(dtype=float)
            prediction = frame.predicted_effect.to_numpy(dtype=float)
            bootstrap = _rowwise_spearman(truth, prediction, indices)
            bootstrap_values[(scope, str(method))] = bootstrap
            methods[str(method)] = {
                "n_targets": int(frame.target.nunique()),
                "n_target_state_effects": int(len(frame)),
                "spearman": _finite_spearman(truth, prediction),
                "spearman_target_bootstrap_ci95": [
                    float(np.nanquantile(bootstrap, 0.025)),
                    float(np.nanquantile(bootstrap, 0.975)),
                ],
                "pearson": float(np.corrcoef(truth, prediction)[0, 1]),
                "sign_accuracy": float(np.mean(np.sign(truth) == np.sign(prediction))),
            }
        delta = (
            bootstrap_values[(scope, "cognate_mrna")]
            - bootstrap_values[(scope, "rna_direct_ridge")]
        )
        point_delta = (
            methods["cognate_mrna"]["spearman"]
            - methods["rna_direct_ridge"]["spearman"]
        )
        result[scope] = {
            "methods": methods,
            "paired_cognate_minus_direct_spearman": {
                "mean_point_difference": float(point_delta),
                "target_bootstrap_ci95": [
                    float(np.nanquantile(delta, 0.025)),
                    float(np.nanquantile(delta, 0.975)),
                ],
                "bootstrap_probability_difference_le_zero": float(
                    np.nanmean(delta <= 0)
                ),
            },
        }
    return {
        "protocol": {
            "arrayed_endpoint": "log1p CD25 MFI minus matched AAVS1 control",
            "state_mapping": "time 0 to resting; time 48 h to stimulated",
            "prediction_aggregation": "mean of the two held-out GSE278572 donor predictions",
            "uncertainty": "bootstrap over arrayed perturbation targets",
            "bootstrap_replicates": int(bootstrap_replicates),
            "seed": int(seed),
        },
        "scopes": result,
    }


def write_outputs(
    donor_effects: pd.DataFrame,
    comparison: pd.DataFrame,
    summary: dict[str, object],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    donor_effects.to_csv(output_dir / "arrayed_cd25_donor_effects.csv", index=False)
    comparison.to_csv(output_dir / "arrayed_cd25_comparison.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    all_targets = summary["scopes"]["all_targets"]
    no_il2ra = summary["scopes"]["excluding_on_target_il2ra"]
    cognate = all_targets["methods"]["cognate_mrna"]
    direct = all_targets["methods"]["rna_direct_ridge"]
    measured = all_targets["methods"]["gse278572_measured_adt"]
    paired = all_targets["paired_cognate_minus_direct_spearman"]
    lines = [
        "# Orthogonal arrayed-flow CD25 validation",
        "",
        f"Overlapping perturbations: **{cognate['n_targets']} targets / "
        f"{cognate['n_target_state_effects']} target-state effects**",
        f"Measured Perturb-CITE CD25 versus arrayed flow rho: "
        f"**{measured['spearman']:.4f}**",
        f"Cognate IL2RA-mRNA prediction versus arrayed flow rho: "
        f"**{cognate['spearman']:.4f}**",
        f"Direct RNA-program ridge versus arrayed flow rho: **{direct['spearman']:.4f}**",
        f"Paired cognate-minus-direct rho: **{paired['mean_point_difference']:.4f} "
        f"[{paired['target_bootstrap_ci95'][0]:.4f}, "
        f"{paired['target_bootstrap_ci95'][1]:.4f}]**",
        f"Cognate rho after excluding IL2RA on-target effects: "
        f"**{no_il2ra['methods']['cognate_mrna']['spearman']:.4f}**",
        "",
        "The flow experiment uses separate arrayed perturbations and donor-labelled "
        "samples from the same study. It is an orthogonal assay validation, not an "
        "independent cohort; the public tables do not map its donor IDs to GSE278572 A/B.",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    donor_effects, arrayed_effects = load_arrayed_effects(args.data_tables_zip)
    comparison = _comparison_frame(
        arrayed_effects, args.predictions, args.causal_consensus
    )
    summary = summarize_comparison(
        comparison,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    write_outputs(donor_effects, comparison, summary, args.output_dir)
    print((args.output_dir / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
