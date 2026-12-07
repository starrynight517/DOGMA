from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .post_transcriptional import _cognate_predictions, _load_modalities
from .protein_transfer import _finite_spearman, _weighted_knn_regression
from .statistics import bootstrap_mean_ci
from .virtual_flow import _gmm_gate


EXPECTED_FATE = {
    "AND": "CD4_fated",
    "B2M": "CD4_fated",
    "F5": "CD8_fated",
    "MHC2": "CD8_fated",
    "OT1": "CD8_fated",
    "OT2": "CD4_fated",
}

STATES = ("double_negative", "CD4_single_positive", "CD8_single_positive", "double_positive")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recover protein-defined CD4/CD8 thymic lineage fate from RNA in a completely "
            "held-out genotype"
        )
    )
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--mouse-h5ad", type=Path, required=True)
    parser.add_argument("--protein-gene-map", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--knn-k", type=int, default=15)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _lineage_proportions(cd4_high: np.ndarray, cd8_high: np.ndarray) -> dict[str, float]:
    cd4_high = np.asarray(cd4_high, dtype=bool)
    cd8_high = np.asarray(cd8_high, dtype=bool)
    return {
        "double_negative": float(np.mean(~cd4_high & ~cd8_high)),
        "CD4_single_positive": float(np.mean(cd4_high & ~cd8_high)),
        "CD8_single_positive": float(np.mean(~cd4_high & cd8_high)),
        "double_positive": float(np.mean(cd4_high & cd8_high)),
    }


def _fate(score: float) -> str:
    return "CD8_fated" if score > 0.0 else "CD4_fated"


def evaluate(
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    (
        proteins,
        transcripts,
        features,
        donors,
        genotypes,
        _experiments,
        _clusters,
        protein_names,
        _mapping,
        _missing,
    ) = _load_modalities(
        args.graph,
        args.mouse_h5ad,
        args.protein_gene_map,
        "rna_kmeans_4",
        args.seed,
    )
    lookup = {str(name): index for index, name in enumerate(protein_names)}
    marker_indices = np.asarray([lookup["CD4"], lookup["CD8a"]], dtype=int)
    targets = proteins[:, marker_indices]
    cognate = transcripts[:, marker_indices]
    rows: list[dict[str, object]] = []
    threshold_rows: list[dict[str, object]] = []

    for held_out in sorted(set(genotypes.tolist()) - {"B6"}):
        query = genotypes == held_out
        train = ~query
        gates = [_gmm_gate(targets[train, index], seed=args.seed) for index in range(2)]
        base_thresholds = np.asarray([gate["threshold"] for gate in gates])
        component_gaps = np.asarray([gate["high_mean"] - gate["low_mean"] for gate in gates])
        predictions = {
            "rna_state_ridge": Ridge(alpha=args.ridge_alpha)
            .fit(features[train], targets[train])
            .predict(features[query]),
            "cognate_mrna": _cognate_predictions(
                cognate[train],
                cognate[query],
                targets[train],
                alpha=args.ridge_alpha,
            ),
            "pca_knn": _weighted_knn_regression(
                features[train], features[query], targets[train], k=args.knn_k
            ),
        }
        query_donors = donors[query]
        for shift in (-0.1, 0.0, 0.1):
            thresholds = base_thresholds + shift * component_gaps
            truth_high = targets[query] > thresholds[None, :]
            for marker, gate, threshold in zip(
                ("CD4", "CD8a"), gates, thresholds, strict=True
            ):
                threshold_rows.append(
                    {
                        "held_out_genotype": held_out,
                        "threshold_shift_fraction": shift,
                        "marker": marker,
                        "threshold": float(threshold),
                        "low_mean": gate["low_mean"],
                        "high_mean": gate["high_mean"],
                        "separation": gate["separation"],
                    }
                )
            for held_out_donor in sorted(np.unique(query_donors).tolist()):
                donor_query = query_donors == held_out_donor
                truth = _lineage_proportions(
                    truth_high[donor_query, 0], truth_high[donor_query, 1]
                )
                for method, prediction in predictions.items():
                    predicted_high = prediction > thresholds[None, :]
                    predicted = _lineage_proportions(
                        predicted_high[donor_query, 0], predicted_high[donor_query, 1]
                    )
                    true_score = (
                        truth["CD8_single_positive"] - truth["CD4_single_positive"]
                    )
                    predicted_score = (
                        predicted["CD8_single_positive"]
                        - predicted["CD4_single_positive"]
                    )
                    record: dict[str, object] = {
                        "held_out_genotype": held_out,
                        "held_out_donor": held_out_donor,
                        "expected_fate": EXPECTED_FATE[held_out],
                        "method": method,
                        "threshold_shift_fraction": shift,
                        "n_query": int(donor_query.sum()),
                        "true_restriction_score": true_score,
                        "predicted_restriction_score": predicted_score,
                        "true_surface_fate": _fate(true_score),
                        "predicted_surface_fate": _fate(predicted_score),
                    }
                    for state in STATES:
                        record[f"true_{state}"] = truth[state]
                        record[f"predicted_{state}"] = predicted[state]
                    rows.append(record)
        print(
            f"completed lineage-fate fold genotype={held_out} cells={int(query.sum())}",
            flush=True,
        )

    donor_metrics = pd.DataFrame(rows)
    thresholds = pd.DataFrame(threshold_rows).drop_duplicates()
    central = donor_metrics[donor_metrics.threshold_shift_fraction == 0.0]
    method_metrics: dict[str, object] = {}
    paired_state_mae_vs_cognate: dict[str, object] = {}
    per_genotype_rows: list[dict[str, object]] = []
    for method, frame in central.groupby("method"):
        genotype = frame.groupby("held_out_genotype", as_index=False).mean(
            numeric_only=True
        )
        true_state = genotype[[f"true_{state}" for state in STATES]].to_numpy()
        predicted_state = genotype[
            [f"predicted_{state}" for state in STATES]
        ].to_numpy()
        true_score = genotype.true_restriction_score.to_numpy(dtype=float)
        predicted_score = genotype.predicted_restriction_score.to_numpy(dtype=float)
        state_mae_by_genotype = np.mean(np.abs(true_state - predicted_state), axis=1)
        score_error_by_genotype = np.abs(true_score - predicted_score)
        raw_sign_match = np.sign(true_score) == np.sign(predicted_score)
        expected = np.asarray(
            [EXPECTED_FATE[value] for value in genotype.held_out_genotype], dtype=object
        )
        predicted_fate = np.asarray([_fate(value) for value in predicted_score], dtype=object)
        true_fate = np.asarray([_fate(value) for value in true_score], dtype=object)
        method_metrics[method] = {
            "state_vector_spearman": _finite_spearman(
                true_state.ravel(), predicted_state.ravel()
            ),
            "restriction_score_spearman": _finite_spearman(true_score, predicted_score),
            "state_fraction_mae": bootstrap_mean_ci(
                state_mae_by_genotype,
                replicates=args.bootstrap_replicates,
                seed=args.seed,
            ),
            "restriction_score_absolute_error": bootstrap_mean_ci(
                score_error_by_genotype,
                replicates=args.bootstrap_replicates,
                seed=args.seed,
            ),
            "surface_fate_sign_accuracy": float(np.mean(raw_sign_match)),
            "expected_fate_accuracy": float(np.mean(predicted_fate == expected)),
            "raw_surface_expected_fate_accuracy": float(np.mean(true_fate == expected)),
        }
        for index, genotype_name in enumerate(genotype.held_out_genotype):
            per_genotype_rows.append(
                {
                    "held_out_genotype": genotype_name,
                    "method": method,
                    "expected_fate": expected[index],
                    "true_surface_fate": true_fate[index],
                    "predicted_surface_fate": predicted_fate[index],
                    "true_restriction_score": true_score[index],
                    "predicted_restriction_score": predicted_score[index],
                    "state_fraction_mae": state_mae_by_genotype[index],
                }
            )

    genotype_metrics = pd.DataFrame(per_genotype_rows)
    baseline = genotype_metrics[genotype_metrics.method == "cognate_mrna"].set_index(
        "held_out_genotype"
    )
    for method in sorted(set(genotype_metrics.method) - {"cognate_mrna"}):
        frame = genotype_metrics[genotype_metrics.method == method].set_index(
            "held_out_genotype"
        )
        common = baseline.index.intersection(frame.index)
        improvement = (
            baseline.loc[common, "state_fraction_mae"].to_numpy(dtype=float)
            - frame.loc[common, "state_fraction_mae"].to_numpy(dtype=float)
        )
        paired_state_mae_vs_cognate[method] = bootstrap_mean_ci(
            improvement, replicates=args.bootstrap_replicates, seed=args.seed
        )

    sensitivity: dict[str, object] = {}
    for method, frame in donor_metrics.groupby("method"):
        genotype_shift = (
            frame.groupby(
                ["held_out_genotype", "threshold_shift_fraction"], as_index=False
            )[["true_restriction_score", "predicted_restriction_score"]]
            .mean()
        )
        genotype_shift["match"] = (
            np.sign(genotype_shift.true_restriction_score)
            == np.sign(genotype_shift.predicted_restriction_score)
        )
        stable = genotype_shift.groupby("held_out_genotype").match.all()
        sensitivity[method] = {
            "genotypes_matching_raw_surface_fate_at_all_thresholds": int(stable.sum()),
            "n_genotypes": int(stable.size),
            "accuracy_over_all_genotype_threshold_pairs": float(genotype_shift.match.mean()),
        }

    primary = method_metrics["rna_state_ridge"]
    summary: dict[str, object] = {
        "protocol": {
            "endpoint": "raw CITE-seq CD4/CD8a gates",
            "endpoint_used_in_rna_features": False,
            "outer_split": "leave one complete genotype out",
            "gate_thresholds": "two-component GMM fitted on outer-training proteins only",
            "threshold_sensitivity": "component-gap shifts of -10%, 0%, and +10%",
            "expected_fates": EXPECTED_FATE,
            "success_gate": {
                "surface_fate_sign_accuracy_minimum": 5 / 6,
                "state_vector_spearman_minimum": 0.8,
                "must_improve_state_mae_over_cognate_mrna": True,
                "minimum_threshold_stable_genotypes": 5,
            },
        },
        "method_metrics": method_metrics,
        "paired_state_mae_improvement_vs_cognate_mrna": paired_state_mae_vs_cognate,
        "threshold_sensitivity": sensitivity,
        "decision": {
            "application_passed": bool(
                primary["surface_fate_sign_accuracy"] >= 5 / 6
                and primary["state_vector_spearman"] >= 0.8
                and paired_state_mae_vs_cognate["rna_state_ridge"]["mean"] > 0.0
                and sensitivity["rna_state_ridge"][
                    "genotypes_matching_raw_surface_fate_at_all_thresholds"
                ]
                >= 5
            )
        },
    }
    return donor_metrics, genotype_metrics, thresholds, summary


def write_outputs(
    donor_metrics: pd.DataFrame,
    genotype_metrics: pd.DataFrame,
    thresholds: pd.DataFrame,
    summary: dict[str, object],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    donor_metrics.to_csv(output_dir / "per_donor_lineage_fates.csv", index=False)
    genotype_metrics.to_csv(output_dir / "per_genotype_lineage_fates.csv", index=False)
    thresholds.to_csv(output_dir / "per_fold_thresholds.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    primary = summary["method_metrics"]["rna_state_ridge"]
    rows = genotype_metrics[genotype_metrics.method == "rna_state_ridge"]
    lines = [
        "# RNA-only thymic lineage-fate recovery",
        "",
        f"Application passed: **{summary['decision']['application_passed']}**",
        "",
        f"State-vector Spearman: {primary['state_vector_spearman']:.3f}",
        f"Surface-fate sign accuracy: {primary['surface_fate_sign_accuracy']:.1%}",
        f"Expected-fate accuracy: {primary['expected_fate_accuracy']:.1%}",
        "",
        "| Genotype | Expected | Raw surface | RNA-predicted | True score | Predicted score |",
        "|---|---|---|---|---:|---:|",
    ]
    for row in rows.itertuples(index=False):
        lines.append(
            f"| {row.held_out_genotype} | {row.expected_fate} | {row.true_surface_fate} | "
            f"{row.predicted_surface_fate} | {row.true_restriction_score:.3f} | "
            f"{row.predicted_restriction_score:.3f} |"
        )
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    outputs = evaluate(args)
    write_outputs(*outputs, args.output_dir)
    print((args.output_dir / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
