from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.mixture import GaussianMixture

from .post_transcriptional import _cognate_predictions, _load_modalities
from .protein_transfer import _weighted_knn_regression
from .statistics import bootstrap_mean_ci


FLOW_MARKERS = (
    "CD4",
    "CD8a",
    "CD5",
    "CD69",
    "CD24",
    "CD62L",
    "CD25",
    "CD127(IL-7Ra)",
    "CD357(GITR)",
    "CD278(ICOS)",
)

COMPOSITE_GATES = {
    "lineage_CD4_CD8a": ("CD4", "CD8a"),
    "tcr_signal_CD5_CD69": ("CD5", "CD69"),
    "maturation_CD24_CD62L": ("CD24", "CD62L"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconstruct raw CITE-seq flow gates from RNA in held-out genotypes"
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


def _gmm_gate(values: np.ndarray, *, seed: int) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64).reshape(-1, 1)
    model = GaussianMixture(n_components=2, random_state=seed, n_init=20).fit(values)
    means = model.means_.ravel()
    standard_deviations = np.sqrt(model.covariances_.reshape(-1))
    order = np.argsort(means)
    means = means[order]
    standard_deviations = standard_deviations[order]
    separation = float(
        (means[1] - means[0]) / np.sqrt(np.mean(standard_deviations**2))
    )
    return {
        "threshold": float(means.mean()),
        "low_mean": float(means[0]),
        "high_mean": float(means[1]),
        "separation": separation,
    }


def _quadrant_labels(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    first = np.asarray(first, dtype=bool)
    second = np.asarray(second, dtype=bool)
    return np.asarray(
        [
            "both_high" if left and right else
            "first_high" if left else
            "second_high" if right else
            "both_low"
            for left, right in zip(first, second, strict=True)
        ],
        dtype=object,
    )


def _binary_metrics(truth: np.ndarray, prediction: np.ndarray, score: np.ndarray) -> dict[str, float]:
    truth = np.asarray(truth, dtype=bool)
    prediction = np.asarray(prediction, dtype=bool)
    score = np.asarray(score, dtype=np.float64)
    auroc = float("nan") if np.unique(truth).size < 2 else float(roc_auc_score(truth, score))
    return {
        "auroc": auroc,
        "macro_f1": float(f1_score(truth, prediction, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
    }


def _logistic_predictions(
    train_features: np.ndarray,
    query_features: np.ndarray,
    train_gates: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    probabilities = np.empty((query_features.shape[0], train_gates.shape[1]), dtype=np.float64)
    predictions = np.empty_like(probabilities, dtype=bool)
    for index in range(train_gates.shape[1]):
        labels = train_gates[:, index].astype(int)
        if np.unique(labels).size < 2:
            probability = np.full(query_features.shape[0], labels[0], dtype=np.float64)
        else:
            model = LogisticRegression(
                C=1.0,
                class_weight="balanced",
                max_iter=2000,
                random_state=seed,
            ).fit(train_features, labels)
            probability = model.predict_proba(query_features)[:, 1]
        probabilities[:, index] = probability
        predictions[:, index] = probability >= 0.5
    return predictions, probabilities


def evaluate(
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    (
        proteins,
        transcripts,
        features,
        donors,
        genotypes,
        experiments,
        _strata,
        protein_names,
        mapping,
        _missing,
    ) = _load_modalities(
        args.graph,
        args.mouse_h5ad,
        args.protein_gene_map,
        "rna_kmeans_4",
        args.seed,
    )
    protein_lookup = {str(name): index for index, name in enumerate(protein_names)}
    missing_markers = [marker for marker in FLOW_MARKERS if marker not in protein_lookup]
    if missing_markers:
        raise KeyError(f"Mapped flow markers are missing: {missing_markers}")
    marker_indices = np.asarray([protein_lookup[marker] for marker in FLOW_MARKERS], dtype=int)
    marker_targets = proteins[:, marker_indices]
    marker_transcripts = transcripts[:, marker_indices]

    threshold_rows: list[dict[str, object]] = []
    marker_rows: list[dict[str, object]] = []
    composite_rows: list[dict[str, object]] = []
    cell_rows: list[dict[str, object]] = []
    for held_out in sorted(set(genotypes.tolist()) - {"B6"}):
        query = genotypes == held_out
        train = ~query
        gates = [_gmm_gate(marker_targets[train, index], seed=args.seed) for index in range(len(FLOW_MARKERS))]
        thresholds = np.asarray([gate["threshold"] for gate in gates])
        train_gate_labels = marker_targets[train] > thresholds[None, :]
        truth_gate_labels = marker_targets[query] > thresholds[None, :]

        state_ridge = Ridge(alpha=args.ridge_alpha).fit(features[train], marker_targets[train])
        continuous_predictions = {
            "rna_state_ridge": state_ridge.predict(features[query]),
            "cognate_mrna": _cognate_predictions(
                marker_transcripts[train],
                marker_transcripts[query],
                marker_targets[train],
                alpha=args.ridge_alpha,
            ),
            "pca_knn": _weighted_knn_regression(
                features[train],
                features[query],
                marker_targets[train],
                k=args.knn_k,
            ),
        }
        binary_predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {
            method: (prediction > thresholds[None, :], prediction)
            for method, prediction in continuous_predictions.items()
        }
        binary_predictions["rna_state_logistic"] = _logistic_predictions(
            features[train], features[query], train_gate_labels, seed=args.seed
        )
        binary_predictions["cognate_mrna_logistic"] = _logistic_predictions(
            marker_transcripts[train],
            marker_transcripts[query],
            train_gate_labels,
            seed=args.seed,
        )
        majority = train_gate_labels.mean(axis=0) >= 0.5
        binary_predictions["majority_gate"] = (
            np.broadcast_to(majority, truth_gate_labels.shape).copy(),
            np.broadcast_to(train_gate_labels.mean(axis=0), truth_gate_labels.shape).copy(),
        )

        for index, (marker, gate) in enumerate(zip(FLOW_MARKERS, gates, strict=True)):
            threshold_rows.append(
                {
                    "held_out_genotype": held_out,
                    "marker": marker,
                    "gene": str(mapping.iloc[marker_indices[index]].gene),
                    "train_n": int(train.sum()),
                    "query_n": int(query.sum()),
                    "query_positive_prevalence": float(truth_gate_labels[:, index].mean()),
                    **gate,
                }
            )

        query_donors = donors[query]
        query_indices = np.flatnonzero(query)
        for held_out_donor in sorted(np.unique(query_donors).tolist()):
            donor_mask = query_donors == held_out_donor
            donor_truth = truth_gate_labels[donor_mask]
            for method, (prediction, score) in binary_predictions.items():
                for index, marker in enumerate(FLOW_MARKERS):
                    marker_rows.append(
                        {
                            "held_out_genotype": held_out,
                            "held_out_donor": held_out_donor,
                            "method": method,
                            "marker": marker,
                            "n_query": int(donor_mask.sum()),
                            "positive_prevalence": float(donor_truth[:, index].mean()),
                            **_binary_metrics(
                                donor_truth[:, index],
                                prediction[donor_mask, index],
                                score[donor_mask, index],
                            ),
                        }
                    )
                for gate_name, (first_marker, second_marker) in COMPOSITE_GATES.items():
                    first = FLOW_MARKERS.index(first_marker)
                    second = FLOW_MARKERS.index(second_marker)
                    true_state = _quadrant_labels(donor_truth[:, first], donor_truth[:, second])
                    predicted_state = _quadrant_labels(
                        prediction[donor_mask, first], prediction[donor_mask, second]
                    )
                    composite_rows.append(
                        {
                            "held_out_genotype": held_out,
                            "held_out_donor": held_out_donor,
                            "method": method,
                            "gate": gate_name,
                            "n_query": int(donor_mask.sum()),
                            "n_true_states": int(np.unique(true_state).size),
                            "macro_f1": float(
                                f1_score(true_state, predicted_state, average="macro", zero_division=0)
                            ),
                            "accuracy": float(np.mean(true_state == predicted_state)),
                        }
                    )
            for local_index, global_index in enumerate(query_indices[donor_mask]):
                record: dict[str, object] = {
                    "held_out_genotype": held_out,
                    "held_out_donor": held_out_donor,
                    "mouse_local_index": int(global_index),
                }
                for marker_index, marker in enumerate(FLOW_MARKERS):
                    record[f"truth_{marker}"] = bool(donor_truth[local_index, marker_index])
                    record[f"truth_value_{marker}"] = float(
                        marker_targets[global_index, marker_index]
                    )
                    record[f"predicted_{marker}"] = bool(
                        binary_predictions["rna_state_logistic"][0][donor_mask][
                            local_index, marker_index
                        ]
                    )
                    record[f"score_{marker}"] = float(
                        binary_predictions["rna_state_logistic"][1][donor_mask][
                            local_index, marker_index
                        ]
                    )
                cell_rows.append(record)
        print(f"completed virtual-flow fold genotype={held_out} cells={int(query.sum())}", flush=True)

    marker_metrics = pd.DataFrame(marker_rows)
    composite_metrics = pd.DataFrame(composite_rows)
    thresholds = pd.DataFrame(threshold_rows)
    cell_predictions = pd.DataFrame(cell_rows)
    summary: dict[str, object] = {
        "protocol": {
            "endpoint": "raw CITE-seq protein_expression CLR gates",
            "endpoint_used_in_graph_or_rna_features": False,
            "outer_split": "leave one complete genotype out",
            "gate_thresholds": "two-component GMM fitted on outer-training proteins only",
            "markers": list(FLOW_MARKERS),
            "composite_gates": {key: list(value) for key, value in COMPOSITE_GATES.items()},
            "success_gate": {
                "marker_macro_auroc_minimum": 0.85,
                "composite_macro_f1_minimum": 0.65,
                "must_outperform_cognate_mrna": True,
            },
        },
        "marker_metrics": {},
        "composite_metrics": {},
        "paired_deltas_vs_cognate_mrna": {},
        "paired_deltas_vs_cognate_mrna_logistic": {},
    }
    for method, frame in marker_metrics.groupby("method"):
        summary["marker_metrics"][method] = {}
        for metric in ("auroc", "macro_f1", "balanced_accuracy"):
            values = frame.groupby("held_out_genotype")[metric].mean().to_numpy(dtype=float)
            summary["marker_metrics"][method][metric] = bootstrap_mean_ci(
                values, replicates=args.bootstrap_replicates, seed=args.seed
            )
    for method, frame in composite_metrics.groupby("method"):
        summary["composite_metrics"][method] = {}
        for metric in ("macro_f1", "accuracy"):
            values = frame.groupby("held_out_genotype")[metric].mean().to_numpy(dtype=float)
            summary["composite_metrics"][method][metric] = bootstrap_mean_ci(
                values, replicates=args.bootstrap_replicates, seed=args.seed
            )

    baseline = marker_metrics[marker_metrics.method == "cognate_mrna"].set_index(
        ["held_out_genotype", "held_out_donor", "marker"]
    )
    for method in sorted(set(marker_metrics.method) - {"cognate_mrna"}):
        frame = marker_metrics[marker_metrics.method == method].set_index(baseline.index.names)
        common = baseline.index.intersection(frame.index)
        for metric in ("auroc", "macro_f1", "balanced_accuracy"):
            paired = pd.DataFrame(
                {
                    "genotype": [index[0] for index in common],
                    "delta": frame.loc[common, metric].to_numpy(dtype=float)
                    - baseline.loc[common, metric].to_numpy(dtype=float),
                }
            )
            values = paired.groupby("genotype").delta.mean().to_numpy(dtype=float)
            summary["paired_deltas_vs_cognate_mrna"][f"{method}|{metric}"] = bootstrap_mean_ci(
                values, replicates=args.bootstrap_replicates, seed=args.seed
            )
    logistic_baseline = marker_metrics[
        marker_metrics.method == "cognate_mrna_logistic"
    ].set_index(["held_out_genotype", "held_out_donor", "marker"])
    for method in ("rna_state_logistic",):
        frame = marker_metrics[marker_metrics.method == method].set_index(
            logistic_baseline.index.names
        )
        common = logistic_baseline.index.intersection(frame.index)
        for metric in ("auroc", "macro_f1", "balanced_accuracy"):
            paired = pd.DataFrame(
                {
                    "genotype": [index[0] for index in common],
                    "delta": frame.loc[common, metric].to_numpy(dtype=float)
                    - logistic_baseline.loc[common, metric].to_numpy(dtype=float),
                }
            )
            values = paired.groupby("genotype").delta.mean().to_numpy(dtype=float)
            summary["paired_deltas_vs_cognate_mrna_logistic"][
                f"{method}|{metric}"
            ] = bootstrap_mean_ci(
                values, replicates=args.bootstrap_replicates, seed=args.seed
            )
    return marker_metrics, composite_metrics, thresholds, cell_predictions, summary


def write_outputs(
    marker_metrics: pd.DataFrame,
    composite_metrics: pd.DataFrame,
    thresholds: pd.DataFrame,
    cell_predictions: pd.DataFrame,
    summary: dict[str, object],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    marker_metrics.to_csv(output_dir / "per_donor_marker_metrics.csv", index=False)
    composite_metrics.to_csv(output_dir / "per_donor_composite_metrics.csv", index=False)
    thresholds.to_csv(output_dir / "per_fold_gate_thresholds.csv", index=False)
    cell_predictions.to_csv(output_dir / "per_cell_predictions.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# Virtual flow cytometry from RNA",
        "",
        "All raw-protein gate thresholds are fitted without query-genotype proteins.",
        "",
        "| Method | Marker AUROC | Marker macro-F1 | Composite macro-F1 |",
        "|---|---:|---:|---:|",
    ]
    for method in summary["marker_metrics"]:
        marker = summary["marker_metrics"][method]
        composite = summary["composite_metrics"][method]
        lines.append(
            f"| {method} | {marker['auroc']['mean']:.3f} | {marker['macro_f1']['mean']:.3f} | "
            f"{composite['macro_f1']['mean']:.3f} |"
        )
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    outputs = evaluate(args)
    write_outputs(*outputs, args.output_dir)
    print((args.output_dir / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
