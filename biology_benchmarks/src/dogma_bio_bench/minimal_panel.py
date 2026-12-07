from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .post_transcriptional import _load_modalities
from .protein_transfer import _effect_metrics, _finite_spearman, _safe_nanmean
from .statistics import bootstrap_mean_ci


CANONICAL_PANEL = (
    "CD4",
    "CD8a",
    "CD5",
    "CD69",
    "CD24",
    "CD62L",
    "CD25",
    "CD127(IL-7Ra)",
)

METRICS = (
    "protein_macro_spearman",
    "mae_over_train_sd",
    "rna_cluster_marker_spearman",
    "complete_profile_macro_spearman",
    "complete_profile_mae_over_train_sd",
    "matched_b6_effect_spearman",
    "matched_b6_top_effect_precision",
    "matched_b6_top_effect_sign",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Test whether RNA plus a train-selected minimal antibody panel reconstructs "
            "the remaining surface proteome in held-out genotypes"
        )
    )
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--mouse-h5ad", type=Path, required=True)
    parser.add_argument("--protein-gene-map", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--panel-size", type=int, default=8)
    parser.add_argument("--random-panels", type=int, default=20)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--marker-k", type=int, default=10)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _donor_oof_residuals(
    features: np.ndarray,
    targets: np.ndarray,
    donors: np.ndarray,
    *,
    alpha: float,
) -> np.ndarray:
    residuals = np.empty_like(targets, dtype=np.float64)
    for donor in np.unique(donors):
        query = donors == donor
        train = ~query
        if not train.any():
            raise ValueError("At least two training donors are required for panel selection")
        model = Ridge(alpha=alpha).fit(features[train], targets[train])
        residuals[query] = targets[query] - model.predict(features[query])
    return residuals


def _select_residual_panel(residuals: np.ndarray, panel_size: int) -> np.ndarray:
    if not 0 < panel_size < residuals.shape[1]:
        raise ValueError("panel_size must be between one and the number of proteins minus one")
    centered = np.asarray(residuals, dtype=np.float64) - np.mean(residuals, axis=0)
    scale = np.std(centered, axis=0)
    scale[scale < 1e-8] = 1.0
    standardized = centered / scale[None, :]
    correlation = standardized.T @ standardized / max(standardized.shape[0], 1)
    selected: list[int] = []
    candidates = list(range(residuals.shape[1]))
    for _rank in range(panel_size):
        best_candidate = -1
        best_score = -np.inf
        for candidate in candidates:
            proposed = selected + [candidate]
            remaining = [index for index in candidates if index != candidate]
            covariance = correlation[np.ix_(proposed, proposed)]
            cross = correlation[np.ix_(remaining, proposed)]
            inverse = np.linalg.pinv(covariance + 1e-6 * np.eye(len(proposed)))
            explained = np.einsum("ti,ij,tj->t", cross, inverse, cross)
            score = float(np.mean(np.clip(explained, 0.0, 1.0)))
            if score > best_score + 1e-12:
                best_candidate = candidate
                best_score = score
        selected.append(best_candidate)
        candidates.remove(best_candidate)
    return np.asarray(selected, dtype=int)


def _reconstruction_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    train_targets: np.ndarray,
    clusters: np.ndarray,
    protein_mask: np.ndarray,
) -> dict[str, float]:
    truth = truth[:, protein_mask]
    prediction = prediction[:, protein_mask]
    train_targets = train_targets[:, protein_mask]
    per_protein = [
        _finite_spearman(truth[:, index], prediction[:, index])
        for index in range(truth.shape[1])
    ]
    scale = np.std(train_targets, axis=0)
    scale[scale < 1e-6] = 1.0
    labels = sorted(np.unique(clusters).tolist())
    truth_means = np.stack([truth[clusters == label].mean(axis=0) for label in labels])
    prediction_means = np.stack(
        [prediction[clusters == label].mean(axis=0) for label in labels]
    )
    truth_markers = truth_means - truth_means.mean(axis=0, keepdims=True)
    prediction_markers = prediction_means - prediction_means.mean(axis=0, keepdims=True)
    marker_correlations = [
        _finite_spearman(truth_markers[index], prediction_markers[index])
        for index in range(len(labels))
    ]
    return {
        "protein_macro_spearman": _safe_nanmean(per_protein),
        "mae_over_train_sd": float(
            np.mean(np.abs(truth - prediction) / scale[None, :])
        ),
        "rna_cluster_marker_spearman": _safe_nanmean(marker_correlations),
    }


def _complete_profile_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    train_targets: np.ndarray,
) -> dict[str, float]:
    correlations = [
        _finite_spearman(truth[:, index], prediction[:, index])
        for index in range(truth.shape[1])
    ]
    scale = np.std(train_targets, axis=0)
    scale[scale < 1e-6] = 1.0
    return {
        "complete_profile_macro_spearman": _safe_nanmean(correlations),
        "complete_profile_mae_over_train_sd": float(
            np.mean(np.abs(truth - prediction) / scale[None, :])
        ),
    }


def _fit_panel_predictions(
    features: np.ndarray,
    proteins: np.ndarray,
    train: np.ndarray,
    query: np.ndarray,
    panel: np.ndarray,
    *,
    alpha: float,
) -> dict[str, np.ndarray]:
    rna_model = Ridge(alpha=alpha).fit(features[train], proteins[train])
    rna_prediction = rna_model.predict(features[query])
    combined_model = Ridge(alpha=alpha).fit(
        np.column_stack([features[train], proteins[train][:, panel]]),
        proteins[train],
    )
    combined_prediction = combined_model.predict(
        np.column_stack([features[query], proteins[query][:, panel]])
    )
    panel_model = Ridge(alpha=alpha).fit(proteins[train][:, panel], proteins[train])
    panel_prediction = panel_model.predict(proteins[query][:, panel])
    return {
        "rna_only": rna_prediction,
        "rna_plus_panel": combined_prediction,
        "panel_only": panel_prediction,
    }


def _strategy_summary(
    metrics: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> dict[str, object]:
    output: dict[str, object] = {}
    for (strategy_kind, method), frame in metrics.groupby(["strategy_kind", "method"]):
        output[f"{strategy_kind}|{method}"] = {}
        for metric in METRICS:
            genotype_values = (
                frame.groupby("genotype", as_index=False)[metric].mean()[metric]
                .to_numpy(dtype=float)
            )
            output[f"{strategy_kind}|{method}"][metric] = bootstrap_mean_ci(
                genotype_values, replicates=replicates, seed=seed
            )
    return output


def _paired_delta(
    metrics: pd.DataFrame,
    left: tuple[str, str],
    right: tuple[str, str],
    metric: str,
    *,
    replicates: int,
    seed: int,
    right_reducer: str = "mean",
) -> dict[str, float | int]:
    columns = ["genotype", "held_out_donor"]
    left_frame = metrics[
        (metrics.strategy_kind == left[0]) & (metrics.method == left[1])
    ].groupby(columns, as_index=True)[metric].mean()
    right_values = metrics[
        (metrics.strategy_kind == right[0]) & (metrics.method == right[1])
    ].groupby(columns, as_index=True)[metric]
    if right_reducer == "median":
        right_frame = right_values.median()
    elif right_reducer == "mean":
        right_frame = right_values.mean()
    else:
        raise ValueError(f"Unsupported right reducer: {right_reducer}")
    common = left_frame.index.intersection(right_frame.index)
    paired = pd.DataFrame(
        {
            "genotype": [index[0] for index in common],
            "delta": left_frame.loc[common].to_numpy(dtype=float)
            - right_frame.loc[common].to_numpy(dtype=float),
        }
    )
    values = paired.groupby("genotype").delta.mean().to_numpy(dtype=float)
    return bootstrap_mean_ci(values, replicates=replicates, seed=seed)


def evaluate(
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    (
        proteins,
        _transcripts,
        features,
        donors,
        genotypes,
        experiments,
        clusters,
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
    if args.panel_size > len(CANONICAL_PANEL):
        raise ValueError(
            f"panel_size cannot exceed the {len(CANONICAL_PANEL)} canonical markers"
        )
    protein_lookup = {str(name): index for index, name in enumerate(protein_names)}
    canonical = np.asarray(
        [protein_lookup[name] for name in CANONICAL_PANEL[: args.panel_size]], dtype=int
    )
    rng = np.random.default_rng(args.seed)
    metric_rows: list[dict[str, object]] = []
    panel_rows: list[dict[str, object]] = []
    for held_out in sorted(set(genotypes.tolist()) - {"B6"}):
        query = genotypes == held_out
        train = ~query
        residuals = _donor_oof_residuals(
            features[train],
            proteins[train],
            donors[train],
            alpha=args.ridge_alpha,
        )
        selected = _select_residual_panel(residuals, args.panel_size)
        strategies: list[tuple[str, str, np.ndarray]] = [
            ("residual_greedy", "residual_greedy", selected),
            ("canonical", "canonical", canonical),
        ]
        for random_index in range(args.random_panels):
            random_panel = np.sort(
                rng.choice(proteins.shape[1], size=args.panel_size, replace=False)
            )
            strategies.append(
                ("random", f"random_{random_index:03d}", random_panel)
            )

        for strategy_kind, panel_id, panel in strategies:
            for rank, protein_index in enumerate(panel, start=1):
                panel_rows.append(
                    {
                        "held_out_genotype": held_out,
                        "strategy_kind": strategy_kind,
                        "panel_id": panel_id,
                        "rank": rank,
                        "protein": str(protein_names[protein_index]),
                    }
                )
            predictions = _fit_panel_predictions(
                features,
                proteins,
                train,
                query,
                panel,
                alpha=args.ridge_alpha,
            )
            protein_mask = np.ones(proteins.shape[1], dtype=bool)
            protein_mask[panel] = False
            query_donors = donors[query]
            for held_out_donor in sorted(np.unique(query_donors).tolist()):
                donor_query = query_donors == held_out_donor
                truth = proteins[query][donor_query]
                donor_clusters = clusters[query][donor_query]
                experiment = str(experiments[query][donor_query][0])
                b6 = train & (genotypes == "B6") & (experiments == experiment)
                if not b6.any():
                    b6 = train & (genotypes == "B6")
                for method, fold_prediction in predictions.items():
                    prediction = fold_prediction[donor_query]
                    complete_prediction = prediction.copy()
                    if method != "rna_only":
                        complete_prediction[:, panel] = truth[:, panel]
                    metrics = _reconstruction_metrics(
                        truth,
                        prediction,
                        proteins[train],
                        donor_clusters,
                        protein_mask,
                    )
                    metrics.update(
                        _complete_profile_metrics(
                            truth, complete_prediction, proteins[train]
                        )
                    )
                    effect_metrics, _records = _effect_metrics(
                        truth,
                        prediction,
                        donor_clusters,
                        proteins[b6],
                        clusters[b6],
                        marker_k=args.marker_k,
                        protein_mask=protein_mask,
                    )
                    metrics.update(effect_metrics)
                    metric_rows.append(
                        {
                            "held_out_genotype": held_out,
                            "held_out_donor": held_out_donor,
                            "genotype": held_out,
                            "experiment": experiment,
                            "strategy_kind": strategy_kind,
                            "panel_id": panel_id,
                            "method": method,
                            "panel_size": args.panel_size,
                            "n_unmeasured_proteins": int(protein_mask.sum()),
                            "n_query": int(donor_query.sum()),
                            **metrics,
                        }
                    )
        print(
            f"completed minimal-panel fold genotype={held_out} cells={int(query.sum())}",
            flush=True,
        )

    metrics = pd.DataFrame(metric_rows)
    panels = pd.DataFrame(panel_rows)
    selection_frequency = (
        panels[panels.strategy_kind == "residual_greedy"]
        .groupby("protein", as_index=False)
        .agg(folds_selected=("held_out_genotype", "nunique"), mean_rank=("rank", "mean"))
        .sort_values(["folds_selected", "mean_rank", "protein"], ascending=[False, True, True])
        .reset_index(drop=True)
    )
    deployment_residuals = _donor_oof_residuals(
        features, proteins, donors, alpha=args.ridge_alpha
    )
    deployment_indices = _select_residual_panel(deployment_residuals, args.panel_size)
    deployment_panel = pd.DataFrame(
        {
            "rank": np.arange(1, args.panel_size + 1),
            "protein": protein_names[deployment_indices],
        }
    )

    deltas = {
        metric: _paired_delta(
            metrics,
            ("residual_greedy", "rna_plus_panel"),
            ("residual_greedy", "rna_only"),
            metric,
            replicates=args.bootstrap_replicates,
            seed=args.seed,
        )
        for metric in METRICS
    }
    versus_random = {
        metric: _paired_delta(
            metrics,
            ("residual_greedy", "rna_plus_panel"),
            ("random", "rna_plus_panel"),
            metric,
            replicates=args.bootstrap_replicates,
            seed=args.seed,
            right_reducer="median",
        )
        for metric in METRICS
    }
    reconstruction_delta = deltas["protein_macro_spearman"]
    effect_delta = deltas["matched_b6_effect_spearman"]
    random_delta = versus_random["complete_profile_macro_spearman"]
    random_effect_delta = versus_random["matched_b6_effect_spearman"]
    reconstruction_pass = bool(
        reconstruction_delta["mean"] >= 0.03
        and reconstruction_delta["ci95_low"] > 0.0
    )
    effect_pass = bool(
        effect_delta["mean"] >= 0.05 and effect_delta["ci95_low"] > 0.0
    )
    summary: dict[str, object] = {
        "protocol": {
            "endpoint": "raw CITE-seq protein_expression CLR values",
            "endpoint_used_in_rna_features": False,
            "outer_split": "leave one complete genotype out",
            "panel_selection": (
                "greedy residual-correlation coverage on donor-out-of-fold RNA residuals "
                "from outer-training cells only"
            ),
            "n_total_mapped_proteins": int(proteins.shape[1]),
            "panel_size": args.panel_size,
            "n_unmeasured_proteins": int(proteins.shape[1] - args.panel_size),
            "assay_reduction_fraction": float(1.0 - args.panel_size / proteins.shape[1]),
            "success_gate": {
                "unmeasured_protein_spearman_delta_minimum": 0.03,
                "or_effect_spearman_delta_minimum": 0.05,
                "paired_genotype_bootstrap_ci_must_exclude_zero": True,
                "must_beat_median_random_panel_on_complete_profile": True,
                "random_comparison_ci_must_exclude_zero_for_complete_profile_or_effect": True,
            },
        },
        "strategy_metrics": _strategy_summary(
            metrics, replicates=args.bootstrap_replicates, seed=args.seed
        ),
        "paired_deltas_selected_panel_vs_rna_only": deltas,
        "paired_deltas_selected_panel_vs_random_panel": versus_random,
        "decision": {
            "reconstruction_gate_passed": reconstruction_pass,
            "effect_gate_passed": effect_pass,
            "random_panel_gate_passed": bool(
                random_delta["mean"] > 0.0
                and (
                    random_delta["ci95_low"] > 0.0
                    or random_effect_delta["ci95_low"] > 0.0
                )
            ),
            "application_passed": bool(
                (reconstruction_pass or effect_pass)
                and random_delta["mean"] > 0.0
                and (
                    random_delta["ci95_low"] > 0.0
                    or random_effect_delta["ci95_low"] > 0.0
                )
            ),
        },
        "deployment_panel": deployment_panel.to_dict("records"),
        "selection_frequency": selection_frequency.to_dict("records"),
    }
    return metrics, panels, deployment_panel, summary


def write_outputs(
    metrics: pd.DataFrame,
    panels: pd.DataFrame,
    deployment_panel: pd.DataFrame,
    summary: dict[str, object],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "per_donor_metrics.csv", index=False)
    panels.to_csv(output_dir / "per_fold_panels.csv", index=False)
    deployment_panel.to_csv(output_dir / "deployment_panel.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    selected = summary["strategy_metrics"]["residual_greedy|rna_plus_panel"]
    baseline = summary["strategy_metrics"]["residual_greedy|rna_only"]
    random = summary["strategy_metrics"]["random|rna_plus_panel"]
    decision = summary["decision"]
    lines = [
        "# RNA plus minimal antibody panel",
        "",
        f"Panel: {summary['protocol']['panel_size']} of "
        f"{summary['protocol']['n_total_mapped_proteins']} mapped proteins; "
        f"assay reduction {summary['protocol']['assay_reduction_fraction']:.1%}.",
        "",
        "| Endpoint | RNA only | RNA + selected panel | RNA + random panel |",
        "|---|---:|---:|---:|",
        (
            "| Unmeasured protein macro-Spearman | "
            f"{baseline['protein_macro_spearman']['mean']:.3f} | "
            f"{selected['protein_macro_spearman']['mean']:.3f} | "
            f"{random['protein_macro_spearman']['mean']:.3f} |"
        ),
        (
            "| Complete profile macro-Spearman | "
            f"{baseline['complete_profile_macro_spearman']['mean']:.3f} | "
            f"{selected['complete_profile_macro_spearman']['mean']:.3f} | "
            f"{random['complete_profile_macro_spearman']['mean']:.3f} |"
        ),
        (
            "| Matched-B6 effect Spearman | "
            f"{baseline['matched_b6_effect_spearman']['mean']:.3f} | "
            f"{selected['matched_b6_effect_spearman']['mean']:.3f} | "
            f"{random['matched_b6_effect_spearman']['mean']:.3f} |"
        ),
        "",
        f"Application passed: **{decision['application_passed']}**",
        "",
        "Deployment panel: "
        + ", ".join(row["protein"] for row in summary["deployment_panel"]),
    ]
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    outputs = evaluate(args)
    write_outputs(*outputs, args.output_dir)
    print((args.output_dir / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
