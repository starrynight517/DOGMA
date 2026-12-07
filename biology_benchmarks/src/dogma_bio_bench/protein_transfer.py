from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors

from .graph import adjacency, load_graph
from .propagation import propagate_regression
from .statistics import bootstrap_mean_ci


TECHNICAL_PROTEIN_PATTERNS = ("CD45.1", "CD45.2", "H-2KbboundtoSIINFEKL")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RNA-only graph prediction of independent CITE-seq proteins")
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--mouse-h5ad", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--knn-k", type=int, default=15)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--marker-k", type=int, default=10)
    parser.add_argument(
        "--strata-column",
        default="cell_type",
        help="Observation column used only to form marker/effect pseudobulks.",
    )
    parser.add_argument(
        "--split-unit",
        choices=("donor", "genotype"),
        default="donor",
        help="Hold out one donor, or all donors from one non-B6 genotype.",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _protein_name(value: object) -> str:
    text = str(value)
    text = re.sub(r"^ADT_", "", text)
    text = re.sub(r"_A\d+$", "", text)
    return text


def _clr(counts: np.ndarray) -> np.ndarray:
    logged = np.log1p(np.asarray(counts, dtype=np.float64))
    return logged - logged.mean(axis=1, keepdims=True)


def _weighted_knn_regression(
    train_features: np.ndarray,
    query_features: np.ndarray,
    train_targets: np.ndarray,
    *,
    k: int,
) -> np.ndarray:
    actual_k = min(k, len(train_features))
    model = NearestNeighbors(n_neighbors=actual_k, metric="cosine").fit(train_features)
    distances, indices = model.kneighbors(query_features)
    weights = np.maximum(1.0 - distances, 0.0) + 1e-6
    weights /= weights.sum(axis=1, keepdims=True)
    return np.einsum("qk,qkp->qp", weights, train_targets[indices])


def _group_mean_prediction(
    train_targets: np.ndarray,
    train_groups: np.ndarray,
    query_groups: np.ndarray,
) -> np.ndarray:
    fallback = train_targets.mean(axis=0)
    means = {
        group: train_targets[train_groups == group].mean(axis=0)
        for group in np.unique(train_groups)
    }
    return np.stack([means.get(group, fallback) for group in query_groups])


def _finite_spearman(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    if first.size < 3 or np.std(first) < 1e-10 or np.std(second) < 1e-10:
        return float("nan")
    return float(spearmanr(first, second).statistic)


def _safe_nanmean(values: list[float]) -> float:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return float(finite.mean()) if finite.size else float("nan")


def _strata_labels(
    obs: pd.DataFrame,
    features: np.ndarray,
    specification: str,
    *,
    seed: int,
) -> np.ndarray:
    prefix = "rna_kmeans_"
    if specification.startswith(prefix):
        n_clusters = int(specification.removeprefix(prefix))
        if n_clusters < 2:
            raise ValueError("RNA k-means strata require at least two clusters")
        labels = KMeans(n_clusters=n_clusters, random_state=seed, n_init=20).fit_predict(features)
        return np.asarray([f"K{label}" for label in labels], dtype=object)
    if specification not in obs.columns:
        raise KeyError(f"Missing requested strata column: {specification}")
    return obs[specification].astype(str).to_numpy()


def _prediction_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    train_targets: np.ndarray,
    cell_types: np.ndarray,
    *,
    marker_k: int,
    protein_mask: np.ndarray,
) -> dict[str, float]:
    truth = truth[:, protein_mask]
    prediction = prediction[:, protein_mask]
    train_targets = train_targets[:, protein_mask]
    per_protein = [
        _finite_spearman(truth[:, index], prediction[:, index])
        for index in range(truth.shape[1])
    ]
    per_cell = [
        _finite_spearman(truth[index], prediction[index])
        for index in range(truth.shape[0])
    ]
    scale = np.std(train_targets, axis=0)
    scale[scale < 1e-6] = 1.0

    types = sorted(np.unique(cell_types).tolist())
    truth_type = np.stack([truth[cell_types == label].mean(axis=0) for label in types])
    prediction_type = np.stack([prediction[cell_types == label].mean(axis=0) for label in types])
    truth_marker = truth_type - truth_type.mean(axis=0, keepdims=True)
    prediction_marker = prediction_type - prediction_type.mean(axis=0, keepdims=True)
    per_type_marker_spearman = [
        _finite_spearman(truth_marker[index], prediction_marker[index])
        for index in range(len(types))
    ]
    top_overlap = []
    for index in range(len(types)):
        actual_k = min(marker_k, truth_marker.shape[1])
        true_top = set(np.argsort(truth_marker[index])[-actual_k:].tolist())
        predicted_top = set(np.argsort(prediction_marker[index])[-actual_k:].tolist())
        top_overlap.append(len(true_top & predicted_top) / actual_k)
    return {
        "protein_macro_spearman": _safe_nanmean(per_protein),
        "cell_macro_spearman": _safe_nanmean(per_cell),
        "mae_over_train_sd": float(np.mean(np.abs(truth - prediction) / scale[None, :])),
        "cell_type_marker_spearman": _safe_nanmean(per_type_marker_spearman),
        "cell_type_top_marker_precision": float(np.mean(top_overlap)),
    }


def _effect_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    query_types: np.ndarray,
    b6_targets: np.ndarray,
    b6_types: np.ndarray,
    *,
    marker_k: int,
    protein_mask: np.ndarray,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    common = sorted(set(query_types.tolist()) & set(b6_types.tolist()))
    truth_effects = []
    predicted_effects = []
    records = []
    for label in common:
        baseline = b6_targets[b6_types == label].mean(axis=0)
        truth_effect = truth[query_types == label].mean(axis=0) - baseline
        predicted_effect = prediction[query_types == label].mean(axis=0) - baseline
        truth_effects.append(truth_effect)
        predicted_effects.append(predicted_effect)
        records.append((label, truth_effect, predicted_effect))
    truth_effect = np.stack(truth_effects)[:, protein_mask]
    predicted_effect = np.stack(predicted_effects)[:, protein_mask]
    top_overlap = []
    top_sign = []
    actual_k = min(marker_k, truth_effect.shape[1])
    for index in range(len(common)):
        true_top = np.argsort(np.abs(truth_effect[index]))[-actual_k:]
        predicted_top = set(np.argsort(np.abs(predicted_effect[index]))[-actual_k:].tolist())
        overlap = [item for item in true_top if int(item) in predicted_top]
        top_overlap.append(len(overlap) / actual_k)
        top_sign.append(
            float(np.mean(np.sign(truth_effect[index, overlap]) == np.sign(predicted_effect[index, overlap])))
            if overlap
            else 0.0
        )
    metrics = {
        "matched_b6_effect_spearman": _finite_spearman(truth_effect.ravel(), predicted_effect.ravel()),
        "matched_b6_top_effect_precision": float(np.mean(top_overlap)),
        "matched_b6_top_effect_sign": float(np.mean(top_sign)),
    }
    return metrics, records


def _embed_targets(mouse_targets: np.ndarray, mouse_nodes: np.ndarray, n_nodes: int) -> np.ndarray:
    targets = np.zeros((n_nodes, mouse_targets.shape[1]), dtype=np.float64)
    targets[mouse_nodes] = mouse_targets
    return targets


def evaluate(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    graph = load_graph(str(args.graph))
    obs = graph.obs.sort_values("graph_index").reset_index(drop=True)
    species = obs.species.astype(str).to_numpy()
    mouse_nodes = np.flatnonzero(species == "Mus_musculus")
    mouse_obs = obs.iloc[mouse_nodes].reset_index(drop=True)
    sampled_rows = mouse_obs.sampled_h5ad_row.to_numpy(dtype=np.int64)

    adata = ad.read_h5ad(args.mouse_h5ad, backed="r")
    try:
        raw_proteins = np.asarray(adata.obsm["protein_expression"])[sampled_rows]
        protein_names = np.asarray([_protein_name(value) for value in adata.uns["protein_names"]], dtype=object)
    finally:
        adata.file.close()
    proteins = _clr(raw_proteins)
    functional_mask = np.asarray(
        [not any(pattern in name for pattern in TECHNICAL_PROTEIN_PATTERNS) for name in protein_names],
        dtype=bool,
    )
    donors = mouse_obs.donor_id.astype(str).to_numpy()
    genotypes = mouse_obs.genotype.astype(str).to_numpy()
    experiments = mouse_obs.Experiment.astype(str).to_numpy()
    features = graph.x[mouse_nodes].detach().cpu().numpy().astype(np.float64)
    cell_types = _strata_labels(mouse_obs, features, args.strata_column, seed=args.seed)
    all_targets = _embed_targets(proteins, mouse_nodes, int(graph.num_nodes))

    local_mnn = adjacency(
        graph,
        include_edge_types={"intra_species_mnn"},
        nodes=mouse_nodes,
    )
    full_expression = adjacency(
        graph,
        include_edge_types={"intra_species_mnn", "cross_species_expression"},
    )
    metric_rows = []
    effect_rows = []
    if args.split_unit == "donor":
        folds = [(held_out, donors == held_out) for held_out in sorted(np.unique(donors).tolist())]
    else:
        folds = [
            (held_out, genotypes == held_out)
            for held_out in sorted(set(genotypes.tolist()) - {"B6"})
        ]

    for held_out, query_local in folds:
        train_local = ~query_local
        query_global = np.zeros(int(graph.num_nodes), dtype=bool)
        train_global = np.zeros(int(graph.num_nodes), dtype=bool)
        query_global[mouse_nodes[query_local]] = True
        train_global[mouse_nodes[train_local]] = True

        predictions: dict[str, np.ndarray] = {}
        local_prediction, local_diagnostics = propagate_regression(
            local_mnn,
            proteins,
            train_local,
            max_iter=args.max_iter,
        )
        predictions["mouse_mnn_graph"] = np.asarray(local_prediction)[query_local]

        expression_prediction, expression_diagnostics = propagate_regression(
            full_expression,
            all_targets,
            train_global,
            max_iter=args.max_iter,
        )
        predictions["dogma_expression_graph"] = np.asarray(expression_prediction)[query_global]

        dogma_matrix = adjacency(
            graph,
            query_nodes=np.flatnonzero(query_global),
            hide_query_ontology=True,
        )
        dogma_prediction, dogma_diagnostics = propagate_regression(
            dogma_matrix,
            all_targets,
            train_global,
            max_iter=args.max_iter,
        )
        predictions["dogma"] = np.asarray(dogma_prediction)[query_global]

        ridge = Ridge(alpha=args.ridge_alpha)
        ridge.fit(features[train_local], proteins[train_local])
        predictions["pca_ridge"] = ridge.predict(features[query_local])
        predictions["pca_knn"] = _weighted_knn_regression(
            features[train_local],
            features[query_local],
            proteins[train_local],
            k=args.knn_k,
        )
        predictions["global_mean"] = np.broadcast_to(
            proteins[train_local].mean(axis=0),
            (int(query_local.sum()), proteins.shape[1]),
        ).copy()
        strata_oracle_name = (
            "cell_type_mean_oracle"
            if args.strata_column == "cell_type"
            else "rna_cluster_mean_oracle"
        )
        predictions[strata_oracle_name] = _group_mean_prediction(
            proteins[train_local],
            cell_types[train_local],
            cell_types[query_local],
        )
        predictions["genotype_mean_oracle"] = _group_mean_prediction(
            proteins[train_local],
            genotypes[train_local],
            genotypes[query_local],
        )

        query_donors = donors[query_local]
        for held_out_donor in sorted(np.unique(query_donors).tolist()):
            donor_query = query_donors == held_out_donor
            truth = proteins[query_local][donor_query]
            genotype = str(genotypes[query_local][donor_query][0])
            experiment = str(experiments[query_local][donor_query][0])
            b6 = train_local & (genotypes == "B6") & (experiments == experiment)
            if not b6.any():
                b6 = train_local & (genotypes == "B6")
            for method, fold_prediction in predictions.items():
                prediction = fold_prediction[donor_query]
                metrics = _prediction_metrics(
                    truth,
                    prediction,
                    proteins[train_local],
                    cell_types[query_local][donor_query],
                    marker_k=args.marker_k,
                    protein_mask=functional_mask,
                )
                if genotype != "B6" and b6.any():
                    effect_metrics, records = _effect_metrics(
                        truth,
                        prediction,
                        cell_types[query_local][donor_query],
                        proteins[b6],
                        cell_types[b6],
                        marker_k=args.marker_k,
                        protein_mask=functional_mask,
                    )
                    metrics.update(effect_metrics)
                    for label, true_effect, predicted_effect in records:
                        for protein_index, protein_name in enumerate(protein_names):
                            if not functional_mask[protein_index]:
                                continue
                            effect_rows.append(
                                {
                                    "held_out_fold": held_out,
                                    "held_out_donor": held_out_donor,
                                    "genotype": genotype,
                                    "experiment": experiment,
                                    "method": method,
                                    "strata_column": args.strata_column,
                                    "stratum": label,
                                    "cell_type": label,
                                    "protein": protein_name,
                                    "true_effect": float(true_effect[protein_index]),
                                    "predicted_effect": float(predicted_effect[protein_index]),
                                }
                            )
                metric_rows.append(
                    {
                        "held_out_fold": held_out,
                        "held_out_donor": held_out_donor,
                        "genotype": genotype,
                        "experiment": experiment,
                        "method": method,
                        "strata_column": args.strata_column,
                        "n_query": int(donor_query.sum()),
                        **metrics,
                        "iterations": {
                            "mouse_mnn_graph": local_diagnostics["iterations"],
                            "dogma_expression_graph": expression_diagnostics["iterations"],
                            "dogma": dogma_diagnostics["iterations"],
                        }.get(method, 0),
                        "final_delta": {
                            "mouse_mnn_graph": local_diagnostics["final_delta"],
                            "dogma_expression_graph": expression_diagnostics["final_delta"],
                            "dogma": dogma_diagnostics["final_delta"],
                        }.get(method, 0.0),
                    }
                )
        print(
            f"completed protein fold {args.split_unit}={held_out} cells={int(query_local.sum())}",
            flush=True,
        )

    metrics = pd.DataFrame(metric_rows)
    effects = pd.DataFrame(effect_rows)
    metric_names = [
        "protein_macro_spearman",
        "cell_macro_spearman",
        "mae_over_train_sd",
        "cell_type_marker_spearman",
        "cell_type_top_marker_precision",
        "matched_b6_effect_spearman",
        "matched_b6_top_effect_precision",
        "matched_b6_top_effect_sign",
    ]
    inference_column = "held_out_donor" if args.split_unit == "donor" else "genotype"
    summary: dict[str, object] = {
        "protocol": {
            "endpoint": "raw CITE-seq protein_expression",
            "endpoint_used_in_graph": False,
            "totalvi_denoised_proteins_used": False,
            "outer_split": f"leave one biological {args.split_unit} out",
            "inference_unit": inference_column,
            "effect_stratification": args.strata_column,
            "query_ontology_edges": "removed",
            "functional_proteins": int(functional_mask.sum()),
            "excluded_technical_proteins": protein_names[~functional_mask].tolist(),
            "donors": int(len(np.unique(donors))),
        },
        "metrics": {},
        "paired_deltas_vs_pca_knn": {},
        "paired_deltas_vs_pca_ridge": {},
    }
    for method, frame in metrics.groupby("method"):
        summary["metrics"][method] = {}
        for metric in metric_names:
            values = frame.groupby(inference_column)[metric].mean().dropna().to_numpy(dtype=float)
            if values.size:
                summary["metrics"][method][metric] = bootstrap_mean_ci(
                    values,
                    replicates=args.bootstrap_replicates,
                    seed=args.seed,
                )
    for baseline_method in ("pca_knn", "pca_ridge"):
        summary_key = f"paired_deltas_vs_{baseline_method}"
        baseline = (
            metrics[metrics.method == baseline_method]
            .groupby(inference_column)[metric_names]
            .mean()
        )
        for method in sorted(set(metrics.method) - {baseline_method}):
            frame = (
                metrics[metrics.method == method]
                .groupby(inference_column)[metric_names]
                .mean()
            )
            common = baseline.index.intersection(frame.index)
            for metric in metric_names:
                available = common[
                    baseline.loc[common, metric].notna() & frame.loc[common, metric].notna()
                ]
                if available.empty:
                    continue
                sign = -1.0 if metric == "mae_over_train_sd" else 1.0
                delta = sign * (
                    frame.loc[available, metric].to_numpy(dtype=float)
                    - baseline.loc[available, metric].to_numpy(dtype=float)
                )
                summary[summary_key][f"{method}|{metric}"] = bootstrap_mean_ci(
                    delta,
                    replicates=args.bootstrap_replicates,
                    seed=args.seed,
                )
    return metrics, effects, summary


def write_outputs(
    metrics: pd.DataFrame,
    effects: pd.DataFrame,
    summary: dict[str, object],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "per_donor_metrics.csv", index=False)
    effects.to_csv(output_dir / "per_donor_protein_effects.csv", index=False)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        "# Independent CITE-seq protein transfer",
        "",
        "Raw proteins are never used in graph construction. Query-donor ontology edges are removed.",
        "",
        f"Outer split: {summary['protocol']['outer_split']}.",
        "",
        "| Method | Metric | Mean | 95% outer-unit bootstrap CI | n units |",
        "|---|---|---:|---:|---:|",
    ]
    for method, metric_map in summary["metrics"].items():
        for metric, values in metric_map.items():
            lines.append(
                f"| {method} | {metric} | {values['mean']:.4f} | "
                f"[{values['ci95_low']:.4f}, {values['ci95_high']:.4f}] | {values['n']} |"
            )
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    metrics, effects, summary = evaluate(args)
    write_outputs(metrics, effects, summary, args.output_dir)
    print((args.output_dir / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
