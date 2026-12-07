from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from .graph import adjacency, load_graph
from .propagation import propagate_regression
from .statistics import bootstrap_mean_ci


def _spearman(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first)
    second = np.asarray(second)
    if first.size < 3 or np.ptp(first) < 1e-12 or np.ptp(second) < 1e-12:
        return float("nan")
    return float(spearmanr(first, second).statistic)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Leave-one-organ-out Reactome pathway reconstruction")
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _cell_type_mean(
    targets: np.ndarray,
    cell_types: np.ndarray,
    train: np.ndarray,
    query: np.ndarray,
) -> np.ndarray:
    prediction = np.broadcast_to(targets[train].mean(axis=0), targets.shape).copy()
    for cell_type in sorted(set(cell_types[train].tolist())):
        source = train & (cell_types == cell_type)
        destination = query & (cell_types == cell_type)
        if source.any() and destination.any():
            prediction[destination] = targets[source].mean(axis=0)
    prediction[train] = targets[train]
    return prediction


def evaluate(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, object]]:
    graph = load_graph(str(args.graph))
    obs = graph.obs.sort_values("graph_index").reset_index(drop=True)
    payload = np.load(args.scores, allow_pickle=False)
    targets = payload["scores"].astype(np.float64)
    stable_ids = payload["stable_ids"].astype(str)
    names = payload["names"].astype(str)
    if targets.shape != (int(graph.num_nodes), len(stable_ids)):
        raise ValueError("Pathway score shape does not match graph")

    domains = obs.domain.astype(str).to_numpy()
    cell_types = obs.cell_type.astype(str).to_numpy()
    features = graph.x.detach().cpu().numpy()
    matrices = {
        "mnn": adjacency(graph, include_edge_types={"intra_organ_mnn"}),
        "ontology": adjacency(graph, include_edge_types={"cell_type_ontology"}),
        "dogma": adjacency(graph),
    }
    rows: list[dict[str, object]] = []
    for held_out in sorted(set(domains.tolist())):
        query = domains == held_out
        train = ~query
        predictions: dict[str, np.ndarray] = {}
        for method, matrix in matrices.items():
            prediction, _ = propagate_regression(matrix, targets, train, max_iter=args.max_iter)
            predictions[method] = np.asarray(prediction)
        predictions["cell_type_mean"] = _cell_type_mean(targets, cell_types, train, query)
        ridge = Ridge(alpha=10.0)
        ridge.fit(features[train], targets[train])
        ridge_prediction = np.empty_like(targets)
        ridge_prediction[train] = targets[train]
        ridge_prediction[query] = ridge.predict(features[query])
        predictions["pca_ridge"] = ridge_prediction

        for method, prediction in predictions.items():
            for column, (stable_id, name) in enumerate(zip(stable_ids, names)):
                truth = targets[query, column]
                estimate = prediction[query, column]
                train_iqr = float(np.subtract(*np.quantile(targets[train, column], [0.75, 0.25])))
                cell_rho = _spearman(truth, estimate)

                query_frame = pd.DataFrame(
                    {"cell_type": cell_types[query], "truth": truth, "prediction": estimate}
                )
                grouped = query_frame.groupby("cell_type").agg(
                    truth=("truth", "mean"),
                    prediction=("prediction", "mean"),
                    cells=("truth", "size"),
                )
                grouped = grouped[grouped.cells >= 5]
                pseudobulk_rho = (
                    _spearman(grouped.truth.to_numpy(), grouped.prediction.to_numpy())
                    if len(grouped) >= 5
                    else float("nan")
                )
                rows.append(
                    {
                        "held_out_organ": held_out,
                        "method": method,
                        "pathway_id": stable_id,
                        "pathway_name": name,
                        "n_query_cells": int(query.sum()),
                        "n_query_cell_types": int(len(grouped)),
                        "cell_spearman": cell_rho,
                        "cell_type_pseudobulk_spearman": pseudobulk_rho,
                        "mae_over_train_iqr": float(
                            np.mean(np.abs(truth - estimate)) / max(train_iqr, 1e-8)
                        ),
                    }
                )

    metrics = pd.DataFrame(rows)
    summary: dict[str, object] = {
        "protocol": {
            "outer_split": "leave_one_organ_out",
            "query_cell_type_annotation": "available to DOGMA ontology prior",
            "target_genes_in_node_features": False,
            "pathways": int(len(stable_ids)),
            "organs": int(len(set(domains.tolist()))),
        },
        "metrics": {},
        "paired_deltas_vs_cell_type_mean": {},
    }
    metric_names = ["cell_spearman", "cell_type_pseudobulk_spearman", "mae_over_train_iqr"]
    for method, frame in metrics.groupby("method"):
        summary["metrics"][str(method)] = {
            metric: bootstrap_mean_ci(
                frame[metric].to_numpy(),
                replicates=args.bootstrap_replicates,
                seed=args.seed,
            )
            for metric in metric_names
        }

    index = ["held_out_organ", "pathway_id"]
    baseline = metrics[metrics.method == "cell_type_mean"].set_index(index)
    for method in sorted(set(metrics.method) - {"cell_type_mean"}):
        frame = metrics[metrics.method == method].set_index(index)
        common = baseline.index.intersection(frame.index)
        for metric in metric_names:
            sign = -1.0 if metric == "mae_over_train_iqr" else 1.0
            delta = sign * (frame.loc[common, metric] - baseline.loc[common, metric]).to_numpy(dtype=float)
            summary["paired_deltas_vs_cell_type_mean"][f"{method}|{metric}"] = bootstrap_mean_ci(
                delta,
                replicates=args.bootstrap_replicates,
                seed=args.seed,
            )
    return metrics, summary


def write_outputs(metrics: pd.DataFrame, summary: dict[str, object], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "per_pathway_metrics.csv", index=False)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        "# Leave-one-organ-out Reactome reconstruction",
        "",
        "All target pathway genes are excluded before PCA and graph construction.",
        "",
        "| Method | Metric | Mean | 95% pathway-organ bootstrap CI | n |",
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
    metrics, summary = evaluate(args)
    write_outputs(metrics, summary, args.output_dir)
    print((args.output_dir / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
