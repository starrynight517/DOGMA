from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import kendalltau, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, f1_score

from .graph import adjacency, cosine_knn_adjacency, load_graph
from .propagation import propagate_classification, propagate_regression
from .statistics import bootstrap_mean_ci


METHOD_EDGE_TYPES = {
    "mnn": {"intra_species_mnn"},
    "expression": {"intra_species_mnn", "cross_species_expression"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Donor-held-out mouse thymus trajectory validation")
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _embed_subgraph(local: sp.csr_matrix, nodes: np.ndarray, n_nodes: int) -> sp.csr_matrix:
    coo = local.tocoo()
    return sp.coo_matrix(
        (coo.data, (nodes[coo.row], nodes[coo.col])),
        shape=(n_nodes, n_nodes),
    ).tocsr()


def _finite_text(series: pd.Series) -> np.ndarray:
    values = series.astype(object).to_numpy()
    return np.asarray(
        ["" if pd.isna(value) or str(value).lower() in {"nan", "na"} else str(value) for value in values],
        dtype=object,
    )


def evaluate(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, object]]:
    graph = load_graph(str(args.graph))
    obs = graph.obs.sort_values("graph_index").reset_index(drop=True)
    if not np.array_equal(obs["graph_index"].to_numpy(), np.arange(len(obs))):
        raise ValueError("obs.graph_index is not a dense node ordering")

    mouse = obs["species"].astype(str).eq("Mus_musculus").to_numpy()
    pseudotime = pd.to_numeric(obs["mean_pseudotime"], errors="coerce").to_numpy(dtype=np.float64)
    donor = _finite_text(obs["donor_id"])
    lineage = _finite_text(obs["Lineage_by_genotypeSlingshot"])
    mouse_nodes = np.flatnonzero(mouse & np.isfinite(pseudotime))
    donors = sorted(set(donor[mouse_nodes].tolist()) - {""})
    if len(donors) < 3:
        raise ValueError("At least three mouse donors are required")

    n_nodes = int(graph.num_nodes)
    fixed_adjacencies = {
        method: adjacency(graph, include_edge_types=edge_types)
        for method, edge_types in METHOD_EDGE_TYPES.items()
    }
    local_knn = cosine_knn_adjacency(graph.x[mouse_nodes].detach().cpu().numpy(), k=15)
    fixed_adjacencies["pca_knn"] = _embed_subgraph(local_knn, mouse_nodes, n_nodes)

    rows: list[dict[str, object]] = []
    for held_out in donors:
        query = mouse & (donor == held_out) & np.isfinite(pseudotime)
        train = mouse & (donor != held_out) & np.isfinite(pseudotime)
        query_nodes = np.flatnonzero(query)
        fold_adjacencies = dict(fixed_adjacencies)
        fold_adjacencies["dogma"] = adjacency(
            graph,
            query_nodes=query_nodes,
            hide_query_ontology=True,
        )

        for method, matrix in fold_adjacencies.items():
            prediction, diagnostics = propagate_regression(
                matrix,
                pseudotime,
                train,
                max_iter=args.max_iter,
            )
            truth = pseudotime[query]
            estimate = np.asarray(prediction)[query]
            train_iqr = float(np.subtract(*np.quantile(pseudotime[train], [0.75, 0.25])))
            rows.append(
                {
                    "task": "continuous_pseudotime",
                    "method": method,
                    "held_out_donor": held_out,
                    "n_test": int(query.sum()),
                    "spearman": float(spearmanr(truth, estimate).statistic),
                    "kendall_tau": float(kendalltau(truth, estimate).statistic),
                    "mae_over_train_iqr": float(np.mean(np.abs(truth - estimate)) / max(train_iqr, 1e-8)),
                    **diagnostics,
                }
            )

        ridge = Ridge(alpha=10.0)
        features = graph.x.detach().cpu().numpy()
        ridge.fit(features[train], pseudotime[train])
        estimate = ridge.predict(features[query])
        truth = pseudotime[query]
        train_iqr = float(np.subtract(*np.quantile(pseudotime[train], [0.75, 0.25])))
        rows.append(
            {
                "task": "continuous_pseudotime",
                "method": "pca_ridge",
                "held_out_donor": held_out,
                "n_test": int(query.sum()),
                "spearman": float(spearmanr(truth, estimate).statistic),
                "kendall_tau": float(kendalltau(truth, estimate).statistic),
                "mae_over_train_iqr": float(np.mean(np.abs(truth - estimate)) / max(train_iqr, 1e-8)),
                "iterations": 0,
                "final_delta": 0.0,
            }
        )

        lineage_train = train & (lineage != "")
        lineage_query = query & (lineage != "")
        classes = np.asarray(sorted(set(lineage[lineage_train].tolist())), dtype=object)
        if lineage_query.sum() >= 10 and classes.size >= 2:
            for method, matrix in fold_adjacencies.items():
                predicted, _, diagnostics = propagate_classification(
                    matrix,
                    lineage,
                    lineage_train,
                    classes=classes,
                    max_iter=args.max_iter,
                )
                rows.append(
                    {
                        "task": "cd4_cd8_branch",
                        "method": method,
                        "held_out_donor": held_out,
                        "n_test": int(lineage_query.sum()),
                        "accuracy": float(accuracy_score(lineage[lineage_query], predicted[lineage_query])),
                        "macro_f1": float(
                            f1_score(lineage[lineage_query], predicted[lineage_query], labels=classes, average="macro")
                        ),
                        **diagnostics,
                    }
                )

    metrics = pd.DataFrame(rows)
    summary: dict[str, object] = {
        "protocol": {
            "benchmark": "graph3_mouse_thymus",
            "outer_split": "leave_one_donor_out",
            "query_ontology_edges": "removed",
            "pseudotime_source": "source Slingshot field, never used in graph construction",
            "n_donors": len(donors),
            "n_mouse_cells": int(mouse_nodes.size),
        },
        "metrics": {},
        "paired_deltas_vs_mnn": {},
    }
    for task, task_frame in metrics.groupby("task"):
        task_summary: dict[str, object] = {}
        numeric_metrics = [
            column
            for column in ("spearman", "kendall_tau", "mae_over_train_iqr", "accuracy", "macro_f1")
            if column in task_frame.columns
        ]
        for method, method_frame in task_frame.groupby("method"):
            task_summary[str(method)] = {
                metric: bootstrap_mean_ci(
                    method_frame[metric].to_numpy(),
                    replicates=args.bootstrap_replicates,
                    seed=args.seed,
                )
                for metric in numeric_metrics
                if method_frame[metric].notna().any()
            }
        summary["metrics"][str(task)] = task_summary

        if "mnn" in set(task_frame["method"]):
            base = task_frame[task_frame.method == "mnn"].set_index("held_out_donor")
            for method in sorted(set(task_frame.method) - {"mnn"}):
                other = task_frame[task_frame.method == method].set_index("held_out_donor")
                common = base.index.intersection(other.index)
                for metric in numeric_metrics:
                    if metric not in base or metric not in other:
                        continue
                    sign = -1.0 if metric == "mae_over_train_iqr" else 1.0
                    delta = sign * (other.loc[common, metric] - base.loc[common, metric]).to_numpy(dtype=float)
                    summary["paired_deltas_vs_mnn"][f"{task}|{method}|{metric}"] = bootstrap_mean_ci(
                        delta,
                        replicates=args.bootstrap_replicates,
                        seed=args.seed,
                    )
    return metrics, summary


def write_outputs(metrics: pd.DataFrame, summary: dict[str, object], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "per_donor_metrics.csv", index=False)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [
        "# Donor-held-out mouse thymus trajectory",
        "",
        "Query-donor ontology edges are removed before evaluation.",
        "",
        "| Task | Method | Metric | Mean | 95% bootstrap CI | n donors |",
        "|---|---|---|---:|---:|---:|",
    ]
    for task, methods in summary["metrics"].items():
        for method, metric_map in methods.items():
            for metric, values in metric_map.items():
                lines.append(
                    f"| {task} | {method} | {metric} | {values['mean']:.4f} | "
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
