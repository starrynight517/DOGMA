from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from .expression import bridge_expression_features, load_expression
from .graph import adjacency, load_graph
from .propagation import propagate_classification
from .statistics import bootstrap_mean_ci


TASKS = {
    "graph1": (
        ("Pan_troglodytes", "Callithrix_jacchus"),
        ("Callithrix_jacchus", "Pan_troglodytes"),
    ),
    "graph3": (
        ("Macaca_mulatta", "Callithrix_jacchus"),
        ("Callithrix_jacchus", "Macaca_mulatta"),
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ontology-free few-shot cross-species semantic transfer")
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--benchmark", choices=sorted(TASKS), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=[1, 3, 5, 10, 20])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(41, 61)))
    parser.add_argument("--max-iter", type=int, default=150)
    parser.add_argument("--knn-k", type=int, default=20)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    return parser.parse_args()


def _domain_pkl(graph, domain: str, data_root: Path) -> Path:
    return data_root / graph.raw_expression_pkl_by_domain[domain]["file"]


def _cosine_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    return matrix / norms


def _knn_from_similarity(
    similarity: np.ndarray,
    reference_labels: np.ndarray,
    selected: np.ndarray,
    classes: np.ndarray,
    *,
    k: int,
) -> np.ndarray:
    selected_similarity = similarity[:, selected]
    actual_k = min(k, selected.size)
    if actual_k < selected.size:
        neighbors = np.argpartition(selected_similarity, -actual_k, axis=1)[:, -actual_k:]
    else:
        neighbors = np.broadcast_to(np.arange(selected.size), (similarity.shape[0], selected.size))
    weights = np.take_along_axis(selected_similarity, neighbors, axis=1)
    weights = np.maximum(weights, 0.0) + 1e-6
    selected_labels = reference_labels[selected]
    class_to_index = {label: index for index, label in enumerate(classes.tolist())}
    neighbor_classes = np.vectorize(class_to_index.__getitem__, otypes=[np.int64])(selected_labels[neighbors])
    scores = np.zeros((similarity.shape[0], classes.size), dtype=np.float64)
    rows = np.repeat(np.arange(similarity.shape[0]), actual_k)
    np.add.at(scores, (rows, neighbor_classes.reshape(-1)), weights.reshape(-1))
    return classes[np.argmax(scores, axis=1)]


def _prototype_predict(
    reference: np.ndarray,
    query_normalized: np.ndarray,
    reference_labels: np.ndarray,
    selected: np.ndarray,
    classes: np.ndarray,
) -> np.ndarray:
    prototypes = np.stack(
        [reference[selected[reference_labels[selected] == label]].mean(axis=0) for label in classes]
    )
    prototypes = _cosine_rows(prototypes)
    return classes[np.argmax(query_normalized @ prototypes.T, axis=1)]


def _scores(truth: np.ndarray, prediction: np.ndarray, classes: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(truth, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "macro_f1": float(f1_score(truth, prediction, labels=classes, average="macro", zero_division=0)),
    }


def evaluate(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    graph = load_graph(str(args.graph))
    obs = graph.obs.sort_values("graph_index").reset_index(drop=True)
    metric_rows = []
    selection_rows = []
    for reference_species, query_species in TASKS[args.benchmark]:
        pair_nodes = np.flatnonzero(obs.species.astype(str).isin([reference_species, query_species]).to_numpy())
        pair_obs = obs.iloc[pair_nodes].reset_index(drop=True)
        reference = pair_obs.species.astype(str).eq(reference_species).to_numpy()
        query = pair_obs.species.astype(str).eq(query_species).to_numpy()
        reference_labels = pair_obs.loc[reference, "cell_type"].astype(str).to_numpy(dtype=object)
        query_labels = pair_obs.loc[query, "cell_type"].astype(str).to_numpy(dtype=object)
        classes = np.asarray(sorted(set(reference_labels.tolist())), dtype=object)
        if not np.isin(query_labels, classes).all():
            raise ValueError(f"Unseen query class in {reference_species}->{query_species}")

        matrix = adjacency(
            graph,
            include_edge_types={"intra_species_mnn", "cross_species_expression"},
            nodes=pair_nodes,
        )
        reference_payload = load_expression(_domain_pkl(graph, reference_species, args.data_root))
        query_payload = load_expression(_domain_pkl(graph, query_species, args.data_root))
        reference_features, query_features, feature_diagnostics = bridge_expression_features(
            reference_payload,
            query_payload,
        )
        if reference_features.shape[0] != int(reference.sum()) or query_features.shape[0] != int(query.sum()):
            raise ValueError("Expression payload does not align with graph domain sizes")
        reference_normalized = _cosine_rows(reference_features)
        query_normalized = _cosine_rows(query_features)
        similarity = query_normalized @ reference_normalized.T
        reference_local_nodes = np.flatnonzero(reference)

        for seed in args.seeds:
            rng = np.random.default_rng(seed)
            class_order = {
                label: rng.permutation(np.flatnonzero(reference_labels == label))
                for label in classes
            }
            for budget in sorted(set(args.budgets)):
                if budget < 1:
                    raise ValueError("Label budgets must be positive")
                selected = np.sort(
                    np.concatenate([class_order[label][: min(budget, class_order[label].size)] for label in classes])
                )
                for label in classes:
                    retained = class_order[label][: min(budget, class_order[label].size)]
                    for rank, reference_index in enumerate(retained, start=1):
                        selection_rows.append(
                            {
                                "benchmark": args.benchmark,
                                "reference_species": reference_species,
                                "query_species": query_species,
                                "seed": seed,
                                "budget_per_type": budget,
                                "cell_type": label,
                                "selection_rank": rank,
                                "graph_index": int(pair_obs.iloc[reference_local_nodes[reference_index]].graph_index),
                            }
                        )

                labeled = np.zeros(len(pair_obs), dtype=bool)
                labeled[reference_local_nodes[selected]] = True
                hidden_labels = np.full(len(pair_obs), "__hidden__", dtype=object)
                hidden_labels[reference_local_nodes[selected]] = reference_labels[selected]
                graph_prediction, _, diagnostics = propagate_classification(
                    matrix,
                    hidden_labels,
                    labeled,
                    classes=classes,
                    max_iter=args.max_iter,
                )
                predictions = {
                    "dogma_expression_graph": graph_prediction[query],
                    "shared_gene_knn": _knn_from_similarity(
                        similarity,
                        reference_labels,
                        selected,
                        classes,
                        k=args.knn_k,
                    ),
                    "shared_gene_prototype": _prototype_predict(
                        reference_features,
                        query_normalized,
                        reference_labels,
                        selected,
                        classes,
                    ),
                }
                for method, prediction in predictions.items():
                    metric_rows.append(
                        {
                            "benchmark": args.benchmark,
                            "reference_species": reference_species,
                            "query_species": query_species,
                            "seed": seed,
                            "budget_per_type": budget,
                            "method": method,
                            "n_labeled_reference": int(selected.size),
                            **_scores(query_labels, prediction, classes),
                            **feature_diagnostics,
                            "propagation_iterations": diagnostics["iterations"] if method == "dogma_expression_graph" else np.nan,
                        }
                    )

    metrics = pd.DataFrame(metric_rows)
    selections = pd.DataFrame(selection_rows).drop_duplicates()
    summary: dict[str, object] = {
        "protocol": {
            "ontology_edges_included": False,
            "query_labels_used": False,
            "sampling": "nested random reference cells, up to the stated budget within each cell type",
            "selection_status": "exploratory pressure test",
            "seeds": sorted(set(args.seeds)),
        },
        "metrics": {},
    }
    for (budget, method), frame in metrics.groupby(["budget_per_type", "method"]):
        summary["metrics"][f"budget_{budget}|{method}"] = {
            metric: bootstrap_mean_ci(
                frame[metric].to_numpy(dtype=float),
                replicates=args.bootstrap_replicates,
                seed=42,
            )
            for metric in ("accuracy", "balanced_accuracy", "macro_f1")
        }
    return metrics, selections, summary


def write_outputs(
    metrics: pd.DataFrame,
    selections: pd.DataFrame,
    summary: dict[str, object],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "per_seed_direction_metrics.csv", index=False)
    selections.to_csv(output_dir / "label_selections.csv", index=False)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pivot = metrics.pivot_table(
        index="budget_per_type",
        columns="method",
        values="macro_f1",
        aggfunc="mean",
    )
    methods = pivot.columns.tolist()
    table_lines = [
        "| Budget per type | " + " | ".join(methods) + " |",
        "|---:|" + "|".join(["---:"] * len(methods)) + "|",
    ]
    for budget, values in pivot.iterrows():
        table_lines.append(
            f"| {int(budget)} | "
            + " | ".join(f"{float(values[method]):.4f}" for method in methods)
            + " |"
        )
    (output_dir / "REPORT.md").write_text(
        "# Ontology-free few-shot transfer\n\n"
        "Mean bidirectional macro-F1 across label-sampling seeds.\n\n"
        + "\n".join(table_lines)
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    metrics, selections, summary = evaluate(args)
    write_outputs(metrics, selections, summary, args.output_dir)
    print((args.output_dir / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
