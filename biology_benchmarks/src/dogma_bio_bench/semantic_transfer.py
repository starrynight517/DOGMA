from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from .expression import bridge_knn_predict, load_expression
from .graph import adjacency, load_graph
from .ontology import hierarchical_f1, load_owl
from .propagation import propagate_classification


TASKS = (
    ("graph1", "Pan_troglodytes", "Callithrix_jacchus"),
    ("graph1", "Callithrix_jacchus", "Pan_troglodytes"),
    ("graph3", "Macaca_mulatta", "Callithrix_jacchus"),
    ("graph3", "Callithrix_jacchus", "Macaca_mulatta"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Label-strict cross-species cell semantic transfer")
    parser.add_argument("--graph1", type=Path, required=True)
    parser.add_argument("--graph3", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--ontology", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--benchmarks", nargs="+", choices=("graph1", "graph3"), default=["graph1", "graph3"])
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _domain_pkl(graph, domain: str, data_root: Path) -> Path:
    relative = graph.raw_expression_pkl_by_domain[domain]["file"]
    path = data_root / relative
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def _type_to_term(obs: pd.DataFrame, mask: np.ndarray) -> dict[str, str]:
    pairs = obs.loc[mask, ["cell_type", "cell_type_ontology_term_id"]].dropna().astype(str).drop_duplicates()
    counts = pairs.groupby("cell_type")["cell_type_ontology_term_id"].nunique()
    ambiguous = counts[counts > 1]
    if not ambiguous.empty:
        raise ValueError(f"Cell types map to multiple ontology terms: {ambiguous.to_dict()}")
    return dict(zip(pairs.cell_type, pairs.cell_type_ontology_term_id))


def _score_predictions(
    truth: np.ndarray,
    predictions: np.ndarray,
    truth_terms: np.ndarray,
    type_to_term: dict[str, str],
    ontology,
) -> dict[str, float]:
    labels = np.asarray(sorted(set(truth.tolist())), dtype=object)
    predicted_terms = np.asarray([type_to_term.get(str(label), "") for label in predictions], dtype=object)
    distances = [ontology.distance(str(first), str(second)) for first, second in zip(truth_terms, predicted_terms)]
    finite_distances = [float(value) for value in distances if value is not None]
    return {
        "accuracy": float(accuracy_score(truth, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predictions)),
        "macro_f1": float(f1_score(truth, predictions, labels=labels, average="macro", zero_division=0)),
        "hierarchical_f1": float(
            np.mean(
                [hierarchical_f1(ontology, str(first), str(second)) for first, second in zip(truth_terms, predicted_terms)]
            )
        ),
        "ontology_distance": float(np.mean(finite_distances)) if finite_distances else float("nan"),
    }


def _prediction_rows(
    *,
    benchmark: str,
    reference_species: str,
    query_species: str,
    method: str,
    query_obs: pd.DataFrame,
    truth: np.ndarray,
    predictions: np.ndarray,
    truth_terms: np.ndarray,
    type_to_term: dict[str, str],
    ontology,
) -> list[dict[str, object]]:
    predicted_terms = np.asarray([type_to_term.get(str(label), "") for label in predictions], dtype=object)
    donors = query_obs["donor_id"].astype(object).fillna("unknown").astype(str).to_numpy()
    graph_indices = query_obs["graph_index"].to_numpy(dtype=np.int64)
    result = []
    for graph_index, donor, true_label, predicted_label, true_term, predicted_term in zip(
        graph_indices,
        donors,
        truth,
        predictions,
        truth_terms,
        predicted_terms,
    ):
        distance = ontology.distance(str(true_term), str(predicted_term))
        result.append(
            {
                "benchmark": benchmark,
                "reference_species": reference_species,
                "query_species": query_species,
                "method": method,
                "graph_index": int(graph_index),
                "donor": donor,
                "truth": str(true_label),
                "prediction": str(predicted_label),
                "hierarchical_f1": hierarchical_f1(ontology, str(true_term), str(predicted_term)),
                "ontology_distance": float(distance) if distance is not None else float("nan"),
            }
        )
    return result


def _metrics_from_confusions(confusions: np.ndarray) -> dict[str, np.ndarray]:
    total = confusions.sum(axis=(1, 2))
    true_support = confusions.sum(axis=2)
    predicted_support = confusions.sum(axis=1)
    true_positive = np.diagonal(confusions, axis1=1, axis2=2)
    recall = np.divide(
        true_positive,
        true_support,
        out=np.zeros_like(true_positive, dtype=np.float64),
        where=true_support > 0,
    )
    precision = np.divide(
        true_positive,
        predicted_support,
        out=np.zeros_like(true_positive, dtype=np.float64),
        where=predicted_support > 0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision, dtype=np.float64),
        where=(precision + recall) > 0,
    )
    return {
        "accuracy": np.divide(
            true_positive.sum(axis=1),
            total,
            out=np.zeros_like(total, dtype=np.float64),
            where=total > 0,
        ),
        "balanced_accuracy": recall.mean(axis=1),
        "macro_f1": f1.mean(axis=1),
    }


def _donor_cluster_bootstrap(
    predictions: pd.DataFrame,
    point_metrics: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> tuple[dict[str, object], dict[str, object]]:
    """Resample query donors and keep the two transfer directions fixed."""
    rng = np.random.default_rng(seed)
    direction_columns = ["benchmark", "reference_species", "query_species"]
    directions = list(predictions.groupby(direction_columns, sort=True).groups)
    methods = sorted(predictions.method.unique().tolist())
    metric_names = ["accuracy", "balanced_accuracy", "macro_f1", "hierarchical_f1", "ontology_distance"]
    draws = {
        method: {metric: np.zeros(replicates, dtype=np.float64) for metric in metric_names}
        for method in methods
    }
    donor_count = 0

    for direction in directions:
        direction_mask = np.ones(len(predictions), dtype=bool)
        for column, value in zip(direction_columns, direction):
            direction_mask &= predictions[column].astype(str).eq(str(value)).to_numpy()
        direction_frame = predictions.loc[direction_mask]
        donors = sorted(direction_frame.donor.unique().tolist())
        donor_count += len(donors)
        donor_draws = rng.integers(0, len(donors), size=(replicates, len(donors)))
        donor_multiplicity = np.stack(
            [(donor_draws == index).sum(axis=1) for index in range(len(donors))],
            axis=1,
        ).astype(np.float64)
        labels = sorted(direction_frame.truth.unique().tolist())

        for method in methods:
            method_frame = direction_frame[direction_frame.method == method]
            matrices = []
            hierarchy_sum = []
            hierarchy_count = []
            distance_sum = []
            distance_count = []
            for donor in donors:
                donor_frame = method_frame[method_frame.donor == donor]
                matrices.append(confusion_matrix(donor_frame.truth, donor_frame.prediction, labels=labels))
                hierarchy = donor_frame.hierarchical_f1.to_numpy(dtype=float)
                distance = donor_frame.ontology_distance.to_numpy(dtype=float)
                hierarchy_sum.append(float(np.nansum(hierarchy)))
                hierarchy_count.append(int(np.isfinite(hierarchy).sum()))
                distance_sum.append(float(np.nansum(distance)))
                distance_count.append(int(np.isfinite(distance).sum()))
            sampled_confusions = np.einsum(
                "rd,dij->rij",
                donor_multiplicity,
                np.asarray(matrices, dtype=np.float64),
            )
            for metric, values in _metrics_from_confusions(sampled_confusions).items():
                draws[method][metric] += values / len(directions)
            for metric, sums, counts in (
                ("hierarchical_f1", hierarchy_sum, hierarchy_count),
                ("ontology_distance", distance_sum, distance_count),
            ):
                sampled_sum = donor_multiplicity @ np.asarray(sums, dtype=np.float64)
                sampled_count = donor_multiplicity @ np.asarray(counts, dtype=np.float64)
                draws[method][metric] += np.divide(
                    sampled_sum,
                    sampled_count,
                    out=np.full(replicates, np.nan, dtype=np.float64),
                    where=sampled_count > 0,
                ) / len(directions)

    metric_summary: dict[str, object] = {}
    for method in methods:
        method_points = point_metrics[point_metrics.method == method]
        metric_summary[method] = {}
        for metric in metric_names:
            values = draws[method][metric]
            metric_summary[method][metric] = {
                "mean": float(method_points[metric].mean()),
                "ci95_low": float(np.nanquantile(values, 0.025)),
                "ci95_high": float(np.nanquantile(values, 0.975)),
                "n_directions": len(directions),
                "n_query_donors": donor_count,
                "bootstrap_unit": "query donor within fixed direction",
            }

    paired: dict[str, object] = {}
    baseline = "shared_gene_knn"
    for method in sorted(set(methods) - {baseline}):
        method_points = point_metrics[point_metrics.method == method].set_index(direction_columns)
        baseline_points = point_metrics[point_metrics.method == baseline].set_index(direction_columns)
        common = method_points.index.intersection(baseline_points.index)
        for metric in metric_names:
            sign = -1.0 if metric == "ontology_distance" else 1.0
            point = sign * float((method_points.loc[common, metric] - baseline_points.loc[common, metric]).mean())
            delta = sign * (draws[method][metric] - draws[baseline][metric])
            paired[f"{method}|{metric}"] = {
                "mean": point,
                "ci95_low": float(np.nanquantile(delta, 0.025)),
                "ci95_high": float(np.nanquantile(delta, 0.975)),
                "n_directions": len(directions),
                "n_query_donors": donor_count,
                "positive_favors_method": True,
            }
    return metric_summary, paired


def _cross_edge_vote(
    cross_adjacency,
    reference: np.ndarray,
    query: np.ndarray,
    labels: np.ndarray,
    classes: np.ndarray,
    fallback: np.ndarray,
) -> tuple[np.ndarray, float]:
    prediction = np.asarray(fallback, dtype=object).copy()
    class_to_index = {label: index for index, label in enumerate(classes.tolist())}
    covered = 0
    for node in np.flatnonzero(query):
        neighbors = cross_adjacency.indices[cross_adjacency.indptr[node] : cross_adjacency.indptr[node + 1]]
        neighbors = neighbors[reference[neighbors]]
        if neighbors.size == 0:
            continue
        counts = np.zeros(classes.size, dtype=np.int64)
        for neighbor in neighbors:
            counts[class_to_index[labels[neighbor]]] += 1
        prediction[node] = classes[int(np.argmax(counts))]
        covered += 1
    return prediction, covered / max(int(query.sum()), 1)


def evaluate(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    graphs = {"graph1": load_graph(str(args.graph1)), "graph3": load_graph(str(args.graph3))}
    ontology = load_owl(args.ontology)
    rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    tasks = [task for task in TASKS if task[0] in set(args.benchmarks)]
    for benchmark, reference_species, query_species in tasks:
        graph = graphs[benchmark]
        obs = graph.obs.sort_values("graph_index").reset_index(drop=True)
        reference = obs.species.astype(str).eq(reference_species).to_numpy()
        query = obs.species.astype(str).eq(query_species).to_numpy()
        reference_labels = obs.loc[reference, "cell_type"].astype(str).to_numpy(dtype=object)
        query_labels = obs.loc[query, "cell_type"].astype(str).to_numpy(dtype=object)
        classes = np.asarray(sorted(set(reference_labels.tolist())), dtype=object)
        covered = np.isin(query_labels, classes)
        if not covered.all():
            raise ValueError(
                f"{benchmark} {reference_species}->{query_species} has {(~covered).sum()} query cells with unseen labels"
            )

        all_labels = np.full(len(obs), "__hidden__", dtype=object)
        all_labels[reference] = reference_labels
        query_nodes = np.flatnonzero(query)
        pair_mask = reference | query
        pair_selector = sp.diags(pair_mask.astype(np.float32), format="csr")
        cross_matrix = adjacency(graph, include_edge_types={"cross_species_expression"})
        graph_methods = {
            "mnn": adjacency(graph, include_edge_types={"intra_species_mnn"}),
            "expression_graph": adjacency(
                graph,
                include_edge_types={"intra_species_mnn", "cross_species_expression"},
            ),
            "dogma": adjacency(graph, query_nodes=query_nodes, hide_query_ontology=True),
        }
        graph_methods = {
            method: (pair_selector @ matrix @ pair_selector).tocsr()
            for method, matrix in graph_methods.items()
        }
        type_to_term = _type_to_term(obs, reference)
        truth_terms = obs.loc[query, "cell_type_ontology_term_id"].astype(str).to_numpy(dtype=object)
        expression_prediction = None
        for method, matrix in graph_methods.items():
            predictions, _, diagnostics = propagate_classification(
                matrix,
                all_labels,
                reference,
                classes=classes,
                max_iter=args.max_iter,
            )
            scores = _score_predictions(
                query_labels,
                predictions[query],
                truth_terms,
                type_to_term,
                ontology,
            )
            rows.append(
                {
                    "benchmark": benchmark,
                    "reference_species": reference_species,
                    "query_species": query_species,
                    "method": method,
                    "n_query": int(query.sum()),
                    **scores,
                    **diagnostics,
                }
            )
            prediction_rows.extend(
                _prediction_rows(
                    benchmark=benchmark,
                    reference_species=reference_species,
                    query_species=query_species,
                    method=method,
                    query_obs=obs.loc[query],
                    truth=query_labels,
                    predictions=predictions[query],
                    truth_terms=truth_terms,
                    type_to_term=type_to_term,
                    ontology=ontology,
                )
            )
            if method == "expression_graph":
                expression_prediction = predictions

        if expression_prediction is None:
            raise RuntimeError("Expression graph prediction was not produced")
        cross_matrix = (pair_selector @ cross_matrix @ pair_selector).tocsr()
        vote_prediction, vote_coverage = _cross_edge_vote(
            cross_matrix,
            reference,
            query,
            all_labels,
            classes,
            expression_prediction,
        )
        vote_scores = _score_predictions(
            query_labels,
            vote_prediction[query],
            truth_terms,
            type_to_term,
            ontology,
        )
        rows.append(
            {
                "benchmark": benchmark,
                "reference_species": reference_species,
                "query_species": query_species,
                "method": "dogma_cross_vote",
                "n_query": int(query.sum()),
                "cross_edge_query_coverage": vote_coverage,
                **vote_scores,
            }
        )
        prediction_rows.extend(
            _prediction_rows(
                benchmark=benchmark,
                reference_species=reference_species,
                query_species=query_species,
                method="dogma_cross_vote",
                query_obs=obs.loc[query],
                truth=query_labels,
                predictions=vote_prediction[query],
                truth_terms=truth_terms,
                type_to_term=type_to_term,
                ontology=ontology,
            )
        )

        reference_payload = load_expression(_domain_pkl(graph, reference_species, args.data_root))
        query_payload = load_expression(_domain_pkl(graph, query_species, args.data_root))
        bridge_predictions, diagnostics = bridge_knn_predict(
            reference_payload,
            query_payload,
            reference_labels,
        )
        scores = _score_predictions(query_labels, bridge_predictions, truth_terms, type_to_term, ontology)
        rows.append(
            {
                "benchmark": benchmark,
                "reference_species": reference_species,
                "query_species": query_species,
                "method": "shared_gene_knn",
                "n_query": int(query.sum()),
                **scores,
                **diagnostics,
            }
        )
        prediction_rows.extend(
            _prediction_rows(
                benchmark=benchmark,
                reference_species=reference_species,
                query_species=query_species,
                method="shared_gene_knn",
                query_obs=obs.loc[query],
                truth=query_labels,
                predictions=bridge_predictions,
                truth_terms=truth_terms,
                type_to_term=type_to_term,
                ontology=ontology,
            )
        )

    metrics = pd.DataFrame(rows)
    predictions = pd.DataFrame(prediction_rows)
    metric_summary, paired_summary = _donor_cluster_bootstrap(
        predictions,
        metrics,
        replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    summary: dict[str, object] = {
        "protocol": {
            "tasks": len(tasks),
            "benchmarks": sorted(set(args.benchmarks)),
            "query_labels_used_in_graph": False,
            "query_ontology_edges": "removed",
            "evaluation": "bidirectional primate brain transfer",
            "graph_scope": "reference-query species induced subgraph",
            "confidence_interval": "query-donor cluster bootstrap within fixed transfer direction",
        },
        "metrics": metric_summary,
        "paired_deltas_vs_shared_gene_knn": paired_summary,
    }
    return metrics, predictions, summary


def write_outputs(
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    summary: dict[str, object],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "per_task_metrics.csv", index=False)
    predictions.to_csv(output_dir / "per_cell_predictions.csv", index=False)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        "# Label-strict cross-species cell semantic transfer",
        "",
        "All query-species ontology edges are removed before label propagation.",
        "",
        "Intervals use a query-donor cluster bootstrap within each fixed transfer direction.",
        "",
        "| Method | Metric | Mean | 95% CI | Directions | Query donors |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for method, metric_map in summary["metrics"].items():
        for metric, values in metric_map.items():
            lines.append(
                f"| {method} | {metric} | {values['mean']:.4f} | "
                f"[{values['ci95_low']:.4f}, {values['ci95_high']:.4f}] | "
                f"{values['n_directions']} | {values['n_query_donors']} |"
            )
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    metrics, predictions, summary = evaluate(args)
    write_outputs(metrics, predictions, summary, args.output_dir)
    print((args.output_dir / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
