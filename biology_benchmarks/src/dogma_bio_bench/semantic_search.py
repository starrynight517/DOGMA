from __future__ import annotations

import argparse
from argparse import Namespace
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import optuna
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import f1_score
from torch_geometric.data import Data

from .graph import adjacency
from .propagation import propagate_classification


PAIR = ("Pan_troglodytes", "Callithrix_jacchus")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Graph1-only Optuna search for cross-species semantic transfer")
    parser.add_argument("--core-builder", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--divergence-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _load_builder(path: Path):
    name = "dogma_core_semantic_search_builder"
    spec = importlib.util.spec_from_file_location(name, path.resolve())
    module = importlib.util.module_from_spec(spec)
    if spec.loader is None:
        raise ImportError(path)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _score_bundle(base_graph, bundle, max_iter: int = 300) -> float:
    graph = Data(
        x=base_graph.x,
        edge_index=bundle["edge_index"],
        edge_type=bundle["edge_type"],
        num_nodes=int(base_graph.num_nodes),
    )
    graph.edge_type_mapping = {0: "intra_species_mnn", 1: "cross_species_expression", 2: "cell_type_ontology"}
    obs = base_graph.obs.sort_values("graph_index").reset_index(drop=True)
    species = obs.species.astype(str).to_numpy()
    labels = obs.cell_type.astype(str).to_numpy(dtype=object)
    scores = []
    for reference_species, query_species in (PAIR, PAIR[::-1]):
        reference = species == reference_species
        query = species == query_species
        classes = np.asarray(sorted(set(labels[reference].tolist())), dtype=object)
        hidden = np.full(len(obs), "__hidden__", dtype=object)
        hidden[reference] = labels[reference]
        matrix = adjacency(
            graph,
            include_edge_types={"intra_species_mnn", "cross_species_expression"},
        )
        selector = sp.diags((reference | query).astype(np.float32), format="csr")
        matrix = (selector @ matrix @ selector).tocsr()
        prediction, _, _ = propagate_classification(
            matrix,
            hidden,
            reference,
            classes=classes,
            max_iter=max_iter,
        )
        scores.append(f1_score(labels[query], prediction[query], labels=classes, average="macro", zero_division=0))
    return float(np.mean(scores))


def run_search(args: argparse.Namespace) -> dict[str, object]:
    builder = _load_builder(args.core_builder)
    graph = builder.load_graph(args.graph)
    species_map = builder.collect_species_cells(graph, args.input_dir)
    divergence = builder.load_divergence_times(args.divergence_json)
    cache = builder.prepare_graph_build_cache(
        graph,
        species_map,
        graph_pt=args.graph,
        max_bridge_genes_limit=4000,
        max_intra_species_k=20,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{(args.output_dir / 'study.sqlite3').resolve()}"
    study = optuna.create_study(
        study_name="graph1_semantic_transfer",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        storage=storage,
        load_if_exists=True,
    )

    def objective(trial: optuna.Trial) -> float:
        expression_weight = trial.suggest_float("cluster_expression_weight", 0.6, 0.9, step=0.1)
        build_args = Namespace(
            intra_species_k=15,
            cluster_min_cells=10,
            cluster_match_top_k=trial.suggest_int("cluster_match_top_k", 2, 5),
            cluster_marker_top_n=trial.suggest_int("cluster_marker_top_n", 50, 200, step=50),
            cluster_similarity_threshold=trial.suggest_float("cluster_similarity_threshold", 0.10, 0.30, step=0.05),
            cluster_expression_weight=expression_weight,
            cluster_marker_weight=1.0 - expression_weight,
            bridge_k=trial.suggest_int("bridge_k", 5, 30, step=5),
            candidate_k=trial.suggest_int("candidate_k", 20, 80, step=10),
            max_bridge_genes=4000,
            min_shared_genes=1000,
            cross_species_total_edges=None,
            cross_species_edges_per_node=trial.suggest_float("cross_species_edges_per_node", 5.0, 16.0, step=1.0),
            max_cross_degree_per_node=trial.suggest_int("max_cross_degree_per_node", 20, 80, step=10),
            divergence_tau=10.0,
            ontology_top_k=None,
            ontology_sample_ratio=None,
            ontology_min_distance=1,
            ontology_max_distance=3,
            max_ontology_degree_per_node=None,
            random_state=args.seed,
        )
        started = time.monotonic()
        bundle = builder.build_edge_bundle(
            graph_data=graph,
            species_cells_map=species_map,
            args=build_args,
            divergence_lookup=divergence,
            ontology_graph=None,
            build_cache=cache,
        )
        score = _score_bundle(graph, bundle)
        trial.set_user_attr("runtime_seconds", time.monotonic() - started)
        trial.set_user_attr("cross_edges", bundle["edge_stats"]["cross_species_selected_edges"])
        return score

    remaining = max(0, args.trials - len(study.trials))
    if remaining:
        study.optimize(objective, n_trials=remaining, gc_after_trial=True)
    trials = study.trials_dataframe()
    trials.to_csv(args.output_dir / "trials.csv", index=False)
    best = {
        "objective": float(study.best_value),
        "params": study.best_params,
        "n_trials": len(study.trials),
        "selection_data": "graph1 only",
        "external_test_data": "graph3",
    }
    (args.output_dir / "best.json").write_text(json.dumps(best, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return best


def main() -> None:
    args = parse_args()
    print(json.dumps(run_search(args), indent=2))


if __name__ == "__main__":
    main()
