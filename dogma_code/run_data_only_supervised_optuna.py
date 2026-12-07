#!/usr/bin/env python3
"""Validation-only Optuna search for foundation-free supervised DOGMA heads."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from dogma.data.schema import SplitDefinition
from dogma.downstream.evaluation import _fit_supervised
from dogma.freeze.artifact import FrozenTransportGraph
from run_multiview_architecture_screen import build_graph, fit_standardized_views, inner_split
from graph_topology_utils import graph_inputs, neighbor_frame, topology_features
from run_supervised_multiview_topology_screen import combine_relations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-trials", type=int, default=120)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    benchmark = str(artifact.manifest["benchmark"])
    split_values = artifact.nodes["paper_split"].astype(str).to_numpy()
    paper_train = np.flatnonzero(split_values == "train").astype(np.int64)
    outer_validation = np.flatnonzero(split_values == "validation").astype(np.int64)
    labels = artifact.nodes["cell_type"].astype(str).to_numpy()
    domains = artifact.nodes["domain"].astype(str).to_numpy()

    pca_go = np.stack(artifact.nodes["latent_mean"].map(np.asarray)).astype(np.float32)
    slices = artifact.manifest["node_features"]["feature_slices"]
    pca_start, pca_stop = map(int, slices["pca"])
    go_start, go_stop = map(int, slices["go"])
    raw = {
        "pca": pca_go[:, pca_start:pca_stop],
        "go": pca_go[:, go_start:go_stop],
        "pca_go": pca_go,
    }
    standardized = fit_standardized_views(raw, paper_train)

    def standardize_by_domain(values: np.ndarray) -> np.ndarray:
        transformed = np.empty_like(values, dtype=np.float32)
        train_mask = np.zeros(len(values), dtype=bool)
        train_mask[paper_train] = True
        for domain in sorted(np.unique(domains).tolist()):
            indices = np.flatnonzero(domains == domain)
            reference = indices[train_mask[indices]]
            if len(reference) < 2:
                raise ValueError(f"Domain {domain!r} has fewer than two train cells")
            transformed[indices] = StandardScaler().fit(values[reference]).transform(
                values[indices]
            )
        return transformed

    def domain_block(values: np.ndarray) -> np.ndarray:
        domain_names = sorted(np.unique(domains).tolist())
        result = np.zeros(
            (len(values), values.shape[1] * len(domain_names)), dtype=np.float32
        )
        for domain_index, domain in enumerate(domain_names):
            indices = np.flatnonzero(domains == domain)
            start = domain_index * values.shape[1]
            result[indices, start : start + values.shape[1]] = values[indices]
        return result

    domain_pca = domain_block(standardize_by_domain(raw["pca"]))
    domain_go = domain_block(standardize_by_domain(raw["go"]))
    domain_pca_go = np.concatenate((domain_pca, domain_go), axis=1)
    feature_arrays = {
        "pca": standardized["pca"],
        "pca_raw": raw["pca"],
        "pca_go": standardized["pca_go"],
        "pca_go_raw": raw["pca_go"],
        "pca_go_dual": np.concatenate(
            (standardized["pca"], standardized["go"]), axis=1
        ),
        "pca_domain_block": domain_pca,
        "pca_go_domain_block": domain_pca_go,
        "pca_go_domain_dual": domain_pca_go,
    }
    feature_dims = {
        "pca": (standardized["pca"].shape[1],),
        "pca_raw": (raw["pca"].shape[1],),
        "pca_go": (standardized["pca_go"].shape[1],),
        "pca_go_raw": (raw["pca_go"].shape[1],),
        "pca_go_dual": (
            standardized["pca"].shape[1],
            standardized["go"].shape[1],
        ),
        "pca_domain_block": (domain_pca.shape[1],),
        "pca_go_domain_block": (domain_pca_go.shape[1],),
        "pca_go_domain_dual": (domain_pca.shape[1], domain_go.shape[1]),
    }
    tensors = {
        name: torch.as_tensor(values, dtype=torch.float32, device=device)
        for name, values in feature_arrays.items()
    }
    local_cache = {}
    dogma_cache = {}
    graph_cache = {}

    def graph(local_type: str, k: int, bridge_scale: float):
        dogma_key = float(bridge_scale)
        if dogma_key not in dogma_cache:
            dogma_cache[dogma_key] = build_graph(
                artifact,
                standardized,
                device,
                add_foundation_relations=False,
                foundation_k=int(k),
                foundation_temperature=0.1,
                bridge_scale=float(bridge_scale),
            )
        local_key = (local_type, int(k))
        if local_key not in local_cache:
            frame = neighbor_frame(
                artifact, topology_features(artifact), local_type, int(k)
            )
            local_cache[local_key] = graph_inputs(
                frame, len(artifact.nodes), device, f"{local_type}_k{k}"
            )
        key = (local_type, int(k), float(bridge_scale))
        if key not in graph_cache:
            graph_cache[key] = combine_relations(
                dogma_cache[dogma_key], local_cache[local_key], f"dogma_{local_type}_k{k}"
            )
        return graph_cache[key]

    storage = f"sqlite:///{(args.output_dir / 'optuna_study.db').resolve()}"
    study = optuna.create_study(
        direction="maximize",
        study_name=f"{benchmark}_data_only_supervised",
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
    )

    def objective(trial: optuna.Trial) -> float:
        feature_name = trial.suggest_categorical("features", sorted(tensors))
        local_type = trial.suggest_categorical("local_type", ["knn", "mnn"])
        k = trial.suggest_categorical("local_k", [5, 10, 15, 30])
        bridge_scale = trial.suggest_categorical(
            "bridge_scale", [0.003, 0.01, 0.03, 0.1]
        )
        learning_rate = trial.suggest_categorical(
            "learning_rate", [0.002, 0.003, 0.005, 0.008, 0.01]
        )
        hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 256])
        dropout = trial.suggest_categorical("dropout", [0.1, 0.2, 0.3])
        view_dropout = trial.suggest_categorical("view_dropout", [0.0, 0.05, 0.1])
        core_strength = trial.suggest_categorical(
            "core_strength", [0.03, 0.08, 0.15, 0.3]
        )
        bridge_strength = trial.suggest_categorical(
            "bridge_strength", [0.01, 0.03, 0.08, 0.15]
        )
        local_strength = trial.suggest_categorical(
            "local_strength", [0.03, 0.08, 0.15, 0.3]
        )
        gate_mode = trial.suggest_categorical("gate_mode", ["bounded", "legacy"])
        loss_name = trial.suggest_categorical(
            "loss_name", ["cross_entropy", "label_smoothing"]
        )
        relation_graph = graph(local_type, int(k), float(bridge_scale))
        strengths = [
            float(local_strength)
            if name.startswith(("knn_", "mnn_"))
            else float(bridge_strength)
            if name == "dogma_bridge"
            else float(core_strength)
            for name in relation_graph.relation_names
        ]
        options = {
            "view_dims": feature_dims[feature_name],
            "hidden_dim": int(hidden_dim),
            "dropout": float(dropout),
            "view_dropout": float(view_dropout),
            "gate_mode": gate_mode,
            "initial_relation_strength": strengths,
        }
        scores = []
        for seed in args.seeds:
            inner = inner_split(labels, paper_train, int(seed))
            split = SplitDefinition(
                seed=int(seed),
                train_indices=inner.train_indices,
                validation_indices=inner.validation_indices,
                test_indices=outer_validation,
                protocol=inner.protocol,
            )
            result = _fit_supervised(
                tensors[feature_name],
                relation_graph,
                labels,
                split,
                int(seed),
                80,
                model_type="multiview_relation",
                loss_name=loss_name,
                selection_metric="accuracy",
                learning_rate=float(learning_rate),
                model_options=options,
            )
            scores.append(float(result["accuracy"]))
        mean = float(np.mean(scores))
        std = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
        trial.set_user_attr("seed_scores", scores)
        trial.set_user_attr("mean_accuracy", mean)
        trial.set_user_attr("std_accuracy", std)
        return mean - 0.5 * std

    remaining = max(0, args.n_trials - len(study.trials))
    if remaining:
        study.optimize(objective, n_trials=remaining, gc_after_trial=True)
    best = study.best_trial
    summary: dict[str, Any] = {
        "benchmark": benchmark,
        "node_feature_space": artifact.manifest["node_features"]["feature_space"],
        "selection_split": "validation",
        "test_labels_used": False,
        "foundation_embeddings_loaded": False,
        "completed_trials": len(study.trials),
        "best_objective": float(best.value),
        "best_params": best.params,
        "best_seed_scores": best.user_attrs["seed_scores"],
        "best_mean_accuracy": best.user_attrs["mean_accuracy"],
        "best_std_accuracy": best.user_attrs["std_accuracy"],
    }
    study.trials_dataframe().to_csv(args.output_dir / "trials.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
