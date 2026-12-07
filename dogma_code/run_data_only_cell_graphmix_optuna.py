#!/usr/bin/env python3
"""Validation-only search over PCA-local GCN/GAT heads with weak DOGMA residuals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import torch
from sklearn.preprocessing import StandardScaler

from dogma.data.schema import SplitDefinition
from dogma.downstream.evaluation import (
    GraphInputs,
    _feature_matrix,
    _fit_supervised,
    _graph_inputs,
)
from dogma.freeze.artifact import FrozenTransportGraph
from run_multiview_architecture_screen import fit_standardized_views, inner_split
from graph_topology_utils import graph_inputs, neighbor_frame, topology_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-trials", type=int, default=160)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=100)
    return parser.parse_args()


def scaled_union(
    local: GraphInputs,
    dogma: GraphInputs,
    local_scale: float,
    dogma_scale: float,
    name: str,
) -> GraphInputs:
    edge_index = torch.cat((local.edge_index, dogma.edge_index), dim=1)
    edge_weight = torch.cat(
        (local.edge_weight * float(local_scale), dogma.edge_weight * float(dogma_scale))
    )
    return GraphInputs(
        name=name,
        edge_index=edge_index,
        edge_weight=edge_weight,
        edge_type=torch.zeros(
            edge_index.shape[1], dtype=torch.long, device=edge_index.device
        ),
        num_relations=1,
        relation_names=("scalar",),
    )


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
    values = np.stack(artifact.nodes["latent_mean"].map(np.asarray)).astype(np.float32)
    slices = artifact.manifest["node_features"]["feature_slices"]
    pca_start, pca_stop = map(int, slices["pca"])
    go_start, go_stop = map(int, slices["go"])
    raw = {
        "pca": values[:, pca_start:pca_stop],
        "pca_go": values,
        "go": values[:, go_start:go_stop],
    }
    standardized = fit_standardized_views(raw, paper_train)

    def domain_block(view: np.ndarray) -> np.ndarray:
        domain_names = sorted(np.unique(domains).tolist())
        train_mask = np.zeros(len(view), dtype=bool)
        train_mask[paper_train] = True
        output = np.zeros(
            (len(view), view.shape[1] * len(domain_names)), dtype=np.float32
        )
        for domain_index, domain in enumerate(domain_names):
            indices = np.flatnonzero(domains == domain)
            reference = indices[train_mask[indices]]
            transformed = StandardScaler().fit(view[reference]).transform(view[indices])
            start = domain_index * view.shape[1]
            output[indices, start : start + view.shape[1]] = transformed
        return output

    feature_arrays = {
        "pca": standardized["pca"],
        "pca_l2": topology_features(artifact),
        "pca_raw": raw["pca"],
        "pca_go": standardized["pca_go"],
        "pca_go_global": _feature_matrix(artifact.nodes),
        "pca_go_raw": raw["pca_go"],
        "pca_domain_block": domain_block(raw["pca"]),
        "pca_go_domain_block": domain_block(raw["pca_go"]),
    }
    tensors = {
        name: torch.as_tensor(array, dtype=torch.float32, device=device)
        for name, array in feature_arrays.items()
    }
    local_cache: dict[tuple[str, int], GraphInputs] = {}
    dogma_cache: dict[float, GraphInputs] = {}
    union_cache: dict[tuple[str, int, float, float, float], GraphInputs] = {}

    def graph(
        local_type: str,
        k: int,
        bridge_scale: float,
        local_scale: float,
        dogma_scale: float,
    ) -> GraphInputs:
        local_key = (local_type, int(k))
        if local_key not in local_cache:
            frame = neighbor_frame(
                artifact, topology_features(artifact), local_type, int(k)
            )
            local_cache[local_key] = graph_inputs(
                frame, len(artifact.nodes), device, f"{local_type}_k{k}"
            )
        if float(bridge_scale) not in dogma_cache:
            dogma_cache[float(bridge_scale)] = _graph_inputs(
                artifact,
                "dogma",
                device,
                edge_mode="symmetric",
                bridge_relation_scale=float(bridge_scale),
            )
        key = (
            local_type,
            int(k),
            float(bridge_scale),
            float(local_scale),
            float(dogma_scale),
        )
        if key not in union_cache:
            union_cache[key] = scaled_union(
                local_cache[local_key],
                dogma_cache[float(bridge_scale)],
                float(local_scale),
                float(dogma_scale),
                f"{local_type}_k{k}_dogma",
            )
        return union_cache[key]

    storage = f"sqlite:///{(args.output_dir / 'optuna_study.db').resolve()}"
    study = optuna.create_study(
        direction="maximize",
        study_name=f"{benchmark}_data_only_cell_graphmix",
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
    )

    def objective(trial: optuna.Trial) -> float:
        feature_name = trial.suggest_categorical("features", sorted(tensors))
        local_type = trial.suggest_categorical("local_type", ["knn", "mnn"])
        k = trial.suggest_categorical("local_k", [5, 10, 15, 20, 30, 50])
        bridge_scale = trial.suggest_categorical(
            "bridge_scale", [0.0, 0.001, 0.003, 0.01, 0.03, 0.1]
        )
        local_scale = trial.suggest_categorical("local_scale", [0.3, 1.0, 3.0])
        dogma_scale = trial.suggest_categorical(
            "dogma_scale",
            [0.0, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0],
        )
        model_type = trial.suggest_categorical("model_type", ["gcn", "gatv2"])
        learning_rate = trial.suggest_categorical(
            "learning_rate", [0.003, 0.005, 0.008, 0.01, 0.015]
        )
        loss_name = trial.suggest_categorical(
            "loss_name", ["cross_entropy", "label_smoothing"]
        )
        relation_graph = graph(
            local_type,
            int(k),
            float(bridge_scale),
            float(local_scale),
            float(dogma_scale),
        )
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
                int(args.epochs),
                model_type=str(model_type),
                loss_name=str(loss_name),
                selection_metric="accuracy",
                learning_rate=float(learning_rate),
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
