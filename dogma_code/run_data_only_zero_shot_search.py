#!/usr/bin/env python3
"""Validation-only search for PCA/GO score propagation on DOGMA and local graphs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import scipy.sparse as sparse
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, normalize

from dogma.freeze.artifact import FrozenTransportGraph
from run_deterministic_zero_shot_screen import (
    class_scores,
    dogma_adjacencies,
    metrics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-trials", type=int, default=500)
    parser.add_argument(
        "--task", choices=("zero_shot", "cell_type"), default="zero_shot"
    )
    parser.add_argument(
        "--training-scope", choices=("all_seen", "paper_train"), default="paper_train"
    )
    parser.add_argument("--k-values", nargs="+", type=int, default=[1, 3, 5, 10, 15, 30, 50, 100])
    parser.add_argument(
        "--score-temperatures",
        nargs="+",
        type=float,
        default=[0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0],
    )
    parser.add_argument(
        "--local-temperatures", nargs="+", type=float, default=[0.03, 0.05, 0.1, 0.2, 0.5]
    )
    parser.add_argument(
        "--bridge-scales", nargs="+", type=float, default=[0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
    )
    parser.add_argument(
        "--local-mixes", nargs="+", type=float, default=[0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0]
    )
    parser.add_argument(
        "--alphas", nargs="+", type=float, default=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    )
    parser.add_argument("--steps", nargs="+", type=int, default=[1, 2, 4, 8, 12, 20])
    return parser.parse_args()


def row_normalize(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    row_sum = np.asarray(matrix.sum(axis=1)).ravel()
    inverse = np.zeros_like(row_sum)
    nonzero = row_sum > 0.0
    inverse[nonzero] = 1.0 / row_sum[nonzero]
    return sparse.diags(inverse) @ matrix


def weighted_views(
    pca: np.ndarray,
    go: np.ndarray,
    domains: np.ndarray,
    reference: np.ndarray,
) -> dict[str, np.ndarray]:
    def standardize_by_domain(values: np.ndarray) -> np.ndarray:
        transformed = np.empty_like(values, dtype=np.float32)
        reference_mask = np.zeros(len(values), dtype=bool)
        reference_mask[reference] = True
        for domain in sorted(np.unique(domains).tolist()):
            indices = np.flatnonzero(domains == domain)
            domain_reference = indices[reference_mask[indices]]
            if len(domain_reference) < 2:
                raise ValueError(
                    f"Domain {domain!r} has fewer than two reference cells"
                )
            scaler = StandardScaler().fit(values[domain_reference])
            transformed[indices] = normalize(
                scaler.transform(values[indices])
            ).astype(np.float32)
        return transformed

    pca_values = standardize_by_domain(pca)
    go_values = standardize_by_domain(go)

    def combine(pca_scale: float, go_scale: float) -> np.ndarray:
        values = np.concatenate(
            (pca_values * float(pca_scale), go_values * float(go_scale)), axis=1
        )
        return normalize(values).astype(np.float32)

    return {
        "pca": pca_values,
        "go": go_values,
        "pca_go": combine(1.0, 1.0),
        "pca2_go": combine(2.0, 1.0),
        "pca4_go": combine(4.0, 1.0),
        "pca_go2": combine(1.0, 2.0),
    }


def main() -> None:
    args = parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    benchmark = str(artifact.manifest["benchmark"])
    nodes = artifact.nodes
    labels = nodes["cell_type"].astype(str).to_numpy()
    domains = nodes["domain"].astype(str).to_numpy()
    split = nodes["paper_split"].astype(str).to_numpy()
    paper_train = np.flatnonzero(split == "train").astype(np.int64)
    outer_validation = np.flatnonzero(split == "validation").astype(np.int64)
    if args.task == "zero_shot":
        target_classes = tuple(artifact.manifest["seen_classes"])
        unseen_classes = tuple(artifact.manifest["unseen_classes"])
        seen = np.flatnonzero(np.isin(labels, target_classes)).astype(np.int64)
        if args.training_scope == "paper_train":
            seen = np.intersect1d(seen, paper_train, assume_unique=True)
        evaluation_indices = np.intersect1d(
            np.flatnonzero(np.isin(labels, unseen_classes)),
            outer_validation,
            assume_unique=True,
        )
    else:
        seen = paper_train
        target_classes = tuple(sorted(np.unique(labels[seen]).tolist()))
        evaluation_indices = outer_validation
    class_lookup = {label: index for index, label in enumerate(target_classes)}
    seen_class_ids = np.asarray([class_lookup[labels[index]] for index in seen])

    pca_go = np.stack(nodes["latent_mean"].map(np.asarray)).astype(np.float32)
    slices = artifact.manifest["node_features"]["feature_slices"]
    pca_start, pca_stop = map(int, slices["pca"])
    go_start, go_stop = map(int, slices["go"])
    views = weighted_views(
        pca_go[:, pca_start:pca_stop],
        pca_go[:, go_start:go_stop],
        domains,
        seen,
    )

    seen_domain_counts = [
        int(np.sum(domains[seen] == domain))
        for domain in sorted(np.unique(domains).tolist())
    ]
    if min(seen_domain_counts) < 1:
        raise ValueError("Every domain must contain at least one reference cell")
    max_k = min(max(args.k_values), min(seen_domain_counts))
    neighbor_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    local_neighbor_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, values in views.items():
        neighbors = np.empty((len(values), max_k), dtype=np.int64)
        similarities = np.empty((len(values), max_k), dtype=np.float32)
        for domain in sorted(np.unique(domains).tolist()):
            query_indices = np.flatnonzero(domains == domain)
            seen_positions = np.flatnonzero(domains[seen] == domain)
            distances, local_neighbors = NearestNeighbors(
                n_neighbors=max_k,
                metric="cosine",
                algorithm="brute",
                n_jobs=-1,
            ).fit(values[seen[seen_positions]]).kneighbors(values[query_indices])
            neighbors[query_indices] = seen_positions[local_neighbors]
            similarities[query_indices] = np.clip(
                1.0 - distances, -1.0, 1.0
            )
        neighbor_cache[name] = (
            neighbors,
            similarities,
        )
        local_max_k = min(
            max(args.k_values), min(np.sum(domains == d) for d in np.unique(domains)) - 1
        )
        local_neighbors = np.empty((len(values), local_max_k), dtype=np.int64)
        local_similarities = np.empty((len(values), local_max_k), dtype=np.float32)
        for domain in sorted(np.unique(domains).tolist()):
            indices = np.flatnonzero(domains == domain)
            distances, neighbors = NearestNeighbors(
                n_neighbors=local_max_k + 1,
                metric="cosine",
                algorithm="brute",
                n_jobs=-1,
            ).fit(values[indices]).kneighbors(values[indices])
            local_neighbors[indices] = indices[neighbors[:, 1:]]
            local_similarities[indices] = np.clip(
                1.0 - distances[:, 1:], -1.0, 1.0
            )
        local_neighbor_cache[name] = (local_neighbors, local_similarities)

    base_cache: dict[tuple[str, int, float], np.ndarray] = {}

    def base_scores(view_name: str, k: int, temperature: float) -> np.ndarray:
        key = (view_name, int(k), float(temperature))
        if key not in base_cache:
            neighbors, similarities = neighbor_cache[view_name]
            resolved_k = min(int(k), neighbors.shape[1])
            base_cache[key] = class_scores(
                neighbors[:, :resolved_k],
                similarities[:, :resolved_k],
                seen_class_ids,
                len(target_classes),
                float(temperature),
            )
        return base_cache[key]

    dogma_cache = {
        float(scale): dogma_adjacencies(artifact, float(scale))
        for scale in args.bridge_scales
    }
    local_cache: dict[tuple[str, int, float, bool], sparse.csr_matrix] = {}

    def local_adjacency(
        view_name: str, k: int, temperature: float, symmetric: bool
    ) -> sparse.csr_matrix:
        key = (view_name, int(k), float(temperature), bool(symmetric))
        if key not in local_cache:
            neighbors, similarities = local_neighbor_cache[view_name]
            resolved_k = min(int(k), neighbors.shape[1])
            neighbors = neighbors[:, :resolved_k]
            logits = similarities[:, :resolved_k] / float(temperature)
            logits -= logits.max(axis=1, keepdims=True)
            weights = np.exp(logits)
            weights /= weights.sum(axis=1, keepdims=True)
            source = np.repeat(np.arange(len(nodes), dtype=np.int64), resolved_k)
            target = neighbors.reshape(-1).astype(np.int64)
            matrix = sparse.csr_matrix(
                (weights.reshape(-1), (source, target)),
                shape=(len(nodes), len(nodes)),
            )
            if symmetric:
                matrix = matrix.maximum(matrix.T)
            local_cache[key] = row_normalize(matrix)
        return local_cache[key]

    clamped = np.zeros((len(seen), len(target_classes)), dtype=np.float32)
    clamped[np.arange(len(seen)), seen_class_ids] = 1.0
    storage = f"sqlite:///{(args.output_dir / 'optuna_study.db').resolve()}"
    study = optuna.create_study(
        direction="maximize",
        study_name=f"{benchmark}_data_only_{args.task}",
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
    )

    def objective(trial: optuna.Trial) -> float:
        base_view = trial.suggest_categorical("base_view", sorted(views))
        base_k = trial.suggest_categorical("base_k", sorted(set(args.k_values)))
        score_temperature = trial.suggest_categorical(
            "score_temperature", sorted(set(args.score_temperatures))
        )
        local_view = trial.suggest_categorical("local_view", sorted(views))
        local_k = trial.suggest_categorical("local_k", sorted(set(args.k_values)))
        local_temperature = trial.suggest_categorical(
            "local_temperature", sorted(set(args.local_temperatures))
        )
        local_symmetric = trial.suggest_categorical("local_symmetric", [False, True])
        dogma_mode = trial.suggest_categorical("dogma_mode", ["directed", "symmetric"])
        bridge_scale = trial.suggest_categorical(
            "bridge_scale", sorted(set(args.bridge_scales))
        )
        local_mix = trial.suggest_categorical(
            "local_mix", sorted(set(args.local_mixes))
        )
        alpha = trial.suggest_categorical("alpha", sorted(set(args.alphas)))
        steps = trial.suggest_categorical("steps", sorted(set(args.steps)))
        clamp_seen = trial.suggest_categorical("clamp_seen", [False, True])

        initial = base_scores(base_view, int(base_k), float(score_temperature))
        dogma = dogma_cache[float(bridge_scale)][dogma_mode]
        if float(local_mix) > 0.0:
            local = local_adjacency(
                local_view,
                int(local_k),
                float(local_temperature),
                bool(local_symmetric),
            )
            adjacency = (1.0 - float(local_mix)) * dogma + float(local_mix) * local
        else:
            adjacency = dogma
        scores = initial.copy()
        for _ in range(int(steps)):
            scores = (1.0 - float(alpha)) * initial + float(alpha) * (
                adjacency @ scores
            )
            if clamp_seen:
                scores[seen] = clamped
        if args.task == "zero_shot":
            result = metrics(
                labels[evaluation_indices], scores[evaluation_indices]
            )
            trial.set_user_attr("secondary_metric", result["ami"])
            return float(result["ari"])
        predicted = scores[evaluation_indices].argmax(axis=1)
        truth = np.asarray([class_lookup[label] for label in labels[evaluation_indices]])
        accuracy = float(np.mean(predicted == truth))
        trial.set_user_attr("secondary_metric", accuracy)
        return accuracy

    remaining = max(0, args.n_trials - len(study.trials))
    if remaining:
        study.optimize(objective, n_trials=remaining, gc_after_trial=True)
    best = study.best_trial
    summary: dict[str, Any] = {
        "benchmark": benchmark,
        "node_feature_space": artifact.manifest["node_features"]["feature_space"],
        "task": args.task,
        "selection_split": "validation",
        "test_labels_used": False,
        "foundation_embeddings_loaded": False,
        "training_scope": args.training_scope,
        "completed_trials": len(study.trials),
        "objective_metric": "ari" if args.task == "zero_shot" else "accuracy",
        "best_validation_score": float(best.value),
        "best_validation_secondary": float(best.user_attrs["secondary_metric"]),
        "best_params": best.params,
    }
    study.trials_dataframe().to_csv(args.output_dir / "trials.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
