#!/usr/bin/env python3
"""Validation-only ensemble of view-specific zero-shot prototype scores."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.preprocessing import LabelEncoder

from dogma.downstream.multiview import ZeroShotMultiViewRelation
from dogma.freeze.artifact import FrozenTransportGraph
from dogma.utils import seed_everything
from run_foundation_fixed_protocol import aligned_embedding
from run_multiview_architecture_screen import build_graph, fit_standardized_views


EXPERTS = ("pca_go", "scgpt", "sccello")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--weight-step", type=float, default=0.1)
    parser.add_argument(
        "--temperatures", nargs="+", type=float, default=[0.05, 0.1, 0.2, 0.5, 1.0]
    )
    parser.add_argument("--confidence-powers", nargs="+", type=float, default=[0.0, 1.0])
    parser.add_argument(
        "--training-scope", choices=("all_seen", "paper_train"), default="all_seen"
    )
    parser.add_argument("--fixed-weights", nargs=3, type=float, default=None)
    parser.add_argument("--fixed-temperature", type=float, default=None)
    parser.add_argument("--fixed-confidence-power", type=float, default=None)
    return parser.parse_args()


def train_expert(
    features: torch.Tensor,
    graph,
    labels: np.ndarray,
    seen_classes: tuple[str, ...],
    unseen_classes: tuple[str, ...],
    training_indices: np.ndarray | None,
    evaluation_indices: np.ndarray,
    seed: int,
    epochs: int,
    learning_rate: float,
    hidden_dim: int,
) -> dict[str, Any]:
    seed_everything(seed)
    seen_indices = np.flatnonzero(np.isin(labels, seen_classes))
    if training_indices is not None:
        seen_indices = np.intersect1d(
            seen_indices, training_indices, assume_unique=True
        )
    unseen_indices = np.intersect1d(
        np.flatnonzero(np.isin(labels, unseen_classes)),
        evaluation_indices,
        assume_unique=True,
    )
    encoder = LabelEncoder().fit(list(seen_classes))
    seen_targets = encoder.transform(labels[seen_indices])
    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    validation_parts: list[np.ndarray] = []
    for class_id in range(len(seen_classes)):
        indices = seen_indices[seen_targets == class_id]
        indices = indices[rng.permutation(len(indices))]
        n_validation = 0 if len(indices) == 1 else max(1, int(round(0.20 * len(indices))))
        validation_parts.append(indices[:n_validation])
        train_parts.append(indices[n_validation:])
    train = np.concatenate(train_parts)
    validation = np.concatenate(validation_parts)
    encoded = np.full(len(labels), -1, dtype=np.int64)
    encoded[seen_indices] = encoder.transform(labels[seen_indices])
    y = torch.as_tensor(encoded, dtype=torch.long, device=features.device)
    train_tensor = torch.as_tensor(train, dtype=torch.long, device=features.device)
    validation_tensor = torch.as_tensor(
        validation, dtype=torch.long, device=features.device
    )
    relation_strengths = [
        0.05 if name == "dogma_bridge" else 0.15 for name in graph.relation_names
    ]
    model = ZeroShotMultiViewRelation(
        view_dims=(features.shape[1],),
        n_seen=len(seen_classes),
        num_relations=graph.num_relations,
        hidden_dim=hidden_dim,
        dropout=0.2,
        view_dropout=0.0,
        initial_relation_strength=relation_strengths,
    ).to(features.device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=5e-4
    )
    best_state: dict[str, torch.Tensor] | None = None
    best_validation = -math.inf
    stale = 0
    started = time.perf_counter()
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        _, logits = model(
            features, graph.edge_index, graph.edge_weight, graph.edge_type
        )
        loss = functional.cross_entropy(logits[train_tensor], y[train_tensor])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            _, logits = model(
                features, graph.edge_index, graph.edge_weight, graph.edge_type
            )
            accuracy = (
                logits[validation_tensor]
                .argmax(dim=1)
                .eq(y[validation_tensor])
                .float()
                .mean()
                .item()
            )
        if accuracy > best_validation + 1e-6:
            best_validation = accuracy
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= 20:
                break
    if best_state is None:
        raise RuntimeError("Zero-shot expert did not produce a checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        embedding = model.encode(
            features, graph.edge_index, graph.edge_weight, graph.edge_type
        )
        embedding = functional.normalize(embedding, dim=1)
        prototypes = []
        for class_id in range(len(seen_classes)):
            class_train = train[encoded[train] == class_id]
            prototype = embedding[
                torch.as_tensor(class_train, dtype=torch.long, device=features.device)
            ].mean(dim=0)
            prototypes.append(functional.normalize(prototype, dim=0))
        prototype_matrix = torch.stack(prototypes)
        unseen_tensor = torch.as_tensor(
            unseen_indices, dtype=torch.long, device=features.device
        )
        scores = (embedding[unseen_tensor] @ prototype_matrix.T).cpu().numpy()
    return {
        "scores": scores.astype(np.float32),
        "truth": labels[unseen_indices],
        "unseen_indices": unseen_indices,
        "seen_validation_accuracy": float(best_validation),
        "elapsed_seconds": float(time.perf_counter() - started),
    }


def probabilities(scores: np.ndarray, temperature: float) -> tuple[np.ndarray, np.ndarray]:
    logits = scores / temperature
    logits -= logits.max(axis=1, keepdims=True)
    values = np.exp(logits)
    values /= values.sum(axis=1, keepdims=True)
    entropy = -(values * np.log(values + 1e-12)).sum(axis=1)
    confidence = 1.0 - entropy / math.log(values.shape[1])
    return values, np.clip(confidence, 1e-4, 1.0)


def simplex_weights(step: float) -> list[tuple[float, float, float]]:
    units = int(round(1.0 / step))
    if units <= 0 or not math.isclose(units * step, 1.0, abs_tol=1e-8):
        raise ValueError("weight-step must divide 1.0 exactly")
    return [
        (left / units, middle / units, right / units)
        for left in range(units + 1)
        for middle in range(units + 1 - left)
        for right in (units - left - middle,)
    ]


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    benchmark = str(artifact.manifest["benchmark"])
    split = artifact.nodes["paper_split"].astype(str).to_numpy()
    paper_train = np.flatnonzero(split == "train").astype(np.int64)
    outer_validation = np.flatnonzero(split == "validation").astype(np.int64)
    labels = artifact.nodes["cell_type"].astype(str).to_numpy()
    raw_views = {
        "pca_go": np.stack(artifact.nodes["latent_mean"].map(np.asarray)).astype(np.float32),
        "scgpt": aligned_embedding(artifact, args.baseline_root, "scgpt", benchmark),
        "sccello": aligned_embedding(artifact, args.baseline_root, "sccello", benchmark),
    }
    views = fit_standardized_views(raw_views, paper_train)
    graph = build_graph(
        artifact,
        views,
        device,
        add_foundation_relations=False,
        foundation_k=15,
        foundation_temperature=0.1,
        bridge_scale=1.0,
    )
    expert_runs: dict[tuple[int, str], dict[str, Any]] = {}
    expert_rows = []
    for seed in args.seeds:
        for expert in EXPERTS:
            result = train_expert(
                torch.as_tensor(views[expert], dtype=torch.float32, device=device),
                graph,
                labels,
                tuple(artifact.manifest["seen_classes"]),
                tuple(artifact.manifest["unseen_classes"]),
                (
                    paper_train
                    if args.training_scope == "paper_train"
                    else None
                ),
                outer_validation,
                seed,
                args.epochs,
                args.learning_rate,
                args.hidden_dim,
            )
            expert_runs[(seed, expert)] = result
            assignment = result["scores"].argmax(axis=1)
            expert_rows.append(
                {
                    "seed": seed,
                    "expert": expert,
                    "ari": float(adjusted_rand_score(result["truth"], assignment)),
                    "ami": float(adjusted_mutual_info_score(result["truth"], assignment)),
                    "seen_validation_accuracy": result["seen_validation_accuracy"],
                }
            )
            print(
                f"[{benchmark}] seed={seed} expert={expert} "
                f"validation_ari={expert_rows[-1]['ari']:.4f}",
                flush=True,
            )

    if args.fixed_weights is None:
        weight_options = simplex_weights(args.weight_step)
        temperature_options = args.temperatures
        confidence_options = args.confidence_powers
        selection_mode = "validation_grid"
    else:
        weights = tuple(float(value) for value in args.fixed_weights)
        if any(value < 0.0 for value in weights) or not math.isclose(
            sum(weights), 1.0, abs_tol=1e-8
        ):
            raise ValueError("fixed-weights must be non-negative and sum to 1")
        if args.fixed_temperature is None or args.fixed_confidence_power is None:
            raise ValueError(
                "fixed-temperature and fixed-confidence-power are required with fixed-weights"
            )
        weight_options = [weights]
        temperature_options = [args.fixed_temperature]
        confidence_options = [args.fixed_confidence_power]
        selection_mode = "locked_confirmation"

    search_rows = []
    for temperature, confidence_power, weights in itertools.product(
        temperature_options, confidence_options, weight_options
    ):
        seed_scores = []
        seed_probabilities = []
        consensus_truth = None
        for seed in args.seeds:
            combined = None
            total_weight = None
            truth = None
            for expert, expert_weight in zip(EXPERTS, weights):
                if expert_weight == 0.0:
                    continue
                result = expert_runs[(seed, expert)]
                probability, confidence = probabilities(result["scores"], temperature)
                adaptive_weight = expert_weight * confidence**confidence_power
                contribution = probability * adaptive_weight[:, None]
                combined = contribution if combined is None else combined + contribution
                total_weight = (
                    adaptive_weight
                    if total_weight is None
                    else total_weight + adaptive_weight
                )
                truth = result["truth"]
            if combined is None or total_weight is None or truth is None:
                raise RuntimeError("Ensemble has no active expert")
            assignment = (combined / total_weight[:, None]).argmax(axis=1)
            seed_probabilities.append(combined / total_weight[:, None])
            if consensus_truth is None:
                consensus_truth = truth
            elif not np.array_equal(consensus_truth, truth):
                raise ValueError("Expert seeds produced different evaluation cell order")
            seed_scores.append(float(adjusted_rand_score(truth, assignment)))
        mean = float(np.mean(seed_scores))
        std = float(np.std(seed_scores, ddof=1)) if len(seed_scores) > 1 else 0.0
        seed_ensemble_assignment = np.mean(seed_probabilities, axis=0).argmax(axis=1)
        seed_ensemble_ari = float(
            adjusted_rand_score(consensus_truth, seed_ensemble_assignment)
        )
        search_rows.append(
            {
                "temperature": temperature,
                "confidence_power": confidence_power,
                **{f"weight_{expert}": weight for expert, weight in zip(EXPERTS, weights)},
                "mean_ari": mean,
                "std_ari": std,
                "robust_objective": mean - 0.5 * std,
                "seed_ensemble_ari": seed_ensemble_ari,
                "seed_scores": json.dumps(seed_scores),
            }
        )
    search = pd.DataFrame(search_rows).sort_values(
        ["robust_objective", "mean_ari"], ascending=False
    )
    best = search.iloc[0]
    best_seed_ensemble = search.sort_values(
        ["seed_ensemble_ari", "robust_objective"], ascending=False
    ).iloc[0]
    expert_frame = pd.DataFrame(expert_rows)
    summary = {
        "benchmark": benchmark,
        "selection_split": "validation",
        "test_labels_used": False,
        "seeds": args.seeds,
        "training_scope": args.training_scope,
        "selection_mode": selection_mode,
        "experts": {
            expert: {
                "mean_ari": float(
                    expert_frame.loc[expert_frame["expert"] == expert, "ari"].mean()
                ),
                "std_ari": float(
                    expert_frame.loc[expert_frame["expert"] == expert, "ari"].std(ddof=1)
                ),
            }
            for expert in EXPERTS
        },
        "best_ensemble": {
            key: (float(value) if isinstance(value, (float, np.floating)) else value)
            for key, value in best.to_dict().items()
        },
        "best_seed_ensemble": {
            key: (float(value) if isinstance(value, (float, np.floating)) else value)
            for key, value in best_seed_ensemble.to_dict().items()
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    expert_frame.to_csv(args.output_dir / "expert_metrics.csv", index=False)
    search.to_csv(args.output_dir / "ensemble_search.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
