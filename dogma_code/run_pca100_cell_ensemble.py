#!/usr/bin/env python3
"""Validation-lock a small PCA100/DOGMA ensemble and evaluate it on cell type."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from dogma.data.schema import SplitDefinition
from dogma.downstream.evaluation import _fit_supervised, _graph_inputs
from dogma.freeze.artifact import FrozenTransportGraph
from run_data_only_cell_graphmix_optuna import scaled_union
from run_multiview_architecture_screen import inner_split
from run_pca100_data_only_locked_test import data_only_features, fixed_split
from graph_topology_utils import graph_inputs, neighbor_frame, topology_features


@dataclass(frozen=True)
class Candidate:
    name: str
    features: str
    dogma_scale: float
    bridge_scale: float
    learning_rate: float
    loss_name: str


CANDIDATES = (
    Candidate("pca100_knn", "pca_go_global", 0.0, 0.03, 0.01, "cross_entropy"),
    Candidate("dogma_global_strong", "pca_go_global", 0.3, 0.03, 0.015, "cross_entropy"),
    Candidate("dogma_global_weak", "pca_go_global", 0.03, 0.03, 0.01, "label_smoothing"),
    Candidate("dogma_standardized", "pca_go", 0.03, 0.03, 0.01, "label_smoothing"),
    Candidate("dogma_standardized_ce", "pca_go", 0.03, 0.03, 0.01, "cross_entropy"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--screen-seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--test-seeds", nargs="+", type=int, default=list(range(42, 52)))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--weight-grid-units", type=int, default=6)
    parser.add_argument("--baseline-mean", type=float, default=0.8978659553184395)
    return parser.parse_args()


def mean_ci(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=float)
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return {
        "mean": float(array.mean()),
        "std": std,
        "ci95": float(1.96 * std / math.sqrt(len(array))),
        "n": int(len(array)),
    }


def pop_outputs(result: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    indices = np.asarray(result.pop("output_indices"), dtype=np.int64)
    classes = np.asarray(result.pop("output_classes"), dtype=str)
    truth = np.asarray(result.pop("output_truth"), dtype=np.int64)
    probabilities = np.asarray(result.pop("output_probabilities"), dtype=np.float32)
    return indices, classes, truth, probabilities


def assert_aligned(outputs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> None:
    reference = outputs[0]
    for current in outputs[1:]:
        for expected, observed, name in zip(
            reference[:3], current[:3], ("indices", "classes", "truth"), strict=True
        ):
            if not np.array_equal(expected, observed):
                raise ValueError(f"Ensemble {name} are not aligned")


def main() -> None:
    args = parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    feature_space = str(artifact.manifest["node_features"]["feature_space"])
    if feature_space != "pca100_go200":
        raise ValueError(f"Expected pca100_go200, got {feature_space}")
    labels = artifact.nodes["cell_type"].astype(str).to_numpy()
    split_values = artifact.nodes["paper_split"].astype(str).to_numpy()
    paper_train = np.flatnonzero(split_values == "train").astype(np.int64)
    paper_validation = np.flatnonzero(split_values == "validation").astype(np.int64)
    arrays, _, _ = data_only_features(artifact, paper_train)
    tensors = {
        name: torch.as_tensor(value, dtype=torch.float32, device=device)
        for name, value in arrays.items()
    }

    local_frame = neighbor_frame(artifact, topology_features(artifact), "knn", 15)
    local = graph_inputs(local_frame, len(artifact.nodes), device, "pca100_knn_k15")
    graph_cache = {}
    for candidate in CANDIDATES:
        key = (candidate.bridge_scale, candidate.dogma_scale)
        if key not in graph_cache:
            dogma = _graph_inputs(
                artifact,
                "dogma",
                device,
                edge_mode="symmetric",
                bridge_relation_scale=candidate.bridge_scale,
            )
            graph_cache[key] = scaled_union(
                local,
                dogma,
                1.0,
                candidate.dogma_scale,
                f"pca100_knn_dogma_{candidate.dogma_scale:g}",
            )

    def fit(candidate: Candidate, split: SplitDefinition, seed: int):
        result = _fit_supervised(
            tensors[candidate.features],
            graph_cache[(candidate.bridge_scale, candidate.dogma_scale)],
            labels,
            split,
            int(seed),
            int(args.epochs),
            model_type="gcn",
            loss_name=candidate.loss_name,
            selection_metric="accuracy",
            learning_rate=candidate.learning_rate,
            return_outputs=True,
        )
        outputs = pop_outputs(result)
        return result, outputs

    screen_outputs: dict[int, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    screen_rows = []
    for seed in args.screen_seeds:
        inner = inner_split(labels, paper_train, int(seed))
        split = SplitDefinition(
            seed=int(seed),
            train_indices=inner.train_indices,
            validation_indices=inner.validation_indices,
            test_indices=paper_validation,
            protocol="nested_paper_train_to_outer_validation",
        )
        screen_outputs[int(seed)] = {}
        for candidate in CANDIDATES:
            result, outputs = fit(candidate, split, int(seed))
            screen_outputs[int(seed)][candidate.name] = outputs
            screen_rows.append(
                {
                    "seed": int(seed),
                    "candidate": candidate.name,
                    "outer_validation_accuracy": float(result["accuracy"]),
                    "outer_validation_macro_f1": float(result["macro_f1"]),
                }
            )
            print(
                f"validation seed={seed} {candidate.name}: {result['accuracy']:.4f}",
                flush=True,
            )

    subset_rows = []
    candidate_names = [candidate.name for candidate in CANDIDATES]
    for size in range(1, len(candidate_names) + 1):
        for subset in itertools.combinations(candidate_names, size):
            scores = []
            for seed in args.screen_seeds:
                outputs = [screen_outputs[int(seed)][name] for name in subset]
                assert_aligned(outputs)
                probabilities = np.mean([output[3] for output in outputs], axis=0)
                scores.append(float(accuracy_score(outputs[0][2], probabilities.argmax(axis=1))))
            mean = float(np.mean(scores))
            std = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
            subset_rows.append(
                {
                    "members": list(subset),
                    "size": int(size),
                    "seed_scores": scores,
                    "mean_accuracy": mean,
                    "std_accuracy": std,
                    "robust_objective": mean - 0.5 * std,
                }
            )
    selected_equal = max(
        subset_rows,
        key=lambda row: (
            row["robust_objective"],
            row["mean_accuracy"],
            -row["size"],
        ),
    )
    weight_rows = []
    units = int(args.weight_grid_units)
    if units < 1:
        raise ValueError("weight-grid-units must be positive")
    for allocation in itertools.product(range(units + 1), repeat=len(candidate_names)):
        if sum(allocation) != units:
            continue
        weights = np.asarray(allocation, dtype=np.float64) / float(units)
        scores = []
        for seed in args.screen_seeds:
            outputs = [screen_outputs[int(seed)][name] for name in candidate_names]
            assert_aligned(outputs)
            probabilities = np.tensordot(
                weights,
                np.stack([output[3] for output in outputs]),
                axes=(0, 0),
            )
            scores.append(float(accuracy_score(outputs[0][2], probabilities.argmax(axis=1))))
        mean = float(np.mean(scores))
        std = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
        weight_rows.append(
            {
                "weights": {
                    name: float(weight)
                    for name, weight in zip(candidate_names, weights, strict=True)
                    if weight > 0.0
                },
                "active_members": int(np.count_nonzero(weights)),
                "seed_scores": scores,
                "mean_accuracy": mean,
                "std_accuracy": std,
                "robust_objective": mean - 0.5 * std,
            }
        )
    selected = max(
        weight_rows,
        key=lambda row: (
            row["robust_objective"],
            row["mean_accuracy"],
            -row["active_members"],
        ),
    )
    selected_weights = dict(selected["weights"])
    selected_names = list(selected_weights)
    print(
        json.dumps(
            {
                "best_equal_weight_ensemble": selected_equal,
                "selected_validation_ensemble": selected,
            },
            indent=2,
        ),
        flush=True,
    )

    candidate_lookup = {candidate.name: candidate for candidate in CANDIDATES}
    test_rows = []
    for seed in args.test_seeds:
        outputs = []
        for name in selected_names:
            result, output = fit(candidate_lookup[name], fixed_split(artifact.nodes, int(seed)), int(seed))
            outputs.append(output)
            test_rows.append(
                {
                    "seed": int(seed),
                    "method": name,
                    "accuracy": float(result["accuracy"]),
                    "macro_f1": float(result["macro_f1"]),
                }
            )
        assert_aligned(outputs)
        probabilities = np.sum(
            [selected_weights[name] * output[3] for name, output in zip(selected_names, outputs, strict=True)],
            axis=0,
        )
        prediction = probabilities.argmax(axis=1)
        ensemble_accuracy = float(accuracy_score(outputs[0][2], prediction))
        ensemble_macro_f1 = float(
            f1_score(outputs[0][2], prediction, average="macro", zero_division=0)
        )
        test_rows.append(
            {
                "seed": int(seed),
                "method": "validation_locked_ensemble",
                "accuracy": ensemble_accuracy,
                "macro_f1": ensemble_macro_f1,
            }
        )
        print(f"test seed={seed} ensemble: {ensemble_accuracy:.4f}", flush=True)

    test_frame = pd.DataFrame(test_rows)
    ensemble_scores = test_frame.loc[
        test_frame["method"].eq("validation_locked_ensemble"), "accuracy"
    ].tolist()
    result_summary = mean_ci(ensemble_scores)
    summary = {
        "benchmark": artifact.manifest["benchmark"],
        "node_feature_space": feature_space,
        "foundation_embeddings_loaded": False,
        "selection_split": "validation",
        "evaluation_split": "test",
        "test_labels_used_for_selection": False,
        "post_hoc_exploratory": True,
        "candidates": [asdict(candidate) for candidate in CANDIDATES],
        "best_equal_weight_ensemble": selected_equal,
        "selected_validation_ensemble": selected,
        "test_accuracy": result_summary,
        "baseline_mean": float(args.baseline_mean),
        "delta_vs_baseline_mean": float(result_summary["mean"] - args.baseline_mean),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(screen_rows).to_csv(args.output_dir / "validation_candidates.csv", index=False)
    pd.DataFrame(subset_rows).to_json(
        args.output_dir / "validation_ensembles.json", orient="records", indent=2
    )
    pd.DataFrame(weight_rows).to_json(
        args.output_dir / "validation_weighted_ensembles.json", orient="records", indent=2
    )
    test_frame.to_csv(args.output_dir / "test_metrics.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
