#!/usr/bin/env python3
"""Compare locked DOGMA and KNN three-model ensembles at matched compute."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from dogma.downstream.evaluation import _fit_supervised, _graph_inputs
from dogma.freeze.artifact import FrozenTransportGraph
from run_data_only_cell_graphmix_optuna import scaled_union
from run_pca100_cell_ensemble import CANDIDATES, assert_aligned, pop_outputs
from run_pca100_data_only_locked_test import data_only_features, fixed_split
from graph_topology_utils import graph_inputs, neighbor_frame, topology_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--selection-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--groups", type=int, default=10)
    parser.add_argument("--ensemble-size", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=100)
    return parser.parse_args()


def summarize(values: np.ndarray) -> dict[str, float | int]:
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return {
        "mean": float(values.mean()),
        "std": std,
        "ci95": float(1.96 * std / math.sqrt(len(values))),
        "n": int(len(values)),
    }


def main() -> None:
    args = parse_args()
    if args.ensemble_size != 3:
        raise ValueError("This locked confirmation requires ensemble-size=3")
    torch.set_num_threads(4)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    if artifact.manifest["node_features"]["feature_space"] != "pca100_go200":
        raise ValueError("Matched confirmation requires pca100_go200")
    selection = json.loads(args.selection_summary.read_text(encoding="utf-8"))
    selected_names = list(selection["selected_validation_ensemble"]["members"])
    expected = {"dogma_global_strong", "dogma_global_weak", "dogma_standardized"}
    if set(selected_names) != expected:
        raise ValueError(f"Unexpected locked DOGMA members: {selected_names}")
    lookup = {candidate.name: candidate for candidate in CANDIDATES}
    dogma_candidates = [lookup[name] for name in selected_names]
    knn_candidate = lookup["pca100_knn"]

    split = fixed_split(artifact.nodes, args.seed_start)
    arrays, _, _ = data_only_features(artifact, split.train_indices)
    tensors = {
        name: torch.as_tensor(value, dtype=torch.float32, device=device)
        for name, value in arrays.items()
    }
    labels = artifact.nodes["cell_type"].astype(str).to_numpy()
    local_frame = neighbor_frame(artifact, topology_features(artifact), "knn", 15)
    local = graph_inputs(local_frame, len(artifact.nodes), device, "pca100_knn_k15")
    graph_cache = {}
    for candidate in dogma_candidates:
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

    def fit(candidate, graph, seed: int):
        result: dict[str, Any] = _fit_supervised(
            tensors[candidate.features],
            graph,
            labels,
            fixed_split(artifact.nodes, seed),
            int(seed),
            int(args.epochs),
            model_type="gcn",
            loss_name=candidate.loss_name,
            selection_metric="accuracy",
            learning_rate=candidate.learning_rate,
            return_outputs=True,
        )
        return result, pop_outputs(result)

    rows = []
    for group in range(args.groups):
        seeds = [
            int(args.seed_start + group * args.ensemble_size + offset)
            for offset in range(args.ensemble_size)
        ]
        knn_outputs = []
        dogma_outputs = []
        for seed in seeds:
            result, output = fit(knn_candidate, local, seed)
            knn_outputs.append(output)
            rows.append(
                {
                    "group": group,
                    "seed": seed,
                    "family": "knn",
                    "member": knn_candidate.name,
                    "accuracy": float(result["accuracy"]),
                    "macro_f1": float(result["macro_f1"]),
                }
            )
        rotated = dogma_candidates[group % len(dogma_candidates) :] + dogma_candidates[: group % len(dogma_candidates)]
        for seed, candidate in zip(seeds, rotated, strict=True):
            result, output = fit(
                candidate,
                graph_cache[(candidate.bridge_scale, candidate.dogma_scale)],
                seed,
            )
            dogma_outputs.append(output)
            rows.append(
                {
                    "group": group,
                    "seed": seed,
                    "family": "dogma",
                    "member": candidate.name,
                    "accuracy": float(result["accuracy"]),
                    "macro_f1": float(result["macro_f1"]),
                }
            )
        assert_aligned(knn_outputs)
        assert_aligned(dogma_outputs)
        if not np.array_equal(knn_outputs[0][2], dogma_outputs[0][2]):
            raise ValueError("DOGMA and KNN truth arrays differ")
        truth = knn_outputs[0][2]
        for family, outputs in (("knn_ensemble", knn_outputs), ("dogma_ensemble", dogma_outputs)):
            probabilities = np.mean([output[3] for output in outputs], axis=0)
            prediction = probabilities.argmax(axis=1)
            rows.append(
                {
                    "group": group,
                    "seed": "|".join(map(str, seeds)),
                    "family": family,
                    "member": "equal_probability_average",
                    "accuracy": float(accuracy_score(truth, prediction)),
                    "macro_f1": float(
                        f1_score(truth, prediction, average="macro", zero_division=0)
                    ),
                }
            )
        print(f"group={group} seeds={seeds} complete", flush=True)

    frame = pd.DataFrame(rows)
    pivot = frame.loc[frame["family"].isin(("knn_ensemble", "dogma_ensemble"))].pivot(
        index="group", columns="family", values="accuracy"
    )
    delta = (pivot["dogma_ensemble"] - pivot["knn_ensemble"]).to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    bootstrap = rng.choice(delta, size=(100000, len(delta)), replace=True).mean(axis=1)
    summary = {
        "benchmark": artifact.manifest["benchmark"],
        "node_feature_space": "pca100_go200",
        "foundation_embeddings_loaded": False,
        "selection_summary": str(args.selection_summary.resolve()),
        "test_labels_used_for_selection": False,
        "post_hoc_exploratory": True,
        "groups": int(args.groups),
        "ensemble_size": int(args.ensemble_size),
        "dogma_members": selected_names,
        "knn": summarize(pivot["knn_ensemble"].to_numpy(dtype=float)),
        "dogma": summarize(pivot["dogma_ensemble"].to_numpy(dtype=float)),
        "paired_delta": {
            **summarize(delta),
            "bootstrap_ci95": [
                float(np.quantile(bootstrap, 0.025)),
                float(np.quantile(bootstrap, 0.975)),
            ],
            "wins": int(np.sum(delta > 0)),
            "ties": int(np.sum(delta == 0)),
            "losses": int(np.sum(delta < 0)),
            "per_group": delta.tolist(),
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "member_and_ensemble_metrics.csv", index=False)
    pivot.assign(delta=delta).to_csv(args.output_dir / "paired_ensemble_metrics.csv")
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
