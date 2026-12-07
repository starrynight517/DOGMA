#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dogma.downstream.evaluation import (
    MODEL_TYPES,
    _feature_matrix,
    _fit_zero_shot,
    _graph_inputs,
)
from dogma.freeze.artifact import FrozenTransportGraph


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-type", choices=MODEL_TYPES, required=True)
    parser.add_argument(
        "--edge-mode",
        choices=("symmetric", "directed_scalar", "directed_relation", "directed_uncertainty"),
        default="symmetric",
    )
    parser.add_argument("--bridge-relation-scale", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 52)))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    features = torch.as_tensor(
        _feature_matrix(artifact.nodes), dtype=torch.float32, device=device
    )
    graph = _graph_inputs(
        artifact,
        "dogma",
        device,
        edge_mode=args.edge_mode,
        bridge_relation_scale=args.bridge_relation_scale,
    )
    split = artifact.nodes["paper_split"].astype(str).to_numpy()
    training = np.flatnonzero(split == "train")
    evaluation = np.flatnonzero(split == "validation")
    labels = artifact.nodes["cell_type"].astype(str).to_numpy()
    rows: list[dict[str, object]] = []
    for seed in args.seeds:
        metrics = _fit_zero_shot(
            features,
            graph,
            labels,
            tuple(artifact.manifest["seen_classes"]),
            tuple(artifact.manifest["unseen_classes"]),
            seed,
            args.epochs,
            model_type=args.model_type,
            learning_rate=args.learning_rate,
            evaluation_indices=evaluation,
            training_indices=training,
        )
        rows.append({"seed": seed, **metrics})
        print(f"seed={seed} zero_shot_ari={metrics['ari']:.4f}", flush=True)
    frame = pd.DataFrame(rows)
    values = frame["ari"].to_numpy(dtype=float)
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    summary = {
        "artifact": str(args.artifact.resolve()),
        "selection_split": "validation",
        "test_labels_used": False,
        "model_type": args.model_type,
        "edge_mode": args.edge_mode,
        "bridge_relation_scale": args.bridge_relation_scale,
        "learning_rate": args.learning_rate,
        "seeds": args.seeds,
        "zero_shot_ari_mean": float(values.mean()),
        "zero_shot_ari_ci95": float(1.96 * std / np.sqrt(len(values))),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "validation_seed_metrics.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
