#!/usr/bin/env python3
"""Evaluate frozen foundation embeddings on the DOGMA fixed protocol.

The upstream embeddings are reordered onto each frozen DOGMA artifact by stable
sample-file and original-cell identifiers.  Supervised splits and strict
zero-shot seen/unseen classes therefore exactly match the current method.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import torch
from sklearn.metrics import (
    accuracy_score,
    adjusted_mutual_info_score,
    adjusted_rand_score,
    f1_score,
)
from sklearn.preprocessing import LabelEncoder
from torch import nn

from dogma.downstream.evaluation import METADATA_TASKS, PAPER_TASKS
from dogma.freeze.artifact import FrozenTransportGraph


METHODS = ("scgpt", "sccello", "saturn_pretrain")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", nargs="+", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 52)))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--adapter-hidden-dim", type=int, default=128)
    parser.add_argument("--adapter-output-dim", type=int, default=64)
    parser.add_argument("--adapter-dropout", type=float, default=0.2)
    parser.add_argument("--neighbors", type=int, default=15)
    parser.add_argument(
        "--zero-shot-training-scope",
        choices=("all_seen", "paper_train", "match_locked"),
        default="all_seen",
        help=(
            "Cells allowed to train the zero-shot adapter. match_locked uses "
            "paper_train for graph1/3 and all_seen for graph2."
        ),
    )
    parser.add_argument(
        "--skip-clustering",
        action="store_true",
        help="Skip Leiden when an existing frozen-embedding clustering run will be reused.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mean_ci(values: pd.Series | list[float] | np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return {
        "mean": float(array.mean()),
        "std": std,
        "ci95": float(1.96 * std / math.sqrt(len(array))),
    }


def fit_standardizer(features: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = features[indices].mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = features[indices].std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    return mean, scale


class LinearProbe(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.classifier = nn.Linear(input_dim, output_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features)


class ZeroShotModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        embedding_dim: int,
        output_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(embedding_dim, output_dim)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.adapter(features)
        return embedding, self.classifier(embedding)


def aligned_embedding(
    artifact: FrozenTransportGraph,
    baseline_root: Path,
    method: str,
    benchmark: str,
) -> np.ndarray:
    graph_path = baseline_root / method / "graphs" / f"{benchmark}.pt"
    payload = torch.load(graph_path, map_location="cpu", weights_only=False)
    baseline_obs = payload["obs"].copy()
    baseline_keys = list(
        zip(
            baseline_obs["sampled_h5ad_file"].astype(str),
            baseline_obs["dogma_original_obs_name"].astype(str),
        )
    )
    artifact_keys = list(
        zip(
            artifact.nodes["domain"].astype(str),
            artifact.nodes["source_cell_id"].astype(str),
        )
    )
    if len(set(baseline_keys)) != len(baseline_keys):
        raise ValueError(f"Duplicate baseline cell keys in {graph_path}")
    baseline_index = {key: index for index, key in enumerate(baseline_keys)}
    missing = [key for key in artifact_keys if key not in baseline_index]
    if missing:
        raise ValueError(f"Could not align {len(missing)} cells in {graph_path}; first={missing[0]}")
    order = np.asarray([baseline_index[key] for key in artifact_keys], dtype=np.int64)
    tensor = payload["x"]
    features = (
        tensor.detach().cpu().float().numpy()
        if torch.is_tensor(tensor)
        else np.asarray(tensor, dtype=np.float32)
    )[order]
    aligned_obs = baseline_obs.iloc[order].reset_index(drop=True)
    for task in PAPER_TASKS:
        expected = artifact.nodes[task].astype(str).to_numpy()
        observed = aligned_obs[task].astype(str).to_numpy()
        mismatch = np.flatnonzero(expected != observed)
        if mismatch.size:
            index = int(mismatch[0])
            raise ValueError(
                f"{method}/{benchmark} label mismatch for {task} at {index}: "
                f"artifact={expected[index]!r}, baseline={observed[index]!r}"
            )
    if not np.isfinite(features).all():
        raise ValueError(f"Non-finite features in {graph_path}")
    return np.ascontiguousarray(features, dtype=np.float32)


def fixed_indices(nodes: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    split = nodes["paper_split"].astype(str).to_numpy()
    return tuple(
        np.flatnonzero(split == name).astype(np.int64)
        for name in ("train", "validation", "test")
    )


def classification_run(
    features: np.ndarray,
    labels: np.ndarray,
    train: np.ndarray,
    validation: np.ndarray,
    test: np.ndarray,
    seed: int,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, float | int]:
    set_seed(seed)
    encoder = LabelEncoder().fit(labels.astype(str))
    encoded = encoder.transform(labels.astype(str)).astype(np.int64)
    if set(np.unique(encoded[train])) != set(range(len(encoder.classes_))):
        raise ValueError("The fixed training split does not contain every supervised class")
    mean, scale = fit_standardizer(features, train)
    standardized = (features - mean) / scale
    x = torch.from_numpy(standardized).to(device)
    y = torch.from_numpy(encoded).to(device)
    train_tensor = torch.from_numpy(train).to(device)
    validation_tensor = torch.from_numpy(validation).to(device)
    test_tensor = torch.from_numpy(test).to(device)
    model = LinearProbe(features.shape[1], len(encoder.classes_)).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    loss_function = nn.CrossEntropyLoss()
    best_loss = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    stale = 0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(model(x)[train_tensor], y[train_tensor])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.inference_mode():
            validation_loss = float(
                loss_function(model(x)[validation_tensor], y[validation_tensor]).item()
            )
        if validation_loss < best_loss - 1e-7:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_state is None:
        raise RuntimeError("Linear probe did not produce a checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        prediction = model(x)[test_tensor].argmax(dim=1).cpu().numpy()
    truth = encoded[test]
    return {
        "accuracy": float(accuracy_score(truth, prediction)),
        "macro_f1": float(f1_score(truth, prediction, average="macro", zero_division=0)),
        "classes": int(len(encoder.classes_)),
        "best_validation_loss": float(best_loss),
        "best_epoch": int(best_epoch),
        "epochs_ran": int(epoch),
        "elapsed_seconds": float(time.perf_counter() - started),
    }


def zero_shot_training_cells(
    labels: np.ndarray,
    seen_classes: tuple[str, ...],
    training_indices: np.ndarray | None,
) -> np.ndarray:
    seen_cells = np.flatnonzero(np.isin(labels, seen_classes)).astype(np.int64)
    if training_indices is not None:
        seen_cells = np.intersect1d(
            seen_cells,
            np.asarray(training_indices, dtype=np.int64),
            assume_unique=True,
        )
    observed = set(labels[seen_cells].astype(str))
    missing = set(seen_classes).difference(observed)
    if missing:
        raise ValueError(
            f"Zero-shot training scope has no cells for seen classes: {sorted(missing)}"
        )
    return seen_cells


def zero_shot_run(
    features: np.ndarray,
    labels: np.ndarray,
    seen_classes: tuple[str, ...],
    unseen_classes: tuple[str, ...],
    test_indices: np.ndarray,
    seed: int,
    device: torch.device,
    args: argparse.Namespace,
    training_indices: np.ndarray | None = None,
) -> list[dict[str, float | int | str]]:
    set_seed(seed)
    seen_cells = zero_shot_training_cells(labels, seen_classes, training_indices)
    unseen_all = np.flatnonzero(np.isin(labels, unseen_classes)).astype(np.int64)
    unseen_test = np.intersect1d(unseen_all, test_indices, assume_unique=True)
    lookup = {label: index for index, label in enumerate(seen_classes)}
    seen_targets = np.asarray([lookup[labels[index]] for index in seen_cells], dtype=np.int64)
    mean, scale = fit_standardizer(features, seen_cells)
    standardized = (features - mean) / scale
    x = torch.from_numpy(standardized).to(device)
    seen_tensor = torch.from_numpy(seen_cells).to(device)
    targets = torch.from_numpy(seen_targets).to(device)
    model = ZeroShotModel(
        features.shape[1],
        args.adapter_hidden_dim,
        args.adapter_output_dim,
        len(seen_classes),
        args.adapter_dropout,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    loss_function = nn.CrossEntropyLoss()
    started = time.perf_counter()
    last_loss = math.nan
    for _ in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        _, logits = model(x)
        loss = loss_function(logits[seen_tensor], targets)
        loss.backward()
        optimizer.step()
        last_loss = float(loss.item())
    model.eval()
    with torch.inference_mode():
        latent, logits = model(x)
        latent = torch.nn.functional.normalize(latent, p=2, dim=1)
        prototypes = []
        for class_id, _label in enumerate(seen_classes):
            indices = seen_cells[seen_targets == class_id]
            prototype = latent[torch.from_numpy(indices).to(device)].mean(dim=0)
            prototypes.append(torch.nn.functional.normalize(prototype, p=2, dim=0))
        prototype_matrix = torch.stack(prototypes)
        training_accuracy = float(
            accuracy_score(
                seen_targets,
                logits[seen_tensor].argmax(dim=1).cpu().numpy(),
            )
        )
        rows: list[dict[str, float | int | str]] = []
        for scope, indices in (("test", unseen_test), ("all", unseen_all)):
            index_tensor = torch.from_numpy(indices).to(device)
            assignments = (latent[index_tensor] @ prototype_matrix.T).argmax(dim=1).cpu().numpy()
            truth = labels[indices]
            rows.append(
                {
                    "scope": scope,
                    "ari": float(adjusted_rand_score(truth, assignments)),
                    "ami": float(adjusted_mutual_info_score(truth, assignments)),
                    "cells": int(len(indices)),
                    "classes_evaluated": int(len(np.unique(truth))),
                    "seen_training_cells": int(len(seen_cells)),
                    "seen_training_scope": (
                        "restricted" if training_indices is not None else "all_seen"
                    ),
                    "seen_training_accuracy": training_accuracy,
                    "final_training_loss": last_loss,
                    "elapsed_seconds": float(time.perf_counter() - started),
                }
            )
    return rows


def clustering_run(
    features: np.ndarray,
    labels: np.ndarray,
    test_indices: np.ndarray,
    seed: int,
    neighbors: int,
) -> list[dict[str, float | int | str]]:
    set_seed(seed)
    started = time.perf_counter()
    data = ad.AnnData(X=features)
    sc.pp.neighbors(
        data,
        n_neighbors=neighbors,
        use_rep="X",
        metric="cosine",
        random_state=seed,
    )
    sc.tl.leiden(
        data,
        resolution=1.0,
        random_state=seed,
        key_added="leiden",
        flavor="igraph",
        n_iterations=2,
        directed=False,
    )
    membership = data.obs["leiden"].astype(str).to_numpy()
    all_indices = np.arange(len(labels), dtype=np.int64)
    rows: list[dict[str, float | int | str]] = []
    for scope, indices in (("test", test_indices), ("all", all_indices)):
        rows.append(
            {
                "scope": scope,
                "ari": float(adjusted_rand_score(labels[indices], membership[indices])),
                "ami": float(adjusted_mutual_info_score(labels[indices], membership[indices])),
                "clusters": int(len(np.unique(membership))),
                "cells": int(len(indices)),
                "elapsed_seconds": float(time.perf_counter() - started),
            }
        )
    return rows


def summarize(
    supervised: pd.DataFrame,
    zero_shot: pd.DataFrame,
    clustering: pd.DataFrame,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for (benchmark, method), group in supervised.groupby(["benchmark", "method"], sort=True):
        key = f"{benchmark}/{method}"
        metadata_by_seed = (
            group.loc[group["task"].isin(METADATA_TASKS)]
            .groupby("seed", sort=True)["accuracy"]
            .mean()
        )
        zero = zero_shot.loc[
            (zero_shot["benchmark"] == benchmark) & (zero_shot["method"] == method)
        ]
        item = {
            "cell_type_accuracy": mean_ci(group.loc[group["task"] == "cell_type", "accuracy"]),
            "development_stage_accuracy": mean_ci(
                group.loc[group["task"] == "development_stage", "accuracy"]
            ),
            "metadata_average_3_tasks": mean_ci(metadata_by_seed),
            "zero_shot_test_ari": mean_ci(zero.loc[zero["scope"] == "test", "ari"]),
            "zero_shot_all_ari": mean_ci(zero.loc[zero["scope"] == "all", "ari"]),
        }
        if not clustering.empty:
            cluster = clustering.loc[
                (clustering["benchmark"] == benchmark)
                & (clustering["method"] == method)
            ]
            item.update(
                {
                    "clustering_test_ari": mean_ci(
                        cluster.loc[cluster["scope"] == "test", "ari"]
                    ),
                    "clustering_test_ami": mean_ci(
                        cluster.loc[cluster["scope"] == "test", "ami"]
                    ),
                    "clustering_all_ari": mean_ci(
                        cluster.loc[cluster["scope"] == "all", "ari"]
                    ),
                    "clustering_all_ami": mean_ci(
                        cluster.loc[cluster["scope"] == "all", "ami"]
                    ),
                }
            )
        output[key] = item
    return output


def main() -> None:
    args = parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    supervised_rows: list[dict[str, Any]] = []
    zero_rows: list[dict[str, Any]] = []
    clustering_rows: list[dict[str, Any]] = []
    alignment_audit: list[dict[str, Any]] = []
    for artifact_path in args.artifacts:
        artifact = FrozenTransportGraph.load(artifact_path, verify_hashes=False)
        benchmark = str(artifact.manifest["benchmark"])
        train, validation, test = fixed_indices(artifact.nodes)
        labels = artifact.nodes["cell_type"].astype(str).to_numpy()
        for method in args.methods:
            features = aligned_embedding(artifact, args.baseline_root, method, benchmark)
            alignment_audit.append(
                {
                    "benchmark": benchmark,
                    "method": method,
                    "cells": int(len(features)),
                    "embedding_dim": int(features.shape[1]),
                    "alignment": "bijective stable cell-key mapping",
                }
            )
            for seed in args.seeds:
                for task in PAPER_TASKS:
                    result = classification_run(
                        features,
                        artifact.nodes[task].astype(str).to_numpy(),
                        train,
                        validation,
                        test,
                        seed,
                        device,
                        args,
                    )
                    supervised_rows.append(
                        {
                            "benchmark": benchmark,
                            "method": method,
                            "seed": seed,
                            "task": task,
                            **result,
                        }
                    )
                zero_training_indices = None
                if args.zero_shot_training_scope == "paper_train" or (
                    args.zero_shot_training_scope == "match_locked"
                    and benchmark in {"graph1", "graph3"}
                ):
                    zero_training_indices = train
                for result in zero_shot_run(
                    features,
                    labels,
                    tuple(artifact.manifest["seen_classes"]),
                    tuple(artifact.manifest["unseen_classes"]),
                    test,
                    seed,
                    device,
                    args,
                    training_indices=zero_training_indices,
                ):
                    zero_rows.append(
                        {"benchmark": benchmark, "method": method, "seed": seed, **result}
                    )
                if not args.skip_clustering:
                    for result in clustering_run(features, labels, test, seed, args.neighbors):
                        clustering_rows.append(
                            {"benchmark": benchmark, "method": method, "seed": seed, **result}
                        )
                print(f"[{benchmark}] {method} seed={seed} complete", flush=True)

    supervised = pd.DataFrame(supervised_rows)
    zero_shot = pd.DataFrame(zero_rows)
    clustering = pd.DataFrame(clustering_rows)
    summary = {
        "protocol": {
            "artifacts": [str(path.resolve()) for path in args.artifacts],
            "baseline_root": str(args.baseline_root.resolve()),
            "fixed_supervised_split": True,
            "fixed_zero_shot_classes": True,
            "zero_shot_training_scope": args.zero_shot_training_scope,
            "metadata_average_tasks": list(METADATA_TASKS),
            "seeds": args.seeds,
            "supervised_readout": "frozen-embedding linear probe",
            "zero_shot_readout": "two-layer MLP adapter plus seen prototypes",
            "clustering": f"cosine {args.neighbors}-NN plus Leiden resolution 1",
            "clustering_skipped": bool(args.skip_clustering),
            "test_labels_used_for_selection": False,
        },
        "alignment_audit": alignment_audit,
        "results": summarize(supervised, zero_shot, clustering),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    supervised.to_csv(args.output_dir / "supervised_test.csv", index=False)
    zero_shot.to_csv(args.output_dir / "zero_shot.csv", index=False)
    clustering.to_csv(args.output_dir / "clustering.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
