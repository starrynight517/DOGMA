#!/usr/bin/env python3
"""Run the frozen Graph2 current-consumer foundation-feature ablation.

This audit changes only the node feature matrix.  Both arms use the exact
validation-locked Graph2 cell-type GCN consumer from
``run_pca100_data_only_locked_test.py``.  Foundation graph relations are never
constructed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sklearn.preprocessing import StandardScaler

from dogma.freeze.artifact import FrozenTransportGraph
from run_pca100_data_only_locked_test import (
    data_only_features,
    evaluate_cell_graphmix,
    fixed_split,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "runs/graph2_main_consumer_foundation_concat_v1"
DEFAULT_ARTIFACT = (
    ROOT / "runs/pca100_go200_dogma_20260726/graph2/frozen_transport_graph"
)
DEFAULT_SELECTION = (
    ROOT
    / "runs/pca100_data_only_cell_small_dogma_optuna_20260726/graph2/summary.json"
)
DEFAULT_LOCKED_RUN = ROOT / "runs/pca100_data_only_locked_test_20260726/graph2"
DEFAULT_BASELINE_ROOT = Path(
    "./data/"
    "datasets_sampled_leiden/baseline_reproduction"
)
DEFAULT_PROTOCOL = DEFAULT_OUTPUT_DIR / "PROTOCOL.md"

EXPECTED_ARTIFACT_MANIFEST_SHA256 = (
    "0bf768af7343c3b5f7bb0f52ef0962d29d9b99b9092a32ab1d365033706dc0e7"
)
EXPECTED_SELECTION_SHA256 = (
    "8e9f21fea983a2d9282e53afea467c71837ca4f39809a8229485017bf1a18f9b"
)
EXPECTED_PROTOCOL_SHA256 = (
    "f5c2bc6b3fda1f566720d7c2a142ff956b96dd605c365c837f6b0becbee09cc7"
)
EXPECTED_PARAMS: dict[str, Any] = {
    "bridge_scale": 0.001,
    "dogma_scale": 0.0003,
    "features": "pca_domain_block",
    "learning_rate": 0.01,
    "local_k": 20,
    "local_scale": 1.0,
    "local_type": "knn",
    "loss_name": "cross_entropy",
    "model_type": "gcn",
}
SEEDS = tuple(range(42, 52))
EPOCHS = 80
FOUNDATION_METHODS = ("scgpt", "sccello")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--selection-summary", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--locked-run-dir", type=Path, default=DEFAULT_LOCKED_RUN)
    parser.add_argument("--baseline-root", type=Path, default=DEFAULT_BASELINE_ROOT)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate all locks, alignment, and feature construction without fitting.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ordered_key_hash(keys: Iterable[tuple[str, str]]) -> str:
    digest = hashlib.sha256()
    for domain, cell_id in keys:
        digest.update(domain.encode("utf-8"))
        digest.update(b"\0")
        digest.update(cell_id.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def bijective_alignment_order(
    artifact_keys: list[tuple[str, str]],
    source_keys: list[tuple[str, str]],
    *,
    source_name: str,
) -> np.ndarray:
    if len(set(artifact_keys)) != len(artifact_keys):
        raise ValueError("Artifact (domain, source_cell_id) keys are not unique")
    if len(set(source_keys)) != len(source_keys):
        raise ValueError(f"Duplicate stable cell keys in {source_name}")
    artifact_set = set(artifact_keys)
    source_set = set(source_keys)
    missing = artifact_set.difference(source_set)
    extra = source_set.difference(artifact_set)
    if missing or extra:
        first_missing = next(iter(sorted(missing)), None)
        first_extra = next(iter(sorted(extra)), None)
        raise ValueError(
            f"Non-bijective cell alignment for {source_name}: "
            f"missing={len(missing)} first_missing={first_missing!r}; "
            f"extra={len(extra)} first_extra={first_extra!r}"
        )
    lookup = {key: index for index, key in enumerate(source_keys)}
    return np.asarray([lookup[key] for key in artifact_keys], dtype=np.int64)


def load_key_only_aligned_embedding(
    artifact: FrozenTransportGraph,
    graph_path: Path,
    method: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    payload = torch.load(graph_path, map_location="cpu", weights_only=False)
    if "obs" not in payload or "x" not in payload:
        raise ValueError(f"Foundation payload lacks obs/x: {graph_path}")
    # Deliberately access only the two stable-key columns. Task labels in obs are
    # neither read nor compared, because that would contaminate this alignment.
    key_columns = ("sampled_h5ad_file", "dogma_original_obs_name")
    obs = payload["obs"]
    missing_columns = [column for column in key_columns if column not in obs]
    if missing_columns:
        raise ValueError(f"Missing stable key columns in {graph_path}: {missing_columns}")
    source_key_frame = obs.loc[:, list(key_columns)]
    source_keys = list(
        zip(
            source_key_frame[key_columns[0]].astype(str),
            source_key_frame[key_columns[1]].astype(str),
        )
    )
    artifact_keys = list(
        zip(
            artifact.nodes["domain"].astype(str),
            artifact.nodes["source_cell_id"].astype(str),
        )
    )
    order = bijective_alignment_order(
        artifact_keys,
        source_keys,
        source_name=f"{method}/{artifact.manifest.get('benchmark', 'unknown')}",
    )
    tensor = payload["x"]
    raw = (
        tensor.detach().cpu().float().numpy()
        if torch.is_tensor(tensor)
        else np.asarray(tensor, dtype=np.float32)
    )
    if raw.ndim != 2 or raw.shape[0] != len(source_keys):
        raise ValueError(
            f"Embedding/obs shape mismatch for {method}: {raw.shape} vs {len(source_keys)}"
        )
    aligned = np.ascontiguousarray(raw[order], dtype=np.float32)
    if not np.isfinite(aligned).all():
        raise ValueError(f"Non-finite values in aligned {method} embedding")
    audit = {
        "method": method,
        "source_path": str(graph_path.resolve()),
        "source_sha256": sha256_file(graph_path),
        "source_rows": int(len(source_keys)),
        "embedding_dim": int(aligned.shape[1]),
        "stable_key_mapping": {
            "artifact_columns": ["domain", "source_cell_id"],
            "source_columns": list(key_columns),
            "bijective": True,
            "artifact_ordered_key_sha256": ordered_key_hash(artifact_keys),
            "source_ordered_key_sha256": ordered_key_hash(source_keys),
            "aligned_ordered_key_sha256": ordered_key_hash(
                [source_keys[index] for index in order]
            ),
            "baseline_task_label_columns_accessed": False,
        },
        "payload_metadata": {
            "method": str(payload.get("method", method)),
            "feature_space": str(payload.get("feature_space", "unknown")),
            "model": str(payload.get("model", "unknown")),
        },
    }
    return aligned, audit


def train_only_standardize(
    features: np.ndarray, train_indices: np.ndarray
) -> tuple[np.ndarray, dict[str, float | int]]:
    scaler = StandardScaler().fit(features[train_indices])
    standardized = np.ascontiguousarray(
        scaler.transform(features).astype(np.float32, copy=False)
    )
    train_values = standardized[train_indices]
    audit: dict[str, float | int] = {
        "fit_cells": int(len(train_indices)),
        "features": int(features.shape[1]),
        "max_abs_train_mean": float(
            np.max(np.abs(train_values.mean(axis=0, dtype=np.float64)))
        ),
        "min_train_std": float(train_values.std(axis=0, dtype=np.float64).min()),
        "max_train_std": float(train_values.std(axis=0, dtype=np.float64).max()),
        "zero_variance_features": int(np.sum(np.asarray(scaler.var_) == 0.0)),
    }
    if not np.isfinite(standardized).all():
        raise ValueError("Standardization produced non-finite foundation features")
    return standardized, audit


def validate_locked_selection(selection: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "benchmark_graph2": selection.get("benchmark") == "graph2",
        "validation_selected": selection.get("selection_split") == "validation",
        "test_labels_unused": selection.get("test_labels_used") is False,
        "pca100_go200": selection.get("node_feature_space") == "pca100_go200",
        "no_foundation_in_selection": selection.get("foundation_embeddings_loaded")
        is False,
        "params_exact": selection.get("best_params") == EXPECTED_PARAMS,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"Locked supervised selection failed checks: {failed}")
    return checks


def summarize(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=float)
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return {
        "mean": float(values.mean()),
        "std": std,
        "ci95": float(1.96 * std / math.sqrt(len(values))),
        "n": int(len(values)),
    }


def paired_summary(delta: np.ndarray) -> dict[str, Any]:
    delta = np.asarray(delta, dtype=float)
    if np.all(delta == 0.0):
        statistic, p_value = 0.0, 1.0
    else:
        result = wilcoxon(delta, alternative="two-sided", method="auto")
        statistic, p_value = float(result.statistic), float(result.pvalue)
    return {
        **summarize(delta),
        "normal_ci95": [
            float(delta.mean() - 1.96 * delta.std(ddof=1) / math.sqrt(len(delta))),
            float(delta.mean() + 1.96 * delta.std(ddof=1) / math.sqrt(len(delta))),
        ],
        "wins": int(np.sum(delta > 0.0)),
        "ties": int(np.sum(delta == 0.0)),
        "losses": int(np.sum(delta < 0.0)),
        "wilcoxon_two_sided_statistic": statistic,
        "wilcoxon_two_sided_p": p_value,
    }


def locked_control_frame(locked_run_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    metrics_path = locked_run_dir / "supervised_test.csv"
    summary_path = locked_run_dir / "summary.json"
    frame = pd.read_csv(metrics_path)
    frame = frame.loc[frame["task"].eq("cell_type"), ["seed", "accuracy"]].copy()
    frame["seed"] = frame["seed"].astype(int)
    if sorted(frame["seed"].tolist()) != list(SEEDS):
        raise ValueError("Frozen current-control CSV does not contain seeds 42..51 exactly")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected_mean = float(summary["results"]["cell_type_accuracy"]["mean"])
    if not np.isclose(frame["accuracy"].mean(), expected_mean, atol=1e-15):
        raise ValueError("Frozen current-control CSV and summary disagree")
    provenance = {
        "supervised_test_csv": str(metrics_path.resolve()),
        "supervised_test_csv_sha256": sha256_file(metrics_path),
        "summary_json": str(summary_path.resolve()),
        "summary_json_sha256": sha256_file(summary_path),
        "frozen_mean_accuracy": expected_mean,
    }
    return frame.rename(columns={"accuracy": "frozen_control_accuracy"}), provenance


def main() -> None:
    args = parse_args()
    selection = json.loads(args.selection_summary.read_text(encoding="utf-8"))
    selection_checks = validate_locked_selection(selection)
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    if artifact.manifest.get("benchmark") != "graph2":
        raise ValueError("This frozen runner accepts only Graph2")
    feature_space = artifact.manifest["node_features"]["feature_space"]
    if feature_space != "pca100_go200":
        raise ValueError(f"Expected pca100_go200, got {feature_space}")

    split = fixed_split(artifact.nodes, SEEDS[0])
    split_counts = {
        "train": int(len(split.train_indices)),
        "validation": int(len(split.validation_indices)),
        "test": int(len(split.test_indices)),
    }
    arrays, _, _ = data_only_features(artifact, split.train_indices)
    control = np.ascontiguousarray(arrays["pca_domain_block"], dtype=np.float32)

    embedding_audits: dict[str, Any] = {}
    standardized_embeddings: list[np.ndarray] = []
    standardization_audits: dict[str, Any] = {}
    for method in FOUNDATION_METHODS:
        graph_path = args.baseline_root / method / "graphs/graph2.pt"
        embedding, alignment_audit = load_key_only_aligned_embedding(
            artifact, graph_path, method
        )
        standardized, standardization_audit = train_only_standardize(
            embedding, split.train_indices
        )
        standardized_embeddings.append(standardized)
        embedding_audits[method] = alignment_audit
        standardization_audits[method] = standardization_audit
    augmented = np.ascontiguousarray(
        np.concatenate([control, *standardized_embeddings], axis=1), dtype=np.float32
    )
    if not np.array_equal(augmented[:, : control.shape[1]], control):
        raise RuntimeError("Foundation concatenation altered the current-control block")

    _, locked_provenance = locked_control_frame(args.locked_run_dir)
    manifest = {
        "status": "preflight_complete" if args.preflight_only else "run_complete",
        "post_hoc_exploratory": True,
        "eligible_to_replace_main_table": False,
        "protocol": str(args.protocol.resolve()),
        "protocol": str(args.protocol),
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": sha256_file(Path(__file__)),
        "artifact": str(args.artifact.resolve()),
        "artifact_hash": artifact.manifest["artifact_hash"],
        "selection_summary": str(args.selection_summary.resolve()),
        "selection_checks": selection_checks,
        "locked_control_provenance": locked_provenance,
        "consumer": {
            **EXPECTED_PARAMS,
            "epochs": EPOCHS,
            "seeds": list(SEEDS),
            "paper_split_protocol": split.protocol,
            "foundation_relations_added": False,
            "hyperparameter_search_performed": False,
        },
        "split_counts": split_counts,
        "arms": {
            "current_control": {
                "features": ["pca_domain_block"],
                "dimension": int(control.shape[1]),
            },
            "foundation_concat": {
                "features": ["pca_domain_block", "scgpt", "sccello"],
                "dimension": int(augmented.shape[1]),
                "foundation_standardizer_fit_scope": "paper_train_only",
            },
        },
        "foundation_sources": embedding_audits,
        "foundation_standardization": standardization_audits,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.preflight_only:
        (args.output_dir / "preflight_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)
        return

    torch.set_num_threads(4)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    arm_frames: list[pd.DataFrame] = []
    for arm, features in (
        ("current_control", control),
        ("foundation_concat", augmented),
    ):
        arm_arrays = dict(arrays)
        arm_arrays["pca_domain_block"] = features
        frame = evaluate_cell_graphmix(
            artifact,
            EXPECTED_PARAMS,
            arm_arrays,
            device,
            list(SEEDS),
            EPOCHS,
        )
        frame.insert(0, "arm", arm)
        arm_frames.append(frame)
    arm_metrics = pd.concat(arm_frames, ignore_index=True)
    arm_metrics.to_csv(args.output_dir / "arm_metrics.csv", index=False)

    paired = arm_metrics.pivot(index="seed", columns="arm", values="accuracy")
    paired = paired.loc[list(SEEDS)].reset_index()
    paired["delta_accuracy"] = (
        paired["foundation_concat"] - paired["current_control"]
    )
    frozen, _ = locked_control_frame(args.locked_run_dir)
    paired = paired.merge(frozen, on="seed", how="left", validate="one_to_one")
    paired["control_minus_frozen"] = (
        paired["current_control"] - paired["frozen_control_accuracy"]
    )
    paired.to_csv(args.output_dir / "paired_seed_results.csv", index=False)

    control_difference = paired["control_minus_frozen"].to_numpy(dtype=float)
    exact_reproduction = bool(np.array_equal(control_difference, np.zeros(10)))
    summary = {
        "benchmark": "graph2",
        "task": "cell_type",
        "post_hoc_exploratory": True,
        "eligible_to_replace_main_table": False,
        "current_control": summarize(
            paired["current_control"].to_numpy(dtype=float)
        ),
        "foundation_concat": summarize(
            paired["foundation_concat"].to_numpy(dtype=float)
        ),
        "paired_foundation_minus_control": paired_summary(
            paired["delta_accuracy"].to_numpy(dtype=float)
        ),
        "control_reproduction": {
            "exact_seedwise_accuracy_match": exact_reproduction,
            "max_abs_accuracy_difference": float(np.max(np.abs(control_difference))),
            "valid_for_paired_interpretation": exact_reproduction,
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
