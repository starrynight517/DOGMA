#!/usr/bin/env python3
"""Paired scGPT/scCello augmentation in the six exact main-table consumers."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from dogma.downstream.evaluation import METADATA_TASKS, _fit_supervised
from dogma.freeze.artifact import FrozenTransportGraph
from run_data_only_cell_graphmix_optuna import scaled_union
from run_graph2_main_consumer_foundation_concat import (
    load_key_only_aligned_embedding,
    sha256_file,
    train_only_standardize,
)
from run_multiview_architecture_screen import build_graph
from run_pca100_data_only_locked_test import (
    data_only_features,
    evaluate_cell_graphmix,
    fixed_split,
)
from graph_topology_utils import (
    graph_inputs,
    neighbor_frame,
    topology_features,
)


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "runs/main_consumer_foundation_classification_v1"
PROTOCOL = RUN_ROOT / "PROTOCOL.md"
PROTOCOL_SHA256 = "254adcc39636d75b6d916bdf192bafc3eb9018f37b82c389cdbe7fbfa31955bb"
BASELINE_ROOT = Path(
    "./data/"
    "datasets_sampled_leiden/baseline_reproduction"
)
GRAPHS = ("graph1", "graph2", "graph3")
ARMS = ("current_control", "foundation_concat")
SEEDS = tuple(range(42, 52))
ARTIFACT_MANIFEST_SHA256 = {
    "graph1": "dbea5fe0549f8dffe008a9cb6f47e7579fd9dbb26e60562a367865c6ca2cb44c",
    "graph2": "0bf768af7343c3b5f7bb0f52ef0962d29d9b99b9092a32ab1d365033706dc0e7",
    "graph3": "c815be4fdc988b4c3b3bb18d96e650f4a441331e62348ef87e6251081a45424a",
}
FOUNDATION_SHA256 = {
    "graph1": {
        "scgpt": "d80d88ae9ccc43fa20e70a88dc25f25f568a082c3bc8f66b9fe0834d40968bec",
        "sccello": "721d5618154bcbb1bb49bb48bce025ffb72372fa69104daf751eda715d9bad83",
    },
    "graph2": {
        "scgpt": "a2bc826b48c5a2a2031b5317aeb2878afe827144cd2df7f0f917cb65ac4fe2bf",
        "sccello": "09d5df9167741f324fd069daea6889bf59597e394ffe1f97ef27f2d9a1ff3c1b",
    },
    "graph3": {
        "scgpt": "e62c847e41a4109fa96bc1924c6e6d1355b0d2e51e889cd332384593e532b027",
        "sccello": "60e97de11659073f23eab9e48d9c2b939843f1e14051788afead7058638bb64a",
    },
}
CELL_SELECTIONS = {
    "graph1": (
        ROOT / "runs/pca100_data_only_cell_domain_graphmix_optuna_20260726/graph1/summary.json",
        "76c30bfe29e0f78ab3c93a201a0d02d171dca5cfee54121fbfec65e5a888ee33",
    ),
    "graph2": (
        ROOT / "runs/pca100_data_only_cell_small_dogma_optuna_20260726/graph2/summary.json",
        "8e9f21fea983a2d9282e53afea467c71837ca4f39809a8229485017bf1a18f9b",
    ),
}
GRAPH3_MAIN_SUMMARY = (
    ROOT / "runs/pca100_tissue_gated_dogma_cell_search_20260726/graph3/summary.json"
)
GRAPH3_MAIN_SUMMARY_SHA256 = (
    "ff3a1096b93ef0cb0a13e7564f3c9882d589e38581a30a063ad92e8104021658"
)
FROZEN_SOURCE_SHA256 = {
    ROOT / "dogma_code/run_pca100_data_only_locked_test.py":
        "386dab56e463dc22ff190cf21fa8d14a160d3718b49fcd10419a3824d425003b",
    ROOT / "dogma_code/run_pca100_filtered_dogma_cell_search.py":
        "feda25fec53b3620518cb7a2a29a43494f873b539c7ad89e4551b2f40df0cde3",
    ROOT / "dogma_code/dogma/downstream/evaluation.py":
        "8d04776329bf351f15d472436bd2fbd934a5aea8c4c38d124d6f4461701c8ec1",
    ROOT / "dogma_code/run_data_only_cell_graphmix_optuna.py":
        "2330c122a9aa318e93b6b696eb171b40f5c73a002c8aff5b97a7ab57304b5c02",
    ROOT / "dogma_code/graph_topology_utils.py":
        "a2cca3e21a9a1a1c9eed10b6aedfb4173f4853b4e6079cb33c16f93280f2fba3",
    ROOT / "dogma_code/run_multiview_architecture_screen.py":
        "c8c855d5f518798fd1abc8498fd4679cafd4e3ab95cef9652741836b952b7f95",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", choices=GRAPHS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--baseline-root", type=Path, default=BASELINE_ROOT)
    parser.add_argument("--output-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    return parser.parse_args()


def array_sha256(values: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def mean_ci(values: pd.Series | np.ndarray) -> dict[str, float | int]:
    array = np.asarray(values, dtype=float)
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return {
        "mean": float(array.mean()),
        "std": std,
        "ci95": float(1.96 * std / math.sqrt(len(array))),
        "n": int(len(array)),
    }


def bh_adjust(values: pd.Series) -> pd.Series:
    valid = values.dropna().astype(float)
    output = pd.Series(np.nan, index=values.index, dtype=float)
    if valid.empty:
        return output
    order = np.argsort(valid.to_numpy())
    ranked = valid.to_numpy()[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.clip(adjusted, 0.0, 1.0)
    output.loc[valid.index] = restored
    return output


def paired_stats(candidate: pd.Series, control: pd.Series) -> dict[str, Any]:
    shared = sorted(set(candidate.index) & set(control.index))
    if shared != list(SEEDS):
        raise ValueError(f"Paired series do not contain seeds 42-51: {shared}")
    delta = candidate.loc[shared].to_numpy(dtype=float) - control.loc[shared].to_numpy(dtype=float)
    mean = float(delta.mean())
    half = float(1.96 * delta.std(ddof=1) / math.sqrt(len(delta)))
    zero = np.isclose(delta, 0.0)
    nonzero = delta[~zero]
    if len(nonzero) == 0:
        p_value = 1.0
    else:
        # Accuracy differences are rational correct-count proportions. Round
        # away binary representation noise before ranking so theoretical ties
        # remain ties, then enumerate every sign assignment (n <= 10).
        absolute = np.round(np.abs(nonzero), decimals=12)
        ranks = rankdata(absolute, method="average")
        observed = abs(float(np.dot(np.sign(nonzero), ranks)))
        extreme = 0
        for signs in itertools.product((-1.0, 1.0), repeat=len(ranks)):
            statistic = abs(float(np.dot(np.asarray(signs), ranks)))
            extreme += int(statistic >= observed - 1e-12)
        p_value = float(extreme / (2 ** len(ranks)))
    return {
        "paired_n": len(delta),
        "delta": mean,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
        "wins": int(((delta > 0) & ~zero).sum()),
        "ties": int(zero.sum()),
        "losses": int(((delta < 0) & ~zero).sum()),
        "wilcoxon_p": p_value,
    }


def artifact_path(graph: str) -> Path:
    return ROOT / "runs/pca100_go200_dogma_20260726" / graph / "frozen_transport_graph"


def foundation_features(
    artifact: FrozenTransportGraph,
    graph: str,
    baseline_root: Path,
    paper_train: np.ndarray,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    blocks: list[np.ndarray] = []
    audit: dict[str, Any] = {}
    for method in ("scgpt", "sccello"):
        path = baseline_root / method / "graphs" / f"{graph}.pt"
        embedding, alignment = load_key_only_aligned_embedding(artifact, path, method)
        standardized, scaling = train_only_standardize(embedding, paper_train)
        blocks.append(standardized)
        audit[method] = {"alignment": alignment, "scaling": scaling}
    return blocks, audit


def evaluate_metadata_features(
    artifact: FrozenTransportGraph,
    standardized: dict[str, np.ndarray],
    features_np: np.ndarray,
    arm: str,
    device: torch.device,
) -> pd.DataFrame:
    graph_name = str(artifact.manifest["benchmark"])
    graph = build_graph(
        artifact,
        standardized,
        device,
        add_foundation_relations=False,
        foundation_k=15,
        foundation_temperature=0.1,
        bridge_scale=0.03,
    )
    features = torch.as_tensor(features_np, dtype=torch.float32, device=device)
    bridge_strength = 0.15 if graph_name == "graph3" else 0.05
    options = {
        "view_dims": (features.shape[1],),
        "hidden_dim": 128,
        "dropout": 0.2,
        "view_dropout": 0.0 if graph_name == "graph2" else 0.1,
        "gate_mode": "legacy",
        "initial_relation_strength": [
            bridge_strength if name == "dogma_bridge" else 0.15
            for name in graph.relation_names
        ],
    }
    loss = "cross_entropy" if graph_name == "graph2" else "balanced_cross_entropy"
    selection = "accuracy" if graph_name == "graph2" else "macro_f1"
    epochs = 80 if graph_name == "graph2" else 60
    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        split = fixed_split(artifact.nodes, int(seed))
        for task in sorted(METADATA_TASKS):
            result = _fit_supervised(
                features,
                graph,
                artifact.nodes[task].astype(str).to_numpy(),
                split,
                int(seed),
                epochs,
                model_type="multiview_relation",
                loss_name=loss,
                selection_metric=selection,
                learning_rate=0.005,
                model_options=options,
            )
            rows.append({"arm": arm, "seed": int(seed), "task": task, **result})
            print(
                f"[{graph_name}] {arm} {task} seed={seed} test={result['accuracy']:.4f}",
                flush=True,
            )
    return pd.DataFrame(rows)


def graph3_main_topology(
    artifact: FrozenTransportGraph, device: torch.device
):
    local_frame = neighbor_frame(artifact, topology_features(artifact), "knn", 15)
    local = graph_inputs(local_frame, len(artifact.nodes), device, "pca100_knn_k15")
    frame = artifact.edges.loc[
        artifact.edges["is_message_passing_edge"].astype(bool)
    ].copy()
    tissues = artifact.nodes["tissue"].astype(str).to_numpy()
    src = frame["src"].to_numpy(dtype=np.int64)
    dst = frame["dst"].to_numpy(dtype=np.int64)
    cross = frame["relation_type"].astype(str).str.startswith("cross_").to_numpy()
    same_tissue = tissues[src] == tissues[dst]
    valid = ~np.isin(tissues[src], ("", "nan", "unknown", "None"))
    selected = frame.loc[cross & same_tissue & valid].copy()
    if len(selected) != 73596:
        raise ValueError(f"Graph3 same-tissue residual changed: {len(selected)}")
    residual = graph_inputs(selected, len(artifact.nodes), device, "same_tissue_cross_all")
    if int(local.edge_index.shape[1]) != 234964:
        raise ValueError(
            f"Graph3 symmetric local topology changed: {local.edge_index.shape[1]}"
        )
    if int(residual.edge_index.shape[1]) != 73600:
        raise ValueError(
            f"Graph3 symmetric residual topology changed: {residual.edge_index.shape[1]}"
        )
    return scaled_union(
        local,
        residual,
        1.0,
        3.0,
        "same_tissue_cross_all_scale_3",
    ), {
        "raw_residual_edges": int(len(selected)),
        "local_edges": int(local.edge_index.shape[1]),
        "residual_edges": int(residual.edge_index.shape[1]),
    }


def evaluate_graph3_cell(
    artifact: FrozenTransportGraph,
    features_np: np.ndarray,
    arm: str,
    device: torch.device,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    graph, graph_audit = graph3_main_topology(artifact, device)
    features = torch.as_tensor(features_np, dtype=torch.float32, device=device)
    labels = artifact.nodes["cell_type"].astype(str).to_numpy()
    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        result = _fit_supervised(
            features,
            graph,
            labels,
            fixed_split(artifact.nodes, int(seed)),
            int(seed),
            100,
            model_type="gcn",
            loss_name="label_smoothing",
            selection_metric="accuracy",
            learning_rate=0.01,
        )
        rows.append({"arm": arm, "seed": int(seed), "task": "cell_type", **result})
        print(f"[graph3] {arm} cell_type seed={seed} test={result['accuracy']:.4f}", flush=True)
    return pd.DataFrame(rows), graph_audit


def archived_frames(graph: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    locked_dir = ROOT / "runs/pca100_data_only_locked_test_20260726" / graph
    locked_path = locked_dir / "supervised_test.csv"
    locked = pd.read_csv(locked_path)
    locked["seed"] = locked["seed"].astype(int)
    metadata = locked.loc[
        locked["task"].isin(METADATA_TASKS),
        ["seed", "task", "accuracy", "macro_f1", "validation_accuracy", "validation_macro_f1"],
    ].copy()
    if graph == "graph3":
        cell_path = (
            ROOT / "runs/pca100_tissue_gated_dogma_cell_search_20260726/graph3/test_metrics.csv"
        )
        raw = pd.read_csv(cell_path)
        cell = raw.loc[raw["method"].eq("filtered_dogma"), ["seed", "accuracy", "macro_f1"]].copy()
        source = str(cell_path.resolve())
        source_hash = sha256_file(cell_path)
    else:
        cell = locked.loc[locked["task"].eq("cell_type"), ["seed", "accuracy", "macro_f1"]].copy()
        source = str(locked_path.resolve())
        source_hash = sha256_file(locked_path)
    cell["seed"] = cell["seed"].astype(int)
    return cell, metadata, {
        "cell_source": source,
        "cell_source_sha256": source_hash,
        "metadata_source": str(locked_path.resolve()),
        "metadata_source_sha256": sha256_file(locked_path),
    }


def reproduction_audit(
    graph: str,
    cell_metrics: pd.DataFrame,
    metadata_metrics: pd.DataFrame,
) -> dict[str, Any]:
    archived_cell, archived_metadata, provenance = archived_frames(graph)
    control_cell = cell_metrics.loc[cell_metrics["arm"].eq("current_control")]
    cell = control_cell.merge(
        archived_cell,
        on="seed",
        suffixes=("_rerun", "_archived"),
        validate="one_to_one",
    )
    if len(cell) != len(SEEDS) or sorted(cell["seed"].astype(int).tolist()) != list(SEEDS):
        raise RuntimeError(f"{graph} cell reproduction audit is not a complete 10-seed pairing")
    cell_delta = cell["accuracy_rerun"] - cell["accuracy_archived"]
    control_meta = metadata_metrics.loc[metadata_metrics["arm"].eq("current_control")]
    meta = control_meta.merge(
        archived_metadata,
        on=["seed", "task"],
        suffixes=("_rerun", "_archived"),
        validate="one_to_one",
    )
    expected_meta_keys = {
        (seed, task) for seed in SEEDS for task in sorted(METADATA_TASKS)
    }
    observed_meta_keys = set(
        zip(meta["seed"].astype(int), meta["task"].astype(str))
    )
    if len(meta) != 3 * len(SEEDS) or observed_meta_keys != expected_meta_keys:
        raise RuntimeError(f"{graph} metadata reproduction audit is not a complete 30-row pairing")
    meta_delta = meta["accuracy_rerun"] - meta["accuracy_archived"]
    cell_ok = abs(float(cell_delta.mean())) <= 0.001 and float(cell_delta.abs().max()) <= 0.0015
    meta_ok = abs(float(meta_delta.mean())) <= 0.001 and float(meta_delta.abs().max()) <= 0.0015
    return {
        **provenance,
        "all_accepted": bool(cell_ok and meta_ok),
        "cell": {
            "mean_drift": float(cell_delta.mean()),
            "max_abs_seed_drift": float(cell_delta.abs().max()),
            "accepted": cell_ok,
        },
        "metadata_task_rows": {
            "mean_drift": float(meta_delta.mean()),
            "max_abs_seed_task_drift": float(meta_delta.abs().max()),
            "accepted": meta_ok,
        },
    }


def worker(args: argparse.Namespace) -> None:
    if args.graph is None:
        raise ValueError("--graph is required outside --aggregate-only")
    graph_name = str(args.graph)
    artifact_dir = artifact_path(graph_name)
    if graph_name in CELL_SELECTIONS:
        selection_path, _ = CELL_SELECTIONS[graph_name]
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        cell_params = selection["best_params"]
    else:
        cell_params = None

    torch.set_num_threads(4)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    artifact = FrozenTransportGraph.load(artifact_dir, verify_hashes=False)
    split = fixed_split(artifact.nodes, SEEDS[0])
    arrays, _, standardized = data_only_features(artifact, split.train_indices)
    foundation, foundation_audit = foundation_features(
        artifact, graph_name, args.baseline_root, split.train_indices
    )
    metadata_control = np.ascontiguousarray(standardized["pca_go"], dtype=np.float32)
    metadata_candidate = np.ascontiguousarray(
        np.concatenate([metadata_control, *foundation], axis=1), dtype=np.float32
    )
    if graph_name in CELL_SELECTIONS:
        feature_name = str(cell_params["features"])
        cell_control = np.ascontiguousarray(arrays[feature_name], dtype=np.float32)
    else:
        feature_name = "pca_go"
        cell_control = np.ascontiguousarray(arrays["pca_go"], dtype=np.float32)
    cell_candidate = np.ascontiguousarray(
        np.concatenate([cell_control, *foundation], axis=1), dtype=np.float32
    )
    if not np.array_equal(cell_candidate[:, : cell_control.shape[1]], cell_control):
        raise RuntimeError("Cell concat changed current feature prefix")
    if not np.array_equal(metadata_candidate[:, :300], metadata_control):
        raise RuntimeError("Metadata concat changed current feature prefix")

    output_dir = args.output_root / graph_name
    output_dir.mkdir(parents=True, exist_ok=True)
    preflight = {
        "status": "preflight_complete",
        "graph": graph_name,
        "protocol_sha256": PROTOCOL_SHA256,
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": sha256_file(Path(__file__)),
        "artifact": str(artifact_dir.resolve()),
        "artifact_hash": artifact.manifest["artifact_hash"],
        "artifact_manifest_sha256": ARTIFACT_MANIFEST_SHA256[graph_name],
        "cell_feature": feature_name,
        "cell_dimensions": {
            "current_control": int(cell_control.shape[1]),
            "foundation_concat": int(cell_candidate.shape[1]),
        },
        "metadata_dimensions": {
            "current_control": int(metadata_control.shape[1]),
            "foundation_concat": int(metadata_candidate.shape[1]),
        },
        "feature_sha256": {
            "cell_control": array_sha256(cell_control),
            "cell_candidate": array_sha256(cell_candidate),
            "metadata_control": array_sha256(metadata_control),
            "metadata_candidate": array_sha256(metadata_candidate),
        },
        "foundation": foundation_audit,
        "baseline_task_label_columns_accessed": False,
        "foundation_relations_added": False,
        "seeds": list(SEEDS),
    }
    (output_dir / "preflight_manifest.json").write_text(
        json.dumps(preflight, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if args.preflight_only:
        print(json.dumps(preflight, indent=2, sort_keys=True), flush=True)
        return

    cell_frames: list[pd.DataFrame] = []
    cell_graph_audit: dict[str, Any] = {}
    for arm, features_np in zip(ARMS, (cell_control, cell_candidate)):
        if graph_name in CELL_SELECTIONS:
            arm_arrays = dict(arrays)
            arm_arrays[feature_name] = features_np
            frame = evaluate_cell_graphmix(
                artifact,
                cell_params,
                arm_arrays,
                device,
                list(SEEDS),
                80,
            )
            frame.insert(0, "arm", arm)
        else:
            frame, cell_graph_audit = evaluate_graph3_cell(
                artifact, features_np, arm, device
            )
        cell_frames.append(frame)
    cell_metrics = pd.concat(cell_frames, ignore_index=True)
    metadata_metrics = pd.concat(
        [
            evaluate_metadata_features(
                artifact, standardized, feature_values, arm, device
            )
            for arm, feature_values in zip(
                ARMS, (metadata_control, metadata_candidate)
            )
        ],
        ignore_index=True,
    )
    cell_path = output_dir / "cell_type_metrics.csv"
    metadata_path = output_dir / "metadata_metrics.csv"
    # Preserve the expensive paired outcomes even when the archived replay gate
    # fails; eligibility is decided below and never inferred from file presence.
    cell_metrics.to_csv(cell_path, index=False)
    metadata_metrics.to_csv(metadata_path, index=False)
    reproduction = reproduction_audit(graph_name, cell_metrics, metadata_metrics)
    replay_passed = bool(reproduction["all_accepted"])
    summary = {
        **preflight,
        "status": (
            "complete_post_hoc_exploratory"
            if replay_passed
            else "complete_reproduction_gate_failed"
        ),
        "eligible_to_replace_main_table": False,
        "eligible_for_frozen_primary_inference": replay_passed,
        "control_reproduction": reproduction,
        "cell_graph_audit": cell_graph_audit,
        "results": {
            "cell_type": {
                arm: mean_ci(
                    cell_metrics.loc[cell_metrics["arm"].eq(arm), "accuracy"]
                )
                for arm in ARMS
            },
            "metadata_average_3_tasks": {
                arm: mean_ci(
                    metadata_metrics.loc[metadata_metrics["arm"].eq(arm)]
                    .pivot(index="seed", columns="task", values="accuracy")
                    .mean(axis=1)
                )
                for arm in ARMS
            },
        },
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest = {
        **preflight,
        "status": "complete",
        "outputs": {
            path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in (cell_path, metadata_path, summary_path)
        },
    }
    (output_dir / "hash_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary["results"], indent=2, sort_keys=True), flush=True)


def series_for_primary(
    graph_dir: Path, metric: str, arm: str
) -> pd.Series:
    if metric == "cell_type_accuracy":
        frame = pd.read_csv(graph_dir / "cell_type_metrics.csv")
        return frame.loc[frame["arm"].eq(arm)].set_index("seed")["accuracy"].sort_index()
    frame = pd.read_csv(graph_dir / "metadata_metrics.csv")
    return (
        frame.loc[frame["arm"].eq(arm)]
        .pivot(index="seed", columns="task", values="accuracy")
        .mean(axis=1)
        .sort_index()
    )


def validate_graph_outputs(graph_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    summary_path = graph_dir / "summary.json"
    manifest_path = graph_dir / "hash_manifest.json"
    if not summary_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"Incomplete graph output directory: {graph_dir}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for filename in ("cell_type_metrics.csv", "metadata_metrics.csv", "summary.json"):
        path = graph_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing output file: {path}")
    cell = pd.read_csv(graph_dir / "cell_type_metrics.csv")
    metadata = pd.read_csv(graph_dir / "metadata_metrics.csv")
    expected_cell = {
        (arm, seed, "cell_type") for arm in ARMS for seed in SEEDS
    }
    observed_cell = set(
        zip(cell["arm"].astype(str), cell["seed"].astype(int), cell["task"].astype(str))
    )
    expected_metadata = {
        (arm, seed, task)
        for arm in ARMS
        for seed in SEEDS
        for task in sorted(METADATA_TASKS)
    }
    observed_metadata = set(
        zip(
            metadata["arm"].astype(str),
            metadata["seed"].astype(int),
            metadata["task"].astype(str),
        )
    )
    if len(cell) != len(expected_cell) or observed_cell != expected_cell:
        raise ValueError(f"Cell output is not a unique complete pairing: {graph_dir}")
    if len(metadata) != len(expected_metadata) or observed_metadata != expected_metadata:
        raise ValueError(f"Metadata output is not a unique complete pairing: {graph_dir}")
    return summary, manifest


def aggregate(args: argparse.Namespace) -> None:
    rows: list[dict[str, Any]] = []
    worker_hashes: set[str] = set()
    for graph in GRAPHS:
        graph_dir = args.output_root / graph
        graph_summary, _ = validate_graph_outputs(graph_dir)
        worker_hashes.add(str(graph_summary["runner_sha256"]))
        reproduction = graph_summary.get("control_reproduction", {})
        for metric in ("cell_type_accuracy", "metadata_average_3_tasks"):
            replay_section = (
                "cell" if metric == "cell_type_accuracy" else "metadata_task_rows"
            )
            replay_passed = bool(
                reproduction.get(replay_section, {}).get("accepted", False)
            )
            control = series_for_primary(graph_dir, metric, "current_control")
            candidate = series_for_primary(graph_dir, metric, "foundation_concat")
            row = {
                "graph": graph,
                "metric": metric,
                "control_mean": float(control.mean()),
                "control_ci95": mean_ci(control)["ci95"],
                "foundation_mean": float(candidate.mean()),
                "foundation_ci95": mean_ci(candidate)["ci95"],
                "reproduction_gate_passed": replay_passed,
                **paired_stats(candidate, control),
            }
            rows.append(row)
    worker_hash = next(iter(worker_hashes), "")
    comparison = pd.DataFrame(rows)
    comparison["wilcoxon_q"] = bh_adjust(comparison["wilcoxon_p"])
    comparison["supported_positive"] = (
        comparison["reproduction_gate_passed"]
        & comparison["ci95_low"].gt(0.0)
        & comparison["wilcoxon_q"].lt(0.05)
    )
    comparison["supported_regression"] = (
        comparison["reproduction_gate_passed"]
        & comparison["ci95_high"].lt(0.0)
        & comparison["wilcoxon_q"].lt(0.05)
    )
    comparison_path = args.output_root / "comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    task_rows: list[dict[str, Any]] = []
    for graph in GRAPHS:
        frame = pd.read_csv(args.output_root / graph / "metadata_metrics.csv")
        for task in sorted(METADATA_TASKS):
            control = frame.loc[
                frame["arm"].eq("current_control") & frame["task"].eq(task)
            ].set_index("seed")["accuracy"]
            candidate = frame.loc[
                frame["arm"].eq("foundation_concat") & frame["task"].eq(task)
            ].set_index("seed")["accuracy"]
            task_rows.append(
                {
                    "graph": graph,
                    "task": task,
                    "control_mean": float(control.mean()),
                    "foundation_mean": float(candidate.mean()),
                    **paired_stats(candidate, control),
                }
            )
    task_path = args.output_root / "metadata_task_comparison.csv"
    pd.DataFrame(task_rows).to_csv(task_path, index=False)

    secondary_rows: list[dict[str, Any]] = []
    for graph in GRAPHS:
        graph_dir = args.output_root / graph
        cell = pd.read_csv(graph_dir / "cell_type_metrics.csv")
        metadata = pd.read_csv(graph_dir / "metadata_metrics.csv")
        for metric in ("macro_f1", "validation_accuracy", "validation_macro_f1"):
            control = cell.loc[cell["arm"].eq("current_control")].set_index("seed")[metric]
            candidate = cell.loc[cell["arm"].eq("foundation_concat")].set_index("seed")[metric]
            secondary_rows.append(
                {
                    "graph": graph,
                    "scope": "cell_type",
                    "metric": metric,
                    "control_mean": float(control.mean()),
                    "foundation_mean": float(candidate.mean()),
                    **paired_stats(candidate, control),
                }
            )
        for scope, task in [("metadata_average_3_tasks", None), *[(name, name) for name in sorted(METADATA_TASKS)]]:
            subset = metadata if task is None else metadata.loc[metadata["task"].eq(task)]
            for metric in ("macro_f1", "validation_accuracy", "validation_macro_f1"):
                if task is None:
                    control = (
                        subset.loc[subset["arm"].eq("current_control")]
                        .pivot(index="seed", columns="task", values=metric)
                        .mean(axis=1)
                    )
                    candidate = (
                        subset.loc[subset["arm"].eq("foundation_concat")]
                        .pivot(index="seed", columns="task", values=metric)
                        .mean(axis=1)
                    )
                else:
                    control = subset.loc[subset["arm"].eq("current_control")].set_index("seed")[metric]
                    candidate = subset.loc[subset["arm"].eq("foundation_concat")].set_index("seed")[metric]
                secondary_rows.append(
                    {
                        "graph": graph,
                        "scope": scope,
                        "metric": metric,
                        "control_mean": float(control.mean()),
                        "foundation_mean": float(candidate.mean()),
                        **paired_stats(candidate, control),
                    }
                )
    secondary_path = args.output_root / "secondary_comparison.csv"
    pd.DataFrame(secondary_rows).to_csv(secondary_path, index=False)

    lines = [
        "# Exact-main-consumer scGPT+scCello classification audit",
        "",
        "Status: **complete, post-hoc exploratory; not independently main-table eligible**.",
        "",
        "Both foundation blocks were appended as one train-standardized input block. "
        "All main-table graphs, heads, losses, learning rates, epochs, splits, and seeds were retained.",
        "",
        "| Graph | Metric | Same-run control | + scGPT + scCello | Delta (pp) | Paired 95% CI (pp) | W/T/L | exact p | BH q | Decision |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in comparison.itertuples(index=False):
        decision = (
            "replay gate failed; diagnostic"
            if not row.reproduction_gate_passed
            else "supported positive"
            if row.supported_positive
            else "supported regression"
            if row.supported_regression
            else "inconclusive"
        )
        label = "Cell type" if row.metric == "cell_type_accuracy" else "Metadata-3"
        lines.append(
            f"| G{row.graph[-1]} | {label} | {100*row.control_mean:.2f} +/- {100*row.control_ci95:.2f} | "
            f"{100*row.foundation_mean:.2f} +/- {100*row.foundation_ci95:.2f} | "
            f"{100*row.delta:+.2f} | [{100*row.ci95_low:+.2f}, {100*row.ci95_high:+.2f}] | "
            f"{row.wins}/{row.ties}/{row.losses} | {row.wilcoxon_p:.4g} | "
            f"{row.wilcoxon_q:.4g} | {decision} |"
        )
    lines.extend(
        [
            "",
            "Primary intervals are normal paired-seed intervals over seeds 42-51. "
            "Signed-rank p-values use exact sign enumeration with tie-aware average ranks "
            "and are BH-adjusted across the six primary endpoints. "
            "Task-level metadata accuracy is in `metadata_task_comparison.csv`; "
            "macro-F1 and validation endpoints are in `secondary_comparison.csv`. "
            "The exact executed worker source is archived as `WORKER_SOURCE_6d4752.py`.",
        ]
    )
    report_path = args.output_root / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {
        "status": "complete_post_hoc_exploratory",
        "protocol_sha256": PROTOCOL_SHA256,
        "worker_runner_sha256": worker_hash,
        "runner_sha256": sha256_file(Path(__file__)),
        "graphs": list(GRAPHS),
        "seeds": list(SEEDS),
        "outputs": {
            path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in (
                comparison_path,
                task_path,
                secondary_path,
                report_path,
                args.output_root / "AMENDMENT.md",
                args.output_root / "G1_METADATA_DROP_DIAGNOSIS.md",
                worker_source_path,
            )
            if path.is_file()
        },
    }
    (args.output_root / "aggregate_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(comparison.to_string(index=False), flush=True)


def main() -> None:
    args = parse_args()
    if args.aggregate_only:
        aggregate(args)
    else:
        worker(args)


if __name__ == "__main__":
    main()
