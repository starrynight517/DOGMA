#!/usr/bin/env python3
"""Run the main-table DOGMA zero-shot decoder on a cumulative prior ladder.

The validation-locked decoder is held fixed.  Only its DOGMA prior transition is
replaced by identity, the rebuilt GO graph, or the active-row mean of rebuilt
GO and ontology graphs.  The final stage uses the native frozen DOGMA transition
and must reproduce the archived main-table result exactly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from dogma.freeze.artifact import FrozenTransportGraph
from main_table_aligned_prior_adapter import PriorViews, build_prior_views
from run_data_only_zero_shot_search import weighted_views
from run_deterministic_zero_shot_screen import class_scores, dogma_adjacencies, metrics
from run_pca100_data_only_locked_test import (
    domain_reference_neighbors,
    local_adjacency,
)
from sklearn.preprocessing import StandardScaler


def fairness_feature_views(
    artifact: FrozenTransportGraph,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = np.stack(artifact.nodes["latent_mean"].map(np.asarray)).astype(np.float32)
    slices = artifact.manifest.get("node_features", {}).get("feature_slices", {})
    pca_start, pca_stop = map(int, slices.get("pca", (0, 100)))
    go_start, go_stop = map(int, slices.get("go", (100, 300)))
    if (pca_start, pca_stop, go_start, go_stop) != (0, 100, 100, 300):
        raise ValueError(
            "This protocol is locked to full PCA100+GO200; got "
            f"pca={pca_start, pca_stop}, go={go_start, go_stop}"
        )
    pca = StandardScaler().fit_transform(features[:, pca_start:pca_stop]).astype(np.float32)
    go = StandardScaler().fit_transform(features[:, go_start:go_stop]).astype(np.float32)
    joint = np.concatenate((pca, go), axis=1).astype(np.float32, copy=False)
    if not np.isfinite(joint).all():
        raise ValueError("Non-finite PCA100+GO200 input")
    return pca, go, joint


PROJECT_ROOT = Path(__file__).resolve().parent.parent
STAGES = ("base", "go", "go_ontology", "native_all")
STAGE_DISPLAY = {
    "base": "Base",
    "go": "+GO",
    "go_ontology": "+GO+Ontology",
    "native_all": "Native All",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", nargs="+", type=Path, required=True)
    parser.add_argument("--zero-summaries", nargs="+", type=Path, required=True)
    parser.add_argument("--native-results", nargs="+", type=Path, required=True)
    parser.add_argument("--prior-audit", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--neighbors", type=int, default=15)
    parser.add_argument("--knn-block-size", type=int, default=1024)
    parser.add_argument("--native-tolerance", type=float, default=1e-12)
    return parser.parse_args()


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_transition(name: str, matrix: sp.spmatrix) -> sp.csr_matrix:
    graph = matrix.tocsr().astype(np.float64)
    graph.sum_duplicates()
    graph.sort_indices()
    graph.eliminate_zeros()
    if graph.shape[0] != graph.shape[1]:
        raise ValueError(f"{name} transition must be square")
    if graph.nnz and (not np.isfinite(graph.data).all() or (graph.data < 0).any()):
        raise ValueError(f"{name} transition contains invalid weights")
    totals = np.asarray(graph.sum(axis=1)).ravel()
    active = np.diff(graph.indptr) > 0
    if not np.allclose(totals[active], 1.0, atol=1e-6, rtol=1e-6):
        raise ValueError(f"{name} transition is not row-normalized")
    return graph


def active_row_mean(
    graphs: Mapping[str, sp.spmatrix], names: Sequence[str]
) -> sp.csr_matrix:
    """Average row-stochastic views over those active for each source node."""

    if not names:
        raise ValueError("At least one transition is required")
    selected = [_validate_transition(name, graphs[name]) for name in names]
    shape = selected[0].shape
    if any(graph.shape != shape for graph in selected):
        raise ValueError("Transition shapes differ")
    active_count = np.zeros(shape[0], dtype=np.int32)
    active_masks: list[np.ndarray] = []
    for graph in selected:
        active = np.diff(graph.indptr) > 0
        active_masks.append(active)
        active_count += active
    output = sp.csr_matrix(shape, dtype=np.float64)
    for graph, active in zip(selected, active_masks, strict=True):
        scale = np.zeros(shape[0], dtype=np.float64)
        np.divide(1.0, active_count, out=scale, where=active)
        output = output + sp.diags(scale) @ graph
    output = output.tocsr()
    output.sum_duplicates()
    output.sort_indices()
    output.eliminate_zeros()
    return _validate_transition("active_row_mean", output)


def stage_prior_transition(
    stage: str,
    prior_views: PriorViews,
    native: sp.csr_matrix,
    n_nodes: int,
) -> sp.csr_matrix:
    if stage == "base":
        return sp.eye(n_nodes, format="csr", dtype=np.float64)
    if stage == "go":
        return _validate_transition("go", prior_views.graphs["go"])
    if stage == "go_ontology":
        return active_row_mean(prior_views.graphs, ("go", "ontology"))
    if stage == "native_all":
        return native.tocsr().astype(np.float64)
    raise ValueError(f"Unsupported stage: {stage}")


def _raw_feature_views(artifact: FrozenTransportGraph) -> tuple[np.ndarray, np.ndarray]:
    values = np.stack(artifact.nodes["latent_mean"].map(np.asarray)).astype(np.float32)
    slices = artifact.manifest["node_features"]["feature_slices"]
    pca_start, pca_stop = map(int, slices["pca"])
    go_start, go_stop = map(int, slices["go"])
    pca = np.ascontiguousarray(values[:, pca_start:pca_stop], dtype=np.float32)
    go = np.ascontiguousarray(values[:, go_start:go_stop], dtype=np.float32)
    if pca.shape[1] != 100 or go.shape[1] != 200:
        raise ValueError(f"Expected PCA100+GO200, got PCA{pca.shape[1]}+GO{go.shape[1]}")
    return pca, go


def _decoder_inputs(
    artifact: FrozenTransportGraph, params: Mapping[str, Any]
) -> dict[str, Any]:
    nodes = artifact.nodes
    labels = nodes["cell_type"].astype(str).to_numpy()
    domains = nodes["domain"].astype(str).to_numpy()
    paper_split = nodes["paper_split"].astype(str).to_numpy()
    paper_train = np.flatnonzero(paper_split == "train").astype(np.int64)
    paper_test = np.flatnonzero(paper_split == "test").astype(np.int64)
    seen_classes = tuple(map(str, artifact.manifest["seen_classes"]))
    unseen_classes = tuple(map(str, artifact.manifest["unseen_classes"]))
    seen = np.intersect1d(
        np.flatnonzero(np.isin(labels, seen_classes)), paper_train, assume_unique=True
    )
    class_lookup = {label: index for index, label in enumerate(seen_classes)}
    seen_class_ids = np.asarray([class_lookup[labels[index]] for index in seen])
    pca, go = _raw_feature_views(artifact)
    views = weighted_views(pca, go, domains, seen)
    neighbors, similarities = domain_reference_neighbors(
        views[str(params["base_view"])], domains, seen, int(params["base_k"])
    )
    initial = class_scores(
        neighbors,
        similarities,
        seen_class_ids,
        len(seen_classes),
        float(params["score_temperature"]),
    )
    local = None
    if float(params["local_mix"]) > 0.0:
        local = local_adjacency(
            views[str(params["local_view"])],
            domains,
            int(params["local_k"]),
            float(params["local_temperature"]),
            bool(params["local_symmetric"]),
        ).tocsr()
    clamped = np.zeros((len(seen), len(seen_classes)), dtype=np.float32)
    clamped[np.arange(len(seen)), seen_class_ids] = 1.0
    unseen_all = np.flatnonzero(np.isin(labels, unseen_classes)).astype(np.int64)
    unseen_test = np.intersect1d(unseen_all, paper_test, assume_unique=True)
    return {
        "labels": labels,
        "pca": pca,
        "go": go,
        "seen": seen,
        "clamped": clamped,
        "initial": initial,
        "local": local,
        "unseen_test": unseen_test,
        "unseen_all": unseen_all,
    }


def evaluate_transition(
    inputs: Mapping[str, Any],
    prior_transition: sp.csr_matrix,
    params: Mapping[str, Any],
) -> dict[str, dict[str, float]]:
    local_mix = float(params["local_mix"])
    adjacency = prior_transition
    if local_mix > 0.0:
        adjacency = (1.0 - local_mix) * adjacency + local_mix * inputs["local"]
    scores = np.asarray(inputs["initial"], dtype=np.float32).copy()
    alpha = float(params["alpha"])
    for _ in range(int(params["steps"])):
        scores = (1.0 - alpha) * inputs["initial"] + alpha * (adjacency @ scores)
        if bool(params["clamp_seen"]):
            scores[inputs["seen"]] = inputs["clamped"]
    return {
        "test": metrics(inputs["labels"][inputs["unseen_test"]], scores[inputs["unseen_test"]]),
        "all": metrics(inputs["labels"][inputs["unseen_all"]], scores[inputs["unseen_all"]]),
    }


def _ordered_specs(paths: Sequence[Path], field: str) -> dict[str, Path]:
    output: dict[str, Path] = {}
    for path in paths:
        resolved = path.resolve()
        if field == "artifact":
            item = FrozenTransportGraph.load(resolved, verify_hashes=False)
            benchmark = str(item.manifest["benchmark"])
        else:
            payload = json.loads(resolved.read_text(encoding="utf-8"))
            benchmark = str(payload["benchmark"])
        if benchmark in output:
            raise ValueError(f"Duplicate {field} for {benchmark}")
        output[benchmark] = resolved
    return output


def verify_protocol(
    args: argparse.Namespace,
    artifact_paths: Mapping[str, Path],
    zero_paths: Mapping[str, Path],
    native_paths: Mapping[str, Path],
) -> tuple[dict[str, Any], str]:
    path = args.protocol.resolve()
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("status") != "frozen_before_dogma_stage_scores":
        raise ValueError("Protocol was not frozen before DOGMA ladder outcomes")
    runner = protocol["runner"]
    if project_path(runner["path"]) != Path(__file__).resolve():
        raise ValueError("Protocol points to another runner")
    formal = protocol["formal"]
    observed = {
        "artifacts": [str(path) for path in artifact_paths.values()],
        "zero_summaries": [str(path) for path in zero_paths.values()],
        "native_results": [str(path) for path in native_paths.values()],
        "prior_audit": str(args.prior_audit.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "device": str(args.device),
        "cpu_threads": int(args.cpu_threads),
        "neighbors": int(args.neighbors),
        "knn_block_size": int(args.knn_block_size),
        "native_tolerance": float(args.native_tolerance),
        "stages": list(STAGES),
    }
    for key, value in observed.items():
        expected = formal[key]
        if key in {"artifacts", "zero_summaries", "native_results", "prior_audit", "output_dir"}:
            if isinstance(expected, list):
                expected = [str(project_path(item)) for item in expected]
            else:
                expected = str(project_path(expected))
        if value != expected:
            raise ValueError(f"Formal setting differs for {key}: {value!r} != {expected!r}")
    return protocol, ""


def _native_reference(path: Path) -> dict[str, dict[str, float]]:
    frame = pd.read_csv(path)
    output: dict[str, dict[str, float]] = {}
    for scope in ("test", "all"):
        row = frame.loc[frame["scope"].astype(str).eq(scope)]
        if len(row) != 1:
            raise ValueError(f"Native result {path} lacks unique scope={scope}")
        output[scope] = {"ari": float(row.iloc[0]["ari"]), "ami": float(row.iloc[0]["ami"])}
    return output


def _report(raw: pd.DataFrame, output_dir: Path) -> None:
    test = raw.loc[raw["scope"].eq("test")].copy()
    per_graph = test.pivot(index="stage", columns="benchmark", values="ari").reindex(STAGES)
    per_graph["macro"] = per_graph.mean(axis=1)
    per_graph.insert(0, "stage_display", [STAGE_DISPLAY[stage] for stage in per_graph.index])
    per_graph.reset_index().to_csv(output_dir / "per_graph_and_macro.csv", index=False)

    lines = [
        "# DOGMA main-table zero-shot cumulative prior ladder",
        "",
        "| DOGMA stage | Graph 1 | Graph 2 | Graph 3 | 3-graph macro |",
        "|---|---:|---:|---:|---:|",
    ]
    for stage in STAGES:
        row = per_graph.loc[stage]
        lines.append(
            f"| {STAGE_DISPLAY[stage]} | {row['graph1']:.4f} | {row['graph2']:.4f} | "
            f"{row['graph3']:.4f} | {row['macro']:.4f} |"
        )
    lines.extend(
        (
            "",
            "All entries are deterministic test ARI, so a seed error bar is not applicable.",
            "Base replaces only the prior transition with identity. +GO and +GO+Ontology",
            "use the same rebuilt top-15 views as the baseline fairness table. Native All",
            "uses the frozen DOGMA posterior transition and is an exact reproduction gate.",
            "The validation-selected decoder, initial score view, local smoother, alpha,",
            "iteration count, label scope, and test set are unchanged across stages.",
            "",
        )
    )
    (output_dir / "DOGMA_PRIOR_LADDER.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    torch.set_num_threads(int(args.cpu_threads))
    if args.neighbors < 1 or args.knn_block_size < 1:
        raise ValueError("neighbors and knn-block-size must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is unavailable: {device}")

    artifact_paths = _ordered_specs(args.artifacts, "artifact")
    zero_paths = _ordered_specs(args.zero_summaries, "summary")
    native_paths: dict[str, Path] = {}
    for path in args.native_results:
        resolved = path.resolve()
        benchmark = resolved.parent.name
        if benchmark in native_paths:
            raise ValueError(f"Duplicate native result for {benchmark}")
        native_paths[benchmark] = resolved
    benchmarks = tuple(artifact_paths)
    if set(zero_paths) != set(benchmarks) or set(native_paths) != set(benchmarks):
        raise ValueError("Artifacts, decoder summaries, and native results must cover the same graphs")
    protocol, protocol_hash = verify_protocol(
        args, artifact_paths, zero_paths, native_paths
    )
    expected_gpu = protocol["formal"].get("gpu_name")
    if device.type == "cuda" and torch.cuda.get_device_name(device) != expected_gpu:
        raise ValueError("GPU model differs from the frozen protocol")
    expected_audit = json.loads(args.prior_audit.read_text(encoding="utf-8"))

    args.output_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(args.protocol, args.output_dir / "protocol.FROZEN.json")
    rows: list[dict[str, Any]] = []
    graph_audit: dict[str, Any] = {}
    native_deltas: list[float] = []
    for benchmark in benchmarks:
        started = time.perf_counter()
        artifact = FrozenTransportGraph.load(artifact_paths[benchmark], verify_hashes=False)
        if artifact.manifest["artifact_hash"] != protocol["artifact_hashes"][benchmark]:
            raise ValueError(f"Artifact hash changed for {benchmark}")
        params = json.loads(zero_paths[benchmark].read_text(encoding="utf-8"))["best_params"]
        expected_params = protocol["decoder_params"][benchmark]
        if params != expected_params:
            raise ValueError(f"Decoder parameters changed for {benchmark}")
        inputs = _decoder_inputs(artifact, params)
        prior_pca, prior_go, _ = fairness_feature_views(artifact)
        prior_views = build_prior_views(
            artifact,
            prior_pca,
            prior_go,
            device,
            int(args.neighbors),
            int(args.knn_block_size),
        )
        expected_packet = protocol["expected_prior_packets"][benchmark]
        if prior_views.packet_hash != expected_packet["packet_hash"]:
            raise ValueError(f"Prior packet hash changed for {benchmark}")
        for name in ("go", "ontology"):
            observed_hash = prior_views.audit["graph_hashes"][name]
            if observed_hash != expected_packet["graph_hashes"][name]:
                raise ValueError(f"{benchmark} {name} graph hash changed")
        if expected_audit[benchmark]["packet_hash"] != prior_views.packet_hash:
            raise ValueError(f"Fairness audit packet differs for {benchmark}")

        native = dogma_adjacencies(artifact, float(params["bridge_scale"]))[
            str(params["dogma_mode"])
        ].tocsr()
        reference = _native_reference(native_paths[benchmark])
        for stage in STAGES:
            stage_started = time.perf_counter()
            transition = stage_prior_transition(
                stage, prior_views, native, len(artifact.nodes)
            )
            result = evaluate_transition(inputs, transition, params)
            for scope in ("test", "all"):
                row = {
                    "protocol_hash": protocol_hash,
                    "benchmark": benchmark,
                    "stage": stage,
                    "stage_display": STAGE_DISPLAY[stage],
                    "scope": scope,
                    "seed": "deterministic",
                    "ari": float(result[scope]["ari"]),
                    "ami": float(result[scope]["ami"]),
                    "elapsed_seconds": float(time.perf_counter() - stage_started),
                    "alpha": float(params["alpha"]),
                    "steps": int(params["steps"]),
                    "local_mix": float(params["local_mix"]),
                    "prior_packet_hash": prior_views.packet_hash,
                }
                rows.append(row)
                if stage == "native_all":
                    native_deltas.extend(
                        (
                            abs(row["ari"] - reference[scope]["ari"]),
                            abs(row["ami"] - reference[scope]["ami"]),
                        )
                    )
            print(
                f"[{benchmark}] {STAGE_DISPLAY[stage]} test ARI={result['test']['ari']:.6f}",
                flush=True,
            )
        graph_audit[benchmark] = {
            "artifact": str(artifact.path.resolve()),
            "artifact_hash": artifact.manifest["artifact_hash"],
            "decoder_params": params,
            "prior_packet_hash": prior_views.packet_hash,
            "go_graph_hash": prior_views.audit["graph_hashes"]["go"],
            "ontology_graph_hash": prior_views.audit["graph_hashes"]["ontology"],
            "elapsed_seconds": float(time.perf_counter() - started),
        }

    max_native_delta = max(native_deltas, default=float("inf"))
    if max_native_delta > float(args.native_tolerance):
        raise AssertionError(
            f"Native All reproduction failed: max absolute metric delta={max_native_delta:.3e}"
        )
    raw = pd.DataFrame(rows)
    raw.to_csv(args.output_dir / "raw_results.csv", index=False)
    _report(raw, args.output_dir)
    test = raw.loc[raw["scope"].eq("test")]
    macro = test.groupby("stage", sort=False)["ari"].mean().reindex(STAGES)
    summary = {
        "protocol_id": protocol["protocol_id"],
        "protocol_hash": protocol_hash,
        "status": "complete",
        "task": "zero_shot_unseen_cell_type_clustering",
        "metric": "test_ari",
        "deterministic": True,
        "seed_error_bar_applicable": False,
        "post_hoc_exploratory": True,
        "selection_split": "validation",
        "test_labels_used_for_selection": False,
        "stages": list(STAGES),
        "macro": {stage: float(macro.loc[stage]) for stage in STAGES},
        "native_reproduction_max_absolute_metric_delta": float(max_native_delta),
        "native_reproduction_tolerance": float(args.native_tolerance),
        "graph_audit": graph_audit,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary["macro"], indent=2), flush=True)


if __name__ == "__main__":
    main()
