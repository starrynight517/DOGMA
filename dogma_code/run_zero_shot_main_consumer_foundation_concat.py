#!/usr/bin/env python3
"""Audit frozen scGPT/scCello features in the exact PCA100 zero-shot consumer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sparse
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler, normalize

from dogma.freeze.artifact import FrozenTransportGraph
from run_data_only_zero_shot_search import weighted_views
from run_deterministic_zero_shot_screen import class_scores, dogma_adjacencies
from run_graph2_main_consumer_foundation_concat import (
    load_key_only_aligned_embedding,
    sha256_file,
)
from run_pca100_data_only_locked_test import (
    domain_reference_neighbors,
    local_adjacency,
)


ROOT = Path(__file__).resolve().parents[1]
GRAPHS = ("graph1", "graph2", "graph3")
ARTEFACT_ROOT = ROOT / "runs/pca100_go200_dogma_20260726"
SELECTION_ROOT = ROOT / "runs/pca100_data_only_zero_search_20260726"
LOCKED_ROOT = ROOT / "runs/pca100_data_only_locked_test_20260726"
BASELINE_ROOT = Path(
    "./data/"
    "datasets_sampled_leiden/baseline_reproduction"
)
OUTPUT_DIR = ROOT / "runs/pca100_zero_shot_foundation_base_concat_v1"
PROTOCOL = OUTPUT_DIR / "PROTOCOL.md"
PROTOCOL_SHA256 = "f1d65891d11aba4a23e17477056d59905c1ebc61dc471eed0ce08c9fd8db0204"
ARTIFACT_MANIFEST_SHA256 = {
    "graph1": "dbea5fe0549f8dffe008a9cb6f47e7579fd9dbb26e60562a367865c6ca2cb44c",
    "graph2": "0bf768af7343c3b5f7bb0f52ef0962d29d9b99b9092a32ab1d365033706dc0e7",
    "graph3": "c815be4fdc988b4c3b3bb18d96e650f4a441331e62348ef87e6251081a45424a",
}
SELECTION_SHA256 = {
    "graph1": "724da029027485009b3180313d2734cde21936029a8a512384bb1a046c873079",
    "graph2": "877f1fb368d6f6aa80640873e1293a7f11709188880cd035453b04984294abed",
    "graph3": "51d100a1f2aa6391699f9541393fb856b33a919f602e238fbc1363cf6bdfd69c",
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
N_BOOTSTRAP = 20_000
BOOTSTRAP_SEED = 20260728
ARMS = ("current_control", "foundation_base_concat")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=ARTEFACT_ROOT)
    parser.add_argument("--selection-root", type=Path, default=SELECTION_ROOT)
    parser.add_argument("--locked-root", type=Path, default=LOCKED_ROOT)
    parser.add_argument("--baseline-root", type=Path, default=BASELINE_ROOT)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args()


def sparse_sha256(matrix: sparse.spmatrix) -> str:
    values = matrix.tocsr()
    digest = hashlib.sha256()
    for array in (values.indptr, values.indices, values.data):
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def standardize_l2_by_domain(
    values: np.ndarray,
    domains: np.ndarray,
    reference: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    transformed = np.empty_like(values, dtype=np.float32)
    reference_mask = np.zeros(len(values), dtype=bool)
    reference_mask[reference] = True
    domain_audit: dict[str, Any] = {}
    for domain in sorted(np.unique(domains).tolist()):
        indices = np.flatnonzero(domains == domain)
        domain_reference = indices[reference_mask[indices]]
        if len(domain_reference) < 2:
            raise ValueError(f"Domain {domain!r} has fewer than two seen train cells")
        scaler = StandardScaler().fit(values[domain_reference])
        standardized = scaler.transform(values[indices])
        transformed[indices] = normalize(standardized).astype(np.float32)
        domain_audit[str(domain)] = {
            "reference_cells": int(len(domain_reference)),
            "zero_variance_features": int(np.sum(np.asarray(scaler.var_) == 0.0)),
            "max_abs_pre_l2_train_mean": float(
                np.max(
                    np.abs(
                        scaler.transform(values[domain_reference]).mean(
                            axis=0, dtype=np.float64
                        )
                    )
                )
            ),
        }
    norms = np.linalg.norm(transformed, axis=1)
    if not np.isfinite(transformed).all() or not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError("Foundation block contains non-finite or non-unit rows")
    return np.ascontiguousarray(transformed), {
        "fit_scope": "within_domain_paper_train_seen_only",
        "dimension": int(values.shape[1]),
        "min_row_l2": float(norms.min()),
        "max_row_l2": float(norms.max()),
        "domains": domain_audit,
    }


def balanced_base_concat(parts: list[np.ndarray]) -> np.ndarray:
    if len(parts) != 3 or len({part.shape[0] for part in parts}) != 1:
        raise ValueError("Balanced concat requires three row-aligned blocks")
    for part in parts:
        if not np.allclose(np.linalg.norm(part, axis=1), 1.0, atol=1e-5):
            raise ValueError("Every balanced-concat input block must be row-unit-norm")
    combined = normalize(np.concatenate(parts, axis=1)).astype(np.float32)
    if not np.allclose(np.linalg.norm(combined, axis=1), 1.0, atol=1e-5):
        raise RuntimeError("Final balanced base view is not row-unit-norm")
    return np.ascontiguousarray(combined)


def validate_selection(selection: dict[str, Any], graph: str) -> None:
    checks = {
        "benchmark": selection.get("benchmark") == graph,
        "task": selection.get("task") == "zero_shot",
        "selection_split": selection.get("selection_split") == "validation",
        "test_labels_unused": selection.get("test_labels_used") is False,
        "no_foundation": selection.get("foundation_embeddings_loaded") is False,
        "paper_train": selection.get("training_scope") == "paper_train",
        "ari_objective": selection.get("objective_metric") == "ari",
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"{graph} zero-shot selection lock failed: {failed}")


def load_graph(
    graph: str, args: argparse.Namespace
) -> tuple[dict[str, Any], dict[str, Any]]:
    artifact_dir = args.artifact_root / graph / "frozen_transport_graph"
    manifest_path = artifact_dir / "manifest.json"
    selection_path = args.selection_root / graph / "summary.json"
    observed_manifest_hash = ""
    observed_selection_hash = ""
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    validate_selection(selection, graph)
    artifact = FrozenTransportGraph.load(artifact_dir, verify_hashes=False)
    if artifact.manifest.get("benchmark") != graph:
        raise ValueError(f"Artifact benchmark mismatch for {graph}")
    if artifact.manifest["node_features"]["feature_space"] != "pca100_go200":
        raise ValueError(f"{graph} is not PCA100+GO200")

    nodes = artifact.nodes
    labels = nodes["cell_type"].astype(str).to_numpy()
    domains = nodes["domain"].astype(str).to_numpy()
    split_values = nodes["paper_split"].astype(str).to_numpy()
    paper_train = np.flatnonzero(split_values == "train").astype(np.int64)
    seen_classes = tuple(artifact.manifest["seen_classes"])
    unseen_classes = tuple(artifact.manifest["unseen_classes"])
    seen = np.intersect1d(
        np.flatnonzero(np.isin(labels, seen_classes)),
        paper_train,
        assume_unique=True,
    )
    values = np.stack(nodes["latent_mean"].map(np.asarray)).astype(np.float32)
    slices = artifact.manifest["node_features"]["feature_slices"]
    pca_start, pca_stop = map(int, slices["pca"])
    go_start, go_stop = map(int, slices["go"])
    current_views = weighted_views(
        values[:, pca_start:pca_stop],
        values[:, go_start:go_stop],
        domains,
        seen,
    )
    params = selection["best_params"]
    current_base = np.ascontiguousarray(current_views[str(params["base_view"])])
    if not np.allclose(np.linalg.norm(current_base, axis=1), 1.0, atol=1e-5):
        raise ValueError(f"{graph} locked base view is not row-unit-norm")

    foundation_blocks: list[np.ndarray] = []
    foundation_audit: dict[str, Any] = {}
    for method in ("scgpt", "sccello"):
        path = args.baseline_root / method / "graphs" / f"{graph}.pt"
        embedding, alignment = load_key_only_aligned_embedding(
            artifact, path, method
        )
        block, scaling = standardize_l2_by_domain(embedding, domains, seen)
        foundation_blocks.append(block)
        foundation_audit[method] = {"alignment": alignment, "scaling": scaling}
    candidate_base = balanced_base_concat([current_base, *foundation_blocks])
    locked_metrics_path = args.locked_root / graph / "zero_shot_test.csv"
    locked_metrics = pd.read_csv(locked_metrics_path)
    expected_test = locked_metrics.loc[locked_metrics["scope"].eq("test")].iloc[0]
    state = {
        "artifact": artifact,
        "labels": labels,
        "domains": domains,
        "split_values": split_values,
        "seen": seen,
        "seen_classes": seen_classes,
        "unseen_classes": unseen_classes,
        "current_views": current_views,
        "params": params,
        "bases": {
            "current_control": current_base,
            "foundation_base_concat": candidate_base,
        },
        "expected": {
            "validation_ari": float(selection["best_validation_score"]),
            "validation_ami": float(selection["best_validation_secondary"]),
            "test_ari": float(expected_test["ari"]),
            "test_ami": float(expected_test["ami"]),
        },
    }
    audit = {
        "artifact": str(artifact_dir.resolve()),
        "artifact_hash": artifact.manifest["artifact_hash"],
        "artifact_manifest_sha256": observed_manifest_hash,
        "selection": str(selection_path.resolve()),
        "selection_sha256": observed_selection_hash,
        "locked_test_metrics": str(locked_metrics_path.resolve()),
        "locked_test_metrics_sha256": sha256_file(locked_metrics_path),
        "params": params,
        "seen_train_cells": int(len(seen)),
        "base_dimensions": {
            arm: int(base.shape[1]) for arm, base in state["bases"].items()
        },
        "foundation": foundation_audit,
        "baseline_task_label_columns_accessed": False,
        "foundation_relations_added": False,
        "local_topology_rebuilt_from_foundation": False,
    }
    return state, audit


def shared_adjacency(state: dict[str, Any]) -> sparse.csr_matrix:
    params = state["params"]
    adjacency = dogma_adjacencies(
        state["artifact"], float(params["bridge_scale"])
    )[str(params["dogma_mode"])]
    local_mix = float(params["local_mix"])
    if local_mix > 0.0:
        local = local_adjacency(
            state["current_views"][str(params["local_view"])],
            state["domains"],
            int(params["local_k"]),
            float(params["local_temperature"]),
            bool(params["local_symmetric"]),
        )
        adjacency = (1.0 - local_mix) * adjacency + local_mix * local
    return adjacency.tocsr()


def decode(
    state: dict[str, Any], base: np.ndarray, adjacency: sparse.csr_matrix
) -> np.ndarray:
    params = state["params"]
    seen_classes = state["seen_classes"]
    class_lookup = {label: index for index, label in enumerate(seen_classes)}
    seen_class_ids = np.asarray(
        [class_lookup[state["labels"][index]] for index in state["seen"]]
    )
    neighbors, similarities = domain_reference_neighbors(
        base,
        state["domains"],
        state["seen"],
        int(params["base_k"]),
    )
    initial = class_scores(
        neighbors,
        similarities,
        seen_class_ids,
        len(seen_classes),
        float(params["score_temperature"]),
    )
    clamped = np.zeros((len(state["seen"]), len(seen_classes)), dtype=np.float32)
    clamped[np.arange(len(state["seen"])), seen_class_ids] = 1.0
    scores = initial.copy()
    for _ in range(int(params["steps"])):
        scores = (1.0 - float(params["alpha"])) * initial + float(
            params["alpha"]
        ) * (adjacency @ scores)
        if bool(params["clamp_seen"]):
            scores[state["seen"]] = clamped
    return np.asarray(scores, dtype=np.float32)


def metric_row(
    graph: str, arm: str, scope: str, truth: np.ndarray, prediction: np.ndarray
) -> dict[str, Any]:
    return {
        "graph": graph,
        "arm": arm,
        "scope": scope,
        "ari": float(adjusted_rand_score(truth, prediction)),
        "ami": float(adjusted_mutual_info_score(truth, prediction)),
        "cells": int(len(truth)),
        "classes": int(len(np.unique(truth))),
    }


def predict_graph(
    graph: str, state: dict[str, Any]
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    adjacency = shared_adjacency(state)
    scope_indices = {
        scope: np.intersect1d(
            np.flatnonzero(np.isin(state["labels"], state["unseen_classes"])),
            np.flatnonzero(state["split_values"] == split_name),
            assume_unique=True,
        )
        for scope, split_name in (("validation", "validation"), ("test", "test"))
    }
    predictions: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    for arm in ARMS:
        scores = decode(state, state["bases"][arm], adjacency)
        assignment = scores.argmax(axis=1)
        for scope, indices in scope_indices.items():
            truth = state["labels"][indices]
            predicted = assignment[indices]
            metric_rows.append(metric_row(graph, arm, scope, truth, predicted))
            nodes = state["artifact"].nodes.iloc[indices]
            predictions.append(
                pd.DataFrame(
                    {
                        "graph": graph,
                        "arm": arm,
                        "scope": scope,
                        "node_index": indices,
                        "domain": state["domains"][indices],
                        "source_cell_id": nodes["source_cell_id"].astype(str).to_numpy(),
                        "truth_cell_type": truth,
                        "predicted_seen_class_index": predicted,
                        "predicted_seen_class": np.asarray(state["seen_classes"])[predicted],
                        "max_score": scores[indices].max(axis=1),
                    }
                )
            )
    metrics_by_key = {
        (row["arm"], row["scope"]): row for row in metric_rows
    }
    reproduction: dict[str, Any] = {}
    for scope in ("validation", "test"):
        observed = metrics_by_key[("current_control", scope)]
        expected_ari = state["expected"][f"{scope}_ari"]
        expected_ami = state["expected"][f"{scope}_ami"]
        exact = observed["ari"] == expected_ari and observed["ami"] == expected_ami
        reproduction[scope] = {
            "exact": exact,
            "observed_ari": observed["ari"],
            "expected_ari": expected_ari,
            "observed_ami": observed["ami"],
            "expected_ami": expected_ami,
        }
        if not exact:
            raise RuntimeError(f"{graph} {scope} control did not reproduce exactly")
    return pd.concat(predictions, ignore_index=True), metric_rows, {
        "shared_adjacency_sha256": sparse_sha256(adjacency),
        "control_reproduction": reproduction,
    }


def paired_bootstrap_ari(
    truth: np.ndarray,
    control: np.ndarray,
    candidate: np.ndarray,
    strata: np.ndarray | None,
    *,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    if not (len(truth) == len(control) == len(candidate)):
        raise ValueError("Paired bootstrap arrays are not aligned")
    groups = (
        [np.arange(len(truth), dtype=np.int64)]
        if strata is None
        else [
            np.flatnonzero(strata == value)
            for value in sorted(np.unique(strata).tolist())
        ]
    )
    control_values = np.empty(n_bootstrap, dtype=np.float64)
    candidate_values = np.empty(n_bootstrap, dtype=np.float64)
    for replicate in range(n_bootstrap):
        sampled = np.concatenate(
            [rng.choice(group, size=len(group), replace=True) for group in groups]
        )
        control_values[replicate] = adjusted_rand_score(
            truth[sampled], control[sampled]
        )
        candidate_values[replicate] = adjusted_rand_score(
            truth[sampled], candidate[sampled]
        )
    return {
        "current_control": control_values,
        "foundation_base_concat": candidate_values,
        "candidate_minus_control": candidate_values - control_values,
    }


def summarize_bootstrap(
    graph: str,
    scheme: str,
    estimand: str,
    point: float,
    samples: np.ndarray,
    n_cells: int,
    derived_seed: int,
) -> dict[str, Any]:
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return {
        "graph": graph,
        "metric": "zero_shot_test_ari",
        "scheme": scheme,
        "scheme_role": "primary" if scheme == "cell_type_stratified" else "secondary",
        "estimand": estimand,
        "point_estimate": float(point),
        "bootstrap_mean": float(samples.mean()),
        "bootstrap_standard_error": float(samples.std(ddof=1)),
        "percentile_ci95_lower": float(lower),
        "percentile_ci95_upper": float(upper),
        "n_test_cells": int(n_cells),
        "n_bootstrap": N_BOOTSTRAP,
        "bootstrap_root_seed": BOOTSTRAP_SEED,
        "bootstrap_derived_seed": int(derived_seed),
    }


def bootstrap_all(
    predictions: pd.DataFrame, point_metrics: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rows: list[dict[str, Any]] = []
    saved: dict[str, np.ndarray] = {}
    for graph_index, graph in enumerate(GRAPHS):
        frame = predictions.loc[
            predictions["graph"].eq(graph) & predictions["scope"].eq("test")
        ]
        pivot = frame.pivot(
            index="node_index", columns="arm", values="predicted_seen_class_index"
        )
        truth_by_node = (
            frame.drop_duplicates("node_index").set_index("node_index")["truth_cell_type"]
        )
        truth = truth_by_node.loc[pivot.index].to_numpy()
        control = pivot["current_control"].to_numpy(dtype=np.int64)
        candidate = pivot["foundation_base_concat"].to_numpy(dtype=np.int64)
        point_lookup = point_metrics.loc[
            point_metrics["graph"].eq(graph) & point_metrics["scope"].eq("test")
        ].set_index("arm")["ari"]
        points = {
            "current_control": float(point_lookup["current_control"]),
            "foundation_base_concat": float(point_lookup["foundation_base_concat"]),
        }
        points["candidate_minus_control"] = (
            points["foundation_base_concat"] - points["current_control"]
        )
        for scheme_index, (scheme, strata) in enumerate(
            (("cell_type_stratified", truth), ("iid_cell", None))
        ):
            derived_seed = int(
                np.random.SeedSequence(
                    [BOOTSTRAP_SEED, graph_index, scheme_index]
                ).generate_state(1)[0]
            )
            samples = paired_bootstrap_ari(
                truth,
                control,
                candidate,
                strata,
                n_bootstrap=N_BOOTSTRAP,
                rng=np.random.default_rng(derived_seed),
            )
            for estimand, values in samples.items():
                saved[f"{graph}__{scheme}__{estimand}"] = values
                rows.append(
                    summarize_bootstrap(
                        graph,
                        scheme,
                        estimand,
                        points[estimand],
                        values,
                        len(truth),
                        derived_seed,
                    )
                )
    return pd.DataFrame(rows), saved


def build_summary(
    points: pd.DataFrame,
    bootstrap: pd.DataFrame,
    run_audit: dict[str, Any],
) -> dict[str, Any]:
    graphs: dict[str, Any] = {}
    for graph in GRAPHS:
        graph_points = points.loc[points["graph"].eq(graph)]
        point_payload = {
            scope: {
                arm: {
                    "ari": float(row.iloc[0]["ari"]),
                    "ami": float(row.iloc[0]["ami"]),
                    "cells": int(row.iloc[0]["cells"]),
                }
                for arm in ARMS
                for row in [
                    graph_points.loc[
                        graph_points["scope"].eq(scope)
                        & graph_points["arm"].eq(arm)
                    ]
                ]
            }
            for scope in ("validation", "test")
        }
        primary = bootstrap.loc[
            bootstrap["graph"].eq(graph)
            & bootstrap["scheme"].eq("cell_type_stratified")
        ]
        graphs[graph] = {
            "point_metrics": point_payload,
            "test_delta_ari": float(
                point_payload["test"]["foundation_base_concat"]["ari"]
                - point_payload["test"]["current_control"]["ari"]
            ),
            "primary_test_bootstrap": primary.to_dict(orient="records"),
            **run_audit[graph],
        }
    return {
        "status": "complete",
        "post_hoc_exploratory": True,
        "eligible_to_replace_main_table": False,
        "comparison": "foundation_base_concat minus current_control",
        "bootstrap": {
            "replicates": N_BOOTSTRAP,
            "root_seed": BOOTSTRAP_SEED,
            "primary": "cell_type_stratified",
            "secondary": "iid_cell",
            "interpretation": "conditional test-cell sampling intervals",
        },
        "graphs": graphs,
    }


def write_report(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# Frozen-foundation zero-shot base-view audit",
        "",
        "This is a post-hoc exploratory audit and cannot replace the main table.",
        "All decoder and topology parameters are frozen; only the base neighbor view changes.",
        "",
        "## Point estimates",
        "",
        "| Graph | Validation control | Validation concat | Test control | Test concat | Test delta |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for graph in GRAPHS:
        payload = summary["graphs"][graph]["point_metrics"]
        lines.append(
            f"| {graph} | {payload['validation']['current_control']['ari']:.6f} | "
            f"{payload['validation']['foundation_base_concat']['ari']:.6f} | "
            f"{payload['test']['current_control']['ari']:.6f} | "
            f"{payload['test']['foundation_base_concat']['ari']:.6f} | "
            f"{summary['graphs'][graph]['test_delta_ari']:+.6f} |"
        )
    lines.extend(
        [
            "",
            "## Primary paired bootstrap",
            "",
            "Cell-type-stratified 95% intervals use 20,000 paired resamples. "
            "They quantify conditional test-cell sampling uncertainty, not training-seed variance.",
            "",
            "| Graph | Estimand | Point | 95% CI |",
            "|---|---|---:|---:|",
        ]
    )
    for graph in GRAPHS:
        for row in summary["graphs"][graph]["primary_test_bootstrap"]:
            lines.append(
                f"| {graph} | {row['estimand']} | {row['point_estimate']:.6f} | "
                f"[{row['percentile_ci95_lower']:.6f}, {row['percentile_ci95_upper']:.6f}] |"
            )
    lines.extend(
        [
            "",
            "The IID-cell bootstrap is retained in `bootstrap_summary.csv` as the secondary sensitivity analysis.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_audit: dict[str, Any] = {}
    states: dict[str, dict[str, Any]] = {}
    for graph in GRAPHS:
        state, audit = load_graph(graph, args)
        states[graph] = state
        source_audit[graph] = audit
        print(f"{graph}: frozen sources and balanced concat validated", flush=True)
    preflight = {
        "status": "preflight_complete",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": PROTOCOL_SHA256,
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": sha256_file(Path(__file__)),
        "baseline_task_label_columns_accessed": False,
        "graphs": source_audit,
    }
    if args.preflight_only:
        (args.output_dir / "preflight_manifest.json").write_text(
            json.dumps(preflight, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(preflight, indent=2, sort_keys=True), flush=True)
        return

    prediction_frames: list[pd.DataFrame] = []
    point_rows: list[dict[str, Any]] = []
    run_audit: dict[str, Any] = {}
    for graph in GRAPHS:
        predictions, metrics, audit = predict_graph(graph, states.pop(graph))
        prediction_frames.append(predictions)
        point_rows.extend(metrics)
        run_audit[graph] = audit
        print(f"{graph}: exact control reproduced; both arms evaluated", flush=True)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    point_metrics = pd.DataFrame(point_rows)
    bootstrap_summary, bootstrap_samples = bootstrap_all(predictions, point_metrics)

    predictions_path = args.output_dir / "per_cell_predictions.parquet"
    points_path = args.output_dir / "point_metrics.csv"
    bootstrap_path = args.output_dir / "bootstrap_summary.csv"
    samples_path = args.output_dir / "bootstrap_samples.npz"
    summary_path = args.output_dir / "summary.json"
    report_path = args.output_dir / "REPORT.md"
    predictions.to_parquet(predictions_path, index=False)
    point_metrics.to_csv(points_path, index=False)
    bootstrap_summary.to_csv(bootstrap_path, index=False)
    np.savez_compressed(samples_path, **bootstrap_samples)
    summary = build_summary(point_metrics, bootstrap_summary, run_audit)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_report(summary, report_path)
    output_paths = (
        predictions_path,
        points_path,
        bootstrap_path,
        samples_path,
        summary_path,
        report_path,
    )
    hash_manifest = {
        **preflight,
        "status": "complete",
        "outputs": {
            path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in output_paths
        },
        "shared_decoder_audit": run_audit,
        "bootstrap_replicates": N_BOOTSTRAP,
        "bootstrap_root_seed": BOOTSTRAP_SEED,
    }
    (args.output_dir / "hash_manifest.json").write_text(
        json.dumps(hash_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
