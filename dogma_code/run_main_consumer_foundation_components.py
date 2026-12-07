#!/usr/bin/env python3
"""Four-arm scGPT/scCello ablation in the six exact main-table consumers."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student_t

from dogma.downstream.evaluation import METADATA_TASKS
from dogma.freeze.artifact import FrozenTransportGraph
import run_main_consumer_foundation_classification as base


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "runs/main_consumer_foundation_components_v1"
PROTOCOL = RUN_ROOT / "PROTOCOL.md"
PROTOCOL_SHA256 = "0bc815e556bdb1389e39f805eccdf2a973e49f9913baf0c2c033d21e3b9306fa"
BASE_RUNNER_SHA256 = "015eca1223679f98156d3a852ca298454c057b3a875c2082b3c2239eaf26f8cc"
RUNNER_LOCK = RUN_ROOT / "RUNNER_LOCK.json"
ARMS = ("current_control", "scgpt_only", "sccello_only", "foundation_concat")
AUGMENTED_ARMS = ARMS[1:]
GRAPHS = base.GRAPHS
SEEDS = base.SEEDS
DIRECT_SOURCE_SHA256 = {
    ROOT / "dogma_code/run_graph2_main_consumer_foundation_concat.py":
        "c36f32645bc23c81f8cd4dbe2e212001ebcb15633f4b9042f2e5f54ebf7c118b",
    ROOT / "dogma_code/dogma/freeze/artifact.py":
        "93c06d33b50f81762f95c721305dca185edb6c296fcfdfe7819cee5aab5cd9cc",
}
ARCHIVED_CONTROL_SHA256 = {
    "graph1": "837ce32882e2323bb42bf447a0c039b974870c3db5c60928cf596a66d1ef0802",
    "graph2": "9b61c12a2024266089517d612535743fde2c1646b43e58d1cf35a1fa2c883750",
    "graph3": "39419997a3635ffecb66a57d3f022202a0107d04c8688b09df139d7e65be546b",
}
GRAPH3_CELL_ARCHIVE_SHA256 = (
    "a5548bc505268328ea768e286e71a019db0cdc43cf15bc23f1046fe589299dac"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", choices=GRAPHS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--baseline-root", type=Path, default=base.BASELINE_ROOT)
    parser.add_argument("--output-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--runner-lock", type=Path, default=RUNNER_LOCK)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    return parser.parse_args()


def validate_frozen_inputs(
    graph: str, protocol: Path, runner_lock: Path
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    lock = json.loads(runner_lock.read_text(encoding="utf-8")) if runner_lock.is_file() else {}
    if graph in base.CELL_SELECTIONS:
        selection_path, _ = base.CELL_SELECTIONS[graph]
        return json.loads(selection_path.read_text(encoding="utf-8"))["best_params"], lock
    return None, lock


def feature_arms(control: np.ndarray, foundations: list[np.ndarray]) -> dict[str, np.ndarray]:
    scgpt, sccello = foundations
    values = {
        "current_control": control,
        "scgpt_only": np.concatenate([control, scgpt], axis=1),
        "sccello_only": np.concatenate([control, sccello], axis=1),
        "foundation_concat": np.concatenate([control, scgpt, sccello], axis=1),
    }
    output = {
        arm: np.ascontiguousarray(matrix, dtype=np.float32)
        for arm, matrix in values.items()
    }
    for arm, matrix in output.items():
        if not np.array_equal(matrix[:, : control.shape[1]], control):
            raise RuntimeError(f"{arm} changed the frozen control prefix")
    offset = control.shape[1]
    if not np.array_equal(output["scgpt_only"][:, offset:], output["foundation_concat"][:, offset:offset + scgpt.shape[1]]):
        raise RuntimeError("scGPT suffix differs between the single and joint arms")
    if not np.array_equal(output["sccello_only"][:, offset:], output["foundation_concat"][:, offset + scgpt.shape[1]:]):
        raise RuntimeError("scCello suffix differs between the single and joint arms")
    return output


def paired_t_stats(candidate: pd.Series, control: pd.Series) -> dict[str, Any]:
    result = base.paired_stats(candidate, control)
    shared = sorted(set(candidate.index) & set(control.index))
    delta = candidate.loc[shared].to_numpy(dtype=float) - control.loc[shared].to_numpy(dtype=float)
    mean = float(delta.mean())
    half = float(student_t.ppf(0.975, df=len(delta) - 1) * delta.std(ddof=1) / math.sqrt(len(delta)))
    result["ci95_low"] = mean - half
    result["ci95_high"] = mean + half
    result["ci_method"] = "paired_t_df9"
    return result


def worker(args: argparse.Namespace) -> None:
    if args.graph is None:
        raise ValueError("--graph is required outside --aggregate-only")
    graph_name = str(args.graph)
    cell_params, runner_lock = validate_frozen_inputs(
        graph_name, args.protocol, args.runner_lock
    )
    torch.set_num_threads(4)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; CPU fallback is forbidden")
    device = torch.device(args.device)
    artifact_dir = base.artifact_path(graph_name)
    artifact = FrozenTransportGraph.load(artifact_dir, verify_hashes=False)
    split = base.fixed_split(artifact.nodes, SEEDS[0])
    arrays, _, standardized = base.data_only_features(artifact, split.train_indices)
    foundations, foundation_audit = base.foundation_features(
        artifact, graph_name, args.baseline_root, split.train_indices
    )

    metadata_control = np.ascontiguousarray(standardized["pca_go"], dtype=np.float32)
    if graph_name in base.CELL_SELECTIONS:
        assert cell_params is not None
        cell_feature = str(cell_params["features"])
    else:
        cell_feature = "pca_go"
    cell_control = np.ascontiguousarray(arrays[cell_feature], dtype=np.float32)
    cell_features = feature_arms(cell_control, foundations)
    metadata_features = feature_arms(metadata_control, foundations)

    output_dir = args.output_root / graph_name
    output_dir.mkdir(parents=True, exist_ok=True)
    preflight = {
        "status": "preflight_complete",
        "graph": graph_name,
        "protocol_sha256": PROTOCOL_SHA256,
        "base_runner_sha256": BASE_RUNNER_SHA256,
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": base.sha256_file(Path(__file__)),
        "runner_lock": str(args.runner_lock.resolve()),
        "runner_lock_sha256": base.sha256_file(args.runner_lock),
        "archived_runner": str(Path(runner_lock["archived_runner"]).resolve()),
        "artifact": str(artifact_dir.resolve()),
        "artifact_hash": artifact.manifest["artifact_hash"],
        "artifact_manifest_sha256": base.ARTIFACT_MANIFEST_SHA256[graph_name],
        "cell_feature": cell_feature,
        "cell_dimensions": {
            arm: int(matrix.shape[1]) for arm, matrix in cell_features.items()
        },
        "metadata_dimensions": {
            arm: int(matrix.shape[1]) for arm, matrix in metadata_features.items()
        },
        "cell_feature_sha256": {
            arm: base.array_sha256(matrix) for arm, matrix in cell_features.items()
        },
        "metadata_feature_sha256": {
            arm: base.array_sha256(matrix) for arm, matrix in metadata_features.items()
        },
        "foundation": foundation_audit,
        "baseline_task_label_columns_accessed": False,
        "foundation_relations_added": False,
        "seeds": list(SEEDS),
        "arms": list(ARMS),
        "runtime": {
            "python": __import__("sys").version,
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "requested_device": args.device,
            "actual_device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
    }
    preflight_path = output_dir / "preflight_manifest.json"
    preflight_path.write_text(
        json.dumps(preflight, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if args.preflight_only:
        print(json.dumps(preflight, indent=2, sort_keys=True), flush=True)
        return

    cell_frames: list[pd.DataFrame] = []
    cell_graph_audit: dict[str, Any] = {}
    for arm in ARMS:
        matrix = cell_features[arm]
        if graph_name in base.CELL_SELECTIONS:
            assert cell_params is not None
            arm_arrays = dict(arrays)
            arm_arrays[cell_feature] = matrix
            frame = base.evaluate_cell_graphmix(
                artifact, cell_params, arm_arrays, device, list(SEEDS), 80
            )
            frame.insert(0, "arm", arm)
        else:
            frame, cell_graph_audit = base.evaluate_graph3_cell(
                artifact, matrix, arm, device
            )
        cell_frames.append(frame)
    cell_metrics = pd.concat(cell_frames, ignore_index=True)

    metadata_frames = [
        base.evaluate_metadata_features(
            artifact, standardized, metadata_features[arm], arm, device
        )
        for arm in ARMS
    ]
    metadata_metrics = pd.concat(metadata_frames, ignore_index=True)

    cell_path = output_dir / "cell_type_metrics.csv"
    metadata_path = output_dir / "metadata_metrics.csv"
    cell_metrics.to_csv(cell_path, index=False)
    metadata_metrics.to_csv(metadata_path, index=False)
    reproduction = base.reproduction_audit(graph_name, cell_metrics, metadata_metrics)
    summary = {
        **preflight,
        "status": (
            "complete_post_hoc_exploratory"
            if reproduction["all_accepted"]
            else "complete_with_endpoint_replay_failure"
        ),
        "eligible_to_replace_main_table": False,
        "control_reproduction": reproduction,
        "cell_graph_audit": cell_graph_audit,
        "results": {
            "cell_type": {
                arm: base.mean_ci(
                    cell_metrics.loc[cell_metrics["arm"].eq(arm), "accuracy"]
                )
                for arm in ARMS
            },
            "metadata_average_3_tasks": {
                arm: base.mean_ci(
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
            path.name: {"sha256": base.sha256_file(path), "bytes": path.stat().st_size}
            for path in (cell_path, metadata_path, summary_path)
        },
    }
    (output_dir / "hash_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary["results"], indent=2, sort_keys=True), flush=True)


def validate_graph_outputs(graph_dir: Path) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    summary_path = graph_dir / "summary.json"
    manifest_path = graph_dir / "hash_manifest.json"
    if not summary_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"Incomplete component output: {graph_dir}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for filename in ("cell_type_metrics.csv", "metadata_metrics.csv", "summary.json"):
        path = graph_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing output file: {path}")
    cell = pd.read_csv(graph_dir / "cell_type_metrics.csv")
    metadata = pd.read_csv(graph_dir / "metadata_metrics.csv")
    expected_cell = {(arm, seed, "cell_type") for arm in ARMS for seed in SEEDS}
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
        raise ValueError(f"Incomplete or duplicate cell rows: {graph_dir}")
    if len(metadata) != len(expected_metadata) or observed_metadata != expected_metadata:
        raise ValueError(f"Incomplete or duplicate metadata rows: {graph_dir}")
    return summary, cell, metadata


def endpoint_series(
    cell: pd.DataFrame,
    metadata: pd.DataFrame,
    endpoint: str,
    arm: str,
    column: str,
) -> pd.Series:
    if endpoint == "cell_type":
        return cell.loc[cell["arm"].eq(arm)].set_index("seed")[column].sort_index()
    return (
        metadata.loc[metadata["arm"].eq(arm)]
        .pivot(index="seed", columns="task", values=column)
        .mean(axis=1)
        .sort_index()
    )


def endpoint_gate(summary: dict[str, Any], endpoint: str) -> bool:
    section = "cell" if endpoint == "cell_type" else "metadata_task_rows"
    return bool(summary["control_reproduction"][section]["accepted"])


def contrast_stats(delta: pd.Series) -> dict[str, Any]:
    zero = pd.Series(np.zeros(len(delta), dtype=float), index=delta.index)
    return paired_t_stats(delta, zero)


def mean_t_ci(values: pd.Series) -> float:
    array = values.to_numpy(dtype=float)
    return float(
        student_t.ppf(0.975, df=len(array) - 1)
        * array.std(ddof=1)
        / math.sqrt(len(array))
    )


def aggregate(args: argparse.Namespace) -> None:
    _, runner_lock = validate_frozen_inputs("graph1", args.protocol, args.runner_lock)
    graph_payloads: dict[str, tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]] = {}
    worker_hashes: set[str] = set()
    for graph in GRAPHS:
        payload = validate_graph_outputs(args.output_root / graph)
        graph_payloads[graph] = payload
        worker_hashes.add(str(payload[0].get("runner_sha256", "")))

    rows: list[dict[str, Any]] = []
    simple_rows: list[dict[str, Any]] = []
    arm_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    for graph in GRAPHS:
        summary, cell, metadata = graph_payloads[graph]
        for endpoint in ("cell_type", "metadata_average_3_tasks"):
            arm_values = {
                arm: endpoint_series(cell, metadata, endpoint, arm, "accuracy")
                for arm in ARMS
            }
            control = arm_values["current_control"]
            for arm, values in arm_values.items():
                arm_rows.append(
                    {
                        "graph": graph,
                        "endpoint": endpoint,
                        "arm": arm,
                        "mean": float(values.mean()),
                        "ci95": mean_t_ci(values),
                        "n": len(values),
                    }
                )
            c = arm_values["current_control"]
            g = arm_values["scgpt_only"]
            s = arm_values["sccello_only"]
            b = arm_values["foundation_concat"]
            effects = {
                "scgpt_main_effect": ("component_main_effect", ((g - c) + (b - s)) / 2.0),
                "sccello_main_effect": ("component_main_effect", ((s - c) + (b - g)) / 2.0),
                "joint_concat_vs_control": ("joint_concat_replication", b - c),
                "interaction": ("interaction_exploratory", b - g - s + c),
            }
            for contrast, (family, delta) in effects.items():
                rows.append(
                    {
                        "family": family,
                        "graph": graph,
                        "endpoint": endpoint,
                        "contrast": contrast,
                        "reproduction_gate_passed": endpoint_gate(summary, endpoint),
                        **contrast_stats(delta),
                    }
                )
            simple_effects = {
                "scgpt_vs_control": g - c,
                "sccello_vs_control": s - c,
                "sccello_given_scgpt": b - g,
                "scgpt_given_sccello": b - s,
            }
            for contrast, delta in simple_effects.items():
                simple_rows.append(
                    {
                        "graph": graph,
                        "endpoint": endpoint,
                        "contrast": contrast,
                        "reproduction_gate_passed": endpoint_gate(summary, endpoint),
                        **contrast_stats(delta),
                    }
                )
            validation_column = (
                "validation_accuracy"
                if endpoint == "cell_type" or graph == "graph2"
                else "validation_macro_f1"
            )
            validation_control = endpoint_series(
                cell, metadata, endpoint, "current_control", validation_column
            )
            for arm in AUGMENTED_ARMS:
                validation_candidate = endpoint_series(
                    cell, metadata, endpoint, arm, validation_column
                )
                validation_rows.append(
                    {
                        "graph": graph,
                        "endpoint": endpoint,
                        "arm": arm,
                        "selection_metric": validation_column,
                        "control_mean": float(validation_control.mean()),
                        "candidate_mean": float(validation_candidate.mean()),
                        **paired_t_stats(validation_candidate, validation_control),
                    }
                )
    comparison = pd.DataFrame(rows)
    comparison["wilcoxon_q"] = comparison.groupby("family", group_keys=False)[
        "wilcoxon_p"
    ].transform(base.bh_adjust)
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
    simple_path = args.output_root / "simple_effects.csv"
    pd.DataFrame(simple_rows).to_csv(simple_path, index=False)
    arm_path = args.output_root / "arm_summary.csv"
    pd.DataFrame(arm_rows).to_csv(arm_path, index=False)
    validation_path = args.output_root / "validation_comparison.csv"
    pd.DataFrame(validation_rows).to_csv(validation_path, index=False)

    task_rows: list[dict[str, Any]] = []
    secondary_rows: list[dict[str, Any]] = []
    for graph in GRAPHS:
        _, cell, metadata = graph_payloads[graph]
        for arm in AUGMENTED_ARMS:
            for task in sorted(METADATA_TASKS):
                control = metadata.loc[
                    metadata["arm"].eq("current_control") & metadata["task"].eq(task)
                ].set_index("seed")["accuracy"]
                candidate = metadata.loc[
                    metadata["arm"].eq(arm) & metadata["task"].eq(task)
                ].set_index("seed")["accuracy"]
                task_rows.append(
                    {
                        "graph": graph,
                        "task": task,
                        "arm": arm,
                        "control_mean": float(control.mean()),
                        "candidate_mean": float(candidate.mean()),
                        **paired_t_stats(candidate, control),
                    }
                )
            for endpoint in ("cell_type", "metadata_average_3_tasks"):
                for metric in ("macro_f1", "validation_selection_score"):
                    control = endpoint_series(
                        cell, metadata, endpoint, "current_control", metric
                    )
                    candidate = endpoint_series(cell, metadata, endpoint, arm, metric)
                    secondary_rows.append(
                        {
                            "graph": graph,
                            "endpoint": endpoint,
                            "arm": arm,
                            "metric": metric,
                            "control_mean": float(control.mean()),
                            "candidate_mean": float(candidate.mean()),
                            **paired_t_stats(candidate, control),
                        }
                    )
    task_path = args.output_root / "metadata_task_comparison.csv"
    pd.DataFrame(task_rows).to_csv(task_path, index=False)
    secondary_path = args.output_root / "secondary_comparison.csv"
    pd.DataFrame(secondary_rows).to_csv(secondary_path, index=False)

    arm_summary = pd.DataFrame(arm_rows)
    lines = [
        "# Exact-main-consumer foundation component ablation",
        "",
        "Status: **complete, post-hoc exploratory; not main-table eligible**.",
        "",
        "## Arm means",
        "",
        "| Graph | Endpoint | Control | scGPT only | scCello only | Both |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for graph in GRAPHS:
        for endpoint_name in ("cell_type", "metadata_average_3_tasks"):
            subset = arm_summary.loc[
                arm_summary["graph"].eq(graph)
                & arm_summary["endpoint"].eq(endpoint_name)
            ].set_index("arm")
            endpoint = "Cell type" if endpoint_name == "cell_type" else "Metadata-3"
            cells = [
                f"{100*subset.loc[arm, 'mean']:.2f} +/- {100*subset.loc[arm, 'ci95']:.2f}"
                for arm in ARMS
            ]
            lines.append(
                f"| G{graph[-1]} | {endpoint} | " + " | ".join(cells) + " |"
            )
    lines.extend(
        [
            "",
            "## Factorial component effects",
            "",
            "| Family | Graph | Endpoint | Contrast | Effect (pp) | Paired t(9) 95% CI (pp) | exact p | BH q | Decision |",
            "|---|---|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in comparison.itertuples(index=False):
        decision = (
            "replay gate failed; diagnostic"
            if not row.reproduction_gate_passed
            else "positive interaction; no standalone synergy claim"
            if row.family == "interaction_exploratory" and row.supported_positive
            else "negative interaction"
            if row.family == "interaction_exploratory" and row.supported_regression
            else "supported positive"
            if row.supported_positive
            else "supported regression"
            if row.supported_regression
            else "inconclusive"
        )
        endpoint = "Cell type" if row.endpoint == "cell_type" else "Metadata-3"
        lines.append(
            f"| {row.family} | G{row.graph[-1]} | {endpoint} | {row.contrast} | "
            f"{100*row.delta:+.2f} | [{100*row.ci95_low:+.2f}, {100*row.ci95_high:+.2f}] | "
            f"{row.wilcoxon_p:.4g} | {row.wilcoxon_q:.4g} | {decision} |"
        )
    lines.extend(
        [
            "",
            "The 12 factorial component main effects, six joint-concat replications, and six interactions "
            "use separate BH families. Paired intervals use t(9); exact p-values enumerate all paired-rank "
            "sign assignments. Simple effects, validation, task-level, and macro-F1 outputs are reported "
            "without outcome-selected fallback.",
        ]
    )
    report_path = args.output_root / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {
        "status": "complete_post_hoc_exploratory",
        "protocol_sha256": PROTOCOL_SHA256,
        "base_runner_sha256": BASE_RUNNER_SHA256,
        "worker_runner_sha256": next(iter(worker_hashes)),
        "aggregate_runner_sha256": base.sha256_file(Path(__file__)),
        "graphs": list(GRAPHS),
        "arms": list(ARMS),
        "seeds": list(SEEDS),
        "outputs": {
            path.name: {"sha256": base.sha256_file(path), "bytes": path.stat().st_size}
            for path in (
                comparison_path,
                simple_path,
                arm_path,
                validation_path,
                task_path,
                secondary_path,
                report_path,
                args.protocol,
                args.runner_lock,
                Path(runner_lock["archived_runner"]),
            )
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
