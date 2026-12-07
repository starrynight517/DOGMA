#!/usr/bin/env python3
from __future__ import annotations

import gc
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd
import torch


FIXED_RANDOM_SEED = 42
DEFAULT_NUM_SEEDS = 10
SCRIPT_PATH = Path(__file__).resolve()
DOGMA_CODE_DIR = SCRIPT_PATH.parent
DOGMA_ROOT = DOGMA_CODE_DIR.parent
GRAPH1_CODE_DIR = DOGMA_CODE_DIR / "graph1"
GRAPH3_CODE_DIR = DOGMA_CODE_DIR / "graph3"
DEFAULT_OUTPUT_DIR = DOGMA_ROOT / "graph13_best_task_repeat_results" / "current_best_20260422"

# Keep graph1 ahead of any graph3 adapter shims. The graph3 adapter manages its
# own sys.path ordering when needed.
if str(GRAPH1_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(GRAPH1_CODE_DIR))


@dataclass(frozen=True)
class TaskRunSpec:
    graph_name: str
    task_group: str
    best_dir: Path


TASK_RUN_SPECS: Sequence[TaskRunSpec] = (
    TaskRunSpec(
        graph_name="graph1",
        task_group="classification",
        best_dir=DOGMA_ROOT / "graph1" / "optuna_classification_1000trials_ontology_cl_go250_cache_gpu1_20260421",
    ),
    TaskRunSpec(
        graph_name="graph1",
        task_group="zero_shot",
        best_dir=DOGMA_ROOT / "graph1" / "optuna_zero_shot_1000trials_ontology_cl_go250_cache_gpu1_20260421",
    ),
    TaskRunSpec(
        graph_name="graph1",
        task_group="clustering",
        best_dir=DOGMA_ROOT / "graph1" / "optuna_clustering_1000trials_ontology_cl_go250_cache_clusterfocus_gpu1_20260421",
    ),
    TaskRunSpec(
        graph_name="graph3",
        task_group="classification",
        best_dir=DOGMA_ROOT / "graph3" / "optuna_classification_1000trials_ontology_cl_cache_gpu1_20260421",
    ),
    TaskRunSpec(
        graph_name="graph3",
        task_group="zero_shot",
        best_dir=DOGMA_ROOT / "graph3" / "optuna_zero_shot_1000trials_ontology_cl_cache_gpu1_20260421",
    ),
    TaskRunSpec(
        graph_name="graph3",
        task_group="clustering",
        best_dir=DOGMA_ROOT / "graph3" / "optuna_clustering_1000trials_ontology_cl_cache_clusterfocus_gpu1_20260421",
    ),
)


def _load_module(module_name: str, module_path: Path) -> Any:
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached

    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module '{module_name}' from {module_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_graph1_optuna_module() -> Any:
    return _load_module("graph1_optuna_repeat_runner", GRAPH1_CODE_DIR / "optuna_graph1_optimization.py")


def load_graph3_optuna_module() -> Any:
    adapter = _load_module("graph3_adapter_repeat_runner", GRAPH3_CODE_DIR / "_graph3_adapter.py")
    return adapter.load_optuna_module()


def get_eval_seeds(num_seeds: int) -> List[int]:
    return [FIXED_RANDOM_SEED + idx for idx in range(num_seeds)]


def summarize_metric(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean()) if arr.size else 0.0
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    sem = float(std / np.sqrt(arr.size)) if arr.size else 0.0
    ci95 = float(1.96 * sem)
    return {
        "mean": mean,
        "std": std,
        "sem": sem,
        "ci95_half_width": ci95,
        "ci95_low": mean - ci95,
        "ci95_high": mean + ci95,
        "n": int(arr.size),
    }


def make_optimizer(module: Any, spec: TaskRunSpec, output_dir: Path) -> Any:
    ontology_path = getattr(module, "DEFAULT_ONTOLOGY_OWL", DOGMA_ROOT / "cl.owl")
    optimizer = module.Graph1Optimizer(
        graph_pt=module.DEFAULT_GRAPH_PT,
        input_dir=module.DEFAULT_INPUT_DIR,
        ontology_owl_path=ontology_path,
        output_dir=output_dir,
        classification_test_size=0.3,
        classification_val_size=0.3,
        zero_shot_seen_ratio=0.6,
        classification_epochs=None,
        zero_shot_epochs=None,
        single_task=spec.task_group,
        divergence_times_json=None,
        random_state=FIXED_RANDOM_SEED,
        quick_eval=False,
    )
    return optimizer


def add_summary_rows(
    summary_rows: List[Dict[str, Any]],
    per_seed_rows: Iterable[Dict[str, Any]],
) -> None:
    df = pd.DataFrame(per_seed_rows)
    if df.empty:
        return
    group_cols = [
        "graph_name",
        "task_group",
        "task_name",
        "task_display_name",
        "model_type",
        "metric_name",
    ]
    for keys, group in df.groupby(group_cols, dropna=False):
        graph_name, task_group, task_name, task_display_name, model_type, metric_name = keys
        stats = summarize_metric(group["value"].astype(float).tolist())
        summary_rows.append(
            {
                "graph_name": graph_name,
                "task_group": task_group,
                "task_name": task_name,
                "task_display_name": task_display_name,
                "model_type": model_type,
                "metric_name": metric_name,
                **stats,
            }
        )


def add_overall_rows(
    per_seed_rows: List[Dict[str, Any]],
    *,
    graph_name: str,
    task_group: str,
    seed: int,
    task_to_scores: Dict[str, Dict[str, float]],
) -> None:
    if not task_to_scores:
        return
    model_names = sorted({model_name for scores in task_to_scores.values() for model_name in scores})
    for model_name in model_names:
        values = [scores[model_name] for scores in task_to_scores.values() if model_name in scores]
        if not values:
            continue
        per_seed_rows.append(
            {
                "graph_name": graph_name,
                "task_group": task_group,
                "task_name": "__task_average__",
                "task_display_name": "Task Average",
                "model_type": model_name,
                "metric_name": "accuracy",
                "seed": seed,
                "value": float(np.mean(values)),
            }
        )


def evaluate_classification(
    optimizer: Any,
    module: Any,
    graph_template: Any,
    graph_name: str,
    eval_seeds: Sequence[int],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for seed in eval_seeds:
        optimizer.current_eval_seed = seed
        module.set_global_seed(seed)
        graph_instance = optimizer.clone_graph(graph_template)
        task_results = optimizer.evaluate_multi_task_classification_performance(graph_instance)
        graph_best_by_task: Dict[str, Dict[str, float]] = {}
        for task_name, score_map in task_results.items():
            task_display = task_name.replace("_", " ").title()
            graph_best = max(float(score_map.get("GCN", 0.0)), float(score_map.get("GAT", 0.0)))
            graph_best_by_task[task_name] = {
                "GCN": float(score_map.get("GCN", 0.0)),
                "GAT": float(score_map.get("GAT", 0.0)),
                "GraphBest": graph_best,
            }
            for model_type, value in graph_best_by_task[task_name].items():
                rows.append(
                    {
                        "graph_name": graph_name,
                        "task_group": "classification",
                        "task_name": task_name,
                        "task_display_name": task_display,
                        "model_type": model_type,
                        "metric_name": "accuracy",
                        "seed": seed,
                        "value": float(value),
                    }
                )
        add_overall_rows(
            rows,
            graph_name=graph_name,
            task_group="classification",
            seed=seed,
            task_to_scores=graph_best_by_task,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    return rows


def evaluate_zero_shot(
    optimizer: Any,
    module: Any,
    graph_template: Any,
    graph_name: str,
    eval_seeds: Sequence[int],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for seed in eval_seeds:
        optimizer.current_eval_seed = seed
        module.set_global_seed(seed)
        graph_instance = optimizer.clone_graph(graph_template)
        task_results = optimizer.evaluate_multi_task_zero_shot_performance(graph_instance)
        for task_name, score_map in task_results.items():
            task_display = f"{task_name.replace('_', ' ').title()} Zero-Shot"
            graph_best = max(float(score_map.get("GCN", 0.0)), float(score_map.get("GAT", 0.0)))
            with_best = {
                "GCN": float(score_map.get("GCN", 0.0)),
                "GAT": float(score_map.get("GAT", 0.0)),
                "MLP": float(score_map.get("MLP", 0.0)),
                "GraphBest": graph_best,
            }
            for model_type, value in with_best.items():
                rows.append(
                    {
                        "graph_name": graph_name,
                        "task_group": "zero_shot",
                        "task_name": task_name,
                        "task_display_name": task_display,
                        "model_type": model_type,
                        "metric_name": "ari",
                        "seed": seed,
                        "value": float(value),
                    }
                )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    return rows


def evaluate_clustering(
    optimizer: Any,
    module: Any,
    graph_template: Any,
    graph_name: str,
    eval_seeds: Sequence[int],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    baseline_sum = float(optimizer.kmeans_baseline["ari"]) + float(optimizer.kmeans_baseline["ami"])
    for seed in eval_seeds:
        optimizer.current_eval_seed = seed
        module.set_global_seed(seed)
        graph_instance = optimizer.clone_graph(graph_template)
        metrics = optimizer.evaluate_clustering_performance(graph_instance)
        ari = float(metrics.get("ari", 0.0))
        ami = float(metrics.get("ami", 0.0))
        combined = ari + ami
        improvement_pct = ((combined - baseline_sum) / baseline_sum * 100.0) if baseline_sum > 0 else combined * 100.0
        for metric_name, value in (
            ("ari", ari),
            ("ami", ami),
            ("combined_ari_ami", combined),
            ("improvement_pct_vs_kmeans", improvement_pct),
        ):
            rows.append(
                {
                    "graph_name": graph_name,
                    "task_group": "clustering",
                    "task_name": "cell_type",
                    "task_display_name": "Cell Type Clustering",
                    "model_type": "Leiden",
                    "metric_name": metric_name,
                    "seed": seed,
                    "value": float(value),
                }
            )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    return rows


def build_report_table(summary_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    def pick_row(
        graph_name: str,
        task_group: str,
        task_name: str,
        model_type: str,
        metric_name: str,
    ) -> pd.Series:
        match = summary_df[
            (summary_df["graph_name"] == graph_name)
            & (summary_df["task_group"] == task_group)
            & (summary_df["task_name"] == task_name)
            & (summary_df["model_type"] == model_type)
            & (summary_df["metric_name"] == metric_name)
        ]
        if match.empty:
            raise KeyError(
                f"Missing summary row for graph={graph_name}, task_group={task_group}, "
                f"task_name={task_name}, model_type={model_type}, metric_name={metric_name}"
            )
        return match.iloc[0]

    for graph_name in ("graph1", "graph3"):
        cls = pick_row(graph_name, "classification", "__task_average__", "GraphBest", "accuracy")
        zs = pick_row(graph_name, "zero_shot", "cell_type", "GraphBest", "ari")
        cl_ari = pick_row(graph_name, "clustering", "cell_type", "Leiden", "ari")
        cl_ami = pick_row(graph_name, "clustering", "cell_type", "Leiden", "ami")
        cl_imp = pick_row(graph_name, "clustering", "cell_type", "Leiden", "improvement_pct_vs_kmeans")
        rows.extend(
            [
                {
                    "graph_name": graph_name,
                    "task_group": "classification",
                    "selection": "GraphBest task-average accuracy",
                    "mean": float(cls["mean"]),
                    "ci95_low": float(cls["ci95_low"]),
                    "ci95_high": float(cls["ci95_high"]),
                    "n": int(cls["n"]),
                },
                {
                    "graph_name": graph_name,
                    "task_group": "zero_shot",
                    "selection": "GraphBest cell_type ARI",
                    "mean": float(zs["mean"]),
                    "ci95_low": float(zs["ci95_low"]),
                    "ci95_high": float(zs["ci95_high"]),
                    "n": int(zs["n"]),
                },
                {
                    "graph_name": graph_name,
                    "task_group": "clustering",
                    "selection": "Leiden ARI",
                    "mean": float(cl_ari["mean"]),
                    "ci95_low": float(cl_ari["ci95_low"]),
                    "ci95_high": float(cl_ari["ci95_high"]),
                    "n": int(cl_ari["n"]),
                },
                {
                    "graph_name": graph_name,
                    "task_group": "clustering",
                    "selection": "Leiden AMI",
                    "mean": float(cl_ami["mean"]),
                    "ci95_low": float(cl_ami["ci95_low"]),
                    "ci95_high": float(cl_ami["ci95_high"]),
                    "n": int(cl_ami["n"]),
                },
                {
                    "graph_name": graph_name,
                    "task_group": "clustering",
                    "selection": "Improvement % vs KMeans",
                    "mean": float(cl_imp["mean"]),
                    "ci95_low": float(cl_imp["ci95_low"]),
                    "ci95_high": float(cl_imp["ci95_high"]),
                    "n": int(cl_imp["n"]),
                },
            ]
        )
    return pd.DataFrame(rows)


def write_markdown_report(
    report_path: Path,
    summary_df: pd.DataFrame,
    overview_df: pd.DataFrame,
    params_payload: List[Dict[str, Any]],
    eval_seeds: Sequence[int],
) -> None:
    lines: List[str] = []
    lines.append("# DOGMA graph1/graph3 latest task repeats")
    lines.append("")
    lines.append(f"- Date: {pd.Timestamp.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}")
    lines.append(f"- Eval seeds: {list(eval_seeds)}")
    lines.append("- Source params: 2026-04-21 latest best task directories")
    lines.append("")
    lines.append("## Overview")
    lines.append("")
    lines.append("| Graph | Task | Selection | Mean | 95% CI | n |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: |")
    for row in overview_df.itertuples(index=False):
        lines.append(
            f"| {row.graph_name} | {row.task_group} | {row.selection} | "
            f"{row.mean:.4f} | [{row.ci95_low:.4f}, {row.ci95_high:.4f}] | {row.n} |"
        )
    lines.append("")
    lines.append("## Latest Param Directories")
    lines.append("")
    for payload in params_payload:
        lines.append(
            f"- `{payload['graph_name']} {payload['task_group']}`: "
            f"`{payload['best_dir']}`"
        )
        lines.append(f"  - params: `{json.dumps(payload['best_params'], ensure_ascii=False, sort_keys=True)}`")
    lines.append("")
    lines.append("## Detailed Metric Rows")
    lines.append("")
    detailed_df = summary_df[
        summary_df["metric_name"].isin(["accuracy", "ari", "ami", "improvement_pct_vs_kmeans"])
    ].copy()
    lines.append("| Graph | Task Group | Task | Model | Metric | Mean | 95% CI | n |")
    lines.append("| --- | --- | --- | --- | --- | ---: | ---: | ---: |")
    for row in detailed_df.itertuples(index=False):
        lines.append(
            f"| {row.graph_name} | {row.task_group} | {row.task_name} | {row.model_type} | {row.metric_name} | "
            f"{row.mean:.4f} | [{row.ci95_low:.4f}, {row.ci95_high:.4f}] | {row.n} |"
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    output_dir = DEFAULT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_seeds = get_eval_seeds(DEFAULT_NUM_SEEDS)

    graph1_module = load_graph1_optuna_module()
    graph3_module = load_graph3_optuna_module()
    modules = {
        "graph1": graph1_module,
        "graph3": graph3_module,
    }

    all_per_seed_rows: List[Dict[str, Any]] = []
    all_summary_rows: List[Dict[str, Any]] = []
    params_payload: List[Dict[str, Any]] = []

    for spec in TASK_RUN_SPECS:
        module = modules[spec.graph_name]
        task_output_dir = output_dir / spec.graph_name / spec.task_group
        task_output_dir.mkdir(parents=True, exist_ok=True)
        best_params_path = spec.best_dir / "best_params.json"
        best_graph_path = spec.best_dir / "best_cell_graph.pt"
        best_params = json.loads(best_params_path.read_text(encoding="utf-8"))
        graph_template = torch.load(best_graph_path, map_location="cpu", weights_only=False)
        if getattr(graph_template, "edge_index", None) is None:
            raise ValueError(f"{best_graph_path} missing edge_index")

        print("=" * 80)
        print(f"Running {spec.graph_name} {spec.task_group}")
        print(f"best_dir={spec.best_dir}")
        print(f"best_graph={best_graph_path}")
        print(f"best_params={json.dumps(best_params, ensure_ascii=False, sort_keys=True)}")
        print(f"eval_seeds={eval_seeds}")

        optimizer = make_optimizer(module=module, spec=spec, output_dir=task_output_dir)
        if spec.task_group == "classification":
            per_seed_rows = evaluate_classification(
                optimizer=optimizer,
                module=module,
                graph_template=graph_template,
                graph_name=spec.graph_name,
                eval_seeds=eval_seeds,
            )
        elif spec.task_group == "zero_shot":
            per_seed_rows = evaluate_zero_shot(
                optimizer=optimizer,
                module=module,
                graph_template=graph_template,
                graph_name=spec.graph_name,
                eval_seeds=eval_seeds,
            )
        elif spec.task_group == "clustering":
            per_seed_rows = evaluate_clustering(
                optimizer=optimizer,
                module=module,
                graph_template=graph_template,
                graph_name=spec.graph_name,
                eval_seeds=eval_seeds,
            )
        else:
            raise ValueError(f"Unsupported task group: {spec.task_group}")

        params_payload.append(
            {
                "graph_name": spec.graph_name,
                "task_group": spec.task_group,
                "best_dir": str(spec.best_dir),
                "best_params": best_params,
                "best_graph_path": str(best_graph_path),
                "eval_seeds": list(eval_seeds),
            }
        )
        all_per_seed_rows.extend(per_seed_rows)
        add_summary_rows(all_summary_rows, per_seed_rows)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    per_seed_df = pd.DataFrame(all_per_seed_rows)
    summary_df = pd.DataFrame(all_summary_rows)
    overview_df = build_report_table(summary_df)

    per_seed_csv = output_dir / "per_seed_metrics.csv"
    summary_csv = output_dir / "summary_metrics.csv"
    summary_json = output_dir / "summary_metrics.json"
    overview_csv = output_dir / "overview_metrics.csv"
    params_json = output_dir / "evaluated_task_params.json"
    report_md = output_dir / "report.md"

    per_seed_df.to_csv(per_seed_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    overview_df.to_csv(overview_csv, index=False)
    summary_json.write_text(summary_df.to_json(orient="records", force_ascii=False, indent=2), encoding="utf-8")
    params_json.write_text(json.dumps(params_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(
        report_path=report_md,
        summary_df=summary_df,
        overview_df=overview_df,
        params_payload=params_payload,
        eval_seeds=eval_seeds,
    )

    print("\nSaved outputs:")
    for path in (per_seed_csv, summary_csv, summary_json, overview_csv, params_json, report_md):
        print(f"  {path}")


if __name__ == "__main__":
    main()
