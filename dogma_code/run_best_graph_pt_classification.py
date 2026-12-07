#!/usr/bin/env python3
"""
Run repeated classification on DOGMA best graph .pt files and summarize error bars.

Default inputs match the classification directories listed in
DOGMA/current_best_task_params_20260420.md:
- graph1: optuna_classification_100trials_10ep_results
- graph2: optuna_classification_500trials_3stage_seed42_parallel_gpu1_20260416

Evaluation protocol:
- fixed split random_state=42
- repeated training seeds = 42..51 by default
- tasks: cell_type / tissue / development_stage / sex
- models: GCN / GAT by default; MLP remains available explicitly
- epochs=100, hidden_dim=128, num_layers=3, dropout=0.5, lr=0.01
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch_geometric.nn import GATConv, GCNConv

SCRIPT_PATH = Path(__file__).resolve()
DOGMA_CODE_DIR = SCRIPT_PATH.parent
if str(DOGMA_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(DOGMA_CODE_DIR))

from classification_ontology_edges import (
    build_split_safe_ontology_edge_index,
    load_ontology_graph_for_graph,
)
from fixed_optuna_protocol import load_fixed_optuna_protocol


FIXED_RANDOM_SEED = 42

DOGMA_ROOT = SCRIPT_PATH.parents[1]
DEFAULT_OUTPUT_DIR = DOGMA_ROOT / "best_graph_classification_errorbar_results" / "current_best_20260420"
DEFAULT_GRAPH_PTS = [
    DOGMA_ROOT / "graph1" / "optuna_classification_100trials_10ep_results" / "best_cell_graph.pt",
    DOGMA_ROOT / "graph2" / "optuna_classification_500trials_3stage_seed42_parallel_gpu1_20260416" / "best_cell_graph.pt",
]
TASK_SPECS = [
    ("cell_type_ontology_term_id", "cell_type", "Cell Type"),
    ("tissue_ontology_term_id", "tissue", "Tissue"),
    ("development_stage_ontology_term_id", "development_stage", "Development Stage"),
    ("sex_ontology_term_id", "sex", "Sex"),
]
TASK_NAME_TO_DISPLAY = {task_name: display_name for _field, task_name, display_name in TASK_SPECS}


class GCNClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int = 3, dropout: float = 0.5):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(input_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.batch_norms = nn.ModuleList(nn.BatchNorm1d(hidden_dim) for _ in range(num_layers))
        self.classifier = nn.Linear(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.batch_norms[-1](x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(x)


class GATClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 3,
        dropout: float = 0.5,
        heads: int = 4,
    ):
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by heads={heads}")
        self.convs = nn.ModuleList()
        self.convs.append(GATConv(input_dim, hidden_dim // heads, heads=heads, dropout=dropout))
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout))
        self.convs.append(GATConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout))
        self.batch_norms = nn.ModuleList(nn.BatchNorm1d(hidden_dim) for _ in range(num_layers))
        self.classifier = nn.Linear(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.batch_norms[-1](x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(x)


class MLPClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int = 3, dropout: float = 0.5):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(input_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
        self.layers.append(nn.Linear(hidden_dim, hidden_dim))
        self.batch_norms = nn.ModuleList(nn.BatchNorm1d(hidden_dim) for _ in range(num_layers))
        self.classifier = nn.Linear(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor | None = None) -> torch.Tensor:
        del edge_index
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.batch_norms[-1](x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(x)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Repeated classification for DOGMA best graph pt files")
    parser.add_argument("--graph-pts", nargs="+", type=Path, default=DEFAULT_GRAPH_PTS)
    parser.add_argument(
        "--fixed-artifacts",
        nargs="*",
        type=Path,
        default=[],
        help="Frozen artifact directories supplying exact 50/20/30 splits and ontology-label visibility.",
    )
    parser.add_argument("--model-types", nargs="+", choices=["GCN", "GAT", "MLP"], default=["GCN", "GAT"])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--val-size", type=float, default=0.3)
    parser.add_argument("--num-seeds", type=int, default=10)
    parser.add_argument("--gat-heads", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=0)
    return parser.parse_args()


def set_global_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_eval_seeds(num_seeds: int) -> List[int]:
    return [FIXED_RANDOM_SEED + idx for idx in range(num_seeds)]


def ensure_edge_index(graph_data) -> None:
    if getattr(graph_data, "edge_index", None) is None or graph_data.edge_index.numel() == 0:
        graph_data.edge_index = torch.empty((2, 0), dtype=torch.long)


def infer_graph_name(graph_pt: Path) -> str:
    for parent in graph_pt.parents:
        if parent.name in {"graph1", "graph2", "graph3"}:
            return parent.name
    return graph_pt.parents[1].name


def load_graph(graph_pt: Path):
    graph_data = torch.load(graph_pt, map_location="cpu", weights_only=False)
    ensure_edge_index(graph_data)
    if not hasattr(graph_data, "obs"):
        raise ValueError(f"{graph_pt} does not contain .obs metadata")
    return graph_data


def prepare_labels(obs: pd.DataFrame, field: str) -> Tuple[torch.Tensor, LabelEncoder]:
    if field not in obs.columns:
        raise KeyError(f"Missing label field: {field}")
    labels = obs[field].fillna("unknown").astype(str).to_numpy()
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(labels)
    return torch.tensor(encoded, dtype=torch.long), encoder


def create_train_val_test_split(labels: np.ndarray, test_size: float, val_size: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(len(labels))
    unique_labels, counts = np.unique(labels, return_counts=True)
    use_stratify = counts.min() >= 2 and len(unique_labels) >= 2

    try:
        train_idx, temp_idx = train_test_split(
            indices,
            test_size=test_size + val_size,
            stratify=labels if use_stratify else None,
            random_state=FIXED_RANDOM_SEED,
        )
        temp_labels = labels[temp_idx] if use_stratify else None
        if use_stratify and np.unique(temp_labels).size < 2:
            temp_labels = None
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=test_size / (test_size + val_size),
            stratify=temp_labels,
            random_state=FIXED_RANDOM_SEED,
        )
        return train_idx, val_idx, test_idx
    except ValueError:
        train_idx, temp_idx = train_test_split(
            indices,
            test_size=test_size + val_size,
            random_state=FIXED_RANDOM_SEED,
        )
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=test_size / (test_size + val_size),
            random_state=FIXED_RANDOM_SEED,
        )
        return train_idx, val_idx, test_idx


def build_model(
    model_type: str,
    input_dim: int,
    output_dim: int,
    hidden_dim: int,
    num_layers: int,
    dropout: float,
    gat_heads: int,
) -> nn.Module:
    if model_type == "GCN":
        return GCNClassifier(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
    if model_type == "GAT":
        return GATClassifier(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_layers=num_layers,
            dropout=dropout,
            heads=gat_heads,
        )
    if model_type == "MLP":
        return MLPClassifier(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
    raise ValueError(f"Unsupported model_type: {model_type}")


def train_model(
    model: nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    labels: torch.Tensor,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    device: torch.device,
    epochs: int,
    lr: float,
    log_every: int = 0,
) -> nn.Module:
    x = x.to(device)
    edge_index = edge_index.to(device)
    labels = labels.to(device)
    train_idx_t = torch.as_tensor(train_idx, dtype=torch.long, device=device)
    val_idx_t = torch.as_tensor(val_idx, dtype=torch.long, device=device)
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(x, edge_index)
        loss = criterion(logits[train_idx_t], labels[train_idx_t])
        loss.backward()
        optimizer.step()

        if log_every > 0 and (epoch % log_every == 0 or epoch == epochs - 1):
            model.eval()
            with torch.no_grad():
                val_pred = model(x, edge_index)[val_idx_t].argmax(dim=1)
                val_acc = accuracy_score(labels[val_idx_t].cpu().numpy(), val_pred.cpu().numpy())
            print(f"      epoch={epoch:03d} loss={loss.item():.4f} val_acc={val_acc:.4f}")

    return model


def evaluate_model(
    model: nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    labels: torch.Tensor,
    test_idx: np.ndarray,
    encoder: LabelEncoder,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    x = x.to(device)
    edge_index = edge_index.to(device)
    labels = labels.to(device)
    test_idx_t = torch.as_tensor(test_idx, dtype=torch.long, device=device)

    with torch.no_grad():
        logits = model(x, edge_index)
        pred = logits[test_idx_t].argmax(dim=1)

    y_true = labels[test_idx_t].cpu().numpy()
    y_pred = pred.cpu().numpy()
    unique_eval_labels = np.unique(np.concatenate([y_true, y_pred]))
    target_names = [str(encoder.inverse_transform([label])[0]) for label in unique_eval_labels]
    report = classification_report(
        y_true,
        y_pred,
        labels=unique_eval_labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
    }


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
        "n": int(arr.size),
    }


def plot_metric_error_bars(summary_df: pd.DataFrame, metric: str, output_path: Path, model_order: Sequence[str]) -> None:
    metric_df = summary_df[summary_df["metric"] == metric].copy()
    if metric_df.empty:
        return

    graph_order = list(dict.fromkeys(metric_df["graph_name"].tolist()))
    task_order = [task_name for _field, task_name, _display in TASK_SPECS]
    num_graphs = len(graph_order)
    fig, axes = plt.subplots(1, num_graphs, figsize=(7 * num_graphs, 6), squeeze=False)
    width = 0.24 if len(model_order) >= 3 else 0.32

    for ax, graph_name in zip(axes[0], graph_order):
        graph_df = metric_df[metric_df["graph_name"] == graph_name].copy()
        x = np.arange(len(task_order))
        for idx, model_type in enumerate(model_order):
            model_df = graph_df[graph_df["model_type"] == model_type].set_index("task_name")
            means = [float(model_df.loc[task_name, "mean"]) for task_name in task_order]
            stds = [float(model_df.loc[task_name, "std"]) for task_name in task_order]
            offset = (idx - (len(model_order) - 1) / 2.0) * width
            bars = ax.bar(x + offset, means, width=width, yerr=stds, capsize=4, label=model_type, alpha=0.85)
            for bar, value in zip(bars, means):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    value + 0.01,
                    f"{value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        ax.set_title(graph_name)
        ax.set_xticks(x)
        ax.set_xticklabels([TASK_NAME_TO_DISPLAY[task_name] for task_name in task_order], rotation=20)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.legend()

    fig.suptitle(f"DOGMA Best Graph {metric.replace('_', ' ').title()} With Error Bars", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def compute_gain_vs_mlp(summary_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    accuracy_df = summary_df[summary_df["metric"] == "accuracy"].copy()
    rows: List[Dict[str, object]] = []
    for (graph_name, source_dir, graph_pt, task_name, task_display_name), group in accuracy_df.groupby(
        ["graph_name", "source_dir", "graph_pt", "task_name", "task_display_name"]
    ):
        model_to_mean = {row.model_type: float(row.mean) for row in group.itertuples()}
        if "MLP" not in model_to_mean:
            continue
        mlp_mean = model_to_mean["MLP"]
        for model_type in ("GCN", "GAT"):
            if model_type not in model_to_mean:
                continue
            rows.append(
                {
                    "graph_name": graph_name,
                    "source_dir": source_dir,
                    "graph_pt": graph_pt,
                    "task_name": task_name,
                    "task_display_name": task_display_name,
                    "model_type": model_type,
                    "graph_mean_accuracy": model_to_mean[model_type],
                    "mlp_mean_accuracy": mlp_mean,
                    "gain_vs_mlp": model_to_mean[model_type] - mlp_mean,
                }
            )

    gain_df = pd.DataFrame(rows)
    score_rows: List[Dict[str, object]] = []
    if not gain_df.empty:
        for (graph_name, source_dir, graph_pt), group in gain_df.groupby(["graph_name", "source_dir", "graph_pt"]):
            score_rows.append(
                {
                    "graph_name": graph_name,
                    "source_dir": source_dir,
                    "graph_pt": graph_pt,
                    "dogma_like_mean_score": float(group["gain_vs_mlp"].mean()),
                    "n_task_model_pairs": int(len(group)),
                }
            )
    return gain_df, pd.DataFrame(score_rows)


def save_outputs(
    output_dir: Path,
    per_seed_rows: List[Dict[str, object]],
    summary_rows: List[Dict[str, object]],
    model_order: Sequence[str],
) -> None:
    per_seed_df = pd.DataFrame(per_seed_rows)
    summary_df = pd.DataFrame(summary_rows)
    per_seed_csv = output_dir / "per_seed_metrics.csv"
    summary_csv = output_dir / "summary_metrics.csv"
    summary_json = output_dir / "summary_metrics.json"
    overall_csv = output_dir / "overall_task_averages.csv"
    gain_csv = output_dir / "gain_vs_mlp_accuracy.csv"
    score_csv = output_dir / "dogma_like_mean_score.csv"

    per_seed_df.to_csv(per_seed_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(summary_rows, handle, ensure_ascii=False, indent=2)

    overall_rows = []
    for (graph_name, source_dir, model_type, metric), group in summary_df.groupby(
        ["graph_name", "source_dir", "model_type", "metric"]
    ):
        overall_rows.append(
            {
                "graph_name": graph_name,
                "source_dir": source_dir,
                "model_type": model_type,
                "metric": metric,
                "mean_of_task_means": float(group["mean"].mean()),
                "mean_of_task_stds": float(group["std"].mean()),
            }
        )
    pd.DataFrame(overall_rows).to_csv(overall_csv, index=False)

    gain_df, score_df = compute_gain_vs_mlp(summary_df)
    gain_df.to_csv(gain_csv, index=False)
    score_df.to_csv(score_csv, index=False)

    plot_metric_error_bars(summary_df, "accuracy", output_dir / "accuracy_error_bars.png", model_order=model_order)
    plot_metric_error_bars(summary_df, "macro_f1", output_dir / "macro_f1_error_bars.png", model_order=model_order)

    print("\nSaved outputs:")
    for path in [
        per_seed_csv,
        summary_csv,
        summary_json,
        overall_csv,
        gain_csv,
        score_csv,
        output_dir / "accuracy_error_bars.png",
        output_dir / "macro_f1_error_bars.png",
    ]:
        print(f"  {path}")


def run_repeated_classification(
    graph_pt: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    graph_data = load_graph(graph_pt)
    x = graph_data.x.float().cpu()
    edge_index = graph_data.edge_index.cpu()
    obs = graph_data.obs.copy()
    graph_name = infer_graph_name(graph_pt)
    source_dir = graph_pt.parent.name
    eval_seeds = get_eval_seeds(args.num_seeds)
    ontology_graph = load_ontology_graph_for_graph(graph_data, graph_pt)
    fixed_artifact = getattr(args, "fixed_artifact_map", {}).get(graph_name)
    fixed_protocol = (
        load_fixed_optuna_protocol(obs, fixed_artifact)
        if fixed_artifact is not None
        else None
    )

    print(f"\n=== {graph_name} ===")
    print(f"graph_pt={graph_pt}")
    print(f"source_dir={source_dir}")
    print(
        f"num_nodes={graph_data.num_nodes} feature_dim={graph_data.x.shape[1]} "
        f"num_edges={edge_index.shape[1]} seeds={eval_seeds}"
    )

    per_seed_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []

    for field, task_name, task_display_name in TASK_SPECS:
        labels, encoder = prepare_labels(obs, field)
        if fixed_protocol is not None:
            train_idx = fixed_protocol.train_indices.copy()
            val_idx = fixed_protocol.validation_indices.copy()
            test_idx = fixed_protocol.test_indices.copy()
            ontology_reference_idx = fixed_protocol.ontology_reference_indices
        else:
            train_idx, val_idx, test_idx = create_train_val_test_split(
                labels.numpy(),
                test_size=args.test_size,
                val_size=args.val_size,
            )
            ontology_reference_idx = train_idx
        task_edge_index, ontology_guard_stats = build_split_safe_ontology_edge_index(
            graph_data,
            ontology_reference_idx,
            ontology_graph,
        )
        print(
            f"  task={task_name} field={field} classes={len(encoder.classes_)} "
            f"split(train/val/test)={len(train_idx)}/{len(val_idx)}/{len(test_idx)}"
        )
        print(
            "    split-safe ontology edges: "
            f"removed_directed={ontology_guard_stats['removed_directed_edges']} "
            f"rebuilt_undirected={ontology_guard_stats['ontology_undirected_edges']} "
            f"final_directed_edges={task_edge_index.shape[1]}"
        )

        for model_type in args.model_types:
            metric_lists: Dict[str, List[float]] = {"accuracy": [], "macro_f1": [], "weighted_f1": []}
            print(f"    model={model_type}")
            for seed in eval_seeds:
                set_global_seed(seed)
                model = build_model(
                    model_type=model_type,
                    input_dim=x.shape[1],
                    output_dim=len(encoder.classes_),
                    hidden_dim=args.hidden_dim,
                    num_layers=args.num_layers,
                    dropout=args.dropout,
                    gat_heads=args.gat_heads,
                )
                model = train_model(
                    model=model,
                    x=x,
                    edge_index=task_edge_index,
                    labels=labels,
                    train_idx=train_idx,
                    val_idx=val_idx,
                    device=device,
                    epochs=args.epochs,
                    lr=args.lr,
                    log_every=args.log_every,
                )
                metrics = evaluate_model(
                    model=model,
                    x=x,
                    edge_index=task_edge_index,
                    labels=labels,
                    test_idx=test_idx,
                    encoder=encoder,
                    device=device,
                )
                for metric_name, value in metrics.items():
                    metric_lists[metric_name].append(value)
                per_seed_rows.append(
                    {
                        "graph_name": graph_name,
                        "source_dir": source_dir,
                        "graph_pt": str(graph_pt),
                        "task_name": task_name,
                        "task_display_name": task_display_name,
                        "label_field": field,
                        "model_type": model_type,
                        "seed": seed,
                        **metrics,
                    }
                )
                print(
                    f"      seed={seed} accuracy={metrics['accuracy']:.4f} "
                    f"macro_f1={metrics['macro_f1']:.4f} weighted_f1={metrics['weighted_f1']:.4f}"
                )

            for metric_name, values in metric_lists.items():
                stats = summarize_metric(values)
                summary_rows.append(
                    {
                        "graph_name": graph_name,
                        "source_dir": source_dir,
                        "graph_pt": str(graph_pt),
                        "task_name": task_name,
                        "task_display_name": task_display_name,
                        "label_field": field,
                        "model_type": model_type,
                        "metric": metric_name,
                        **stats,
                    }
                )
                print(
                    f"      summary {metric_name}: mean={stats['mean']:.4f} std={stats['std']:.4f} "
                    f"sem={stats['sem']:.4f} ci95=+-{stats['ci95_half_width']:.4f}"
                )

    return per_seed_rows, summary_rows


def main() -> None:
    args = parse_args()
    args.fixed_artifact_map = {}
    for artifact_dir in args.fixed_artifacts:
        manifest_path = artifact_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing fixed artifact manifest: {manifest_path}")
        with manifest_path.open("r", encoding="utf-8") as handle:
            benchmark = str(json.load(handle)["benchmark"])
        if benchmark in args.fixed_artifact_map:
            raise ValueError(f"Duplicate fixed artifact for {benchmark}")
        args.fixed_artifact_map[benchmark] = artifact_dir
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    all_per_seed_rows: List[Dict[str, object]] = []
    all_summary_rows: List[Dict[str, object]] = []

    for graph_pt in args.graph_pts:
        per_seed_rows, summary_rows = run_repeated_classification(graph_pt=graph_pt, args=args, device=device)
        all_per_seed_rows.extend(per_seed_rows)
        all_summary_rows.extend(summary_rows)
        save_outputs(
            output_dir=args.output_dir,
            per_seed_rows=all_per_seed_rows,
            summary_rows=all_summary_rows,
            model_order=args.model_types,
        )


if __name__ == "__main__":
    main()
