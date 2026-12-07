#!/usr/bin/env python3
"""Select a high-precision DOGMA residual for Graph3 cell annotation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from dogma.data.schema import SplitDefinition
from dogma.downstream.evaluation import _fit_supervised
from dogma.freeze.artifact import FrozenTransportGraph
from run_data_only_cell_graphmix_optuna import scaled_union
from run_multiview_architecture_screen import inner_split
from run_pca100_data_only_locked_test import data_only_features, fixed_split
from graph_topology_utils import graph_inputs, neighbor_frame, topology_features


PRESETS: dict[str, dict[str, tuple[str, float]]] = {
    "high_precision": {
        "ontology_admissible": ("transition_prob_mean", 0.0),
        "static_similarity": ("support_logit", 0.90),
        "cross_species_homology_bridge": ("existence_prob", 0.90),
        "cross_species_homology_core": ("existence_prob", 0.50),
    },
    "strict": {
        "ontology_admissible": ("transition_prob_mean", 0.50),
        "static_similarity": ("support_logit", 0.95),
        "cross_species_homology_bridge": ("existence_prob", 0.95),
        "cross_species_homology_core": ("existence_prob", 0.75),
    },
    "posterior_top": {
        "ontology_admissible": ("transition_prob_mean", 0.50),
        "static_similarity": ("support_logit", 0.90),
        "cross_species_homology_bridge": ("transition_prob_mean", 0.95),
        "cross_species_homology_core": ("transition_prob_mean", 0.50),
    },
    "evolutionary": {
        "ontology_admissible": ("transition_prob_mean", 0.0),
        "static_similarity": ("support_logit", 0.90),
        "cross_species_homology_bridge": ("evolutionary_compatibility", 0.75),
        "cross_species_homology_core": ("evolutionary_compatibility", 0.50),
    },
    "no_bridge": {
        "ontology_admissible": ("transition_prob_mean", 0.0),
        "static_similarity": ("support_logit", 0.75),
        "cross_species_homology_core": ("existence_prob", 0.50),
    },
    "static_only": {
        "static_similarity": ("support_logit", 0.90),
    },
    "cross_high_precision": {
        "cross_species_homology_bridge": ("existence_prob", 0.90),
        "cross_species_homology_core": ("existence_prob", 0.50),
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--screen-seeds", nargs="+", type=int, default=list(range(42, 52)))
    parser.add_argument("--test-seeds", nargs="+", type=int, default=list(range(42, 52)))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--fixed-topology", default=None)
    parser.add_argument("--fixed-head-summary", type=Path, default=None)
    parser.add_argument("--topology-prefixes", nargs="+", default=None)
    parser.add_argument(
        "--model-types",
        nargs="+",
        choices=["gcn", "gatv2", "appnp", "gcnii", "sage"],
        default=["gcn", "gatv2", "appnp", "gcnii", "sage"],
    )
    parser.add_argument(
        "--residual-scales",
        nargs="+",
        type=float,
        default=[0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
    )
    return parser.parse_args()


def summarize(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=float)
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return {
        "mean": float(array.mean()),
        "std": std,
        "ci95": float(1.96 * std / math.sqrt(len(array))),
        "n": int(len(array)),
    }


def filtered_frame(
    artifact: FrozenTransportGraph,
    preset: dict[str, tuple[str, float]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = artifact.edges.loc[
        artifact.edges["is_message_passing_edge"].astype(bool)
    ].copy()
    split = artifact.nodes["paper_split"].astype(str).to_numpy()
    src = frame["src"].to_numpy(dtype=np.int64)
    dst = frame["dst"].to_numpy(dtype=np.int64)
    reference_pair = (split[src] == "train") & (split[dst] == "train")
    parts = []
    audit = {}
    for relation, (metric, quantile) in preset.items():
        relation_mask = frame["relation_type"].astype(str).eq(relation).to_numpy()
        reference_values = frame.loc[relation_mask & reference_pair, metric].dropna().to_numpy(dtype=float)
        if len(reference_values) == 0:
            continue
        threshold = float(np.quantile(reference_values, float(quantile)))
        keep = relation_mask & frame[metric].notna().to_numpy() & frame[metric].ge(threshold).to_numpy()
        selected = frame.loc[keep].copy()
        parts.append(selected)
        audit[relation] = {
            "metric": metric,
            "reference_quantile": float(quantile),
            "threshold": threshold,
            "reference_edges": int(len(reference_values)),
            "selected_edges": int(len(selected)),
        }
    if not parts:
        raise ValueError("Filter preset selected no relations")
    return pd.concat(parts, ignore_index=True), audit


def main() -> None:
    args = parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    if artifact.manifest["node_features"]["feature_space"] != "pca100_go200":
        raise ValueError("Expected pca100_go200")
    labels = artifact.nodes["cell_type"].astype(str).to_numpy()
    split_values = artifact.nodes["paper_split"].astype(str).to_numpy()
    paper_train = np.flatnonzero(split_values == "train").astype(np.int64)
    paper_validation = np.flatnonzero(split_values == "validation").astype(np.int64)
    arrays, _, _ = data_only_features(artifact, paper_train)
    tensors = {
        name: torch.as_tensor(value, dtype=torch.float32, device=device)
        for name, value in arrays.items()
    }
    local_frame = neighbor_frame(artifact, topology_features(artifact), "knn", 15)
    local = graph_inputs(local_frame, len(artifact.nodes), device, "pca100_knn_k15")
    filtered_graphs = {}
    filter_audit = {}
    for name, preset in PRESETS.items():
        frame, audit = filtered_frame(artifact, preset)
        filtered_graphs[name] = graph_inputs(frame, len(artifact.nodes), device, name)
        filter_audit[name] = {
            "directed_edges": int(len(frame)),
            "relations": audit,
        }
    edge_frame = artifact.edges.loc[
        artifact.edges["is_message_passing_edge"].astype(bool)
    ].copy()
    tissues = artifact.nodes["tissue"].astype(str).to_numpy()
    domains = artifact.nodes["domain"].astype(str).to_numpy()
    src = edge_frame["src"].to_numpy(dtype=np.int64)
    dst = edge_frame["dst"].to_numpy(dtype=np.int64)
    cross = edge_frame["relation_type"].astype(str).str.startswith("cross_").to_numpy()
    same_tissue = tissues[src] == tissues[dst]
    valid_tissue = ~np.isin(tissues[src], ("", "nan", "unknown", "None"))
    tissue_matched = cross & same_tissue & valid_tissue
    tissue_variants = {
        "same_tissue_cross_all": tissue_matched,
        "same_tissue_cross_core": tissue_matched
        & edge_frame["relation_type"].astype(str).str.endswith("_core").to_numpy(),
        "same_tissue_cross_bridge": tissue_matched
        & edge_frame["relation_type"].astype(str).str.endswith("_bridge").to_numpy(),
    }
    for name, mask in tissue_variants.items():
        selected = edge_frame.loc[mask].copy()
        if selected.empty:
            continue
        filtered_graphs[name] = graph_inputs(selected, len(artifact.nodes), device, name)
        pairs = sorted(
            {
                "|".join(sorted((domains[int(left)], domains[int(right)])))
                for left, right in selected[["src", "dst"]].itertuples(index=False)
            }
        )
        filter_audit[name] = {
            "directed_edges": int(len(selected)),
            "routing_field": "tissue",
            "domain_pairs": pairs,
            "relation_counts": selected["relation_type"].astype(str).value_counts().to_dict(),
        }

    graph_candidates: dict[str, Any] = {"knn_only": local}
    graph_params: dict[str, dict[str, Any]] = {
        "knn_only": {"preset": None, "residual_scale": 0.0}
    }
    for preset_name, dogma_graph in filtered_graphs.items():
        for scale in args.residual_scales:
            name = f"{preset_name}_scale_{float(scale):g}"
            graph_candidates[name] = scaled_union(
                local,
                dogma_graph,
                1.0,
                float(scale),
                name,
            )
            graph_params[name] = {
                "preset": preset_name,
                "residual_scale": float(scale),
            }
    if args.topology_prefixes is not None:
        prefixes = tuple(map(str, args.topology_prefixes))
        keep_names = {
            name
            for name in graph_candidates
            if name == "knn_only" or name.startswith(prefixes)
        }
        graph_candidates = {
            name: graph for name, graph in graph_candidates.items() if name in keep_names
        }
        graph_params = {
            name: params for name, params in graph_params.items() if name in keep_names
        }

    def screen_split(seed: int) -> SplitDefinition:
        inner = inner_split(labels, paper_train, int(seed))
        return SplitDefinition(
            seed=int(seed),
            train_indices=inner.train_indices,
            validation_indices=inner.validation_indices,
            test_indices=paper_validation,
            protocol="nested_paper_train_to_outer_validation",
        )

    def fit(
        graph,
        feature_name: str,
        loss_name: str,
        learning_rate: float,
        split: SplitDefinition,
        seed: int,
        model_type: str = "gcn",
    ) -> dict[str, Any]:
        return _fit_supervised(
            tensors[feature_name],
            graph,
            labels,
            split,
            int(seed),
            int(args.epochs),
            model_type=model_type,
            loss_name=loss_name,
            selection_metric="accuracy",
            learning_rate=float(learning_rate),
        )

    topology_rows = []
    if args.fixed_topology is None:
        for graph_name, graph in graph_candidates.items():
            for seed in args.screen_seeds:
                result = fit(
                    graph,
                    "pca_go_global",
                    "cross_entropy",
                    0.01,
                    screen_split(int(seed)),
                    int(seed),
                )
                topology_rows.append(
                    {
                        "graph": graph_name,
                        "seed": int(seed),
                        "accuracy": float(result["accuracy"]),
                        **graph_params[graph_name],
                    }
                )
            print(f"screened {graph_name}", flush=True)
        topology_frame = pd.DataFrame(topology_rows)
        topology_summary = (
            topology_frame.groupby("graph", as_index=False)
            .accuracy.agg(["mean", "std"])
            .reset_index()
        )
        topology_summary["objective"] = topology_summary["mean"] - 0.5 * topology_summary["std"]
        best_graph_name = str(
            topology_summary.sort_values(
                ["objective", "mean", "graph"], ascending=[False, False, True]
            ).iloc[0]["graph"]
        )
    else:
        if args.fixed_topology not in graph_candidates:
            raise ValueError(f"Unknown fixed topology: {args.fixed_topology}")
        best_graph_name = str(args.fixed_topology)
        topology_frame = pd.DataFrame(
            [{"graph": best_graph_name, **graph_params[best_graph_name]}]
        )
        topology_summary = topology_frame.copy()
    best_graph = graph_candidates[best_graph_name]
    print(f"selected topology: {best_graph_name}", flush=True)

    if args.fixed_head_summary is None:
        head_options = [
            (model_type, feature, loss, learning_rate)
            for model_type in args.model_types
            for feature in ("pca_go_global", "pca_go")
            for loss in ("cross_entropy", "label_smoothing")
            for learning_rate in (0.008, 0.01, 0.015)
        ]
        head_rows = []
        for model_type, feature, loss, learning_rate in head_options:
            for seed in args.screen_seeds:
                result = fit(
                    best_graph,
                    feature,
                    loss,
                    learning_rate,
                    screen_split(int(seed)),
                    int(seed),
                    model_type,
                )
                head_rows.append(
                    {
                        "model_type": model_type,
                        "features": feature,
                        "loss_name": loss,
                        "learning_rate": learning_rate,
                        "seed": int(seed),
                        "accuracy": float(result["accuracy"]),
                    }
                )
        head_frame = pd.DataFrame(head_rows)
        grouped_heads = (
            head_frame.groupby(["model_type", "features", "loss_name", "learning_rate"], as_index=False)
            .accuracy.agg(["mean", "std"])
            .reset_index()
        )
        grouped_heads["objective"] = grouped_heads["mean"] - 0.5 * grouped_heads["std"]
        selected_head = grouped_heads.sort_values(
            ["objective", "mean", "model_type", "features", "loss_name", "learning_rate"],
            ascending=[False, False, True, True, True, True],
        ).iloc[0]
        selected_model = str(selected_head["model_type"])
        selected_features = str(selected_head["features"])
        selected_loss = str(selected_head["loss_name"])
        selected_lr = float(selected_head["learning_rate"])
        selected_validation_mean = float(selected_head["mean"])
        selected_validation_std = float(selected_head["std"])
    else:
        fixed_summary = json.loads(args.fixed_head_summary.read_text(encoding="utf-8"))
        fixed_head = fixed_summary["selected_head"]
        selected_model = str(fixed_head["model_type"])
        selected_features = str(fixed_head["features"])
        selected_loss = str(fixed_head["loss_name"])
        selected_lr = float(fixed_head["learning_rate"])
        selected_validation_mean = float(fixed_head["validation_mean"])
        selected_validation_std = float(fixed_head["validation_std"])
        head_frame = pd.DataFrame([fixed_head])
        grouped_heads = head_frame.copy()
    print(
        f"selected head: {selected_model} {selected_features} {selected_loss} lr={selected_lr}",
        flush=True,
    )

    test_rows = []
    for seed in args.test_seeds:
        locked = fixed_split(artifact.nodes, int(seed))
        for method, graph, feature, loss, learning_rate, model_type in (
            ("knn_gcn", local, "pca_go_global", "cross_entropy", 0.01, "gcn"),
            (
                "knn_matched_head",
                local,
                selected_features,
                selected_loss,
                selected_lr,
                selected_model,
            ),
            (
                "filtered_dogma",
                best_graph,
                selected_features,
                selected_loss,
                selected_lr,
                selected_model,
            ),
        ):
            result = fit(graph, feature, loss, learning_rate, locked, int(seed), model_type)
            test_rows.append(
                {
                    "seed": int(seed),
                    "method": method,
                    "accuracy": float(result["accuracy"]),
                    "macro_f1": float(result["macro_f1"]),
                }
            )
        print(f"test seed={seed} complete", flush=True)
    test_frame = pd.DataFrame(test_rows)
    pivot = test_frame.pivot(index="seed", columns="method", values="accuracy")
    deltas = (pivot["filtered_dogma"] - pivot["knn_matched_head"]).to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    bootstrap = rng.choice(deltas, size=(100000, len(deltas)), replace=True).mean(axis=1)
    summary = {
        "benchmark": artifact.manifest["benchmark"],
        "node_feature_space": "pca100_go200",
        "foundation_embeddings_loaded": False,
        "selection_split": "validation",
        "evaluation_split": "test",
        "test_labels_used_for_selection": False,
        "post_hoc_exploratory": True,
        "selected_topology": {
            "name": best_graph_name,
            **graph_params[best_graph_name],
        },
        "selected_head": {
            "model_type": selected_model,
            "features": selected_features,
            "loss_name": selected_loss,
            "learning_rate": selected_lr,
            "validation_mean": selected_validation_mean,
            "validation_std": selected_validation_std,
        },
        "knn_gcn": summarize(pivot["knn_gcn"].tolist()),
        "knn_matched_head": summarize(pivot["knn_matched_head"].tolist()),
        "filtered_dogma": summarize(pivot["filtered_dogma"].tolist()),
        "paired_delta": {
            **summarize(deltas.tolist()),
            "bootstrap_ci95": [
                float(np.quantile(bootstrap, 0.025)),
                float(np.quantile(bootstrap, 0.975)),
            ],
            "wins": int(np.sum(deltas > 0)),
            "ties": int(np.sum(deltas == 0)),
            "losses": int(np.sum(deltas < 0)),
        },
        "filter_audit": filter_audit,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    topology_frame.to_csv(args.output_dir / "validation_topology_trials.csv", index=False)
    topology_summary.to_csv(args.output_dir / "validation_topology_summary.csv", index=False)
    head_frame.to_csv(args.output_dir / "validation_head_trials.csv", index=False)
    grouped_heads.to_csv(args.output_dir / "validation_head_summary.csv", index=False)
    test_frame.to_csv(args.output_dir / "test_metrics.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
