#!/usr/bin/env python3
"""Bootstrap uncertainty for the deterministic main-table DOGMA zero-shot scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from dogma.freeze.artifact import FrozenTransportGraph
from run_data_only_zero_shot_search import weighted_views
from run_deterministic_zero_shot_screen import class_scores, dogma_adjacencies
from run_pca100_data_only_locked_test import (
    domain_reference_neighbors,
    local_adjacency,
)


GRAPHS = ("graph1", "graph2", "graph3")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/main_table_zero_shot_errorbars_20260728"),
    )
    parser.add_argument("--n-bootstrap", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260728)
    return parser.parse_args()


def predict_zero_shot(
    artifact: FrozenTransportGraph, params: dict[str, Any]
) -> pd.DataFrame:
    nodes = artifact.nodes
    labels = nodes["cell_type"].astype(str).to_numpy()
    domains = nodes["domain"].astype(str).to_numpy()
    split_values = nodes["paper_split"].astype(str).to_numpy()
    paper_train = np.flatnonzero(split_values == "train").astype(np.int64)
    paper_test = np.flatnonzero(split_values == "test").astype(np.int64)
    seen_classes = tuple(artifact.manifest["seen_classes"])
    unseen_classes = tuple(artifact.manifest["unseen_classes"])
    seen = np.intersect1d(
        np.flatnonzero(np.isin(labels, seen_classes)), paper_train, assume_unique=True
    )
    class_lookup = {label: index for index, label in enumerate(seen_classes)}
    seen_class_ids = np.asarray([class_lookup[labels[index]] for index in seen])

    values = np.stack(nodes["latent_mean"].map(np.asarray)).astype(np.float32)
    slices = artifact.manifest["node_features"]["feature_slices"]
    pca_start, pca_stop = map(int, slices["pca"])
    go_start, go_stop = map(int, slices["go"])
    views = weighted_views(
        values[:, pca_start:pca_stop],
        values[:, go_start:go_stop],
        domains,
        seen,
    )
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
    adjacency = dogma_adjacencies(
        artifact, float(params["bridge_scale"])
    )[str(params["dogma_mode"])]
    local_mix = float(params["local_mix"])
    if local_mix > 0.0:
        local = local_adjacency(
            views[str(params["local_view"])],
            domains,
            int(params["local_k"]),
            float(params["local_temperature"]),
            bool(params["local_symmetric"]),
        )
        adjacency = (1.0 - local_mix) * adjacency + local_mix * local

    clamped = np.zeros((len(seen), len(seen_classes)), dtype=np.float32)
    clamped[np.arange(len(seen)), seen_class_ids] = 1.0
    scores = initial.copy()
    for _ in range(int(params["steps"])):
        scores = (1.0 - float(params["alpha"])) * initial + float(
            params["alpha"]
        ) * (adjacency @ scores)
        if bool(params["clamp_seen"]):
            scores[seen] = clamped

    unseen_test = np.intersect1d(
        np.flatnonzero(np.isin(labels, unseen_classes)),
        paper_test,
        assume_unique=True,
    )
    return pd.DataFrame(
        {
            "node_index": unseen_test,
            "domain": domains[unseen_test],
            "donor": nodes.iloc[unseen_test]["donor"].astype(str).to_numpy(),
            "truth": labels[unseen_test],
            "prediction": scores[unseen_test].argmax(axis=1),
        }
    )


def bootstrap_ari(
    truth: np.ndarray,
    prediction: np.ndarray,
    strata: np.ndarray | None,
    *,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n_cells = len(truth)
    if strata is None:
        stratum_indices = [np.arange(n_cells, dtype=np.int64)]
    else:
        stratum_indices = [
            np.flatnonzero(strata == stratum)
            for stratum in sorted(np.unique(strata).tolist())
        ]
    values = np.empty(n_bootstrap, dtype=np.float64)
    for bootstrap_index in range(n_bootstrap):
        sampled = np.concatenate(
            [
                rng.choice(indices, size=len(indices), replace=True)
                for indices in stratum_indices
            ]
        )
        values[bootstrap_index] = adjusted_rand_score(
            truth[sampled], prediction[sampled]
        )
    return values


def summarize_bootstrap(
    graph: str,
    scheme: str,
    point: float,
    values: np.ndarray,
    n_cells: int,
    n_classes: int,
    n_bootstrap: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    lower, upper = np.quantile(values, [0.025, 0.975])
    standard_error = float(values.std(ddof=1))
    return {
        "graph": graph,
        "metric": "zero_shot_test_ari",
        "scheme": scheme,
        "point_estimate": point,
        "bootstrap_mean": float(values.mean()),
        "bootstrap_standard_error": standard_error,
        "normal_ci95_half_width": float(1.96 * standard_error),
        "percentile_ci95_lower": float(lower),
        "percentile_ci95_upper": float(upper),
        "percentile_ci95_half_width": float((upper - lower) / 2.0),
        "n_test_cells": n_cells,
        "n_unseen_classes_present": n_classes,
        "n_bootstrap": n_bootstrap,
        "bootstrap_seed": bootstrap_seed,
    }


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    output_dir = (root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}

    for graph_index, graph in enumerate(GRAPHS):
        artifact_dir = (
            root
            / "runs"
            / "pca100_go200_dogma_20260726"
            / graph
            / "frozen_transport_graph"
        )
        zero_summary = (
            root
            / "runs"
            / "pca100_data_only_zero_search_20260726"
            / graph
            / "summary.json"
        )
        locked_metrics = (
            root
            / "runs"
            / "pca100_data_only_locked_test_20260726"
            / graph
            / "zero_shot_test.csv"
        )
        artifact = FrozenTransportGraph.load(artifact_dir, verify_hashes=False)
        params = json.loads(zero_summary.read_text(encoding="utf-8"))["best_params"]
        predictions = predict_zero_shot(artifact, params)
        point = float(
            adjusted_rand_score(predictions["truth"], predictions["prediction"])
        )
        locked = pd.read_csv(locked_metrics)
        expected = float(locked.loc[locked["scope"] == "test", "ari"].iloc[0])
        if not np.isclose(point, expected, atol=1e-12, rtol=0.0):
            raise RuntimeError(
                f"{graph}: reproduced ARI {point} does not match locked ARI {expected}"
            )

        predictions.insert(0, "graph", graph)
        predictions.to_parquet(output_dir / f"{graph}_test_predictions.parquet", index=False)
        truth = predictions["truth"].to_numpy()
        prediction = predictions["prediction"].to_numpy()
        schemes = {
            "iid_cell": None,
            # The frozen paper split is stratified by cell type. Holding its class
            # composition fixed isolates test-cell sampling uncertainty.
            "cell_type_stratified": truth,
        }
        for scheme_index, (scheme, strata) in enumerate(schemes.items()):
            rng_seed = int(
                np.random.SeedSequence(
                    [args.bootstrap_seed, graph_index, scheme_index]
                ).generate_state(1)[0]
            )
            values = bootstrap_ari(
                truth,
                prediction,
                strata,
                n_bootstrap=args.n_bootstrap,
                rng=np.random.default_rng(rng_seed),
            )
            arrays[f"{graph}__{scheme}"] = values
            rows.append(
                summarize_bootstrap(
                    graph,
                    scheme,
                    point,
                    values,
                    len(predictions),
                    predictions["truth"].nunique(),
                    args.n_bootstrap,
                    args.bootstrap_seed,
                )
            )
        print(f"{graph}: reproduced locked ARI={point:.9f}", flush=True)

    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "bootstrap_summary.csv", index=False)
    np.savez_compressed(output_dir / "bootstrap_samples.npz", **arrays)
    provenance = {
        "purpose": "Conditional test-sample uncertainty for deterministic DOGMA zero-shot ARI",
        "main_table_source": "FULL_PERFORMANCE_TABLE.md",
        "point_estimate_source": "runs/pca100_data_only_locked_test_20260726",
        "prediction_reproduction": "Exact validation-locked PCA100+GO200 DOGMA-only decoder",
        "interval": "2.5th and 97.5th percentiles of nonparametric bootstrap ARI",
        "primary_scheme": "cell_type_stratified",
        "primary_scheme_reason": "The frozen paper split is stratified by cell type",
        "not_estimated": "Training-seed variance; the decoder is deterministic",
        "n_bootstrap": args.n_bootstrap,
        "bootstrap_seed": args.bootstrap_seed,
    }
    (output_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
