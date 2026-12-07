#!/usr/bin/env python3
"""Validation-only fusion screen for two frozen stochastic partition archives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from dogma.downstream.clustering import partition_medoid
from dogma.freeze.artifact import FrozenTransportGraph
from run_clustering_ensemble_screen import refined_intersection
from run_label_free_clustering_refinement import mean_ci


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--primary-memberships", required=True, type=Path)
    parser.add_argument("--secondary-memberships", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("primary", "secondary", "intersection", "primary_refined", "secondary_refined"),
        default=["primary", "secondary", "intersection", "primary_refined", "secondary_refined"],
    )
    parser.add_argument("--minimum-sizes", nargs="+", type=int, default=[1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200])
    parser.add_argument(
        "--minimum-fractions",
        nargs="+",
        type=float,
        default=[0.0, 0.02, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4],
    )
    return parser.parse_args()


def combine(
    primary: np.ndarray,
    secondary: np.ndarray,
    mode: str,
    minimum_size: int,
    minimum_fraction: float,
) -> np.ndarray:
    if mode == "primary":
        return primary.copy()
    if mode == "secondary":
        return secondary.copy()
    if mode == "intersection":
        pairs = np.stack((primary, secondary), axis=1)
        return np.unique(pairs, axis=0, return_inverse=True)[1].astype(np.int64)
    if mode == "primary_refined":
        return refined_intersection(
            primary, secondary, minimum_size, minimum_fraction
        )
    if mode == "secondary_refined":
        return refined_intersection(
            secondary, primary, minimum_size, minimum_fraction
        )
    raise ValueError(mode)


def load_by_seed(path: Path) -> dict[int, np.ndarray]:
    archive = np.load(path)
    return {
        int(seed): membership.astype(np.int64)
        for seed, membership in zip(archive["seeds"], archive["memberships"])
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    labels = artifact.nodes["cell_type"].astype(str).to_numpy()
    split = artifact.nodes["paper_split"].astype(str).to_numpy()
    validation = np.flatnonzero(split == "validation")
    test = np.flatnonzero(split == "test")
    all_indices = np.arange(len(labels))
    primary = load_by_seed(args.primary_memberships)
    secondary = load_by_seed(args.secondary_memberships)
    seeds = sorted(set(primary).intersection(secondary))
    if not seeds:
        raise ValueError("Partition archives have no common seeds")

    parameter_rows: list[tuple[str, int, float]] = []
    for mode in args.modes:
        if mode in {"primary_refined", "secondary_refined"}:
            parameter_rows.extend(
                (mode, size, fraction)
                for size in args.minimum_sizes
                for fraction in args.minimum_fractions
            )
        else:
            parameter_rows.append((mode, 0, 0.0))
    screen_rows = []
    cache: dict[tuple[str, int, float], list[np.ndarray]] = {}
    for mode, size, fraction in parameter_rows:
        key = (mode, size, fraction)
        assignments = [
            combine(primary[seed], secondary[seed], mode, size, fraction)
            for seed in seeds
        ]
        cache[key] = assignments
        scores = [
            float(adjusted_rand_score(labels[validation], item[validation]))
            for item in assignments
        ]
        mean = float(np.mean(scores))
        std = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
        screen_rows.append(
            {
                "mode": mode,
                "minimum_size": size,
                "minimum_fraction": fraction,
                "stable_objective": mean - 0.25 * std,
                "validation_mean_ari": mean,
                "validation_std_ari": std,
                "clusters": json.dumps([int(len(np.unique(item))) for item in assignments]),
            }
        )
    screen = pd.DataFrame(screen_rows).sort_values(
        ["stable_objective", "validation_mean_ari"], ascending=False
    )
    selected = screen.iloc[0]
    selected_key = (
        str(selected["mode"]),
        int(selected["minimum_size"]),
        float(selected["minimum_fraction"]),
    )
    assignments = cache[selected_key]
    deployed, medoid_index, medoid_agreement = partition_medoid(assignments)
    rows = []
    for seed, membership in zip(seeds, assignments):
        for scope, indices in (("validation", validation), ("test", test), ("all", all_indices)):
            rows.append(
                {
                    "seed": seed,
                    "scope": scope,
                    "ari": float(adjusted_rand_score(labels[indices], membership[indices])),
                    "ami": float(adjusted_mutual_info_score(labels[indices], membership[indices])),
                    "clusters": int(len(np.unique(membership))),
                }
            )
    final = pd.DataFrame(rows)
    medoid_rows = []
    for scope, indices in (("validation", validation), ("test", test), ("all", all_indices)):
        medoid_rows.append(
            {
                "scope": scope,
                "ari": float(adjusted_rand_score(labels[indices], deployed[indices])),
                "ami": float(adjusted_mutual_info_score(labels[indices], deployed[indices])),
                "clusters": int(len(np.unique(deployed))),
            }
        )
    medoid_frame = pd.DataFrame(medoid_rows)
    summary = {
        "benchmark": str(artifact.manifest["benchmark"]),
        "protocol": {
            "selection_split": "validation",
            "test_labels_used_for_selection": False,
            "direct_cell_type_loss_used": False,
            "foundation_embeddings_loaded": False,
            "seeds": seeds,
        },
        "screened_configurations": len(parameter_rows),
        "best_params": {
            "mode": str(selected["mode"]),
            "minimum_size": int(selected["minimum_size"]),
            "minimum_fraction": float(selected["minimum_fraction"]),
        },
        "partition_aggregation": {
            "method": "label_free_partition_medoid_after_fusion",
            "selected_seed": int(seeds[medoid_index]),
            "mean_pairwise_agreement": list(map(float, medoid_agreement)),
        },
        "medoid_results": {
            row.scope: {"ari": float(row.ari), "ami": float(row.ami), "clusters": int(row.clusters)}
            for row in medoid_frame.itertuples(index=False)
        },
        "results": {
            scope: {
                metric: mean_ci(final.loc[final["scope"] == scope, metric].tolist())
                for metric in ("ari", "ami")
            }
            for scope in ("validation", "test", "all")
        },
    }
    screen.to_csv(args.output_dir / "screen.csv", index=False)
    final.to_csv(args.output_dir / "final_metrics.csv", index=False)
    medoid_frame.to_csv(args.output_dir / "medoid_metrics.csv", index=False)
    np.savez_compressed(
        args.output_dir / "final_memberships.npz",
        seeds=np.asarray(seeds, dtype=np.int64),
        memberships=np.stack(assignments).astype(np.int64),
        medoid=deployed,
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
