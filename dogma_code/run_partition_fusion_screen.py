#!/usr/bin/env python3
"""Validation-only fusion of stable DOGMA and spectral-Leiden partitions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

from dogma.downstream.clustering import partition_medoid
from dogma.freeze.artifact import FrozenTransportGraph
from run_clustering_ensemble_screen import refined_intersection
from run_clustering_spectral_screen import spectral_view
from run_data_only_topology_search import ontology_features
from run_label_free_clustering_refinement import mean_ci
from run_spectral_leiden_screen import knn_graph, memberships


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--basis-path", required=True, type=Path)
    parser.add_argument("--spectral-summary", required=True, type=Path)
    parser.add_argument("--spectral-leiden-summary", required=True, type=Path)
    parser.add_argument("--stable-memberships", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--minimum-sizes",
        nargs="+",
        type=int,
        default=[1, 2, 3, 5, 8, 12, 20, 30, 50, 75, 100, 150, 200],
    )
    parser.add_argument(
        "--minimum-fractions",
        nargs="+",
        type=float,
        default=[0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3],
    )
    return parser.parse_args()


def fuse_partitions(
    stable: np.ndarray,
    spectral: np.ndarray,
    mode: str,
    minimum_size: int,
    minimum_fraction: float,
) -> np.ndarray:
    if mode == "stable":
        return stable.copy()
    if mode == "spectral_leiden":
        return spectral.copy()
    if mode == "intersection":
        pairs = np.stack((stable, spectral), axis=1)
        return np.unique(pairs, axis=0, return_inverse=True)[1].astype(np.int64)
    if mode == "stable_primary":
        return refined_intersection(
            stable, spectral, minimum_size, minimum_fraction
        )
    if mode == "spectral_primary":
        return refined_intersection(
            spectral, stable, minimum_size, minimum_fraction
        )
    raise ValueError(mode)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    labels = artifact.nodes["cell_type"].astype(str).to_numpy()
    split = artifact.nodes["paper_split"].astype(str).to_numpy()
    validation = np.flatnonzero(split == "validation")
    test = np.flatnonzero(split == "test")
    all_indices = np.arange(len(labels))

    basis = np.load(args.basis_path)
    spectral_summary = json.loads(args.spectral_summary.read_text(encoding="utf-8"))
    view_params = dict(spectral_summary["best_params"])
    ontology, _ = ontology_features(artifact.nodes)
    embedding = spectral_view(
        basis["eigenvalues"], basis["eigenvectors"], ontology, view_params
    )
    decoder_summary = json.loads(
        args.spectral_leiden_summary.read_text(encoding="utf-8")
    )
    decoder_params = dict(decoder_summary["best_params"])
    k = int(decoder_params["k"])
    distances, neighbor_indices = NearestNeighbors(
        n_neighbors=k + 1,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    ).fit(embedding).kneighbors(embedding)
    spectral_graph, spectral_weights = knn_graph(
        neighbor_indices[:, 1:],
        np.clip(1.0 - distances[:, 1:], -1.0, 1.0),
        k,
        float(decoder_params["temperature"]),
        str(decoder_params["sym_mode"]),
        str(decoder_params.get("edge_kernel", "softmax")),
    )
    spectral_membership = memberships(
        spectral_graph, spectral_weights, decoder_params, [42]
    )[0]
    stable_archive = np.load(args.stable_memberships)
    stable_membership = stable_archive["medoid"].astype(np.int64)

    candidates: list[tuple[str, int, float, np.ndarray]] = [
        ("stable", 0, 0.0, stable_membership),
        ("spectral_leiden", 0, 0.0, spectral_membership),
    ]
    pairs = np.stack((stable_membership, spectral_membership), axis=1)
    intersection = np.unique(pairs, axis=0, return_inverse=True)[1].astype(np.int64)
    candidates.append(("intersection", 0, 0.0, intersection))
    for minimum_size in args.minimum_sizes:
        for minimum_fraction in args.minimum_fractions:
            candidates.append(
                (
                    "stable_primary",
                    minimum_size,
                    minimum_fraction,
                    refined_intersection(
                        stable_membership,
                        spectral_membership,
                        minimum_size,
                        minimum_fraction,
                    ),
                )
            )
            candidates.append(
                (
                    "spectral_primary",
                    minimum_size,
                    minimum_fraction,
                    refined_intersection(
                        spectral_membership,
                        stable_membership,
                        minimum_size,
                        minimum_fraction,
                    ),
                )
            )
    rows = []
    for mode, minimum_size, minimum_fraction, membership in candidates:
        rows.append(
            {
                "mode": mode,
                "minimum_size": minimum_size,
                "minimum_fraction": minimum_fraction,
                "validation_ari": float(
                    adjusted_rand_score(labels[validation], membership[validation])
                ),
                "validation_ami": float(
                    adjusted_mutual_info_score(
                        labels[validation], membership[validation]
                    )
                ),
                "clusters": int(len(np.unique(membership))),
            }
        )
    screen = pd.DataFrame(rows).sort_values(
        ["validation_ari", "validation_ami"], ascending=False
    )
    selected = screen.iloc[0]
    best_params = {
        "mode": str(selected["mode"]),
        "minimum_size": int(selected["minimum_size"]),
        "minimum_fraction": float(selected["minimum_fraction"]),
    }
    stable_seeds = stable_archive["seeds"].astype(np.int64)
    fused_memberships = [
        fuse_partitions(
            stable,
            spectral_membership,
            best_params["mode"],
            best_params["minimum_size"],
            best_params["minimum_fraction"],
        )
        for stable in stable_archive["memberships"]
    ]
    deployed, medoid_index, medoid_agreement = partition_medoid(fused_memberships)
    final_rows = []
    for seed, membership in zip(stable_seeds, fused_memberships):
        for scope, indices in (
            ("validation", validation),
            ("test", test),
            ("all", all_indices),
        ):
            final_rows.append(
                {
                    "seed": int(seed),
                    "scope": scope,
                    "ari": float(
                        adjusted_rand_score(labels[indices], membership[indices])
                    ),
                    "ami": float(
                        adjusted_mutual_info_score(
                            labels[indices], membership[indices]
                        )
                    ),
                    "clusters": int(len(np.unique(membership))),
                }
            )
    final = pd.DataFrame(final_rows)
    medoid_rows = []
    for scope, indices in (
        ("validation", validation),
        ("test", test),
        ("all", all_indices),
    ):
        medoid_rows.append(
            {
                "scope": scope,
                "ari": float(adjusted_rand_score(labels[indices], deployed[indices])),
                "ami": float(
                    adjusted_mutual_info_score(labels[indices], deployed[indices])
                ),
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
        },
        "spectral_view_params": view_params,
        "spectral_leiden_params": decoder_params,
        "screened_configurations": len(candidates),
        "best_params": best_params,
        "partition_aggregation": {
            "method": "label_free_partition_medoid_after_fusion",
            "selected_seed": int(stable_seeds[medoid_index]),
            "selected_index": medoid_index,
            "mean_pairwise_agreement": list(map(float, medoid_agreement)),
        },
        "medoid_results": {
            row.scope: {
                "ari": float(row.ari),
                "ami": float(row.ami),
                "clusters": int(row.clusters),
            }
            for row in medoid_frame.itertuples(index=False)
        },
        "results": {
            scope: {
                metric: mean_ci(
                    final.loc[final["scope"] == scope, metric].tolist()
                )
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
        seeds=stable_seeds,
        memberships=np.stack(fused_memberships).astype(np.int64),
        medoid=deployed,
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
