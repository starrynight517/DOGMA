#!/usr/bin/env python3
"""Validation-only hierarchical decoders on a frozen DOGMA spectral view."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from dogma.freeze.artifact import FrozenTransportGraph
from run_clustering_spectral_screen import spectral_view
from run_data_only_topology_search import ontology_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--basis-path", required=True, type=Path)
    parser.add_argument("--spectral-summary", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--linkages", nargs="+", choices=("ward", "average", "complete"), default=["ward", "average"]
    )
    parser.add_argument("--cluster-min", type=int, default=20)
    parser.add_argument("--cluster-max", type=int, default=80)
    return parser.parse_args()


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
    spectral_params = dict(spectral_summary["best_params"])
    ontology, _ = ontology_features(artifact.nodes)
    embedding = spectral_view(
        basis["eigenvalues"], basis["eigenvectors"], ontology, spectral_params
    )

    rows: list[dict[str, object]] = []
    assignments: dict[tuple[str, int], np.ndarray] = {}
    for method in args.linkages:
        metric = "euclidean" if method == "ward" else "cosine"
        hierarchy = linkage(embedding, method=method, metric=metric)
        for requested_clusters in range(args.cluster_min, args.cluster_max + 1):
            membership = (
                fcluster(hierarchy, t=requested_clusters, criterion="maxclust") - 1
            ).astype(np.int64)
            actual_clusters = int(len(np.unique(membership)))
            assignments[(method, requested_clusters)] = membership
            rows.append(
                {
                    "linkage": method,
                    "requested_clusters": requested_clusters,
                    "actual_clusters": actual_clusters,
                    "validation_ari": float(
                        adjusted_rand_score(
                            labels[validation], membership[validation]
                        )
                    ),
                    "validation_ami": float(
                        adjusted_mutual_info_score(
                            labels[validation], membership[validation]
                        )
                    ),
                }
            )
    screen = pd.DataFrame(rows).sort_values(
        ["validation_ari", "validation_ami"], ascending=False
    )
    selected = screen.iloc[0]
    key = (str(selected["linkage"]), int(selected["requested_clusters"]))
    membership = assignments[key]
    final_rows = []
    for scope, indices in (
        ("validation", validation),
        ("test", test),
        ("all", all_indices),
    ):
        final_rows.append(
            {
                "scope": scope,
                "ari": float(adjusted_rand_score(labels[indices], membership[indices])),
                "ami": float(
                    adjusted_mutual_info_score(labels[indices], membership[indices])
                ),
                "clusters": int(len(np.unique(membership))),
            }
        )
    final = pd.DataFrame(final_rows)
    summary = {
        "benchmark": str(artifact.manifest["benchmark"]),
        "protocol": {
            "selection_split": "validation",
            "test_labels_used_for_selection": False,
            "direct_cell_type_loss_used": False,
            "foundation_embeddings_loaded": False,
        },
        "spectral_params": spectral_params,
        "screened_configurations": int(len(screen)),
        "best_params": {
            "linkage": key[0],
            "n_clusters": key[1],
        },
        "results": {
            row.scope: {
                "ari": float(row.ari),
                "ami": float(row.ami),
                "clusters": int(row.clusters),
            }
            for row in final.itertuples(index=False)
        },
    }
    screen.to_csv(args.output_dir / "screen.csv", index=False)
    final.to_csv(args.output_dir / "final_metrics.csv", index=False)
    np.savez_compressed(
        args.output_dir / "membership.npz", membership=membership
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
