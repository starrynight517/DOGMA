#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score


def mean_ci(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return {
        "mean": float(array.mean()),
        "std": std,
        "ci95": float(1.96 * std / np.sqrt(len(array))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--evaluation-split", choices=("validation", "test", "all"), default="test"
    )
    parser.add_argument("--bridge-relation-scale", type=float, default=1.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 52)))
    args = parser.parse_args()

    nodes = pd.read_parquet(args.artifact / "nodes.parquet")
    edges = pd.read_parquet(args.artifact / "edges.parquet")
    edges = edges.loc[edges["is_message_passing_edge"].astype(bool)].copy()
    if args.bridge_relation_scale != 1.0 and "relation_type" in edges:
        bridge = edges["relation_type"].astype(str).str.endswith("_bridge")
        edges.loc[bridge, "transition_prob_mean"] *= args.bridge_relation_scale
    edges = edges.loc[edges["transition_prob_mean"].gt(0)]
    pairs: dict[tuple[int, int], float] = {}
    for src, dst, weight in edges[
        ["src", "dst", "transition_prob_mean"]
    ].itertuples(index=False):
        if int(src) == int(dst):
            continue
        key = tuple(sorted((int(src), int(dst))))
        pairs[key] = max(pairs.get(key, 0.0), float(weight))
    graph = ig.Graph(n=len(nodes), edges=list(pairs), directed=False)
    split = nodes["paper_split"].astype(str).to_numpy()
    evaluation = (
        np.arange(len(nodes), dtype=np.int64)
        if args.evaluation_split == "all"
        else np.flatnonzero(split == args.evaluation_split)
    )
    truth = nodes["cell_type"].astype(str).to_numpy()[evaluation]
    rows: list[dict[str, float | int]] = []
    for seed in args.seeds:
        partition = leidenalg.find_partition(
            graph,
            leidenalg.RBConfigurationVertexPartition,
            weights=list(pairs.values()),
            resolution_parameter=1.0,
            seed=seed,
        )
        membership = np.asarray(partition.membership, dtype=np.int64)[evaluation]
        rows.append(
            {
                "seed": seed,
                "ari": float(adjusted_rand_score(truth, membership)),
                "ami": float(adjusted_mutual_info_score(truth, membership)),
                "clusters": int(len(partition)),
            }
        )
    frame = pd.DataFrame(rows)
    summary = {
        "artifact": str(args.artifact.resolve()),
        "evaluation_split": args.evaluation_split,
        "bridge_relation_scale": args.bridge_relation_scale,
        "n_seeds": len(args.seeds),
        "ari": mean_ci(frame["ari"].tolist()),
        "ami": mean_ci(frame["ami"].tolist()),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "per_seed_metrics.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
