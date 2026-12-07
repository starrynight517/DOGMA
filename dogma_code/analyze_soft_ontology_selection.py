#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()

    nodes = pd.read_parquet(args.artifact / "nodes.parquet")
    edges = pd.read_parquet(args.artifact / "edges.parquet")
    evidence = pd.read_parquet(args.artifact / "evidence.parquet")
    src = edges["src"].to_numpy(dtype=int)
    dst = edges["dst"].to_numpy(dtype=int)
    domains = nodes["domain"].astype(str).to_numpy()
    labels = nodes["cell_type"].astype(str).to_numpy()
    split = nodes["paper_split"].astype(str).to_numpy()
    mask = (domains[src] != domains[dst]) & (split[src] != "test") & (split[dst] != "test")
    cross = edges.loc[mask, ["edge_id", "src", "dst"]].copy()
    selected = evidence.loc[
        evidence["evidence_type"].isin(
            [
                "cross_tissue_expression",
                "cross_species_expression",
                "ontology_soft_compatibility",
            ]
        ),
        ["edge_id", "evidence_type", "raw_score"],
    ]
    scores = selected.pivot_table(
        index="edge_id", columns="evidence_type", values="raw_score", aggfunc="max"
    )
    expression_columns = [
        column
        for column in ("cross_tissue_expression", "cross_species_expression")
        if column in scores
    ]
    scores["expression"] = scores[expression_columns].max(axis=1)
    frame = cross.join(scores, on="edge_id")
    frame["agreement"] = labels[frame["src"].to_numpy(dtype=int)] == labels[
        frame["dst"].to_numpy(dtype=int)
    ]
    frame = frame.dropna(subset=["expression", "ontology_soft_compatibility"])
    output: dict[str, object] = {
        "edges": int(len(frame)),
        "base_agreement": float(frame["agreement"].mean()),
        "scores": {},
    }
    for ontology_weight in (0.0, 0.25, 0.5, 1.0, 2.0):
        score = frame["expression"] + ontology_weight * frame[
            "ontology_soft_compatibility"
        ]
        key = f"expression_plus_{ontology_weight:g}_ontology"
        metrics: dict[str, float] = {
            "auc": float(roc_auc_score(frame["agreement"], score))
        }
        order = np.argsort(-score.to_numpy())
        agreement = frame["agreement"].to_numpy()[order]
        for fraction in (0.02, 0.05, 0.10, 0.20):
            keep = max(1, int(round(fraction * len(frame))))
            metrics[f"top_{fraction:g}_agreement"] = float(agreement[:keep].mean())
        output["scores"][key] = metrics
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
