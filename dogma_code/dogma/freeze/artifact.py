"""Read-only access helpers for validated, frozen DOGMA graph artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch

from .validator import validate_artifact


@dataclass
class FrozenTransportGraph:
    """In-memory view of one immutable transport graph and its evidence tables."""
    path: Path
    manifest: dict
    nodes: pd.DataFrame
    edges: pd.DataFrame
    evidence: pd.DataFrame
    conditions: pd.DataFrame

    @classmethod
    def load(cls, path: Path, verify_hashes: bool = True) -> "FrozenTransportGraph":
        """Validate an artifact before loading its manifest and Parquet tables."""
        validate_artifact(path, verify_hashes=verify_hashes)
        return cls(
            path=path,
            manifest=json.loads((path / "manifest.json").read_text(encoding="utf-8")),
            nodes=pd.read_parquet(path / "nodes.parquet"),
            edges=pd.read_parquet(path / "edges.parquet"),
            evidence=pd.read_parquet(path / "evidence.parquet"),
            conditions=pd.read_parquet(path / "conditions.parquet"),
        )

    def select_condition(self, condition_id: int | str) -> "FrozenTransportGraph":
        """Return a view containing edges for a single experimental condition."""
        if isinstance(condition_id, int):
            row = self.conditions.loc[self.conditions["condition_id"].eq(condition_id)]
            if row.empty:
                raise KeyError(condition_id)
            condition = str(row.iloc[0]["condition"])
        else:
            condition = str(condition_id)
        return FrozenTransportGraph(
            path=self.path,
            manifest=self.manifest,
            nodes=self.nodes,
            edges=self.edges.loc[self.edges["condition"].astype(str).eq(condition)].copy(),
            evidence=self.evidence,
            conditions=self.conditions.loc[
                self.conditions["condition"].astype(str).eq(condition)
            ].copy(),
        )

    def marginalize_conditions(self, weights: dict[str, float]) -> pd.DataFrame:
        """Combine condition-specific edges using caller-provided mixture weights."""
        frame = self.edges.copy()
        frame["condition_weight"] = frame["condition"].map(weights).fillna(0.0)
        frame["weighted_prob"] = frame["transition_prob_mean"] * frame["condition_weight"]
        return (
            frame.groupby(["src", "dst", "relation_type"], as_index=False)["weighted_prob"]
            .sum()
            .rename(columns={"weighted_prob": "transition_prob_mean"})
        )

    def to_pyg(self):
        return torch.load(self.path / "graph.pt", weights_only=False)

    def audit_edge(self, edge_id: str) -> dict:
        """Collect an edge, its endpoint nodes, and all supporting evidence rows."""
        edge = self.edges.loc[self.edges["edge_id"].eq(edge_id)]
        if edge.empty:
            raise KeyError(edge_id)
        row = edge.iloc[0]
        return {
            "edge": row.to_dict(),
            "source_node": self.nodes.iloc[int(row["src"])].to_dict(),
            "target_node": self.nodes.iloc[int(row["dst"])].to_dict(),
            "evidence": self.evidence.loc[
                self.evidence["edge_id"].eq(edge_id)
            ].to_dict(orient="records"),
        }
