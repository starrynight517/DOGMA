"""Typed records for dataset capabilities and reproducible splits."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np

from dogma.utils import semantic_hash


class DataLevel(IntEnum):
    """Ordered levels of temporal and causal information in an asset."""

    D0_STATIC = 0
    D1_TIME = 1
    D2_DIRECTIONAL = 2
    D3_INTERVENTIONAL = 3
    D4_EVOLUTIONARY = 4


@dataclass(frozen=True)
class AssetCapability:
    asset: str
    n_cells: int
    n_genes: int
    data_level: str
    adapters_enabled: tuple[str, ...]
    adapters_disabled: dict[str, str]
    claim_guards: tuple[str, ...]
    layers: tuple[str, ...]
    relevant_obs: tuple[str, ...]


@dataclass(frozen=True)
class CapabilityReport:
    """Capability summary used to constrain downstream scientific claims."""

    assets: tuple[AssetCapability, ...]
    global_claim_guards: tuple[str, ...] = (
        "physical_time",
        "true_velocity",
        "causal_transport",
        "absolute_growth_or_death",
        "ancestor_descendant_identity",
    )

    @property
    def report_hash(self) -> str:
        return semantic_hash(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "assets": [asdict(asset) for asset in self.assets],
            "global_claim_guards": list(self.global_claim_guards),
            "summary": {
                "asset_count": len(self.assets),
                "rna_velocity_enabled": sum(
                    "rna_velocity" in asset.adapters_enabled for asset in self.assets
                ),
                "weak_pseudotime_enabled": sum(
                    "weak_pseudotime" in asset.adapters_enabled for asset in self.assets
                ),
            },
        }


@dataclass(frozen=True)
class SplitDefinition:
    """Indices and metadata describing one reproducible data split."""

    seed: int
    train_indices: np.ndarray
    validation_indices: np.ndarray
    test_indices: np.ndarray
    seen_classes: tuple[str, ...] = field(default_factory=tuple)
    unseen_classes: tuple[str, ...] = field(default_factory=tuple)
    protocol: str = "paper_stratified_50_20_30"

    @property
    def split_hash(self) -> str:
        return semantic_hash(
            {
                "seed": self.seed,
                "train": self.train_indices.tolist(),
                "validation": self.validation_indices.tolist(),
                "test": self.test_indices.tolist(),
                "seen_classes": list(self.seen_classes),
                "unseen_classes": list(self.unseen_classes),
                "protocol": self.protocol,
            }
        )
