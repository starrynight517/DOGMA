"""Train and evaluate downstream graph models on frozen DOGMA artifacts."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional
from sklearn.metrics import (
    accuracy_score,
    adjusted_mutual_info_score,
    adjusted_rand_score,
    f1_score,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch import nn
from torch_geometric.nn import APPNP, GATv2Conv, GCN2Conv, GCNConv, SAGEConv

from dogma.data.schema import SplitDefinition
from dogma.evidence.ontology import OntologyIndex
from dogma.freeze.artifact import FrozenTransportGraph
from dogma.utils import seed_everything

from .multiview import SupervisedMultiViewRelation, ZeroShotMultiViewRelation
from .pyg_export import message_passing_edges


PAPER_TASKS = ("cell_type", "development_stage", "sex", "tissue")
METADATA_TASKS = frozenset(("development_stage", "sex", "tissue"))
MODEL_TYPES = (
    "gcn",
    "appnp",
    "gcnii",
    "sage",
    "gatv2",
    "gatv2_relation",
    "transport",
    "transport_basis",
)
EDGE_MODES = ("symmetric", "directed_scalar", "directed_relation", "directed_uncertainty")
METADATA_LOSSES = (
    "cross_entropy",
    "balanced_cross_entropy",
    "label_smoothing",
    "balanced_label_smoothing",
    "balanced_focal",
)


def _fixed_split(nodes: pd.DataFrame, column: str, seed: int, protocol: str) -> SplitDefinition:
    """Convert a frozen split column into index arrays used by evaluators."""
    values = nodes[column].astype(str).to_numpy()
    return SplitDefinition(
        seed=seed,
        train_indices=np.flatnonzero(values == "train"),
        validation_indices=np.flatnonzero(values == "validation"),
        test_indices=np.flatnonzero(values == "test"),
        protocol=protocol,
    )


@dataclass
class GraphInputs:
    """Tensor bundle passed to downstream message-passing models."""
    name: str
    edge_index: torch.Tensor
    edge_weight: torch.Tensor
    edge_type: torch.Tensor | None = None
    num_relations: int = 1
    relation_names: tuple[str, ...] = ("scalar",)


class SupervisedGCN(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim, cached=True)
        self.conv2 = GCNConv(hidden_dim, hidden_dim, cached=True)
        self.conv3 = GCNConv(hidden_dim, hidden_dim, cached=True)
        self.classifier = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = functional.relu(self.conv1(x, edge_index, edge_weight))
        x = functional.dropout(x, p=0.5, training=self.training)
        x = functional.relu(self.conv2(x, edge_index, edge_weight))
        x = functional.dropout(x, p=0.5, training=self.training)
        x = self.conv3(x, edge_index, edge_weight)
        return self.classifier(x)


class SupervisedAPPNP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.input = nn.Linear(input_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, output_dim)
        self.propagation = APPNP(K=10, alpha=0.1, dropout=0.0, cached=True)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = functional.dropout(x, p=0.5, training=self.training)
        x = functional.relu(self.input(x))
        x = functional.dropout(x, p=0.5, training=self.training)
        x = self.output(x)
        return self.propagation(x, edge_index, edge_weight)


class SupervisedGCNII(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 128, layers: int = 4):
        super().__init__()
        self.input = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList(
            GCN2Conv(
                hidden_dim,
                alpha=0.1,
                theta=0.5,
                layer=index + 1,
                shared_weights=True,
                cached=True,
            )
            for index in range(layers)
        )
        self.output = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = functional.dropout(x, p=0.5, training=self.training)
        x = functional.relu(self.input(x))
        initial = x
        for layer in self.layers:
            x = functional.dropout(x, p=0.5, training=self.training)
            x = functional.relu(layer(x, initial, edge_index, edge_weight))
        return self.output(x)


class SupervisedSAGE(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.conv1 = SAGEConv(input_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.conv3 = SAGEConv(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = functional.relu(self.conv1(x, edge_index))
        x = functional.dropout(x, p=0.5, training=self.training)
        x = functional.relu(self.conv2(x, edge_index))
        x = functional.dropout(x, p=0.5, training=self.training)
        x = self.conv3(x, edge_index)
        return self.classifier(x)


class ZeroShotGCN(nn.Module):
    def __init__(self, input_dim: int, n_seen: int):
        super().__init__()
        self.conv1 = GCNConv(input_dim, 64, cached=True)
        self.conv2 = GCNConv(64, 64, cached=True)
        self.classifier = nn.Linear(64, n_seen)

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = functional.relu(self.conv1(x, edge_index, edge_weight))
        x = functional.dropout(x, p=0.2, training=self.training)
        return self.conv2(x, edge_index, edge_weight)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encode(x, edge_index, edge_weight, edge_type)
        return embedding, self.classifier(embedding)


class SupervisedGATv2(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 128,
        heads: int = 4,
    ):
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        channels = hidden_dim // heads
        self.conv1 = GATv2Conv(
            input_dim,
            channels,
            heads=heads,
            dropout=0.2,
            edge_dim=1,
            residual=True,
        )
        self.conv2 = GATv2Conv(
            hidden_dim,
            channels,
            heads=heads,
            dropout=0.2,
            edge_dim=1,
            residual=True,
        )
        self.conv3 = GATv2Conv(
            hidden_dim,
            channels,
            heads=heads,
            dropout=0.2,
            edge_dim=1,
            residual=True,
        )
        self.classifier = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> torch.Tensor:
        edge_attr = edge_weight.unsqueeze(-1)
        x = functional.relu(self.conv1(x, edge_index, edge_attr))
        x = functional.dropout(x, p=0.5, training=self.training)
        x = functional.relu(self.conv2(x, edge_index, edge_attr))
        x = functional.dropout(x, p=0.5, training=self.training)
        x = self.conv3(x, edge_index, edge_attr)
        return self.classifier(x)


class ZeroShotGATv2(nn.Module):
    def __init__(self, input_dim: int, n_seen: int, hidden_dim: int = 64, heads: int = 4):
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        channels = hidden_dim // heads
        self.conv1 = GATv2Conv(
            input_dim,
            channels,
            heads=heads,
            dropout=0.2,
            edge_dim=1,
            residual=True,
        )
        self.conv2 = GATv2Conv(
            hidden_dim,
            channels,
            heads=heads,
            dropout=0.2,
            edge_dim=1,
            residual=True,
        )
        self.classifier = nn.Linear(hidden_dim, n_seen)

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> torch.Tensor:
        edge_attr = edge_weight.unsqueeze(-1)
        x = functional.relu(self.conv1(x, edge_index, edge_attr))
        x = functional.dropout(x, p=0.2, training=self.training)
        return self.conv2(x, edge_index, edge_attr)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encode(x, edge_index, edge_weight, edge_type)
        return embedding, self.classifier(embedding)


def _relation_edge_attributes(
    edge_weight: torch.Tensor,
    edge_type: torch.Tensor | None,
    num_relations: int,
) -> torch.Tensor:
    if edge_type is None:
        edge_type = torch.zeros_like(edge_weight, dtype=torch.long)
    strength = edge_weight / edge_weight.mean().clamp_min(1e-8)
    strength = strength.clamp(max=10.0).unsqueeze(-1)
    relation = functional.one_hot(
        edge_type, num_classes=max(1, int(num_relations))
    ).to(dtype=edge_weight.dtype)
    return torch.cat((strength, relation), dim=1)


class SupervisedRelationGATv2(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_relations: int,
        hidden_dim: int = 128,
        heads: int = 4,
    ):
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.num_relations = max(1, int(num_relations))
        channels = hidden_dim // heads
        kwargs = {
            "heads": heads,
            "dropout": 0.2,
            "edge_dim": 1 + self.num_relations,
            "residual": True,
            "add_self_loops": False,
        }
        self.conv1 = GATv2Conv(input_dim, channels, **kwargs)
        self.conv2 = GATv2Conv(hidden_dim, channels, **kwargs)
        self.conv3 = GATv2Conv(hidden_dim, channels, **kwargs)
        self.classifier = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> torch.Tensor:
        edge_attr = _relation_edge_attributes(
            edge_weight, edge_type, self.num_relations
        )
        x = functional.relu(self.conv1(x, edge_index, edge_attr))
        x = functional.dropout(x, p=0.5, training=self.training)
        x = functional.relu(self.conv2(x, edge_index, edge_attr))
        x = functional.dropout(x, p=0.5, training=self.training)
        x = self.conv3(x, edge_index, edge_attr)
        return self.classifier(x)


class ZeroShotRelationGATv2(nn.Module):
    def __init__(
        self,
        input_dim: int,
        n_seen: int,
        num_relations: int,
        hidden_dim: int = 64,
        heads: int = 4,
    ):
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.num_relations = max(1, int(num_relations))
        channels = hidden_dim // heads
        kwargs = {
            "heads": heads,
            "dropout": 0.2,
            "edge_dim": 1 + self.num_relations,
            "residual": True,
            "add_self_loops": False,
        }
        self.conv1 = GATv2Conv(input_dim, channels, **kwargs)
        self.conv2 = GATv2Conv(hidden_dim, channels, **kwargs)
        self.classifier = nn.Linear(hidden_dim, n_seen)

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> torch.Tensor:
        edge_attr = _relation_edge_attributes(
            edge_weight, edge_type, self.num_relations
        )
        x = functional.relu(self.conv1(x, edge_index, edge_attr))
        x = functional.dropout(x, p=0.2, training=self.training)
        return self.conv2(x, edge_index, edge_attr)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encode(x, edge_index, edge_weight, edge_type)
        return embedding, self.classifier(embedding)


class DirectedRelationLayer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, num_relations: int):
        super().__init__()
        self.num_relations = max(1, int(num_relations))
        self.self_linear = nn.Linear(input_dim, output_dim)
        self.forward_linear = nn.Linear(input_dim, output_dim, bias=False)
        self.reverse_linear = nn.Linear(input_dim, output_dim, bias=False)
        self.forward_relation_gate = nn.Parameter(torch.zeros(self.num_relations))
        self.reverse_relation_gate = nn.Parameter(torch.zeros(self.num_relations))
        self.norm = nn.LayerNorm(output_dim)

    @staticmethod
    def _weighted_aggregate(
        x: torch.Tensor,
        source: torch.Tensor,
        target: torch.Tensor,
        weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        aggregate = x.new_zeros((x.shape[0], x.shape[1]))
        aggregate.index_add_(0, target, x[source] * weight.unsqueeze(-1))
        incoming = weight.new_zeros(x.shape[0])
        incoming.index_add_(0, target, weight)
        return aggregate, incoming

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None,
    ) -> torch.Tensor:
        if edge_type is None:
            edge_type = torch.zeros(
                edge_index.shape[1], dtype=torch.long, device=edge_index.device
            )
        src, dst = edge_index
        forward_aggregate_total = x.new_zeros((x.shape[0], x.shape[1]))
        reverse_aggregate_total = x.new_zeros((x.shape[0], x.shape[1]))
        forward_mass = edge_weight.new_zeros(x.shape[0])
        reverse_mass = edge_weight.new_zeros(x.shape[0])
        for relation in range(self.num_relations):
            mask = edge_type == relation
            if not bool(mask.any()):
                continue
            relation_weight = edge_weight[mask]
            forward_aggregate, forward_incoming = self._weighted_aggregate(
                x, src[mask], dst[mask], relation_weight
            )
            reverse_aggregate, reverse_incoming = self._weighted_aggregate(
                x, dst[mask], src[mask], relation_weight
            )
            forward_gate = 2.0 * torch.sigmoid(self.forward_relation_gate[relation])
            reverse_gate = 2.0 * torch.sigmoid(self.reverse_relation_gate[relation])
            forward_aggregate_total += forward_gate * forward_aggregate
            reverse_aggregate_total += reverse_gate * reverse_aggregate
            forward_mass += forward_incoming
            reverse_mass += reverse_incoming
        forward = self.forward_linear(forward_aggregate_total)
        reverse = self.reverse_linear(reverse_aggregate_total)
        forward /= forward_mass.clamp_min(1.0).unsqueeze(-1)
        reverse /= reverse_mass.clamp_min(1.0).unsqueeze(-1)
        return self.norm(self.self_linear(x) + forward + reverse)


class BasisDirectedRelationLayer(nn.Module):
    """Directed weighted relation convolution with shared basis transforms."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_relations: int,
        num_bases: int = 2,
    ):
        super().__init__()
        self.num_relations = max(1, int(num_relations))
        self.num_bases = max(1, min(int(num_bases), self.num_relations))
        self.self_linear = nn.Linear(input_dim, output_dim)
        self.forward_bases = nn.Parameter(
            torch.empty(self.num_bases, input_dim, output_dim)
        )
        self.reverse_bases = nn.Parameter(
            torch.empty(self.num_bases, input_dim, output_dim)
        )
        self.forward_coefficients = nn.Parameter(
            torch.zeros(self.num_relations, self.num_bases)
        )
        self.reverse_coefficients = nn.Parameter(
            torch.zeros(self.num_relations, self.num_bases)
        )
        self.forward_relation_gate = nn.Parameter(torch.zeros(self.num_relations))
        self.reverse_relation_gate = nn.Parameter(torch.zeros(self.num_relations))
        self.norm = nn.LayerNorm(output_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.self_linear.reset_parameters()
        nn.init.xavier_uniform_(self.forward_bases[0])
        nn.init.xavier_uniform_(self.reverse_bases[0])
        if self.num_bases > 1:
            nn.init.normal_(self.forward_bases[1:], std=0.01)
            nn.init.normal_(self.reverse_bases[1:], std=0.01)
        with torch.no_grad():
            self.forward_coefficients.zero_()
            self.reverse_coefficients.zero_()
            self.forward_coefficients[:, 0] = 1.0
            self.reverse_coefficients[:, 0] = 1.0
            self.forward_relation_gate.zero_()
            self.reverse_relation_gate.zero_()
        self.norm.reset_parameters()

    @staticmethod
    def _weighted_aggregate(
        x: torch.Tensor,
        source: torch.Tensor,
        target: torch.Tensor,
        weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        aggregate = x.new_zeros((x.shape[0], x.shape[1]))
        aggregate.index_add_(0, target, x[source] * weight.unsqueeze(-1))
        incoming = weight.new_zeros(x.shape[0])
        incoming.index_add_(0, target, weight)
        return aggregate, incoming

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None,
    ) -> torch.Tensor:
        if edge_type is None:
            edge_type = torch.zeros(
                edge_index.shape[1], dtype=torch.long, device=edge_index.device
            )
        src, dst = edge_index
        forward_by_basis = [x.new_zeros(x.shape) for _ in range(self.num_bases)]
        reverse_by_basis = [x.new_zeros(x.shape) for _ in range(self.num_bases)]
        forward_mass = edge_weight.new_zeros(x.shape[0])
        reverse_mass = edge_weight.new_zeros(x.shape[0])
        for relation in range(self.num_relations):
            mask = edge_type == relation
            if not bool(mask.any()):
                continue
            relation_weight = edge_weight[mask]
            forward_aggregate, forward_incoming = self._weighted_aggregate(
                x, src[mask], dst[mask], relation_weight
            )
            reverse_aggregate, reverse_incoming = self._weighted_aggregate(
                x, dst[mask], src[mask], relation_weight
            )
            forward_gate = 2.0 * torch.sigmoid(self.forward_relation_gate[relation])
            reverse_gate = 2.0 * torch.sigmoid(self.reverse_relation_gate[relation])
            for basis in range(self.num_bases):
                forward_by_basis[basis] += (
                    forward_gate
                    * self.forward_coefficients[relation, basis]
                    * forward_aggregate
                )
                reverse_by_basis[basis] += (
                    reverse_gate
                    * self.reverse_coefficients[relation, basis]
                    * reverse_aggregate
                )
            forward_mass += forward_incoming
            reverse_mass += reverse_incoming
        forward = sum(
            aggregate @ transform
            for aggregate, transform in zip(forward_by_basis, self.forward_bases)
        )
        reverse = sum(
            aggregate @ transform
            for aggregate, transform in zip(reverse_by_basis, self.reverse_bases)
        )
        forward /= forward_mass.clamp_min(1.0).unsqueeze(-1)
        reverse /= reverse_mass.clamp_min(1.0).unsqueeze(-1)
        return self.norm(self.self_linear(x) + forward + reverse)


class SupervisedTransport(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_relations: int,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.conv1 = DirectedRelationLayer(input_dim, hidden_dim, num_relations)
        self.conv2 = DirectedRelationLayer(hidden_dim, hidden_dim, num_relations)
        self.conv3 = DirectedRelationLayer(hidden_dim, hidden_dim, num_relations)
        self.classifier = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = functional.relu(self.conv1(x, edge_index, edge_weight, edge_type))
        x = functional.dropout(x, p=0.5, training=self.training)
        x = functional.relu(self.conv2(x, edge_index, edge_weight, edge_type))
        x = functional.dropout(x, p=0.5, training=self.training)
        x = self.conv3(x, edge_index, edge_weight, edge_type)
        return self.classifier(x)


class ZeroShotTransport(nn.Module):
    def __init__(self, input_dim: int, n_seen: int, num_relations: int, hidden_dim: int = 64):
        super().__init__()
        self.conv1 = DirectedRelationLayer(input_dim, hidden_dim, num_relations)
        self.conv2 = DirectedRelationLayer(hidden_dim, hidden_dim, num_relations)
        self.classifier = nn.Linear(hidden_dim, n_seen)

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = functional.relu(self.conv1(x, edge_index, edge_weight, edge_type))
        x = functional.dropout(x, p=0.2, training=self.training)
        return self.conv2(x, edge_index, edge_weight, edge_type)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encode(x, edge_index, edge_weight, edge_type)
        return embedding, self.classifier(embedding)


class SupervisedBasisTransport(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_relations: int,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.conv1 = BasisDirectedRelationLayer(input_dim, hidden_dim, num_relations)
        self.conv2 = BasisDirectedRelationLayer(hidden_dim, hidden_dim, num_relations)
        self.conv3 = BasisDirectedRelationLayer(hidden_dim, hidden_dim, num_relations)
        self.classifier = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = functional.relu(self.conv1(x, edge_index, edge_weight, edge_type))
        x = functional.dropout(x, p=0.5, training=self.training)
        x = functional.relu(self.conv2(x, edge_index, edge_weight, edge_type))
        x = functional.dropout(x, p=0.5, training=self.training)
        x = self.conv3(x, edge_index, edge_weight, edge_type)
        return self.classifier(x)


class ZeroShotBasisTransport(nn.Module):
    def __init__(self, input_dim: int, n_seen: int, num_relations: int, hidden_dim: int = 64):
        super().__init__()
        self.conv1 = BasisDirectedRelationLayer(input_dim, hidden_dim, num_relations)
        self.conv2 = BasisDirectedRelationLayer(hidden_dim, hidden_dim, num_relations)
        self.classifier = nn.Linear(hidden_dim, n_seen)

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = functional.relu(self.conv1(x, edge_index, edge_weight, edge_type))
        x = functional.dropout(x, p=0.2, training=self.training)
        return self.conv2(x, edge_index, edge_weight, edge_type)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encode(x, edge_index, edge_weight, edge_type)
        return embedding, self.classifier(embedding)


def _build_supervised_model(
    model_type: str,
    input_dim: int,
    output_dim: int,
    num_relations: int = 1,
    model_options: dict[str, Any] | None = None,
) -> nn.Module:
    model_options = model_options or {}
    if model_type == "multiview_relation":
        view_dims = model_options.get("view_dims")
        if view_dims is None or sum(map(int, view_dims)) != input_dim:
            raise ValueError("multiview_relation requires view_dims summing to input_dim")
        return SupervisedMultiViewRelation(
            view_dims=view_dims,
            output_dim=output_dim,
            num_relations=num_relations,
            hidden_dim=int(model_options.get("hidden_dim", 128)),
            dropout=float(model_options.get("dropout", 0.2)),
            view_dropout=float(model_options.get("view_dropout", 0.1)),
            initial_relation_strength=model_options.get(
                "initial_relation_strength", 0.15
            ),
            initial_view_weights=model_options.get("initial_view_weights"),
            gate_delta_scale=float(model_options.get("gate_delta_scale", 1.0)),
            trainable_view_prior=bool(
                model_options.get("trainable_view_prior", True)
            ),
            gate_mode=str(model_options.get("gate_mode", "bounded")),
        )
    if model_type == "gcn":
        return SupervisedGCN(input_dim, output_dim)
    if model_type == "appnp":
        return SupervisedAPPNP(input_dim, output_dim)
    if model_type == "gcnii":
        return SupervisedGCNII(input_dim, output_dim)
    if model_type == "sage":
        return SupervisedSAGE(input_dim, output_dim)
    if model_type == "gatv2":
        return SupervisedGATv2(input_dim, output_dim)
    if model_type == "gatv2_relation":
        return SupervisedRelationGATv2(
            input_dim, output_dim, num_relations
        )
    if model_type == "transport":
        return SupervisedTransport(input_dim, output_dim, num_relations)
    if model_type == "transport_basis":
        return SupervisedBasisTransport(input_dim, output_dim, num_relations)
    raise ValueError(f"Unsupported model type: {model_type}")


def _build_zero_shot_model(
    model_type: str,
    input_dim: int,
    n_seen: int,
    num_relations: int = 1,
    model_options: dict[str, Any] | None = None,
) -> nn.Module:
    model_options = model_options or {}
    if model_type == "multiview_relation":
        view_dims = model_options.get("view_dims")
        if view_dims is None or sum(map(int, view_dims)) != input_dim:
            raise ValueError("multiview_relation requires view_dims summing to input_dim")
        return ZeroShotMultiViewRelation(
            view_dims=view_dims,
            n_seen=n_seen,
            num_relations=num_relations,
            hidden_dim=int(model_options.get("hidden_dim", 96)),
            dropout=float(model_options.get("dropout", 0.2)),
            view_dropout=float(model_options.get("view_dropout", 0.1)),
            initial_relation_strength=model_options.get(
                "initial_relation_strength", 0.15
            ),
            initial_view_weights=model_options.get("initial_view_weights"),
            gate_delta_scale=float(model_options.get("gate_delta_scale", 1.0)),
            trainable_view_prior=bool(
                model_options.get("trainable_view_prior", True)
            ),
            gate_mode=str(model_options.get("gate_mode", "bounded")),
        )
    if model_type == "gcn":
        return ZeroShotGCN(input_dim, n_seen)
    if model_type == "gatv2":
        return ZeroShotGATv2(input_dim, n_seen)
    if model_type == "gatv2_relation":
        return ZeroShotRelationGATv2(input_dim, n_seen, num_relations)
    if model_type == "transport":
        return ZeroShotTransport(input_dim, n_seen, num_relations)
    if model_type == "transport_basis":
        return ZeroShotBasisTransport(input_dim, n_seen, num_relations)
    raise ValueError(f"Unsupported model type: {model_type}")


def _transport_gate_summary(model: nn.Module, graph: GraphInputs) -> str:
    if hasattr(model, "gate_summary"):
        summary = model.gate_summary()
        relation_names = list(graph.relation_names)
        for key in ("forward_relation_gates", "reverse_relation_gates"):
            values = summary.get(key, [])
            summary[key] = {
                name: float(values[index])
                for index, name in enumerate(relation_names)
                if index < len(values)
            }
        return json.dumps(summary, sort_keys=True)
    layers = [
        layer
        for layer in (getattr(model, "conv1", None), getattr(model, "conv2", None), getattr(model, "conv3", None))
        if isinstance(layer, (DirectedRelationLayer, BasisDirectedRelationLayer))
    ]
    if not layers:
        return "{}"
    result: dict[str, dict[str, float]] = {}
    for relation, name in enumerate(graph.relation_names):
        result[name] = {
            "forward_gate": float(
                np.mean(
                    [
                        2.0 * torch.sigmoid(layer.forward_relation_gate[relation]).item()
                        for layer in layers
                    ]
                )
            ),
            "reverse_gate": float(
                np.mean(
                    [
                        2.0 * torch.sigmoid(layer.reverse_relation_gate[relation]).item()
                        for layer in layers
                    ]
                )
            ),
        }
    return json.dumps(result, sort_keys=True)


def _inverse_sqrt_class_weights(
    encoded_labels: np.ndarray,
    train_indices: np.ndarray,
    n_classes: int,
    device: torch.device,
) -> torch.Tensor:
    counts = np.bincount(encoded_labels[train_indices], minlength=n_classes).astype(np.float64)
    if np.any(counts <= 0):
        raise ValueError("Every encoded class must have at least one training example")
    weights = np.reciprocal(np.sqrt(counts))
    weights /= weights.mean()
    return torch.as_tensor(weights, dtype=torch.float32, device=device)


def _feature_matrix(nodes: pd.DataFrame) -> np.ndarray:
    features = np.stack(nodes["latent_mean"].map(np.asarray)).astype(np.float32)
    return StandardScaler().fit_transform(features).astype(np.float32)


def _method_edges(artifact: FrozenTransportGraph, method: str) -> pd.DataFrame:
    if method == "dogma":
        return artifact.edges.loc[artifact.edges["is_message_passing_edge"].astype(bool)].copy()
    if method == "mnn":
        frame = pd.read_parquet(artifact.path / "baselines" / "mnn_edges.parquet")
        return frame.rename(columns={"transition_prob": "transition_prob_mean"})
    raise ValueError(method)


def _graph_inputs(
    artifact: FrozenTransportGraph,
    method: str,
    device: torch.device,
    edge_mode: str = "symmetric",
    cross_relation_scale: float = 1.0,
    bridge_relation_scale: float = 1.0,
) -> GraphInputs:
    if edge_mode not in EDGE_MODES:
        raise ValueError(f"Unsupported edge mode: {edge_mode}")
    if cross_relation_scale < 0:
        raise ValueError("cross_relation_scale must be non-negative")
    if bridge_relation_scale < 0:
        raise ValueError("bridge_relation_scale must be non-negative")
    frame = _method_edges(artifact, method)
    if "relation_type" in frame:
        relation = frame["relation_type"].astype(str)
        if cross_relation_scale != 1.0:
            frame.loc[
                relation.str.startswith("cross_"), "transition_prob_mean"
            ] *= cross_relation_scale
        if bridge_relation_scale != 1.0:
            frame.loc[
                relation.str.endswith("_bridge"), "transition_prob_mean"
            ] *= bridge_relation_scale
    if edge_mode == "symmetric":
        edge_index, edge_weight = message_passing_edges(
            frame, len(artifact.nodes), symmetrize=True
        )
        edge_type = np.zeros(edge_index.shape[1], dtype=np.int64)
        num_relations = 1
        relation_names = ("symmetric",)
    else:
        frame = frame.loc[frame["src"].ne(frame["dst"])].copy()
        edge_index = frame[["src", "dst"]].to_numpy(dtype=np.int64).T
        edge_weight = frame["transition_prob_mean"].to_numpy(dtype=np.float32)
        if edge_mode == "directed_uncertainty":
            existence = (
                frame["existence_prob"].to_numpy(dtype=float)
                if "existence_prob" in frame
                else np.ones(len(frame), dtype=float)
            )
            conflict = (
                frame["conflict_score"].to_numpy(dtype=float)
                if "conflict_score" in frame
                else np.zeros(len(frame), dtype=float)
            )
            if {"transition_prob_q05", "transition_prob_q95"}.issubset(frame.columns):
                width = (
                    frame["transition_prob_q95"] - frame["transition_prob_q05"]
                ).to_numpy(dtype=float)
                positive = width[width > 0]
                scale = float(np.quantile(positive, 0.75)) if len(positive) else 1.0
                interval_gate = np.exp(-width / max(scale, 1e-6))
            else:
                interval_gate = np.ones(len(frame), dtype=float)
            confidence = np.clip(existence, 0.0, 1.0) * np.clip(
                1.0 - conflict, 0.0, 1.0
            ) * interval_gate
            edge_weight = edge_weight * confidence.astype(np.float32)
        if edge_mode == "directed_scalar" or "relation_type" not in frame:
            edge_type = np.zeros(len(frame), dtype=np.int64)
            num_relations = 1
            relation_names = ("scalar",)
        else:
            relations = sorted(frame["relation_type"].astype(str).unique().tolist())
            lookup = {relation: index for index, relation in enumerate(relations)}
            edge_type = frame["relation_type"].astype(str).map(lookup).to_numpy(dtype=np.int64)
            num_relations = len(relations)
            relation_names = tuple(relations)
    return GraphInputs(
        name=method,
        edge_index=torch.as_tensor(edge_index, dtype=torch.long, device=device),
        edge_weight=torch.as_tensor(edge_weight, dtype=torch.float32, device=device),
        edge_type=torch.as_tensor(edge_type, dtype=torch.long, device=device),
        num_relations=num_relations,
        relation_names=relation_names,
    )


def _fit_supervised(
    features: torch.Tensor,
    graph: GraphInputs,
    labels: np.ndarray,
    split,
    seed: int,
    epochs: int,
    *,
    allowed_classes: set[str] | None = None,
    model_type: str = "gcn",
    loss_name: str = "cross_entropy",
    selection_metric: str = "accuracy",
    learning_rate: float = 0.01,
    patience: int = 20,
    model_options: dict[str, Any] | None = None,
    return_outputs: bool = False,
) -> dict[str, Any]:
    if patience < 1:
        raise ValueError("patience must be positive")
    seed_everything(seed)
    labels = labels.astype(str)
    if allowed_classes is None:
        allowed_classes = set(labels[split.train_indices])
    encoder = LabelEncoder().fit(sorted(allowed_classes))
    encoded = np.full(len(labels), -1, dtype=np.int64)
    known = np.isin(labels, encoder.classes_)
    encoded[known] = encoder.transform(labels[known])
    train = split.train_indices[encoded[split.train_indices] >= 0]
    validation = split.validation_indices[encoded[split.validation_indices] >= 0]
    test_all = split.test_indices
    test = test_all[encoded[test_all] >= 0]
    if len(train) == 0 or len(validation) == 0 or len(test) == 0:
        raise ValueError("Split has no evaluable cells after class visibility filtering")
    y = torch.as_tensor(encoded, dtype=torch.long, device=features.device)
    train_tensor = torch.as_tensor(train, dtype=torch.long, device=features.device)
    validation_tensor = torch.as_tensor(validation, dtype=torch.long, device=features.device)
    test_tensor = torch.as_tensor(test, dtype=torch.long, device=features.device)
    model = _build_supervised_model(
        model_type,
        features.shape[1],
        len(encoder.classes_),
        graph.num_relations,
        model_options=model_options,
    ).to(features.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=5e-4)
    class_weights = None
    if loss_name in {
        "balanced_cross_entropy",
        "balanced_label_smoothing",
        "balanced_focal",
    }:
        class_weights = _inverse_sqrt_class_weights(
            encoded, train, len(encoder.classes_), features.device
        )
    elif loss_name not in {"cross_entropy", "label_smoothing"}:
        raise ValueError(f"Unsupported supervised loss: {loss_name}")
    if selection_metric not in {"accuracy", "macro_f1"}:
        raise ValueError(f"Unsupported selection metric: {selection_metric}")
    best_state: dict[str, torch.Tensor] | None = None
    best_validation = -math.inf
    best_validation_accuracy = np.nan
    best_validation_macro_f1 = np.nan
    best_epoch = 0
    stale = 0
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(features, graph.edge_index, graph.edge_weight, graph.edge_type)
        train_logits = logits[train_tensor]
        train_labels = y[train_tensor]
        if loss_name == "balanced_focal":
            per_cell_loss = functional.cross_entropy(
                train_logits,
                train_labels,
                weight=class_weights,
                reduction="none",
            )
            true_probability = train_logits.softmax(dim=1).gather(
                1, train_labels.unsqueeze(1)
            ).squeeze(1)
            loss = ((1.0 - true_probability).pow(1.5) * per_cell_loss).mean()
        else:
            loss = functional.cross_entropy(
                train_logits,
                train_labels,
                weight=class_weights,
                label_smoothing=(0.1 if "label_smoothing" in loss_name else 0.0),
            )
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = model(features, graph.edge_index, graph.edge_weight, graph.edge_type)
            validation_prediction = logits[validation_tensor].argmax(dim=1)
            validation_accuracy = validation_prediction.eq(y[validation_tensor]).float().mean().item()
            validation_macro_f1 = f1_score(
                y[validation_tensor].cpu().numpy(),
                validation_prediction.cpu().numpy(),
                average="macro",
                zero_division=0,
            )
        validation_score = (
            validation_macro_f1 if selection_metric == "macro_f1" else validation_accuracy
        )
        if validation_score > best_validation + 1e-6:
            best_validation = validation_score
            best_validation_accuracy = validation_accuracy
            best_validation_macro_f1 = validation_macro_f1
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_logits = model(
            features, graph.edge_index, graph.edge_weight, graph.edge_type
        )[test_tensor]
        prediction = test_logits.argmax(dim=1).cpu().numpy()
    truth = encoded[test]
    result: dict[str, Any] = {
        "accuracy": float(accuracy_score(truth, prediction)),
        "macro_f1": float(f1_score(truth, prediction, average="macro", zero_division=0)),
        "validation_accuracy": float(best_validation_accuracy),
        "validation_macro_f1": float(best_validation_macro_f1),
        "validation_selection_score": float(best_validation),
        "test_cells": int(len(test)),
        "test_cell_coverage": float(len(test) / len(test_all)),
        "classes_trained": int(len(encoder.classes_)),
        "model_type": model_type,
        "loss_name": loss_name,
        "selection_metric": selection_metric,
        "learning_rate": float(learning_rate),
        "patience": int(patience),
        "best_epoch": int(best_epoch),
        "epochs_ran": int(epoch),
        "elapsed_seconds": float(time.perf_counter() - start),
        "relation_gates": _transport_gate_summary(model, graph),
    }
    if return_outputs:
        result.update(
            {
                "output_indices": test.copy(),
                "output_classes": encoder.classes_.copy(),
                "output_truth": truth.copy(),
                "output_probabilities": test_logits.softmax(dim=1).cpu().numpy(),
            }
        )
    return result


def _fit_zero_shot(
    features: torch.Tensor,
    graph: GraphInputs,
    labels: np.ndarray,
    seen_classes: tuple[str, ...],
    unseen_classes: tuple[str, ...],
    seed: int,
    epochs: int,
    *,
    model_type: str = "gcn",
    learning_rate: float = 0.01,
    evaluation_indices: np.ndarray | None = None,
    training_indices: np.ndarray | None = None,
    model_options: dict[str, Any] | None = None,
) -> dict[str, float | int | str]:
    seed_everything(seed)
    labels = labels.astype(str)
    seen_indices = np.flatnonzero(np.isin(labels, seen_classes))
    if training_indices is not None:
        seen_indices = np.intersect1d(
            seen_indices,
            np.asarray(training_indices, dtype=np.int64),
            assume_unique=True,
        )
    unseen_indices = np.flatnonzero(np.isin(labels, unseen_classes))
    if evaluation_indices is not None:
        unseen_indices = np.intersect1d(
            unseen_indices,
            np.asarray(evaluation_indices, dtype=np.int64),
            assume_unique=True,
        )
    if unseen_indices.size == 0:
        raise ValueError("Zero-shot evaluation subset contains no unseen cells")
    seen_encoder = LabelEncoder().fit(list(seen_classes))
    seen_y = seen_encoder.transform(labels[seen_indices])
    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    validation_parts: list[np.ndarray] = []
    for class_id in range(len(seen_classes)):
        class_indices = seen_indices[seen_y == class_id]
        class_indices = class_indices[rng.permutation(len(class_indices))]
        n_validation = 0 if len(class_indices) == 1 else max(1, int(round(0.20 * len(class_indices))))
        validation_parts.append(class_indices[:n_validation])
        train_parts.append(class_indices[n_validation:])
    train = np.concatenate(train_parts)
    validation = np.concatenate(validation_parts)
    encoded = np.full(len(labels), -1, dtype=np.int64)
    encoded[seen_indices] = seen_encoder.transform(labels[seen_indices])
    y = torch.as_tensor(encoded, dtype=torch.long, device=features.device)
    train_tensor = torch.as_tensor(train, dtype=torch.long, device=features.device)
    validation_tensor = torch.as_tensor(validation, dtype=torch.long, device=features.device)
    model = _build_zero_shot_model(
        model_type,
        features.shape[1],
        len(seen_classes),
        graph.num_relations,
        model_options=model_options,
    ).to(features.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=5e-4)
    best_state: dict[str, torch.Tensor] | None = None
    best_validation = -math.inf
    stale = 0
    start = time.perf_counter()
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        _, logits = model(
            features, graph.edge_index, graph.edge_weight, graph.edge_type
        )
        loss = functional.cross_entropy(logits[train_tensor], y[train_tensor])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            _, logits = model(
                features, graph.edge_index, graph.edge_weight, graph.edge_type
            )
            accuracy = logits[validation_tensor].argmax(1).eq(y[validation_tensor]).float().mean().item()
        if accuracy > best_validation + 1e-6:
            best_validation = accuracy
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 20:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        embedding = model.encode(
            features, graph.edge_index, graph.edge_weight, graph.edge_type
        )
        embedding = functional.normalize(embedding, dim=1)
        prototypes = []
        for class_id in range(len(seen_classes)):
            class_train = train[encoded[train] == class_id]
            prototype = embedding[
                torch.as_tensor(class_train, dtype=torch.long, device=features.device)
            ].mean(dim=0)
            prototypes.append(functional.normalize(prototype, dim=0))
        prototype_matrix = torch.stack(prototypes)
        unseen_tensor = torch.as_tensor(unseen_indices, dtype=torch.long, device=features.device)
        assignments = (embedding[unseen_tensor] @ prototype_matrix.T).argmax(dim=1).cpu().numpy()
    truth = labels[unseen_indices]
    return {
        "ari": float(adjusted_rand_score(truth, assignments)),
        "ami": float(adjusted_mutual_info_score(truth, assignments)),
        "validation_seen_accuracy": float(best_validation),
        "unseen_cells": int(len(unseen_indices)),
        "seen_classes": int(len(seen_classes)),
        "unseen_classes": int(len(unseen_classes)),
        "unseen_classes_evaluated": int(len(np.unique(truth))),
        "model_type": model_type,
        "learning_rate": float(learning_rate),
        "elapsed_seconds": float(time.perf_counter() - start),
        "relation_gates": _transport_gate_summary(model, graph),
    }


def _cluster(
    artifact: FrozenTransportGraph,
    method: str,
    seed: int,
) -> dict[str, float]:
    frame = _method_edges(artifact, method)
    pairs: dict[tuple[int, int], float] = {}
    for src, dst, weight in frame[["src", "dst", "transition_prob_mean"]].itertuples(index=False):
        if int(src) == int(dst):
            continue
        key = tuple(sorted((int(src), int(dst))))
        pairs[key] = max(pairs.get(key, 0.0), float(weight))
    graph = ig.Graph(n=len(artifact.nodes), edges=list(pairs), directed=False)
    weights = list(pairs.values())
    partition = leidenalg.find_partition(
        graph,
        leidenalg.RBConfigurationVertexPartition,
        weights=weights,
        resolution_parameter=1.0,
        seed=seed,
    )
    truth = artifact.nodes["cell_type"].astype(str).to_numpy()
    membership = np.asarray(partition.membership)
    return {
        "ari": float(adjusted_rand_score(truth, membership)),
        "ami": float(adjusted_mutual_info_score(truth, membership)),
        "clusters": int(len(partition)),
    }


def _weighted_fraction(weights: np.ndarray, mask: np.ndarray) -> float:
    return float(weights[mask].sum() / max(weights.sum(), 1e-12))


def biological_graph_metrics(
    artifact: FrozenTransportGraph,
    method: str,
) -> dict[str, float | int | None]:
    edges = _method_edges(artifact, method)
    nodes = artifact.nodes
    src = edges["src"].to_numpy(dtype=int)
    dst = edges["dst"].to_numpy(dtype=int)
    weights = edges["transition_prob_mean"].to_numpy(dtype=float)
    cell_type = nodes["cell_type"].astype(str).to_numpy()
    tissue = nodes["tissue"].astype(str).to_numpy()
    donor = nodes["donor"].astype(str).to_numpy()
    batch = nodes["batch"].astype(str).to_numpy()
    domain = nodes["domain"].astype(str).to_numpy()
    species = nodes["species"].astype(str).to_numpy()
    same_type = cell_type[src] == cell_type[dst]
    cross_domain = domain[src] != domain[dst]
    cross_species = species[src] != species[dst]
    within_type = same_type
    counts = pd.Series(cell_type).value_counts()
    rare_classes = set(counts[counts <= max(25, int(np.quantile(counts, 0.25)))].index)
    rare_nodes = np.flatnonzero(np.isin(cell_type, list(rare_classes)))
    same_type_sources = set(src[same_type].tolist())
    rare_retained = np.mean([int(node in same_type_sources) for node in rare_nodes]) if len(rare_nodes) else np.nan
    output: dict[str, float | int | None] = {
        "directed_edges": int(len(edges)),
        "cell_type_homophily_weighted": _weighted_fraction(weights, same_type),
        "tissue_homophily_weighted": _weighted_fraction(weights, tissue[src] == tissue[dst]),
        "batch_mixing_within_cell_type": _weighted_fraction(weights[within_type], batch[src][within_type] != batch[dst][within_type]) if within_type.any() else np.nan,
        "donor_mixing_within_cell_type": _weighted_fraction(weights[within_type], donor[src][within_type] != donor[dst][within_type]) if within_type.any() else np.nan,
        "cross_domain_mass": _weighted_fraction(weights, cross_domain),
        "cross_domain_cell_type_agreement": _weighted_fraction(weights[cross_domain], same_type[cross_domain]) if cross_domain.any() else np.nan,
        "cross_species_mass": _weighted_fraction(weights, cross_species),
        "cross_species_cell_type_agreement": _weighted_fraction(weights[cross_species], same_type[cross_species]) if cross_species.any() else np.nan,
        "rare_state_same_type_neighbor_coverage": float(rare_retained),
        "rare_classes": int(len(rare_classes)),
    }
    if method == "dogma":
        output["mean_90pct_edge_interval_width"] = float(
            (edges["transition_prob_q95"] - edges["transition_prob_q05"]).mean()
        )
    ontology_path = Path(artifact.manifest["ontology"]["path"])
    ontology = OntologyIndex.from_owl(ontology_path)
    terms = nodes["cell_type_ontology_term_id"].astype(str).to_numpy()
    pair_cache: dict[tuple[str, str], bool] = {}
    compatible = np.zeros(len(edges), dtype=bool)
    evaluable = np.zeros(len(edges), dtype=bool)
    for index, (left, right) in enumerate(zip(terms[src], terms[dst])):
        key = tuple(sorted((left, right)))
        if left not in ontology.nodes or right not in ontology.nodes:
            continue
        evaluable[index] = True
        if key not in pair_cache:
            pair_cache[key] = ontology.distance(left, right, 2) is not None
        compatible[index] = pair_cache[key]
    if evaluable.any():
        output["ontology_violation_mass"] = _weighted_fraction(
            weights[evaluable], ~compatible[evaluable]
        )
    time = pd.to_numeric(nodes["mean_pseudotime"], errors="coerce").to_numpy(dtype=float)
    time_mask = np.isfinite(time[src]) & np.isfinite(time[dst])
    if time_mask.any():
        output["weak_pseudotime_forward_mass"] = _weighted_fraction(
            weights[time_mask], time[dst[time_mask]] >= time[src[time_mask]]
        )
        output["weak_pseudotime_mean_delta"] = float(
            np.average(time[dst[time_mask]] - time[src[time_mask]], weights=weights[time_mask])
        )
    return output


def _mean_ci(values: pd.Series) -> tuple[float, float]:
    values = values.dropna().astype(float)
    if len(values) == 0:
        return np.nan, np.nan
    mean = float(values.mean())
    if len(values) == 1:
        return mean, 0.0
    return mean, float(1.96 * values.std(ddof=1) / math.sqrt(len(values)))


def _markdown_summary(summary: dict[str, Any]) -> str:
    lines = ["# DOGMA versus MNN benchmark", ""]
    lines.append(
        "Frozen graphs are evaluated without task-specific edge search. "
        f"Model: {summary['model_type']}; metadata loss: {summary['metadata_loss']}; "
        f"learning rate: {summary['learning_rate']}; "
        "values are mean +/- 95% CI half-width."
    )
    lines.append("")
    lines.append("| Benchmark | Method | Cell type acc | Dev. stage acc | Metadata avg | Zero-shot ARI | Clustering ARI | Clustering AMI |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for row in summary["paper_table"]:
        lines.append(
            "| {benchmark} | {method} | {cell_type_accuracy} | {development_stage_accuracy} | {metadata_average} | {zero_shot_ari} | {clustering_ari} | {clustering_ami} |".format(**row)
        )
    lines.extend(["", "## Donor-held-out cell type", ""])
    lines.append("| Benchmark | Method | Accuracy | Macro F1 | Test-cell coverage |")
    lines.append("|---|---|---:|---:|---:|")
    for row in summary["donor_held_out_table"]:
        lines.append(
            "| {benchmark} | {method} | {accuracy} | {macro_f1} | {test_cell_coverage} |".format(**row)
        )
    lines.extend(["", "## Biological graph audits", ""])
    lines.append("| Benchmark | Method | Cell-type homophily | Donor mixing within type | Ontology violation mass | Weak-time forward mass | Rare-state coverage |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for row in summary["biological_table"]:
        lines.append(
            "| {benchmark} | {method} | {cell_type_homophily_weighted} | {donor_mixing_within_cell_type} | {ontology_violation_mass} | {weak_pseudotime_forward_mass} | {rare_state_same_type_neighbor_coverage} |".format(**row)
        )
    lines.extend(["", "## Reliability negative controls", ""])
    lines.append("| Benchmark | Evidence | Observed reliability | Permuted reliability | Delta |")
    lines.append("|---|---|---:|---:|---:|")
    for row in summary["calibration_controls"]:
        lines.append(
            "| {benchmark} | {evidence} | {observed} | {permuted} | {delta} |".format(**row)
        )
    lines.extend(["", "## Claim boundary", ""])
    lines.append(
        "These local data support static graph reuse and one weak expression-derived pseudotime diagnostic only. They do not validate physical-time velocity, lineage transport, causal perturbation response, or absolute growth/death."
    )
    return "\n".join(lines) + "\n"


def run_benchmarks(
    artifact_paths: list[Path],
    output_dir: Path,
    *,
    seeds: list[int],
    epochs: int = 100,
    device_name: str = "cuda:0",
    model_type: str = "gcn",
    metadata_loss: str = "cross_entropy",
    learning_rate: float = 0.01,
    edge_mode: str = "symmetric",
    cross_relation_scale: float = 1.0,
    bridge_relation_scale: float = 1.0,
) -> dict[str, Any]:
    if model_type not in MODEL_TYPES:
        raise ValueError(f"Unsupported model type: {model_type}")
    if metadata_loss not in METADATA_LOSSES:
        raise ValueError(f"Unsupported metadata loss: {metadata_loss}")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if edge_mode not in EDGE_MODES:
        raise ValueError(f"Unsupported edge mode: {edge_mode}")
    if cross_relation_scale < 0:
        raise ValueError("cross_relation_scale must be non-negative")
    if bridge_relation_scale < 0:
        raise ValueError("bridge_relation_scale must be non-negative")
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)
    supervised_rows: list[dict[str, Any]] = []
    zero_shot_rows: list[dict[str, Any]] = []
    clustering_rows: list[dict[str, Any]] = []
    donor_rows: list[dict[str, Any]] = []
    biological_rows: list[dict[str, Any]] = []

    for artifact_path in artifact_paths:
        artifact = FrozenTransportGraph.load(artifact_path, verify_hashes=False)
        benchmark = str(artifact.manifest["benchmark"])
        print(f"[{benchmark}] loading frozen graph", flush=True)
        features_np = _feature_matrix(artifact.nodes)
        features = torch.as_tensor(features_np, dtype=torch.float32, device=device)
        graphs = {
            method: _graph_inputs(
                artifact,
                method,
                device,
                edge_mode=edge_mode,
                cross_relation_scale=(cross_relation_scale if method == "dogma" else 1.0),
                bridge_relation_scale=(bridge_relation_scale if method == "dogma" else 1.0),
            )
            for method in ("mnn", "dogma")
        }
        paper_split = _fixed_split(
            artifact.nodes,
            "paper_split",
            int(artifact.manifest["seed"]),
            str(artifact.manifest["split_protocols"]["paper"]),
        )
        donor_split = _fixed_split(
            artifact.nodes,
            "donor_split",
            int(artifact.manifest["seed"]),
            str(artifact.manifest["split_protocols"]["donor"]),
        )
        for method in ("mnn", "dogma"):
            biological_rows.append(
                {"benchmark": benchmark, "method": method, **biological_graph_metrics(artifact, method)}
            )
            for seed in seeds:
                print(f"[{benchmark}] method={method} seed={seed}", flush=True)
                for task in PAPER_TASKS:
                    labels = artifact.nodes[task].astype(str).to_numpy()
                    is_metadata = task in METADATA_TASKS
                    metrics = _fit_supervised(
                        features,
                        graphs[method],
                        labels,
                        paper_split,
                        seed,
                        epochs,
                        model_type=model_type,
                        loss_name=(
                            metadata_loss
                            if is_metadata
                            else "cross_entropy"
                        ),
                        selection_metric=("macro_f1" if is_metadata else "accuracy"),
                        learning_rate=learning_rate,
                    )
                    supervised_rows.append(
                        {"benchmark": benchmark, "method": method, "seed": seed, "task": task, **metrics}
                    )
                    print(
                        f"  supervised {task}: accuracy={metrics['accuracy']:.4f}",
                        flush=True,
                    )
                labels = artifact.nodes["cell_type"].astype(str).to_numpy()
                zero_metrics = _fit_zero_shot(
                    features,
                    graphs[method],
                    labels,
                    tuple(artifact.manifest["seen_classes"]),
                    tuple(artifact.manifest["unseen_classes"]),
                    seed,
                    epochs,
                    model_type=model_type,
                    learning_rate=learning_rate,
                )
                zero_shot_rows.append(
                    {"benchmark": benchmark, "method": method, "seed": seed, **zero_metrics}
                )
                print(f"  strict zero-shot: ARI={zero_metrics['ari']:.4f}", flush=True)
                clustering_rows.append(
                    {"benchmark": benchmark, "method": method, "seed": seed, **_cluster(artifact, method, seed)}
                )
                allowed = set(labels[donor_split.train_indices])
                donor_metrics = _fit_supervised(
                    features,
                    graphs[method],
                    labels,
                    donor_split,
                    seed,
                    epochs,
                    allowed_classes=allowed,
                    model_type=model_type,
                    learning_rate=learning_rate,
                )
                donor_rows.append(
                    {"benchmark": benchmark, "method": method, "seed": seed, **donor_metrics}
                )
                print(
                    f"  donor held out: accuracy={donor_metrics['accuracy']:.4f}",
                    flush=True,
                )
        del features, graphs
        if device.type == "cuda":
            torch.cuda.empty_cache()

    supervised = pd.DataFrame(supervised_rows)
    zero_shot = pd.DataFrame(zero_shot_rows)
    clustering = pd.DataFrame(clustering_rows)
    donor = pd.DataFrame(donor_rows)
    biological = pd.DataFrame(biological_rows)
    supervised.to_csv(output_dir / "supervised_seed_metrics.csv", index=False)
    zero_shot.to_csv(output_dir / "zero_shot_seed_metrics.csv", index=False)
    clustering.to_csv(output_dir / "clustering_seed_metrics.csv", index=False)
    donor.to_csv(output_dir / "donor_held_out_seed_metrics.csv", index=False)
    biological.to_csv(output_dir / "biological_graph_metrics.csv", index=False)

    paper_table: list[dict[str, str]] = []
    donor_table: list[dict[str, str]] = []
    for benchmark in sorted(supervised["benchmark"].unique()):
        for method in ("mnn", "dogma"):
            subset = supervised.loc[
                supervised["benchmark"].eq(benchmark) & supervised["method"].eq(method)
            ]
            per_seed = subset.pivot(index="seed", columns="task", values="accuracy")
            per_seed["metadata_average"] = per_seed[sorted(METADATA_TASKS)].mean(axis=1)
            zero = zero_shot.loc[
                zero_shot["benchmark"].eq(benchmark) & zero_shot["method"].eq(method), "ari"
            ]
            cluster_subset = clustering.loc[
                clustering["benchmark"].eq(benchmark) & clustering["method"].eq(method)
            ]
            values: dict[str, tuple[float, float]] = {
                "cell_type_accuracy": _mean_ci(per_seed["cell_type"]),
                "development_stage_accuracy": _mean_ci(per_seed["development_stage"]),
                "metadata_average": _mean_ci(per_seed["metadata_average"]),
                "zero_shot_ari": _mean_ci(zero),
                "clustering_ari": _mean_ci(cluster_subset["ari"]),
                "clustering_ami": _mean_ci(cluster_subset["ami"]),
            }
            paper_table.append(
                {
                    "benchmark": benchmark,
                    "method": method,
                    **{
                        key: f"{mean:.4f} +/- {ci:.4f}"
                        for key, (mean, ci) in values.items()
                    },
                }
            )
            donor_subset = donor.loc[
                donor["benchmark"].eq(benchmark) & donor["method"].eq(method)
            ]
            donor_values = {
                "accuracy": _mean_ci(donor_subset["accuracy"]),
                "macro_f1": _mean_ci(donor_subset["macro_f1"]),
                "test_cell_coverage": _mean_ci(donor_subset["test_cell_coverage"]),
            }
            donor_table.append(
                {
                    "benchmark": benchmark,
                    "method": method,
                    **{
                        key: f"{mean:.4f} +/- {ci:.4f}"
                        for key, (mean, ci) in donor_values.items()
                    },
                }
            )

    biological_table: list[dict[str, str]] = []
    biological_columns = (
        "cell_type_homophily_weighted",
        "donor_mixing_within_cell_type",
        "ontology_violation_mass",
        "weak_pseudotime_forward_mass",
        "rare_state_same_type_neighbor_coverage",
    )
    for row in biological.to_dict(orient="records"):
        biological_table.append(
            {
                "benchmark": str(row["benchmark"]),
                "method": str(row["method"]),
                **{
                    column: (
                        "NA"
                        if pd.isna(row.get(column))
                        else f"{float(row[column]):.4f}"
                    )
                    for column in biological_columns
                },
            }
        )

    calibration_controls: list[dict[str, str]] = []
    for artifact_path in artifact_paths:
        audit = json.loads((artifact_path / "audit_report.json").read_text(encoding="utf-8"))
        benchmark = str(audit["benchmark"])
        ontology = audit["support_diagnostics"]["ontology"]
        calibration_controls.append(
            {
                "benchmark": benchmark,
                "evidence": "ontology labels",
                "observed": f"{ontology['reliability_mean']:.4f}",
                "permuted": f"{ontology['permuted_label_reliability_mean']:.4f}",
                "delta": f"{ontology['reliability_drop_under_permutation']:.4f}",
            }
        )
        pseudotime = audit["support_diagnostics"]["weak_pseudotime"]
        if pseudotime.get("enabled"):
            calibration_controls.append(
                {
                    "benchmark": benchmark,
                    "evidence": "weak pseudotime",
                    "observed": f"{pseudotime['mean']:.4f}",
                    "permuted": f"{pseudotime['permuted_time_reliability_mean']:.4f}",
                    "delta": f"{pseudotime['reliability_drop_under_permutation']:.4f}",
                }
            )

    supervised_pairs = supervised.pivot_table(
        index=["benchmark", "seed", "task"],
        columns="method",
        values="accuracy",
    ).reset_index()
    supervised_pairs["dogma_minus_mnn"] = supervised_pairs["dogma"] - supervised_pairs["mnn"]
    paired_deltas = (
        supervised_pairs.groupby(["benchmark", "task"])["dogma_minus_mnn"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    paired_deltas["ci95_half_width"] = (
        1.96 * paired_deltas["std"] / np.sqrt(paired_deltas["count"])
    ).fillna(0.0)
    paired_deltas.to_csv(output_dir / "paired_supervised_deltas.csv", index=False)

    summary = {
        "device": str(device),
        "model_type": model_type,
        "metadata_loss": metadata_loss,
        "learning_rate": float(learning_rate),
        "edge_mode": edge_mode,
        "cross_relation_scale": float(cross_relation_scale),
        "bridge_relation_scale": float(bridge_relation_scale),
        "metadata_selection_metric": "macro_f1",
        "seeds": seeds,
        "epochs_max": epochs,
        "paper_table": paper_table,
        "donor_held_out_table": donor_table,
        "biological_table": biological_table,
        "calibration_controls": calibration_controls,
        "paired_supervised_deltas": paired_deltas.to_dict(orient="records"),
        "frozen_before_evaluation": True,
        "task_specific_edge_search": False,
        "biological_metrics": biological.to_dict(orient="records"),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    (output_dir / "REPORT.md").write_text(_markdown_summary(summary), encoding="utf-8")
    return summary
