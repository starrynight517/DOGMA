"""Fuse multiple feature views and propagate relation-specific graph signals."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as functional
from torch import nn


class MultiViewEncoder(nn.Module):
    """Project heterogeneous cell representations and learn per-cell view gates."""

    def __init__(
        self,
        view_dims: Sequence[int],
        hidden_dim: int,
        dropout: float = 0.2,
        view_dropout: float = 0.1,
        initial_view_weights: Sequence[float] | None = None,
        gate_delta_scale: float = 1.0,
        trainable_view_prior: bool = True,
        gate_mode: str = "bounded",
    ) -> None:
        super().__init__()
        self.view_dims = tuple(int(dim) for dim in view_dims)
        if not self.view_dims or any(dim <= 0 for dim in self.view_dims):
            raise ValueError("view_dims must contain positive dimensions")
        if not 0.0 <= view_dropout < 1.0:
            raise ValueError("view_dropout must be in [0, 1)")
        if gate_delta_scale < 0.0:
            raise ValueError("gate_delta_scale must be non-negative")
        if gate_mode not in {"bounded", "legacy"}:
            raise ValueError("gate_mode must be 'bounded' or 'legacy'")
        self.view_dropout = float(view_dropout)
        self.gate_delta_scale = float(gate_delta_scale)
        self.gate_mode = gate_mode
        self.projectors = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for dim in self.view_dims
            ]
        )
        self.gate_network = nn.Sequential(
            nn.LayerNorm(hidden_dim * len(self.view_dims)),
            nn.Linear(hidden_dim * len(self.view_dims), hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, len(self.view_dims)),
        )
        if initial_view_weights is None:
            prior = torch.full((len(self.view_dims),), 1.0 / len(self.view_dims))
        else:
            prior = torch.as_tensor(tuple(initial_view_weights), dtype=torch.float32)
            if prior.shape != (len(self.view_dims),) or bool((prior <= 0.0).any()):
                raise ValueError("initial_view_weights must be positive and match view_dims")
            prior = prior / prior.sum()
        self.view_prior = nn.Parameter(
            prior.log(), requires_grad=bool(trainable_view_prior)
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.last_mean_gates: torch.Tensor | None = None
        if gate_mode == "bounded":
            nn.init.zeros_(self.gate_network[-1].weight)
            nn.init.zeros_(self.gate_network[-1].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        expected = sum(self.view_dims)
        if features.ndim != 2 or features.shape[1] != expected:
            raise ValueError(
                f"Expected a [n_cells, {expected}] feature matrix, got {tuple(features.shape)}"
            )
        chunks = torch.split(features, self.view_dims, dim=1)
        projected = [projector(chunk) for projector, chunk in zip(self.projectors, chunks)]
        context = torch.cat(projected, dim=1)
        raw_delta = self.gate_network(context)
        gate_delta = (
            self.gate_delta_scale * raw_delta.tanh()
            if self.gate_mode == "bounded"
            else raw_delta
        )
        logits = gate_delta + self.view_prior
        if self.training and self.view_dropout > 0.0 and len(projected) > 1:
            keep = torch.rand(len(projected), device=features.device) >= self.view_dropout
            if not bool(keep.any()):
                keep[torch.randint(len(projected), (1,), device=features.device)] = True
            logits = logits.masked_fill(~keep.unsqueeze(0), torch.finfo(logits.dtype).min)
        gates = logits.softmax(dim=1)
        self.last_mean_gates = gates.detach().mean(dim=0)
        stacked = torch.stack(projected, dim=1)
        return self.output_norm((stacked * gates.unsqueeze(-1)).sum(dim=1))


class ResidualMultiRelationLayer(nn.Module):
    """Directed relation propagation with an identity path and learnable weak gates."""

    def __init__(
        self,
        hidden_dim: int,
        num_relations: int,
        dropout: float = 0.2,
        initial_relation_strength: float | Sequence[float] = 0.15,
    ) -> None:
        super().__init__()
        if num_relations <= 0:
            raise ValueError("num_relations must be positive")
        self.num_relations = int(num_relations)
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.forward_transforms = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_relations)]
        )
        self.reverse_transforms = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_relations)]
        )
        self.node_gate = nn.Linear(hidden_dim, 2 * num_relations)
        if isinstance(initial_relation_strength, Sequence):
            strengths = tuple(float(value) for value in initial_relation_strength)
            if len(strengths) != num_relations:
                raise ValueError(
                    "initial_relation_strength must have one value per relation"
                )
        else:
            strengths = (float(initial_relation_strength),) * num_relations
        if any(not 0.0 < value < 1.0 for value in strengths):
            raise ValueError("initial relation strengths must be in (0, 1)")
        initial_logits = torch.tensor(
            [math.log(value / (1.0 - value)) for value in strengths],
            dtype=torch.float32,
        )
        self.forward_relation_gate = nn.Parameter(
            initial_logits.clone()
        )
        self.reverse_relation_gate = nn.Parameter(
            initial_logits.clone()
        )
        self.dropout = nn.Dropout(dropout)
        nn.init.zeros_(self.node_gate.weight)
        nn.init.zeros_(self.node_gate.bias)

    @staticmethod
    def _aggregate(
        features: torch.Tensor,
        source: torch.Tensor,
        target: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        aggregate = features.new_zeros(features.shape)
        aggregate.index_add_(0, target, features[source] * weights.unsqueeze(1))
        mass = weights.new_zeros(features.shape[0])
        mass.index_add_(0, target, weights)
        return aggregate / mass.clamp_min(1e-8).unsqueeze(1)

    def forward(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None,
    ) -> torch.Tensor:
        if edge_type is None:
            edge_type = torch.zeros(
                edge_index.shape[1], dtype=torch.long, device=edge_index.device
            )
        normalized = self.input_norm(features)
        source, target = edge_index
        node_gates = self.node_gate(normalized).tanh().chunk(2, dim=1)
        update = torch.zeros_like(features)
        for relation in range(self.num_relations):
            mask = edge_type == relation
            if not bool(mask.any()):
                continue
            weights = edge_weight[mask].clamp_min(0.0)
            forward = self._aggregate(
                normalized, source[mask], target[mask], weights
            )
            reverse = self._aggregate(
                normalized, target[mask], source[mask], weights
            )
            forward_gate = torch.sigmoid(
                self.forward_relation_gate[relation] + node_gates[0][:, relation]
            ).unsqueeze(1)
            reverse_gate = torch.sigmoid(
                self.reverse_relation_gate[relation] + node_gates[1][:, relation]
            ).unsqueeze(1)
            update = update + forward_gate * self.forward_transforms[relation](forward)
            update = update + reverse_gate * self.reverse_transforms[relation](reverse)
        return self.output_norm(features + self.dropout(update))


class _MultiViewRelationBase(nn.Module):
    def __init__(
        self,
        view_dims: Sequence[int],
        num_relations: int,
        hidden_dim: int,
        dropout: float,
        view_dropout: float,
        initial_relation_strength: float | Sequence[float],
        initial_view_weights: Sequence[float] | None,
        gate_delta_scale: float,
        trainable_view_prior: bool,
        gate_mode: str,
    ) -> None:
        super().__init__()
        self.view_encoder = MultiViewEncoder(
            view_dims,
            hidden_dim,
            dropout=dropout,
            view_dropout=view_dropout,
            initial_view_weights=initial_view_weights,
            gate_delta_scale=gate_delta_scale,
            trainable_view_prior=trainable_view_prior,
            gate_mode=gate_mode,
        )
        self.conv1 = ResidualMultiRelationLayer(
            hidden_dim,
            num_relations,
            dropout=dropout,
            initial_relation_strength=initial_relation_strength,
        )
        self.conv2 = ResidualMultiRelationLayer(
            hidden_dim,
            num_relations,
            dropout=dropout,
            initial_relation_strength=initial_relation_strength,
        )
        self.dropout = float(dropout)

    def encode(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> torch.Tensor:
        base = self.view_encoder(features)
        hidden = functional.gelu(self.conv1(base, edge_index, edge_weight, edge_type))
        hidden = functional.dropout(hidden, p=self.dropout, training=self.training)
        hidden = self.conv2(hidden, edge_index, edge_weight, edge_type)
        return hidden + base

    def gate_summary(self) -> dict[str, list[float]]:
        view_gates = self.view_encoder.last_mean_gates
        return {
            "view_gates": (
                view_gates.detach().cpu().tolist()
                if view_gates is not None
                else self.view_encoder.view_prior.softmax(dim=0).detach().cpu().tolist()
            ),
            "forward_relation_gates": torch.stack(
                [layer.forward_relation_gate.sigmoid() for layer in (self.conv1, self.conv2)]
            )
            .mean(dim=0)
            .detach()
            .cpu()
            .tolist(),
            "reverse_relation_gates": torch.stack(
                [layer.reverse_relation_gate.sigmoid() for layer in (self.conv1, self.conv2)]
            )
            .mean(dim=0)
            .detach()
            .cpu()
            .tolist(),
        }


class SupervisedMultiViewRelation(_MultiViewRelationBase):
    def __init__(
        self,
        view_dims: Sequence[int],
        output_dim: int,
        num_relations: int,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        view_dropout: float = 0.1,
        initial_relation_strength: float | Sequence[float] = 0.15,
        initial_view_weights: Sequence[float] | None = None,
        gate_delta_scale: float = 1.0,
        trainable_view_prior: bool = True,
        gate_mode: str = "bounded",
    ) -> None:
        super().__init__(
            view_dims,
            num_relations,
            hidden_dim,
            dropout,
            view_dropout,
            initial_relation_strength,
            initial_view_weights,
            gate_delta_scale,
            trainable_view_prior,
            gate_mode,
        )
        self.classifier = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.classifier(self.encode(features, edge_index, edge_weight, edge_type))


class ZeroShotMultiViewRelation(_MultiViewRelationBase):
    def __init__(
        self,
        view_dims: Sequence[int],
        n_seen: int,
        num_relations: int,
        hidden_dim: int = 96,
        dropout: float = 0.2,
        view_dropout: float = 0.1,
        initial_relation_strength: float | Sequence[float] = 0.15,
        initial_view_weights: Sequence[float] | None = None,
        gate_delta_scale: float = 1.0,
        trainable_view_prior: bool = True,
        gate_mode: str = "bounded",
    ) -> None:
        super().__init__(
            view_dims,
            num_relations,
            hidden_dim,
            dropout,
            view_dropout,
            initial_relation_strength,
            initial_view_weights,
            gate_delta_scale,
            trainable_view_prior,
            gate_mode,
        )
        self.classifier = nn.Linear(hidden_dim, n_seen)

    def forward(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encode(features, edge_index, edge_weight, edge_type)
        return embedding, self.classifier(embedding)
