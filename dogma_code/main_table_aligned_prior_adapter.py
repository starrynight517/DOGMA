"""Parameter-free prior adapter for main-table-aligned embedding controls.

The adapter preserves each baseline's native embedding and evaluation path.  It
only adds a deterministic residual propagation step before the unchanged
main-table evaluator.  Every graph in this module is rebuilt from node-level
inputs; DOGMA candidate, retained, or posterior edge endpoints are never read.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from dogma.config import divergence_time
from dogma.evidence.ontology import OntologyIndex
from dogma.evidence.weak_pseudotime import forward_score
from dogma.freeze.artifact import FrozenTransportGraph


BUILDER_VERSION = "main_table_aligned_prior_views_v2"
PERMUTED_GO_SEED = 1701
ALL_GRAPH_NAMES = (
    "go",
    "ontology",
    "within_expression",
    "cross_expression",
    "evolution",
    "pseudotime",
)
_STAGE_GRAPHS: Mapping[str, tuple[str, ...]] = {
    "base": (),
    "native": (),
    "permuted_go": ("permuted_go",),
    "go": ("go",),
    "go_ontology": ("go", "ontology"),
    "all": ALL_GRAPH_NAMES,
}


@dataclass(frozen=True)
class PriorViews:
    graphs: Mapping[str, sp.csr_matrix]
    packet_hash: str
    audit: Mapping[str, Any]


def stage_graph_names(stage: str) -> tuple[str, ...]:
    """Return the cumulative prior views for a declared comparison stage."""

    try:
        return _STAGE_GRAPHS[str(stage)]
    except KeyError as error:
        raise ValueError(
            f"Unsupported prior stage {stage!r}; expected one of {tuple(_STAGE_GRAPHS)}"
        ) from error


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes())
    return digest.hexdigest()


def _sparse_sha256(matrix: sp.spmatrix) -> str:
    values = matrix.tocsr().astype(np.float32)
    values.sum_duplicates()
    values.sort_indices()
    digest = hashlib.sha256()
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(values.indptr, dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(values.indices, dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(values.data, dtype=np.float32).tobytes())
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _row_normalize(matrix: sp.spmatrix) -> sp.csr_matrix:
    values = matrix.tocsr().astype(np.float32)
    values.sum_duplicates()
    values.setdiag(0.0)
    values.eliminate_zeros()
    if values.nnz and (not np.isfinite(values.data).all() or (values.data < 0).any()):
        raise ValueError("Prior graph weights must be finite and nonnegative")
    totals = np.asarray(values.sum(axis=1)).ravel().astype(np.float32)
    inverse = np.zeros_like(totals)
    np.divide(1.0, totals, out=inverse, where=totals > 0)
    output = (sp.diags(inverse) @ values).tocsr().astype(np.float32)
    output.sum_duplicates()
    output.sort_indices()
    output.eliminate_zeros()
    return output


def _validate_features(
    name: str, features: np.ndarray, n_nodes: int | None = None
) -> np.ndarray:
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2 or not len(values) or not values.shape[1]:
        raise ValueError(f"{name} must be a nonempty two-dimensional matrix")
    if n_nodes is not None and len(values) != n_nodes:
        raise ValueError(
            f"{name} has {len(values)} rows but the artifact has {n_nodes} nodes"
        )
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values")
    return np.ascontiguousarray(values, dtype=np.float32)


def _device(value: torch.device | str) -> torch.device:
    resolved = torch.device(value)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {resolved}")
    return resolved


def _knn_edges(
    features: np.ndarray,
    query: np.ndarray,
    candidates: np.ndarray,
    neighbors: int,
    device: torch.device,
    block_size: int,
    *,
    exclude_self: bool,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    if not len(query) or not len(candidates):
        return [], [], []
    maximum = len(candidates) - (1 if exclude_self else 0)
    k = min(int(neighbors), maximum)
    if k < 1:
        return [], [], []
    candidate_tensor = F.normalize(
        torch.as_tensor(features[candidates], dtype=torch.float32, device=device),
        p=2,
        dim=1,
    )
    destination_bias = torch.arange(
        len(candidates), dtype=torch.float32, device=device
    ) * (1e-7 / max(len(candidates), 1))
    candidate_lookup = (
        {int(node): local for local, node in enumerate(candidates)}
        if exclude_self
        else {}
    )
    rows: list[np.ndarray] = []
    columns: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(query), block_size):
            stop = min(start + block_size, len(query))
            query_tensor = F.normalize(
                torch.as_tensor(
                    features[query[start:stop]], dtype=torch.float32, device=device
                ),
                p=2,
                dim=1,
            )
            scores = query_tensor @ candidate_tensor.T - destination_bias
            if exclude_self:
                for offset, source in enumerate(query[start:stop]):
                    local = candidate_lookup.get(int(source))
                    if local is not None:
                        scores[offset, local] = -torch.inf
            top_values, top_indices = torch.topk(
                scores, k=k, dim=1, largest=True, sorted=True
            )
            rows.append(np.repeat(query[start:stop], k))
            columns.append(candidates[top_indices.cpu().numpy().reshape(-1)])
            weights.append(
                ((top_values + 1.0) * 0.5)
                .clamp_min(1e-6)
                .cpu()
                .numpy()
                .reshape(-1)
                .astype(np.float32)
            )
    return rows, columns, weights


def _matrix_from_parts(
    rows: Sequence[np.ndarray],
    columns: Sequence[np.ndarray],
    weights: Sequence[np.ndarray],
    n_nodes: int,
    *,
    symmetric: bool = False,
) -> sp.csr_matrix:
    if not rows:
        return sp.csr_matrix((n_nodes, n_nodes), dtype=np.float32)
    matrix = sp.coo_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(columns))),
        shape=(n_nodes, n_nodes),
        dtype=np.float32,
    ).tocsr()
    if symmetric:
        matrix = matrix.maximum(matrix.T).tocsr()
    return _row_normalize(matrix)


def _within_domain_knn(
    features: np.ndarray,
    domains: np.ndarray,
    neighbors: int,
    device: torch.device,
    block_size: int,
) -> sp.csr_matrix:
    rows: list[np.ndarray] = []
    columns: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    for domain in sorted(np.unique(domains)):
        indices = np.flatnonzero(domains == domain).astype(np.int64)
        part_rows, part_columns, part_weights = _knn_edges(
            features,
            indices,
            indices,
            neighbors,
            device,
            block_size,
            exclude_self=True,
        )
        rows.extend(part_rows)
        columns.extend(part_columns)
        weights.extend(part_weights)
    return _matrix_from_parts(rows, columns, weights, len(features))


def _cross_domain_knn(
    features: np.ndarray,
    domains: np.ndarray,
    neighbors: int,
    device: torch.device,
    block_size: int,
) -> sp.csr_matrix:
    """Build k outgoing expression neighbors for every ordered domain pair."""

    rows: list[np.ndarray] = []
    columns: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    ordered_domains = sorted(np.unique(domains))
    for source_domain in ordered_domains:
        source = np.flatnonzero(domains == source_domain).astype(np.int64)
        for target_domain in ordered_domains:
            if source_domain == target_domain:
                continue
            target = np.flatnonzero(domains == target_domain).astype(np.int64)
            part_rows, part_columns, part_weights = _knn_edges(
                features,
                source,
                target,
                neighbors,
                device,
                block_size,
                exclude_self=False,
            )
            rows.extend(part_rows)
            columns.extend(part_columns)
            weights.extend(part_weights)
    return _matrix_from_parts(rows, columns, weights, len(features))


def _ontology_matrix(nodes: pd.DataFrame) -> tuple[np.ndarray, tuple[str, ...]]:
    if "ontology_posterior" not in nodes:
        return np.zeros((len(nodes), 0), dtype=np.float32), ()
    parsed: list[dict[str, float]] = []
    terms: set[str] = set()
    for value in nodes["ontology_posterior"]:
        if isinstance(value, str):
            item = json.loads(value) if value else {}
        elif isinstance(value, Mapping):
            item = dict(value)
        elif value is None or (isinstance(value, float) and math.isnan(value)):
            item = {}
        else:
            raise TypeError(f"Unsupported ontology posterior value: {type(value)!r}")
        clean = {
            str(term): float(score)
            for term, score in item.items()
            if str(term).strip().lower() != "unknown"
            and np.isfinite(float(score))
            and float(score) > 0
        }
        parsed.append(clean)
        terms.update(clean)
    ordered = tuple(sorted(terms))
    lookup = {term: index for index, term in enumerate(ordered)}
    matrix = np.zeros((len(nodes), len(ordered)), dtype=np.float32)
    for row, item in enumerate(parsed):
        for term, score in item.items():
            matrix[row, lookup[term]] = score
    totals = matrix.sum(axis=1, keepdims=True)
    np.divide(matrix, totals, out=matrix, where=totals > 0)
    return matrix, ordered


def _ontology_resource(artifact: FrozenTransportGraph) -> Path:
    config = artifact.manifest.get("config", {})
    candidate = config.get("ontology_path")
    if not candidate:
        candidate = artifact.manifest.get("ontology", {}).get("path")
    path = Path(str(candidate or ""))
    if not path.exists():
        raise FileNotFoundError(f"Frozen ontology resource is unavailable: {path}")
    return path


def _ontology_graph(
    artifact: FrozenTransportGraph,
    neighbors: int,
    device: torch.device,
    block_size: int,
) -> tuple[sp.csr_matrix, dict[str, Any]]:
    posteriors, terms = _ontology_matrix(artifact.nodes)
    n_nodes = len(posteriors)
    valid = np.flatnonzero(posteriors.sum(axis=1) > 0).astype(np.int64)
    resource = _ontology_resource(artifact)
    ontology = OntologyIndex.from_owl(resource)
    max_distance = int(
        artifact.manifest.get("config", {}).get("ontology_max_distance", 2)
    )
    if len(valid) < 2 or not terms:
        return sp.csr_matrix((n_nodes, n_nodes), dtype=np.float32), {
            "builder": "train_safe_ontology_posterior_directed_topk_v2",
            "valid_posterior_cells": int(len(valid)),
            "zero_or_unknown_posterior_cells": int(n_nodes - len(valid)),
            "terms": list(terms),
            "resource": str(resource.resolve()),
            "resource_sha256": _file_sha256(resource),
            "max_distance": max_distance,
        }
    compatibility = np.zeros((len(terms), len(terms)), dtype=np.float32)
    for left, left_term in enumerate(terms):
        for right in range(left, len(terms)):
            score = ontology.compatibility(left_term, terms[right], max_distance)
            compatibility[left, right] = score
            compatibility[right, left] = score
    k = min(int(neighbors), len(valid) - 1)
    rows: list[np.ndarray] = []
    columns: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    with torch.inference_mode():
        posterior_tensor = torch.as_tensor(
            posteriors[valid], dtype=torch.float32, device=device
        )
        compatibility_tensor = torch.as_tensor(
            compatibility, dtype=torch.float32, device=device
        )
        destination_bias = torch.arange(
            len(valid), dtype=torch.float32, device=device
        ) * (1e-7 / max(len(valid), 1))
        for start in range(0, len(valid), block_size):
            stop = min(start + block_size, len(valid))
            scores = (
                posterior_tensor[start:stop]
                @ compatibility_tensor
                @ posterior_tensor.T
            ) - destination_bias
            local_rows = torch.arange(start, stop, device=device)
            scores[torch.arange(stop - start, device=device), local_rows] = -torch.inf
            top_values, top_indices = torch.topk(
                scores, k=k, dim=1, largest=True, sorted=True
            )
            for offset in range(stop - start):
                keep = top_values[offset] > 0
                count = int(keep.sum().item())
                if not count:
                    continue
                rows.append(
                    np.full(count, valid[start + offset], dtype=np.int64)
                )
                columns.append(valid[top_indices[offset][keep].cpu().numpy()])
                weights.append(
                    top_values[offset][keep].cpu().numpy().astype(np.float32)
                )
    # Keep the directed top-k budget. An undirected closure can turn popular
    # ontology states into thousand-degree hubs and make this view incomparable
    # with the other k-neighbor priors.
    graph = _matrix_from_parts(rows, columns, weights, n_nodes, symmetric=False)
    return graph, {
        "builder": "train_safe_ontology_posterior_directed_topk_v2",
        "valid_posterior_cells": int(len(valid)),
        "zero_or_unknown_posterior_cells": int(n_nodes - len(valid)),
        "terms": list(terms),
        "ontology_resource_terms": int(sum(term in ontology.nodes for term in terms)),
        "resource": str(resource.resolve()),
        "resource_sha256": _file_sha256(resource),
        "max_distance": max_distance,
        "compatibility": "expected P_i C P_j^T with exp(-0.7 * ontology distance)",
    }


def _evolution_constants(
    artifact: FrozenTransportGraph,
) -> tuple[dict[tuple[str, str], float], dict[str, Any]]:
    """Rebuild species-pair weights from taxonomy and the frozen decay constant."""

    species = sorted(artifact.nodes["species"].dropna().astype(str).unique())
    tau = float(artifact.manifest.get("config", {}).get("divergence_tau_mya", 45.0))
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError(f"Invalid frozen divergence_tau_mya: {tau}")
    constants: dict[tuple[str, str], float] = {}
    for left_index, left in enumerate(species):
        for right in species[left_index + 1 :]:
            distance = float(divergence_time(left, right))
            constants[(left, right)] = float(math.exp(-distance / tau))
    serializable = {
        "|".join(pair): value for pair, value in sorted(constants.items())
    }
    return constants, {
        "source": "node species plus curated divergence_time and frozen divergence_tau_mya",
        "divergence_tau_mya": tau,
        "species_pair_constants": serializable,
        "pair_resolution": "rebuilt analytically as exp(-divergence_time/tau)",
        "artifact_evidence_read": False,
        "dogma_endpoints_read": False,
    }


def _evolution_graph(
    cross_expression: sp.csr_matrix,
    species: np.ndarray,
    constants: Mapping[tuple[str, str], float],
) -> sp.csr_matrix:
    weighted = cross_expression.copy().tocsr().astype(np.float32)
    for source in range(weighted.shape[0]):
        start, stop = weighted.indptr[source : source + 2]
        for offset in range(start, stop):
            target = int(weighted.indices[offset])
            pair = tuple(sorted((str(species[source]), str(species[target]))))
            weighted.data[offset] *= float(constants.get(pair, 0.0))
    weighted.eliminate_zeros()
    return _row_normalize(weighted)


def _time_values(nodes: pd.DataFrame) -> tuple[np.ndarray, dict[str, int]]:
    times = np.full(len(nodes), np.nan, dtype=float)
    sources: dict[str, int] = {}
    for column in ("mean_pseudotime", "time"):
        if column not in nodes:
            continue
        values = pd.to_numeric(nodes[column], errors="coerce").to_numpy(dtype=float)
        use = ~np.isfinite(times) & np.isfinite(values)
        times[use] = values[use]
        sources[column] = int(use.sum())
    return times, sources


def _pseudotime_graph(
    pca: np.ndarray,
    nodes: pd.DataFrame,
    domains: np.ndarray,
    neighbors: int,
    device: torch.device,
    block_size: int,
) -> tuple[sp.csr_matrix, dict[str, Any]]:
    """Build strict forward neighbors directly from node time and PCA100."""

    times, time_sources = _time_values(nodes)
    rows: list[np.ndarray] = []
    columns: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    domain_audit: dict[str, Any] = {}
    with torch.inference_mode():
        for domain in sorted(np.unique(domains)):
            indices = np.flatnonzero(
                (domains == domain) & np.isfinite(times)
            ).astype(np.int64)
            if len(indices) < 2:
                continue
            tensor = F.normalize(
                torch.as_tensor(pca[indices], dtype=torch.float32, device=device),
                p=2,
                dim=1,
            )
            local_times = torch.as_tensor(
                times[indices], dtype=torch.float32, device=device
            )
            destination_bias = torch.arange(
                len(indices), dtype=torch.float32, device=device
            ) * (1e-7 / max(len(indices), 1))
            k = min(int(neighbors), len(indices) - 1)
            finite_times = times[indices]
            scale = float(
                np.nanmedian(np.abs(finite_times - np.nanmedian(finite_times)))
            )
            scale = max(scale, 1e-3)
            edge_count = 0
            for start in range(0, len(indices), block_size):
                stop = min(start + block_size, len(indices))
                scores = tensor[start:stop] @ tensor.T - destination_bias
                forward = local_times[None, :] > local_times[start:stop, None]
                scores = scores.masked_fill(~forward, -torch.inf)
                top_values, top_indices = torch.topk(
                    scores, k=k, dim=1, largest=True, sorted=True
                )
                for offset in range(stop - start):
                    keep = torch.isfinite(top_values[offset])
                    count = int(keep.sum().item())
                    if not count:
                        continue
                    source = int(indices[start + offset])
                    targets = indices[top_indices[offset][keep].cpu().numpy()]
                    expression_weight = (
                        ((top_values[offset][keep] + 1.0) * 0.5)
                        .clamp_min(1e-6)
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
                    time_weight = np.asarray(
                        [forward_score(times[source], times[target], scale) for target in targets],
                        dtype=np.float32,
                    )
                    rows.append(np.full(count, source, dtype=np.int64))
                    columns.append(targets)
                    weights.append(expression_weight * time_weight)
                    edge_count += count
            domain_audit[str(domain)] = {
                "finite_time_cells": int(len(indices)),
                "strict_forward_edges_before_normalization": int(edge_count),
                "time_scale": scale,
            }
    return _matrix_from_parts(rows, columns, weights, len(nodes)), {
        "source_columns_precedence": ["mean_pseudotime", "time"],
        "source_cell_counts": time_sources,
        "finite_time_cells": int(np.isfinite(times).sum()),
        "construction": "within-domain PCA100 cosine kNN restricted to strictly later nodes",
        "dogma_endpoints_read": False,
        "domains": domain_audit,
    }


def _graph_audit(matrix: sp.csr_matrix) -> dict[str, Any]:
    degree = np.diff(matrix.indptr)
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    active = degree > 0
    return {
        "hash": _sparse_sha256(matrix),
        "edges": int(matrix.nnz),
        "rows_with_edges": int(active.sum()),
        "mean_outdegree": float(degree.mean()) if len(degree) else 0.0,
        "max_outdegree": int(degree.max()) if len(degree) else 0,
        "self_loops": int(np.count_nonzero(matrix.diagonal())),
        "nonzero_rows_sum_to_one": bool(
            np.allclose(totals[active], 1.0, atol=1e-5, rtol=1e-5)
        ),
    }


def build_prior_views(
    artifact: FrozenTransportGraph,
    pca: np.ndarray,
    go: np.ndarray,
    device: torch.device | str,
    neighbors: int,
    block_size: int,
) -> PriorViews:
    """Build the prior packet without consulting any DOGMA edge endpoints."""

    if neighbors < 1:
        raise ValueError("neighbors must be positive")
    if block_size < 1:
        raise ValueError("block_size must be positive")
    n_nodes = len(artifact.nodes)
    pca_values = _validate_features("pca", pca, n_nodes)
    go_values = _validate_features("go", go, n_nodes)
    if pca_values.shape[1] != 100 or go_values.shape[1] != 200:
        raise ValueError(
            "Main-table prior views require PCA100 and GO200; got "
            f"PCA{pca_values.shape[1]} and GO{go_values.shape[1]}"
        )
    resolved_device = _device(device)
    if "domain" not in artifact.nodes:
        raise ValueError("Artifact nodes lack the required domain column")
    domains = artifact.nodes["domain"].astype(str).to_numpy()
    if "species" in artifact.nodes:
        species = artifact.nodes["species"].fillna("unknown").astype(str).to_numpy()
    else:
        species = np.full(n_nodes, "unknown", dtype=object)

    go_graph = _within_domain_knn(
        go_values, domains, neighbors, resolved_device, block_size
    )
    permuted_go = go_values.copy()
    rng = np.random.default_rng(PERMUTED_GO_SEED)
    for domain in sorted(np.unique(domains)):
        indices = np.flatnonzero(domains == domain).astype(np.int64)
        permuted_go[indices] = go_values[rng.permutation(indices)]
    permuted_go_graph = _within_domain_knn(
        permuted_go, domains, neighbors, resolved_device, block_size
    )
    within_expression = _within_domain_knn(
        pca_values, domains, neighbors, resolved_device, block_size
    )
    cross_expression = _cross_domain_knn(
        pca_values, domains, neighbors, resolved_device, block_size
    )
    ontology, ontology_audit = _ontology_graph(
        artifact, neighbors, resolved_device, block_size
    )
    evolution_constants, evolution_audit = _evolution_constants(artifact)
    evolution = _evolution_graph(cross_expression, species, evolution_constants)
    pseudotime, pseudotime_audit = _pseudotime_graph(
        pca_values,
        artifact.nodes,
        domains,
        neighbors,
        resolved_device,
        block_size,
    )
    graphs = {
        "permuted_go": permuted_go_graph,
        "go": go_graph,
        "ontology": ontology,
        "within_expression": within_expression,
        "cross_expression": cross_expression,
        "evolution": evolution,
        "pseudotime": pseudotime,
    }
    graph_audits = {name: _graph_audit(graph) for name, graph in graphs.items()}
    stable_keys = list(
        zip(
            domains.tolist(),
            artifact.nodes.get(
                "source_cell_id", pd.Series(np.arange(n_nodes), index=artifact.nodes.index)
            )
            .astype(str)
            .tolist(),
        )
    )
    packet_contract = {
        "builder": BUILDER_VERSION,
        "neighbors": int(neighbors),
        "node_stable_key_hash": _canonical_hash(stable_keys),
        "graph_hashes": {
            name: item["hash"] for name, item in sorted(graph_audits.items())
        },
    }
    packet_hash = _canonical_hash(packet_contract)
    audit = {
        **packet_contract,
        "packet_hash": packet_hash,
        "base": {
            "operation": "identity",
            "trainable_parameters": 0,
        },
        "adapter": {
            "formula": "T=(1-alpha)Z+alpha*mean_v(P_v Z)",
            "view_average": "per node over views with at least one outgoing edge",
            "zero_view_behavior": "identity",
            "trainable_parameters": 0,
        },
        "input_hashes": {
            "pca": _array_sha256(pca_values),
            "go": _array_sha256(go_values),
            "permuted_go": _array_sha256(permuted_go),
        },
        "permuted_go": {
            "seed": PERMUTED_GO_SEED,
            "scope": "within domain",
        },
        "go": {
            "construction": "within-domain GO cosine kNN",
        },
        "within_expression": {
            "construction": "within-domain PCA100 cosine kNN",
            "dogma_endpoints_read": False,
        },
        "cross_expression": {
            "construction": "PCA100 cosine kNN for every ordered domain pair",
            "dogma_endpoints_read": False,
        },
        "ontology": {
            **ontology_audit,
            "source": "frozen train-safe ontology_posterior",
            "direct_cell_type_or_endpoint_term_ids_read": False,
        },
        "evolution": evolution_audit,
        "pseudotime": pseudotime_audit,
        "graphs": graph_audits,
        "prohibited_inputs": [
            "artifact.edges",
            "DOGMA retained endpoints",
            "transition probabilities",
            "posterior reliability/conflict/outlier fields",
            "cell_type",
            "cell_type_ontology_term_id",
        ],
    }
    return PriorViews(graphs=graphs, packet_hash=packet_hash, audit=audit)


def _validate_transition(name: str, matrix: sp.spmatrix, n_nodes: int) -> sp.csr_matrix:
    graph = matrix.tocsr().astype(np.float32)
    graph.sum_duplicates()
    graph.sort_indices()
    if graph.shape != (n_nodes, n_nodes):
        raise ValueError(
            f"Prior graph {name!r} has shape {graph.shape}; expected {(n_nodes, n_nodes)}"
        )
    if graph.nnz and (not np.isfinite(graph.data).all() or (graph.data < 0).any()):
        raise ValueError(f"Prior graph {name!r} has invalid weights")
    if np.count_nonzero(graph.diagonal()):
        raise ValueError(f"Prior graph {name!r} contains self-loops")
    degree = np.diff(graph.indptr)
    active = degree > 0
    totals = np.asarray(graph.sum(axis=1)).ravel()
    if not np.allclose(totals[active], 1.0, atol=1e-5, rtol=1e-5):
        raise ValueError(f"Prior graph {name!r} is not row-normalized")
    return graph


def apply_prior_residual(
    features: np.ndarray,
    views: PriorViews | Mapping[str, sp.csr_matrix],
    stage: str,
    alpha: float,
) -> np.ndarray:
    """Apply a deterministic residual mean over active outgoing prior views."""

    values = _validate_features("features", features)
    if not np.isfinite(alpha) or not 0.0 <= float(alpha) <= 1.0:
        raise ValueError("alpha must be finite and in [0, 1]")
    names = stage_graph_names(stage)
    if not names or float(alpha) == 0.0:
        return values.copy()
    graphs = views.graphs if isinstance(views, PriorViews) else views
    accumulator = np.zeros_like(values, dtype=np.float32)
    active_count = np.zeros(len(values), dtype=np.int32)
    for name in names:
        if name not in graphs:
            raise KeyError(f"Prior packet lacks graph {name!r} required by stage {stage!r}")
        graph = _validate_transition(name, graphs[name], len(values))
        active = np.diff(graph.indptr) > 0
        if active.any():
            propagated = np.asarray(graph @ values, dtype=np.float32)
            accumulator[active] += propagated[active]
            active_count[active] += 1
    output = values.copy()
    active = active_count > 0
    if active.any():
        mean = accumulator[active] / active_count[active, None]
        output[active] = (
            (1.0 - float(alpha)) * values[active] + float(alpha) * mean
        )
    if not np.isfinite(output).all():
        raise ValueError("Prior residual produced non-finite features")
    return np.ascontiguousarray(output, dtype=np.float32)


__all__ = [
    "ALL_GRAPH_NAMES",
    "PriorViews",
    "apply_prior_residual",
    "build_prior_views",
    "stage_graph_names",
]
