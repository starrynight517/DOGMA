from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from dogma.config import PipelineConfig, divergence_time
from dogma.data.registry import BenchmarkData, ExpressionGroup
from dogma.evidence.base import CandidateEdge, EvidenceRecord
from dogma.evidence.ontology import OntologyIndex
from dogma.evidence.weak_pseudotime import (
    forward_score,
    infer_weak_pseudotime_reliability,
)


@dataclass
class SupportResult:
    """Candidate edges, baseline MNN graph, and construction diagnostics."""

    candidates: dict[tuple[int, int, str], CandidateEdge]
    mnn_edges: pd.DataFrame
    diagnostics: dict[str, object]


def _add_candidate(
    candidates: dict[tuple[int, int, str], CandidateEdge],
    *,
    src: int,
    dst: int,
    relation_type: str,
    condition: str,
) -> CandidateEdge:
    """Create or reuse a directed candidate while preserving richer relations."""

    key = (int(src), int(dst), str(condition))
    if key not in candidates:
        candidates[key] = CandidateEdge(
            src=int(src),
            dst=int(dst),
            relation_type=relation_type,
            condition=condition,
        )
    elif candidates[key].relation_type == "static_similarity" and relation_type != "static_similarity":
        candidates[key].relation_type = relation_type
    return candidates[key]


def _neighbor_arrays(features: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cosine neighbors without each sample's self-match."""

    if len(features) <= 1:
        return np.empty((len(features), 0), dtype=np.int64), np.empty((len(features), 0))
    resolved = min(k + 1, len(features))
    model = NearestNeighbors(n_neighbors=resolved, metric="cosine", algorithm="brute", n_jobs=-1)
    distances, indices = model.fit(features).kneighbors(features)
    if resolved > 1:
        return indices[:, 1:], distances[:, 1:]
    return np.empty((len(features), 0), dtype=np.int64), np.empty((len(features), 0))


def _within_domain_support(
    data: BenchmarkData,
    config: PipelineConfig,
    candidates: dict[tuple[int, int, str], CandidateEdge],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], dict[str, object]]:
    """Build expression-neighbor support independently within each domain."""

    mnn_pairs: set[tuple[int, int]] = set()
    all_pairs: set[tuple[int, int]] = set()
    domain_stats: dict[str, object] = {}
    for domain, frame in data.nodes.groupby("domain", sort=True):
        global_indices = frame["node_index"].to_numpy(dtype=np.int64)
        local_features = normalize(data.statistical_features[global_indices], norm="l2")
        neighbor_indices, distances = _neighbor_arrays(local_features, config.support_k)
        top_mnn = [set(row[: config.mnn_k].tolist()) for row in neighbor_indices]
        domain_mnn: set[tuple[int, int]] = set()
        for local_src, (row, row_distances) in enumerate(zip(neighbor_indices, distances)):
            src = int(global_indices[local_src])
            condition = str(data.nodes.at[src, "condition"])
            for rank, (local_dst, distance) in enumerate(zip(row, row_distances), start=1):
                dst = int(global_indices[int(local_dst)])
                mutual = (
                    rank <= config.mnn_k
                    and local_src in top_mnn[int(local_dst)]
                    and int(local_dst) in top_mnn[local_src]
                )
                # Mutual neighbors receive a stronger reliability prior.
                cosine = float(np.clip(1.0 - distance, -1.0, 1.0))
                score = float(np.clip(0.70 * ((cosine + 1.0) / 2.0) + 0.30 * math.exp(-rank / config.mnn_k), 0.01, 0.999))
                reliability = 0.82 if mutual else 0.56
                edge = _add_candidate(
                    candidates,
                    src=src,
                    dst=dst,
                    relation_type="static_similarity",
                    condition=condition,
                )
                edge.add(
                    EvidenceRecord(
                        evidence_type="expression_mnn",
                        raw_score=cosine,
                        normalized_score=score,
                        reliability_alpha=reliability * 20.0,
                        reliability_beta=(1.0 - reliability) * 20.0,
                        outlier_prior=config.outlier_prior,
                        time_scale="static",
                        source_asset=str(domain),
                        metadata={"rank": rank, "mutual": mutual},
                    )
                )
                all_pairs.add(tuple(sorted((src, dst))))
                if mutual:
                    mnn_pairs.add((src, dst))
                    domain_mnn.add(tuple(sorted((src, dst))))
        domain_stats[str(domain)] = {
            "nodes": int(len(global_indices)),
            "directed_support_edges": int(sum(len(row) for row in neighbor_indices)),
            "undirected_mnn_edges": int(len(domain_mnn)),
        }
    return sorted(mnn_pairs), sorted(all_pairs), domain_stats


def _symbol_index(group: ExpressionGroup) -> dict[str, int]:
    result: dict[str, int] = {}
    for index, symbol in enumerate(group.gene_symbols):
        normalized_symbol = str(symbol).strip().upper()
        if normalized_symbol and normalized_symbol not in {"NAN", "NONE"}:
            result.setdefault(normalized_symbol, index)
    return result


def _log_normalize(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    matrix = matrix.astype(np.float32, copy=True).tocsr()
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    scale = np.divide(1e4, totals, out=np.ones_like(totals), where=totals > 0)
    matrix = sparse.diags(scale.astype(np.float32)) @ matrix
    matrix.data = np.log1p(matrix.data)
    return matrix.tocsr()


def _bridge_pair(
    group_a: ExpressionGroup,
    group_b: ExpressionGroup,
    config: PipelineConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Embed two expression groups in a shared variable-gene PCA space."""

    map_a = _symbol_index(group_a)
    map_b = _symbol_index(group_b)
    shared = sorted(set(map_a).intersection(map_b))
    if len(shared) < 50:
        raise ValueError(
            f"Only {len(shared)} shared gene symbols between {group_a.group_id} and {group_b.group_id}"
        )
    matrix_a = _log_normalize(group_a.raw_expression[:, [map_a[symbol] for symbol in shared]])
    matrix_b = _log_normalize(group_b.raw_expression[:, [map_b[symbol] for symbol in shared]])
    combined = sparse.vstack((matrix_a, matrix_b), format="csr")
    mean = np.asarray(combined.mean(axis=0)).ravel()
    second = np.asarray(combined.power(2).mean(axis=0)).ravel()
    # Select sufficiently expressed shared genes by pooled variance.
    variance = np.maximum(second - mean * mean, 0.0)
    expressed = np.asarray((combined > 0).sum(axis=0)).ravel() >= config.bridge_gene_min_cells
    eligible = np.flatnonzero(expressed)
    keep = min(config.max_bridge_genes, len(eligible))
    selected = eligible[np.argsort(variance[eligible], kind="stable")[-keep:]]
    dense = combined[:, selected].toarray().astype(np.float32, copy=False)
    dense -= dense.mean(axis=0, keepdims=True)
    std = dense.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    dense /= std
    components = min(config.bridge_components, dense.shape[0] - 1, dense.shape[1])
    embedding = PCA(
        n_components=components,
        svd_solver="randomized",
        random_state=config.seed,
    ).fit_transform(dense)
    embedding = normalize(embedding.astype(np.float32), norm="l2")
    n_a = len(group_a.global_indices)
    return (
        embedding[:n_a],
        embedding[n_a:],
        {
            "shared_genes": len(shared),
            "selected_genes": int(keep),
            "components": int(components),
        },
    )


def _cross_neighbor_candidates(
    embedding_a: np.ndarray,
    embedding_b: np.ndarray,
    k: int,
) -> list[tuple[int, int, float, bool]]:
    """Collect bidirectional cross-group neighbors and reciprocity flags."""

    resolved_ab = min(k, len(embedding_b))
    resolved_ba = min(k, len(embedding_a))
    model_b = NearestNeighbors(n_neighbors=resolved_ab, metric="cosine", algorithm="brute", n_jobs=-1)
    dist_ab, idx_ab = model_b.fit(embedding_b).kneighbors(embedding_a)
    model_a = NearestNeighbors(n_neighbors=resolved_ba, metric="cosine", algorithm="brute", n_jobs=-1)
    dist_ba, idx_ba = model_a.fit(embedding_a).kneighbors(embedding_b)
    reverse_sets = [set(row.tolist()) for row in idx_ba]
    result: list[tuple[int, int, float, bool]] = []
    for src, (neighbors, distances) in enumerate(zip(idx_ab, dist_ab)):
        for dst, distance in zip(neighbors, distances):
            result.append((src, int(dst), float(1.0 - distance), src in reverse_sets[int(dst)]))
    forward_sets = [set(row.tolist()) for row in idx_ab]
    for src_b, (neighbors, distances) in enumerate(zip(idx_ba, dist_ba)):
        for dst_a, distance in zip(neighbors, distances):
            result.append((int(dst_a), src_b, float(1.0 - distance), src_b in forward_sets[int(dst_a)]))
    return result


def _add_cross_group_support(
    data: BenchmarkData,
    config: PipelineConfig,
    candidates: dict[tuple[int, int, str], CandidateEdge],
) -> dict[str, object]:
    """Add cross-group expression support and evolutionary evidence."""

    diagnostics: dict[str, object] = {}
    for group_a, group_b in combinations(data.expression_groups, 2):
        embedding_a, embedding_b, bridge_stats = _bridge_pair(group_a, group_b, config)
        candidate_records = _cross_neighbor_candidates(
            embedding_a, embedding_b, config.cross_k
        )
        is_cross_species = group_a.species != group_b.species
        species_distance = divergence_time(group_a.species, group_b.species)
        evolutionary_score = float(math.exp(-species_distance / config.divergence_tau_mya))
        for local_a, local_b, cosine, mutual in candidate_records:
            src_a = int(group_a.global_indices[local_a])
            src_b = int(group_b.global_indices[local_b])
            score = float(np.clip((cosine + 1.0) / 2.0, 0.01, 0.999))
            reliability = 0.74 if mutual else 0.45
            for src, dst in ((src_a, src_b), (src_b, src_a)):
                edge = _add_candidate(
                    candidates,
                    src=src,
                    dst=dst,
                    relation_type=(
                        "cross_species_homology"
                        if is_cross_species
                        else "cross_domain_similarity"
                    ),
                    condition=str(data.nodes.at[src, "condition"]),
                )
                edge.add(
                    EvidenceRecord(
                        evidence_type=(
                            "cross_species_expression"
                            if is_cross_species
                            else "cross_tissue_expression"
                        ),
                        raw_score=cosine,
                        normalized_score=score,
                        reliability_alpha=reliability * 18.0,
                        reliability_beta=(1.0 - reliability) * 18.0,
                        outlier_prior=config.outlier_prior,
                        time_scale="static",
                        source_asset=f"{group_a.path.name}|{group_b.path.name}",
                        metadata={
                            "mutual": mutual,
                            "shared_gene_bridge": True,
                            "cross_species": is_cross_species,
                        },
                    )
                )
                if is_cross_species:
                    edge.add(
                        EvidenceRecord(
                            evidence_type="evolutionary_distance",
                            raw_score=species_distance,
                            normalized_score=max(0.02, evolutionary_score),
                            reliability_alpha=10.0,
                            reliability_beta=10.0,
                            outlier_prior=config.outlier_prior,
                            time_scale="evolutionary",
                            source_asset="curated_divergence_time_table",
                            metadata={"distance_mya": species_distance},
                        )
                    )
        diagnostics[f"{group_a.group_id}|{group_b.group_id}"] = {
            **bridge_stats,
            "directed_candidates_before_coalesce": len(candidate_records) * 2,
            "divergence_mya": species_distance,
            "cross_species": is_cross_species,
        }
    return diagnostics


def _add_cross_domain_joint_pca_support(
    data: BenchmarkData,
    config: PipelineConfig,
    candidates: dict[tuple[int, int, str], CandidateEdge],
) -> dict[str, object]:
    """Connect domains directly when they already share one feature space."""

    diagnostics: dict[str, object] = {}
    if len(data.expression_groups) != 1:
        return diagnostics
    domains = sorted(data.nodes["domain"].unique().tolist())
    for domain_a, domain_b in combinations(domains, 2):
        indices_a = data.nodes.index[data.nodes["domain"].eq(domain_a)].to_numpy(dtype=np.int64)
        indices_b = data.nodes.index[data.nodes["domain"].eq(domain_b)].to_numpy(dtype=np.int64)
        embedding_a = normalize(data.statistical_features[indices_a], norm="l2")
        embedding_b = normalize(data.statistical_features[indices_b], norm="l2")
        records = _cross_neighbor_candidates(embedding_a, embedding_b, config.cross_k)
        for local_a, local_b, cosine, mutual in records:
            global_a = int(indices_a[local_a])
            global_b = int(indices_b[local_b])
            score = float(np.clip((cosine + 1.0) / 2.0, 0.01, 0.999))
            reliability = 0.76 if mutual else 0.50
            for src, dst in ((global_a, global_b), (global_b, global_a)):
                edge = _add_candidate(
                    candidates,
                    src=src,
                    dst=dst,
                    relation_type="cross_domain_similarity",
                    condition=str(data.nodes.at[src, "condition"]),
                )
                edge.add(
                    EvidenceRecord(
                        evidence_type="cross_tissue_expression",
                        raw_score=cosine,
                        normalized_score=score,
                        reliability_alpha=reliability * 18.0,
                        reliability_beta=(1.0 - reliability) * 18.0,
                        outlier_prior=config.outlier_prior,
                        time_scale="static",
                        source_asset=f"{domain_a}|{domain_b}",
                        metadata={"mutual": mutual, "joint_pca": True},
                    )
                )
        diagnostics[f"{domain_a}|{domain_b}"] = {
            "directed_candidates_before_coalesce": len(records) * 2,
            "joint_pca": True,
        }
    return diagnostics


_CROSS_EXPRESSION_TYPES = frozenset(
    ("cross_species_expression", "cross_tissue_expression")
)


def _cross_candidate_score(
    edge: CandidateEdge, config: PipelineConfig
) -> tuple[float, bool]:
    """Rank a cross-domain pair using expression and ontology support."""

    records = [
        record
        for record in edge.evidence
        if record.evidence_type in _CROSS_EXPRESSION_TYPES
    ]
    if not records:
        return 0.0, False
    best = max(records, key=lambda record: record.normalized_score)
    ontology_scores = [
        record.raw_score
        for record in edge.evidence
        if record.evidence_type == "ontology_soft_compatibility"
    ]
    ontology_score = max(ontology_scores, default=0.0)
    mutual = any(bool(record.metadata.get("mutual", False)) for record in records)
    score = (
        float(best.normalized_score)
        + config.cross_ontology_selection_weight * float(ontology_score)
    )
    return score, mutual


def _cross_pair_entries(
    data: BenchmarkData,
    candidates: dict[tuple[int, int, str], CandidateEdge],
    config: PipelineConfig,
) -> tuple[dict[tuple[str, str, int, int], dict[str, object]], dict[tuple[int, int, str], tuple[str, str, int, int]]]:
    """Coalesce directed cross-domain candidates into undirected pair entries."""

    domains = data.nodes["domain"].astype(str).to_numpy()
    clusters = data.nodes["leiden"].astype(str).to_numpy()
    entries: dict[tuple[str, str, int, int], dict[str, object]] = {}
    candidate_to_entry: dict[tuple[int, int, str], tuple[str, str, int, int]] = {}
    for candidate_key, edge in candidates.items():
        src_domain = domains[edge.src]
        dst_domain = domains[edge.dst]
        if src_domain == dst_domain:
            continue
        if src_domain < dst_domain:
            domain_a, domain_b = src_domain, dst_domain
            node_a, node_b = edge.src, edge.dst
        else:
            domain_a, domain_b = dst_domain, src_domain
            node_a, node_b = edge.dst, edge.src
        entry_key = (domain_a, domain_b, int(node_a), int(node_b))
        score, mutual = _cross_candidate_score(edge, config)
        if entry_key not in entries:
            entries[entry_key] = {
                "domain_pair": (domain_a, domain_b),
                "nodes": (int(node_a), int(node_b)),
                "clusters": (str(clusters[node_a]), str(clusters[node_b])),
                "candidate_keys": [],
                "score": score,
                "mutual": mutual,
            }
        entry = entries[entry_key]
        entry["candidate_keys"].append(candidate_key)
        entry["score"] = max(float(entry["score"]), score)
        entry["mutual"] = bool(entry["mutual"]) or mutual
        candidate_to_entry[candidate_key] = entry_key
    return entries, candidate_to_entry


def _reciprocal_cluster_gate(
    entries: dict[tuple[str, str, int, int], dict[str, object]],
    config: PipelineConfig,
) -> tuple[set[tuple[str, str, str, str]], dict[str, object]]:
    """Keep cluster links selected among the top choices from both domains."""

    support: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for entry in entries.values():
        domain_a, domain_b = entry["domain_pair"]
        cluster_a, cluster_b = entry["clusters"]
        support[(domain_a, domain_b, cluster_a, cluster_b)].append(
            float(entry["score"])
        )

    cluster_scores: dict[tuple[str, str, str, str], float] = {}
    for key, values in support.items():
        if len(values) < config.cross_cluster_min_support:
            continue
        top = sorted(values, reverse=True)[:20]
        score = float(np.mean(top))
        if score >= config.cross_cluster_min_score:
            cluster_scores[key] = score

    left_choices: dict[tuple[str, str, str], list[tuple[float, str]]] = defaultdict(list)
    right_choices: dict[tuple[str, str, str], list[tuple[float, str]]] = defaultdict(list)
    for (domain_a, domain_b, cluster_a, cluster_b), score in cluster_scores.items():
        left_choices[(domain_a, domain_b, cluster_a)].append((score, cluster_b))
        right_choices[(domain_a, domain_b, cluster_b)].append((score, cluster_a))

    left_top: set[tuple[str, str, str, str]] = set()
    for (domain_a, domain_b, cluster_a), choices in left_choices.items():
        for _, cluster_b in sorted(choices, key=lambda item: (-item[0], item[1]))[
            : config.cross_cluster_top_k
        ]:
            left_top.add((domain_a, domain_b, cluster_a, cluster_b))
    right_top: set[tuple[str, str, str, str]] = set()
    for (domain_a, domain_b, cluster_b), choices in right_choices.items():
        for _, cluster_a in sorted(choices, key=lambda item: (-item[0], item[1]))[
            : config.cross_cluster_top_k
        ]:
            right_top.add((domain_a, domain_b, cluster_a, cluster_b))
    allowed = left_top.intersection(right_top)
    return allowed, {
        "candidate_cluster_pairs": int(len(support)),
        "eligible_cluster_pairs": int(len(cluster_scores)),
        "reciprocal_cluster_pairs": int(len(allowed)),
    }


def _allocate_pair_budgets(
    total: int,
    capacities: dict[tuple[str, str], int],
    weights: dict[tuple[str, str], float],
) -> dict[tuple[str, str], int]:
    """Distribute a global edge budget across domain pairs by weight."""

    if total <= 0 or not capacities:
        return {key: 0 for key in capacities}
    total = min(total, sum(capacities.values()))
    weight_sum = sum(max(weights.get(key, 0.0), 0.0) for key in capacities)
    if weight_sum <= 0:
        weights = {key: 1.0 for key in capacities}
        weight_sum = float(len(capacities))
    desired = {
        key: total * max(weights.get(key, 0.0), 0.0) / weight_sum
        for key in capacities
    }
    allocated = {
        key: min(capacities[key], int(math.floor(desired[key])))
        for key in capacities
    }
    remaining = total - sum(allocated.values())
    while remaining > 0:
        available = [key for key in capacities if allocated[key] < capacities[key]]
        if not available:
            break
        key = max(
            available,
            key=lambda item: (desired[item] - allocated[item], weights.get(item, 0.0), item),
        )
        allocated[key] += 1
        remaining -= 1
    return allocated


def _apply_cross_domain_capacity_control(
    data: BenchmarkData,
    config: PipelineConfig,
    candidates: dict[tuple[int, int, str], CandidateEdge],
) -> dict[str, object]:
    """Gate and budget cross-domain pairs under degree constraints."""

    if config.cross_control_mode == "none":
        return {"enabled": False, "mode": "none"}

    entries, candidate_to_entry = _cross_pair_entries(data, candidates, config)
    before_directed = len(candidate_to_entry)
    before_undirected = len(entries)
    allowed_cluster_pairs: set[tuple[str, str, str, str]] | None = None
    gate_diagnostics: dict[str, object] = {"enabled": False}
    if config.cross_control_mode == "cluster_budget":
        # Cluster gating removes weak or one-sided domain correspondences first.
        allowed_cluster_pairs, gate_diagnostics = _reciprocal_cluster_gate(entries, config)
        gate_diagnostics["enabled"] = True

    eligible: dict[tuple[str, str, int, int], dict[str, object]] = {}
    for key, entry in entries.items():
        if allowed_cluster_pairs is not None:
            domain_a, domain_b = entry["domain_pair"]
            cluster_a, cluster_b = entry["clusters"]
            if (domain_a, domain_b, cluster_a, cluster_b) not in allowed_cluster_pairs:
                continue
        eligible[key] = entry

    by_domain_pair: dict[tuple[str, str], list[tuple[str, str, int, int]]] = defaultdict(list)
    for key, entry in eligible.items():
        by_domain_pair[entry["domain_pair"]].append(key)
    capacities = {key: len(values) for key, values in by_domain_pair.items()}
    species_by_domain = (
        data.nodes.groupby("domain", sort=True)["species"].first().astype(str).to_dict()
    )
    if config.cross_pair_budget_mode == "availability":
        weights = {key: math.sqrt(max(value, 1)) for key, value in capacities.items()}
    elif config.cross_pair_budget_mode == "divergence":
        weights = {
            key: math.exp(
                -divergence_time(species_by_domain[key[0]], species_by_domain[key[1]])
                / config.divergence_tau_mya
            )
            for key in capacities
        }
    else:
        weights = {key: 1.0 for key in capacities}
    # Allocate the global undirected budget before node-level selection.
    requested_total = int(round(data.n_nodes * config.cross_budget_rho / 2.0))
    budgets = _allocate_pair_budgets(requested_total, capacities, weights)

    degree: dict[int, int] = defaultdict(int)
    selected: set[tuple[str, str, int, int]] = set()
    selected_by_pair: dict[tuple[str, str], int] = defaultdict(int)

    def priority(entry_key: tuple[str, str, int, int]) -> tuple[float, int, tuple[str, str, int, int]]:
        entry = eligible[entry_key]
        return (
            float(entry["score"]) + 0.05 * int(bool(entry["mutual"])),
            int(bool(entry["mutual"])),
            entry_key,
        )

    def select(entry_key: tuple[str, str, int, int]) -> None:
        node_a, node_b = eligible[entry_key]["nodes"]
        domain_pair = eligible[entry_key]["domain_pair"]
        selected.add(entry_key)
        degree[node_a] += 1
        degree[node_b] += 1
        selected_by_pair[domain_pair] += 1

    target_total = min(requested_total, len(eligible))
    if config.cross_selection_strategy == "balanced":
        # Give low-availability nodes an early chance to receive a bridge.
        incident: dict[int, list[tuple[str, str, int, int]]] = defaultdict(list)
        for entry_key, entry in eligible.items():
            node_a, node_b = entry["nodes"]
            incident[node_a].append(entry_key)
            incident[node_b].append(entry_key)
        for values in incident.values():
            values.sort(key=priority, reverse=True)
        node_order = sorted(incident, key=lambda node: (len(incident[node]), node))
        for level in range(1, config.cross_max_degree + 1):
            for node in node_order:
                if len(selected) >= target_total:
                    break
                if degree[node] >= level:
                    continue
                for entry_key in incident[node]:
                    if entry_key in selected:
                        continue
                    node_a, node_b = eligible[entry_key]["nodes"]
                    domain_pair = eligible[entry_key]["domain_pair"]
                    if selected_by_pair[domain_pair] >= budgets[domain_pair]:
                        continue
                    if (
                        degree[node_a] >= config.cross_max_degree
                        or degree[node_b] >= config.cross_max_degree
                    ):
                        continue
                    select(entry_key)
                    break
            if len(selected) >= target_total:
                break

    for domain_pair in sorted(by_domain_pair):
        for entry_key in sorted(by_domain_pair[domain_pair], key=priority, reverse=True):
            if selected_by_pair[domain_pair] >= budgets[domain_pair]:
                break
            if entry_key in selected:
                continue
            node_a, node_b = eligible[entry_key]["nodes"]
            if degree[node_a] >= config.cross_max_degree or degree[node_b] >= config.cross_max_degree:
                continue
            select(entry_key)

    if len(selected) < target_total:
        for entry_key in sorted(eligible, key=priority, reverse=True):
            if len(selected) >= target_total:
                break
            if entry_key in selected:
                continue
            node_a, node_b = eligible[entry_key]["nodes"]
            if degree[node_a] >= config.cross_max_degree or degree[node_b] >= config.cross_max_degree:
                continue
            select(entry_key)

    removed = 0
    if config.cross_control_mode == "annotate_budget":
        # Annotation mode retains non-core pairs but labels their bridge tier.
        for candidate_key, entry_key in candidate_to_entry.items():
            edge = candidates[candidate_key]
            tier = "core" if entry_key in selected else "bridge"
            if edge.relation_type.startswith("cross_"):
                base_relation = edge.relation_type
            else:
                base_relation = "cross_domain_similarity"
            edge.relation_type = f"{base_relation}_{tier}"
    else:
        for candidate_key, entry_key in list(candidate_to_entry.items()):
            if entry_key not in selected:
                del candidates[candidate_key]
                removed += 1
    pair_diagnostics = {
        "|".join(key): {
            "capacity": capacities[key],
            "budget": budgets[key],
            "selected": selected_by_pair.get(key, 0),
            "weight": float(weights[key]),
        }
        for key in sorted(capacities)
    }
    return {
        "enabled": True,
        "mode": config.cross_control_mode,
        "pair_budget_mode": config.cross_pair_budget_mode,
        "selection_strategy": config.cross_selection_strategy,
        "rho": config.cross_budget_rho,
        "max_degree": config.cross_max_degree,
        "requested_undirected_budget": requested_total,
        "candidate_undirected_before_gate": before_undirected,
        "candidate_undirected_after_gate": len(eligible),
        "selected_undirected": len(selected),
        "directed_before": before_directed,
        "directed_after": before_directed - removed,
        "noncore_action": (
            "annotated_bridge"
            if config.cross_control_mode == "annotate_budget"
            else "removed"
        ),
        "maximum_realized_degree": max(degree.values(), default=0),
        "mean_realized_degree": float(np.mean(list(degree.values()))) if degree else 0.0,
        "cluster_gate": gate_diagnostics,
        "domain_pairs": pair_diagnostics,
    }


def _ontology_reliability(
    data: BenchmarkData,
    candidates: dict[tuple[int, int, str], CandidateEdge],
    visible: np.ndarray,
    ontology: OntologyIndex,
    max_distance: int,
) -> tuple[float, dict[str, float]]:
    """Calibrate ontology reliability from visible expression agreement."""

    compatible_scores: list[float] = []
    incompatible_scores: list[float] = []
    terms = data.nodes["cell_type_ontology_term_id"].astype(str).to_numpy()
    for edge in candidates.values():
        if not (visible[edge.src] and visible[edge.dst]):
            continue
        expression = next(
            (item.normalized_score for item in edge.evidence if "expression" in item.evidence_type),
            None,
        )
        if expression is None or terms[edge.src] not in ontology.nodes or terms[edge.dst] not in ontology.nodes:
            continue
        if ontology.distance(terms[edge.src], terms[edge.dst], max_distance) is None:
            incompatible_scores.append(float(expression))
        else:
            compatible_scores.append(float(expression))
    if not compatible_scores or not incompatible_scores:
        return 0.20, {"signal": 0.0, "compatible_n": len(compatible_scores), "incompatible_n": len(incompatible_scores)}
    difference = float(np.mean(compatible_scores) - np.mean(incompatible_scores))
    signal = float(np.clip(difference / 0.25, 0.0, 1.0))
    reliability = float(0.20 + 0.65 * signal)
    return reliability, {
        "signal": signal,
        "compatible_n": len(compatible_scores),
        "incompatible_n": len(incompatible_scores),
        "compatible_mean_expression": float(np.mean(compatible_scores)),
        "incompatible_mean_expression": float(np.mean(incompatible_scores)),
    }


def _permuted_ontology_reliability(
    data: BenchmarkData,
    candidates: dict[tuple[int, int, str], CandidateEdge],
    visible: np.ndarray,
    ontology: OntologyIndex,
    max_distance: int,
    seed: int,
) -> float:
    """Estimate the ontology reliability expected under shuffled labels."""

    terms = data.nodes["cell_type_ontology_term_id"].astype(str).to_numpy().copy()
    rng = np.random.default_rng(seed)
    terms[visible] = rng.permutation(terms[visible])
    compatible_scores: list[float] = []
    incompatible_scores: list[float] = []
    for edge in candidates.values():
        if not (visible[edge.src] and visible[edge.dst]):
            continue
        expression = next(
            (item.normalized_score for item in edge.evidence if "expression" in item.evidence_type),
            None,
        )
        if expression is None:
            continue
        if ontology.distance(terms[edge.src], terms[edge.dst], max_distance) is None:
            incompatible_scores.append(float(expression))
        else:
            compatible_scores.append(float(expression))
    if not compatible_scores or not incompatible_scores:
        return 0.20
    difference = float(np.mean(compatible_scores) - np.mean(incompatible_scores))
    signal = float(np.clip(difference / 0.25, 0.0, 1.0))
    return float(0.20 + 0.65 * signal)


def _retain_ontology_pair(src: int, dst: int, config: PipelineConfig) -> bool:
    """Apply one nested deterministic mask to ontology support and evidence."""

    if config.ontology_edge_dropout <= 0:
        return True
    if config.ontology_edge_dropout >= 1:
        return False
    left, right = sorted((int(src), int(dst)))
    payload = (
        f"dogma-ontology-dropout-v1|{config.ontology_dropout_seed}|{left}|{right}"
    ).encode("ascii")
    value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") / 2**64
    return value >= config.ontology_edge_dropout


def _ontology_mask_summary(
    pairs: set[tuple[int, int]], config: PipelineConfig
) -> dict[str, object]:
    ordered = sorted(tuple(sorted((int(src), int(dst)))) for src, dst in pairs)
    decisions = [
        (src, dst, _retain_ontology_pair(src, dst, config)) for src, dst in ordered
    ]
    payload = "\n".join(
        f"{src},{dst},{int(retained)}" for src, dst, retained in decisions
    ).encode("ascii")
    retained = sum(int(item[2]) for item in decisions)
    return {
        "eligible_unique_undirected_pairs": int(len(decisions)),
        "retained_unique_undirected_pairs": int(retained),
        "dropped_unique_undirected_pairs": int(len(decisions) - retained),
        "realized_retained_fraction": float(retained / len(decisions))
        if decisions
        else 0.0,
        "mask_sha256": hashlib.sha256(payload).hexdigest(),
        "dropout": float(config.ontology_edge_dropout),
        "seed": int(config.ontology_dropout_seed),
        "mask_unit": "unique_undirected_node_pair",
    }


def _add_ontology_support_and_evidence(
    data: BenchmarkData,
    config: PipelineConfig,
    candidates: dict[tuple[int, int, str], CandidateEdge],
    visible: np.ndarray,
    ontology: OntologyIndex,
) -> dict[str, object]:
    """Add leakage-safe hard ontology support after permutation calibration."""

    terms = data.nodes["cell_type_ontology_term_id"].astype(str).to_numpy()
    reliability, diagnostics = _ontology_reliability(
        data, candidates, visible, ontology, config.ontology_max_distance
    )
    permuted_reliability = _permuted_ontology_reliability(
        data,
        candidates,
        visible,
        ontology,
        config.ontology_max_distance,
        config.seed + 1701,
    )
    concentration = 24.0
    mask_pairs: set[tuple[int, int]] = set()
    reliability_drop = reliability - permuted_reliability
    if reliability_drop < config.ontology_min_permutation_gap:
        # Disable the channel when visible labels add no signal over chance.
        diagnostics.update(
            {
                "reliability_mean": reliability,
                "permuted_label_reliability_mean": permuted_reliability,
                "reliability_drop_under_permutation": reliability_drop,
                "positive_observations": 0,
                "negative_observations": 0,
                "visible_cells": int(visible.sum()),
                "channel_enabled": False,
                "disabled_reason": "permutation_gap_below_threshold",
            }
        )
        return diagnostics

    # Propose ontology-compatible neighbors only among visible cells.
    for domain, frame in data.nodes.groupby("domain", sort=True):
        indices = frame["node_index"].to_numpy(dtype=np.int64)
        domain_visible = indices[visible[indices]]
        if len(domain_visible) < 2:
            continue
        domain_features = normalize(
            data.statistical_features[domain_visible], norm="l2"
        )
        local_by_global = {int(value): pos for pos, value in enumerate(domain_visible)}
        for src in domain_visible:
            allowed_terms = ontology.distances_from(
                terms[src], config.ontology_max_distance
            )
            possible = np.asarray(
                [
                    dst
                    for dst in domain_visible
                    if dst != src and terms[dst] in allowed_terms
                ],
                dtype=np.int64,
            )
            if possible.size == 0:
                continue
            src_vector = domain_features[local_by_global[int(src)]]
            possible_local = np.asarray([local_by_global[int(dst)] for dst in possible])
            scores = domain_features[possible_local] @ src_vector
            keep = min(config.ontology_k, len(possible))
            selected = np.argpartition(scores, -keep)[-keep:]
            for position in selected:
                dst = int(possible[position])
                mask_pairs.add(tuple(sorted((int(src), dst))))
                if not _retain_ontology_pair(int(src), dst, config):
                    continue
                edge = _add_candidate(
                    candidates,
                    src=int(src),
                    dst=dst,
                    relation_type="ontology_admissible",
                    condition=str(data.nodes.at[int(src), "condition"]),
                )

    observed = 0
    negative = 0
    for edge in candidates.values():
        if not (visible[edge.src] and visible[edge.dst]):
            continue
        mask_pairs.add(tuple(sorted((int(edge.src), int(edge.dst)))))
        if not _retain_ontology_pair(edge.src, edge.dst, config):
            continue
        source_term = terms[edge.src]
        target_term = terms[edge.dst]
        if source_term not in ontology.nodes or target_term not in ontology.nodes:
            continue
        distance = ontology.distance(
            source_term, target_term, config.ontology_max_distance
        )
        if distance is None:
            score = 0.03
            raw_score = float(config.ontology_max_distance + 1)
            negative += 1
        else:
            score = ontology.compatibility(
                source_term, target_term, config.ontology_max_distance
            )
            raw_score = float(distance)
            observed += 1
        edge.add(
            EvidenceRecord(
                evidence_type="ontology_compatibility",
                raw_score=raw_score,
                normalized_score=float(np.clip(score, 0.01, 0.999)),
                reliability_alpha=reliability * concentration,
                reliability_beta=(1.0 - reliability) * concentration,
                outlier_prior=config.outlier_prior,
                time_scale="static_semantic",
                source_asset=str(ontology.source),
                visibility_reason="reference_label_visible",
                metadata={
                    "source_term": source_term,
                    "target_term": target_term,
                    "distance": distance,
                    "is_a_is_not_direction": True,
                },
            )
        )
    diagnostics.update(
        {
            "reliability_mean": reliability,
            "permuted_label_reliability_mean": permuted_reliability,
            "reliability_drop_under_permutation": reliability - permuted_reliability,
            "positive_observations": observed,
            "negative_observations": negative,
            "visible_cells": int(visible.sum()),
            "channel_enabled": True,
            "edge_dropout": float(config.ontology_edge_dropout),
            "dropout_seed": int(config.ontology_dropout_seed),
            "dropout_mask": _ontology_mask_summary(mask_pairs, config),
        }
    )
    return diagnostics


def _row_softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / np.maximum(exponent.sum(axis=1, keepdims=True), 1e-12)


def _prototype_ontology_posteriors(
    data: BenchmarkData,
    config: PipelineConfig,
    visible: np.ndarray,
    ontology: OntologyIndex,
) -> tuple[list[dict[str, float]], np.ndarray, dict[str, float], dict[str, object]]:
    """Infer per-cell ontology posteriors from visible domain prototypes."""

    terms = data.nodes["cell_type_ontology_term_id"].astype(str).to_numpy()
    domains = data.nodes["domain"].astype(str).to_numpy()
    posteriors: list[dict[str, float]] = [{} for _ in range(data.n_nodes)]
    confidence = np.zeros(data.n_nodes, dtype=float)
    reliability_by_domain: dict[str, float] = {}
    domain_diagnostics: dict[str, object] = {}
    rng = np.random.default_rng(config.seed + 3907)

    for domain in sorted(np.unique(domains).tolist()):
        indices = np.flatnonzero(domains == domain)
        reference = indices[
            visible[indices] & np.isin(terms[indices], list(ontology.nodes))
        ]
        term_names = sorted(np.unique(terms[reference]).tolist())
        if len(reference) < 4 or len(term_names) < 2:
            domain_diagnostics[domain] = {
                "enabled": False,
                "reason": "insufficient_reference_terms",
                "reference_cells": int(len(reference)),
                "terms": int(len(term_names)),
            }
            continue

        features = data.statistical_features[indices].astype(np.float64, copy=True)
        features -= features.mean(axis=0, keepdims=True)
        scale = features.std(axis=0, keepdims=True)
        scale[scale < 1e-6] = 1.0
        features = normalize(features / scale, norm="l2")
        local_by_global = {int(value): position for position, value in enumerate(indices)}
        term_lookup = {term: position for position, term in enumerate(term_names)}
        sums = np.zeros((len(term_names), features.shape[1]), dtype=np.float64)
        counts = np.zeros(len(term_names), dtype=np.int64)
        for global_index in reference:
            term_index = term_lookup[terms[global_index]]
            sums[term_index] += features[local_by_global[int(global_index)]]
            counts[term_index] += 1
        prototypes = normalize(sums, norm="l2")
        probabilities = _row_softmax(
            (features @ prototypes.T) / config.soft_ontology_temperature
        )
        keep = min(config.soft_ontology_top_k, len(term_names))
        for local_index, global_index in enumerate(indices):
            selected = np.argpartition(probabilities[local_index], -keep)[-keep:]
            selected = selected[np.argsort(-probabilities[local_index, selected])]
            values = probabilities[local_index, selected]
            values /= max(values.sum(), 1e-12)
            posteriors[int(global_index)] = {
                term_names[int(term_index)]: float(value)
                for term_index, value in zip(selected, values)
            }
            if len(values) <= 1:
                confidence[int(global_index)] = 1.0
            else:
                entropy = float(-(values * np.log(values + 1e-12)).sum())
                confidence[int(global_index)] = float(
                    np.clip(1.0 - entropy / math.log(len(values)), 0.0, 1.0)
                )

        # Leave-one-out accuracy calibrates each domain without self-matching.
        truth: list[str] = []
        prediction: list[str] = []
        for global_index in reference:
            own_term = terms[global_index]
            own_term_index = term_lookup[own_term]
            if counts[own_term_index] <= 1:
                continue
            local_index = local_by_global[int(global_index)]
            loo_prototypes = prototypes.copy()
            loo_vector = sums[own_term_index] - features[local_index]
            loo_norm = np.linalg.norm(loo_vector)
            if loo_norm <= 1e-12:
                continue
            loo_prototypes[own_term_index] = loo_vector / loo_norm
            scores = features[local_index] @ loo_prototypes.T
            truth.append(own_term)
            prediction.append(term_names[int(np.argmax(scores))])
        if truth:
            truth_array = np.asarray(truth, dtype=object)
            prediction_array = np.asarray(prediction, dtype=object)
            accuracy = float(np.mean(truth_array == prediction_array))
            permuted_accuracy = float(
                np.mean(rng.permutation(truth_array) == prediction_array)
            )
        else:
            accuracy = 0.0
            permuted_accuracy = 0.0
        accuracy_gap = max(0.0, accuracy - permuted_accuracy)
        signal = float(
            np.clip(accuracy_gap / max(1.0 - permuted_accuracy, 1e-6), 0.0, 1.0)
        )
        reliability = float(0.20 + 0.65 * signal)
        enabled = accuracy_gap >= config.soft_ontology_min_accuracy_gap
        if enabled:
            reliability_by_domain[domain] = reliability
        domain_diagnostics[domain] = {
            "enabled": enabled,
            "reference_cells": int(len(reference)),
            "calibration_cells": int(len(truth)),
            "terms": int(len(term_names)),
            "leave_one_out_accuracy": accuracy,
            "permuted_accuracy": permuted_accuracy,
            "accuracy_gap": accuracy_gap,
            "reliability_mean": reliability,
            "mean_posterior_confidence": float(confidence[indices].mean()),
        }
    return posteriors, confidence, reliability_by_domain, domain_diagnostics


def _add_soft_ontology_evidence(
    data: BenchmarkData,
    config: PipelineConfig,
    candidates: dict[tuple[int, int, str], CandidateEdge],
    visible: np.ndarray,
    ontology: OntologyIndex,
) -> dict[str, object]:
    """Attach confidence-weighted compatibility between ontology posteriors."""

    if config.soft_ontology_mode == "none":
        return {"enabled": False, "mode": "none"}
    (
        posteriors,
        confidence,
        reliability_by_domain,
        domain_diagnostics,
    ) = _prototype_ontology_posteriors(data, config, visible, ontology)
    data.nodes["soft_ontology_posterior"] = posteriors
    data.nodes["soft_ontology_confidence"] = confidence
    if not reliability_by_domain:
        return {
            "enabled": False,
            "mode": config.soft_ontology_mode,
            "reason": "no_domain_passed_calibration",
            "domains": domain_diagnostics,
        }

    domains = data.nodes["domain"].astype(str).to_numpy()
    compatibility_cache: dict[tuple[str, str], float] = {}

    def compatibility(left: str, right: str) -> float:
        key = tuple(sorted((left, right)))
        if key not in compatibility_cache:
            compatibility_cache[key] = ontology.compatibility(
                left, right, config.ontology_max_distance
            )
        return compatibility_cache[key]

    used = 0
    skipped = 0
    scores: list[float] = []
    mask_pairs: set[tuple[int, int]] = set()
    concentration = 20.0
    for edge in candidates.values():
        mask_pairs.add(tuple(sorted((int(edge.src), int(edge.dst)))))
        if not _retain_ontology_pair(edge.src, edge.dst, config):
            skipped += 1
            continue
        source_posterior = posteriors[edge.src]
        target_posterior = posteriors[edge.dst]
        source_reliability = reliability_by_domain.get(domains[edge.src])
        target_reliability = reliability_by_domain.get(domains[edge.dst])
        if (
            not source_posterior
            or not target_posterior
            or source_reliability is None
            or target_reliability is None
        ):
            skipped += 1
            continue
        expected_compatibility = 0.0
        for source_term, source_probability in source_posterior.items():
            for target_term, target_probability in target_posterior.items():
                expected_compatibility += (
                    source_probability
                    * target_probability
                    * compatibility(source_term, target_term)
                )
        semantic_probability = float(
            np.clip(0.05 + 0.90 * expected_compatibility, 0.01, 0.99)
        )
        joint_confidence = math.sqrt(
            max(confidence[edge.src], 0.0) * max(confidence[edge.dst], 0.0)
        )
        calibrated_probability = float(
            np.clip(
                0.5 + joint_confidence * (semantic_probability - 0.5),
                0.01,
                0.99,
            )
        )
        reliability = math.sqrt(source_reliability * target_reliability)
        edge.add(
            EvidenceRecord(
                evidence_type="ontology_soft_compatibility",
                raw_score=float(expected_compatibility),
                normalized_score=calibrated_probability,
                reliability_alpha=reliability * concentration,
                reliability_beta=(1.0 - reliability) * concentration,
                outlier_prior=config.outlier_prior,
                time_scale="static_semantic_soft",
                source_asset=str(ontology.source),
                visibility_reason="reference_trained_prototype_posterior",
                metadata={
                    "source_top_term": next(iter(source_posterior)),
                    "target_top_term": next(iter(target_posterior)),
                    "joint_confidence": joint_confidence,
                    "leakage_safe_reference_only": True,
                },
            )
        )
        scores.append(calibrated_probability)
        used += 1
    return {
        "enabled": True,
        "mode": config.soft_ontology_mode,
        "evidence_edges": used,
        "skipped_edges": skipped,
        "coverage": float(used / max(len(candidates), 1)),
        "mean_calibrated_probability": float(np.mean(scores)) if scores else np.nan,
        "dropout_mask": _ontology_mask_summary(mask_pairs, config),
        "domains": domain_diagnostics,
    }


def _add_weak_pseudotime(
    data: BenchmarkData,
    config: PipelineConfig,
    candidates: dict[tuple[int, int, str], CandidateEdge],
    undirected_pairs: list[tuple[int, int]],
) -> dict[str, object]:
    """Add directional evidence from noisy expression-derived pseudotime."""

    times = pd.to_numeric(data.nodes["mean_pseudotime"], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(times)
    if finite.sum() == 0:
        return {"enabled": False, "reason": "missing_mean_pseudotime"}
    pair_array = np.asarray(undirected_pairs, dtype=np.int64)
    reliability = infer_weak_pseudotime_reliability(times, pair_array, config.seed)
    # A shuffled-time baseline records how much ordering signal is identifiable.
    shuffled_times = times.copy()
    rng = np.random.default_rng(config.seed + 2309)
    shuffled_times[finite] = rng.permutation(shuffled_times[finite])
    corrupted_reliability = infer_weak_pseudotime_reliability(
        shuffled_times, pair_array, config.seed
    )
    finite_times = times[finite]
    scale = float(np.nanmedian(np.abs(finite_times - np.nanmedian(finite_times))))
    scale = max(scale, 1e-3)
    used = 0
    for edge in candidates.values():
        if not (finite[edge.src] and finite[edge.dst]):
            continue
        score = forward_score(times[edge.src], times[edge.dst], scale)
        if config.directional_pseudotime_relations:
            if (
                score >= config.pseudotime_relation_threshold
                and edge.relation_type == "static_similarity"
            ):
                edge.relation_type = "developmental_transport"
        else:
            edge.relation_type = "developmental_transport"
        edge.source_time = float(times[edge.src])
        edge.target_time = float(times[edge.dst])
        edge.add(
            EvidenceRecord(
                evidence_type="weak_pseudotime",
                raw_score=float(times[edge.dst] - times[edge.src]),
                normalized_score=float(np.clip(score, 0.01, 0.999)),
                reliability_alpha=float(reliability["alpha"]),
                reliability_beta=float(reliability["beta"]),
                outlier_prior=max(config.outlier_prior, 0.15),
                time_scale="expression_derived_pseudotime",
                source_asset="graph3/Mouse_thymus.h5ad:obs.mean_pseudotime",
                visibility_reason="weak_nonindependent_expression_order",
                metadata={"physical_time": False, "scale": scale},
            )
        )
        used += 1
    return {
        "enabled": True,
        "edges": used,
        "scale": scale,
        **reliability,
        "permuted_time_reliability_mean": corrupted_reliability["mean"],
        "reliability_drop_under_permutation": (
            reliability["mean"] - corrupted_reliability["mean"]
        ),
    }


def build_support(
    data: BenchmarkData,
    config: PipelineConfig,
    ontology_visibility: np.ndarray,
) -> SupportResult:
    """Assemble all candidate-support channels and their diagnostics."""

    if ontology_visibility.shape != (data.n_nodes,):
        raise ValueError("ontology_visibility has the wrong shape")
    candidates: dict[tuple[int, int, str], CandidateEdge] = {}
    # Expression neighborhoods establish the base within- and cross-domain graph.
    mnn_pairs, all_within_pairs, within_diagnostics = _within_domain_support(
        data, config, candidates
    )
    cross_species_diagnostics = _add_cross_group_support(data, config, candidates)
    cross_domain_diagnostics = _add_cross_domain_joint_pca_support(data, config, candidates)
    # Semantic channels are calibrated only from labels allowed by visibility.
    ontology = OntologyIndex.from_owl(config.ontology_path)
    soft_ontology_diagnostics = _add_soft_ontology_evidence(
        data, config, candidates, ontology_visibility, ontology
    )
    ontology_diagnostics = _add_ontology_support_and_evidence(
        data, config, candidates, ontology_visibility, ontology
    )
    # Capacity control runs after evidence attachment so ranking uses all channels.
    cross_capacity_diagnostics = _apply_cross_domain_capacity_control(
        data, config, candidates
    )
    pseudotime_diagnostics = _add_weak_pseudotime(
        data, config, candidates, all_within_pairs
    )

    mnn_frame = pd.DataFrame(mnn_pairs, columns=["src", "dst"])
    if not mnn_frame.empty:
        degree = mnn_frame.groupby("src").size().to_dict()
        mnn_frame["transition_prob"] = [
            1.0 / degree[int(src)] for src in mnn_frame["src"]
        ]
    else:
        mnn_frame["transition_prob"] = pd.Series(dtype=float)
    return SupportResult(
        candidates=candidates,
        mnn_edges=mnn_frame,
        diagnostics={
            "within_domain": within_diagnostics,
            "cross_species": cross_species_diagnostics,
            "cross_domain": cross_domain_diagnostics,
            "cross_capacity_control": cross_capacity_diagnostics,
            "ontology": ontology_diagnostics,
            "soft_ontology": soft_ontology_diagnostics,
            "weak_pseudotime": pseudotime_diagnostics,
            "candidate_edges": len(candidates),
            "mnn_directed_edges": len(mnn_frame),
        },
    )
