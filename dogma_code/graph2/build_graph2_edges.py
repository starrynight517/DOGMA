#!/usr/bin/env python3
"""
Build edges on top of the graph2 edgeless graph.

Design:
1. Intra-organ edges use MNN over retained PCA features for each sampled organ.
2. Ontology edges first filter candidates by cell type ontology distance in hcao.owl,
   then select global top-k edges by cell PCA cosine similarity.
3. No cross-species edges are built; all graph2 cells are treated as Homo sapiens.
"""

from __future__ import annotations

import argparse
import heapq
import json
import pickle
import random
import time
import warnings
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors
from torch_geometric.data import Data

warnings.filterwarnings("ignore")


SCRIPT_PATH = Path(__file__).resolve()
WORKSPACE_ROOT = SCRIPT_PATH.parents[3]
DOGMA_ROOT = WORKSPACE_ROOT / "data"
DEFAULT_GRAPH_PT = DOGMA_ROOT / "graph2" / "graph_from_h5ad" / "edgeless_cell_graph.pt"
DEFAULT_OUTPUT_DIR = DOGMA_ROOT / "graph2" / "graph_with_ontology_edges"
DEFAULT_ONTOLOGY_OWL = DOGMA_ROOT / "hcao.owl"

EDGE_TYPE_TO_ID = {
    "intra_organ_mnn": 0,
    "cell_type_ontology": 1,
}

PERTURBATION_MODES = (
    "none",
    "random_edge_drop",
    "node_drop",
    "subtree_drop",
    "term_missing",
)


@dataclass
class OrganCells:
    organ: str
    source_file: str
    graph_indices: np.ndarray
    leiden_clusters: np.ndarray
    cell_ids: List[str]


@dataclass
class OntologyGraph:
    adjacency: Dict[str, Set[str]]
    nodes: Set[str]
    child_to_parents: Dict[str, Set[str]]
    parent_to_children: Dict[str, Set[str]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build intra-organ MNN edges and PCA-similarity top-k ontology edges for graph2")
    parser.add_argument("--graph-pt", type=Path, default=DEFAULT_GRAPH_PT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--ontology-owl-path", type=Path, default=DEFAULT_ONTOLOGY_OWL)
    parser.add_argument("--intra-organ-k", type=int, default=15)
    parser.add_argument(
        "--ontology-top-k",
        type=int,
        default=None,
        help="Global top-k ontology edges ranked by PCA cosine similarity. Preferred over --ontology-sample-ratio.",
    )
    parser.add_argument(
        "--ontology-sample-ratio",
        type=float,
        default=0.01,
        help="Legacy fallback used only when --ontology-top-k is not set. The ratio is converted to a global top-k budget.",
    )
    parser.add_argument("--ontology-min-distance", type=int, default=1)
    parser.add_argument("--ontology-max-distance", type=int, default=3)
    parser.add_argument(
        "--max-ontology-degree-per-node",
        type=int,
        default=8,
        help="Legacy compatibility argument. Ignored when ontology edges are selected by global PCA top-k.",
    )
    parser.add_argument(
        "--ontology-perturbation-mode",
        type=str,
        choices=PERTURBATION_MODES,
        default="none",
        help="Method for injecting missingness into the cell ontology",
    )
    parser.add_argument(
        "--ontology-perturbation-rate",
        type=float,
        default=0.0,
        help="Missingness rate; 0 disables perturbation",
    )
    parser.add_argument(
        "--ontology-perturbation-seed",
        type=int,
        default=42,
        help="Ontology perturbation seed, independent of model-training seeds",
    )
    parser.add_argument(
        "--ontology-keep-connected-component",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to keep only components connected to dataset CL terms after perturbation",
    )
    parser.add_argument(
        "--ontology-report-path",
        type=Path,
        default=None,
        help="Ontology perturbation report path; defaults to output-dir/ontology_perturbation_report.json",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def get_output_paths(output_dir: Path) -> Dict[str, Path]:
    return {
        "graph_pt": output_dir / "cell_graph_with_edges.pt",
        "summary": output_dir / "edge_summary.txt",
        "stats_json": output_dir / "edge_stats.json",
        "edge_metadata": output_dir / "edge_metadata.pkl",
        "ontology_report": output_dir / "ontology_perturbation_report.json",
    }


def validate_output_dir(output_dir: Path, overwrite: bool) -> None:
    paths = get_output_paths(output_dir)
    existing = [path for path in paths.values() if path.exists()]
    if existing and not overwrite:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(
            f"Output directory '{output_dir}' already contains graph2 edge-building outputs: {names}."
            "Pass --overwrite to replace them."
        )


def load_graph(graph_path: Path) -> Data:
    graph_data = torch.load(graph_path, weights_only=False)
    if not isinstance(graph_data, Data):
        raise TypeError(f"Expected torch_geometric.data.Data, got {type(graph_data)}")
    if not hasattr(graph_data, "obs"):
        raise ValueError("Input graph is missing obs metadata")
    return graph_data


def collect_organ_cells(graph_data: Data) -> Dict[str, OrganCells]:
    obs = graph_data.obs.copy()
    if "graph_index" not in obs.columns:
        raise ValueError("Graph metadata is missing graph_index")

    required = {"organ", "source_file", "leiden_cluster"}
    missing = sorted(required - set(obs.columns))
    if missing:
        raise ValueError(f"Graph metadata is missing required fields: {missing}")

    organ_map: Dict[str, OrganCells] = {}
    for organ, group in obs.groupby("organ", sort=False):
        group = group.sort_values("graph_index")
        source_files = group["source_file"].dropna().astype(str).unique().tolist()
        if len(source_files) != 1:
            raise ValueError(f"Organ '{organ}' maps to multiple source_file values: {source_files}")

        organ_map[str(organ)] = OrganCells(
            organ=str(organ),
            source_file=source_files[0],
            graph_indices=group["graph_index"].to_numpy(dtype=np.int64),
            leiden_clusters=group["leiden_cluster"].astype(str).to_numpy(),
            cell_ids=group.index.astype(str).tolist(),
        )
    return organ_map


def find_intra_organ_mnn(features: np.ndarray, global_indices: np.ndarray, k: int) -> List[Tuple[int, int]]:
    if len(global_indices) <= 1:
        return []

    actual_k = min(k, len(global_indices) - 1)
    if actual_k < 1:
        return []

    nbrs = NearestNeighbors(n_neighbors=actual_k + 1, metric="cosine")
    nbrs.fit(features)
    _, indices = nbrs.kneighbors(features)

    undirected_edges: List[Tuple[int, int]] = []
    for i in range(len(global_indices)):
        neighbors_i = set(indices[i][1:])
        for j in neighbors_i:
            if j <= i:
                continue
            neighbors_j = set(indices[j][1:])
            if i in neighbors_j:
                undirected_edges.append((int(global_indices[i]), int(global_indices[j])))
    return undirected_edges


def l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    return (matrix / norms).astype(np.float32, copy=False)


def normalize_ontology_id(value: str | None) -> str:
    if not value:
        return ""
    text = str(value).strip()
    if not text:
        return ""

    if text.startswith("http://purl.obolibrary.org/obo/"):
        text = text.rsplit("/", 1)[-1]
    elif text.startswith("http://www.w3.org/2002/07/owl#"):
        text = text.rsplit("#", 1)[-1]
        return text
    elif "#" in text:
        text = text.rsplit("#", 1)[-1]

    if "_" in text:
        prefix, suffix = text.split("_", 1)
        if suffix.isdigit():
            return f"{prefix}:{suffix}"
    return text


def clone_ontology_graph(ontology_graph: OntologyGraph) -> OntologyGraph:
    return OntologyGraph(
        adjacency={node: set(neighbors) for node, neighbors in ontology_graph.adjacency.items()},
        nodes=set(ontology_graph.nodes),
        child_to_parents={node: set(parents) for node, parents in ontology_graph.child_to_parents.items()},
        parent_to_children={node: set(children) for node, children in ontology_graph.parent_to_children.items()},
    )


def iter_undirected_ontology_edges(ontology_graph: OntologyGraph) -> Iterable[Tuple[str, str]]:
    for src, neighbors in ontology_graph.adjacency.items():
        for dst in neighbors:
            if src < dst:
                yield src, dst


def ontology_edge_count(ontology_graph: OntologyGraph) -> int:
    return sum(1 for _ in iter_undirected_ontology_edges(ontology_graph))


def connected_components(ontology_graph: OntologyGraph) -> List[Set[str]]:
    visited: Set[str] = set()
    components: List[Set[str]] = []

    for node in ontology_graph.nodes:
        if node in visited:
            continue
        component: Set[str] = set()
        queue: deque[str] = deque([node])
        visited.add(node)
        while queue:
            current = queue.popleft()
            component.add(current)
            for neighbor in ontology_graph.adjacency.get(current, set()):
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                queue.append(neighbor)
        components.append(component)
    return components


def compute_ontology_graph_stats(
    ontology_graph: OntologyGraph,
    *,
    dataset_terms: Set[str] | None = None,
    excluded_terms: Set[str] | None = None,
) -> Dict[str, Any]:
    dataset_terms = set(dataset_terms or set())
    excluded_terms = set(excluded_terms or set())
    active_dataset_terms = dataset_terms - excluded_terms
    covered_dataset_terms = active_dataset_terms & ontology_graph.nodes
    missing_dataset_terms = sorted(active_dataset_terms - ontology_graph.nodes)
    components = connected_components(ontology_graph)

    return {
        "nodes": int(len(ontology_graph.nodes)),
        "undirected_edges": int(ontology_edge_count(ontology_graph)),
        "connected_components": int(len(components)),
        "largest_component_nodes": int(max((len(component) for component in components), default=0)),
        "dataset_term_count": int(len(dataset_terms)),
        "dataset_term_count_active": int(len(active_dataset_terms)),
        "dataset_term_count_covered": int(len(covered_dataset_terms)),
        "dataset_term_coverage": (
            float(len(covered_dataset_terms) / len(active_dataset_terms))
            if active_dataset_terms
            else 0.0
        ),
        "dataset_terms_missing_from_graph": missing_dataset_terms,
        "dataset_terms_excluded": sorted(excluded_terms),
    }


def remove_ontology_edge(ontology_graph: OntologyGraph, node_a: str, node_b: str) -> None:
    ontology_graph.adjacency.get(node_a, set()).discard(node_b)
    ontology_graph.adjacency.get(node_b, set()).discard(node_a)

    ontology_graph.child_to_parents.get(node_a, set()).discard(node_b)
    ontology_graph.child_to_parents.get(node_b, set()).discard(node_a)
    ontology_graph.parent_to_children.get(node_a, set()).discard(node_b)
    ontology_graph.parent_to_children.get(node_b, set()).discard(node_a)


def remove_ontology_node(ontology_graph: OntologyGraph, node: str) -> None:
    if node not in ontology_graph.nodes:
        return

    neighbors = list(ontology_graph.adjacency.get(node, set()))
    for neighbor in neighbors:
        remove_ontology_edge(ontology_graph, node, neighbor)

    for parent in list(ontology_graph.child_to_parents.get(node, set())):
        ontology_graph.parent_to_children.get(parent, set()).discard(node)
    for child in list(ontology_graph.parent_to_children.get(node, set())):
        ontology_graph.child_to_parents.get(child, set()).discard(node)

    ontology_graph.adjacency.pop(node, None)
    ontology_graph.child_to_parents.pop(node, None)
    ontology_graph.parent_to_children.pop(node, None)
    ontology_graph.nodes.discard(node)


def prune_unreferenced_maps(ontology_graph: OntologyGraph) -> None:
    ontology_graph.adjacency = {
        node: {neighbor for neighbor in neighbors if neighbor in ontology_graph.nodes}
        for node, neighbors in ontology_graph.adjacency.items()
        if node in ontology_graph.nodes
    }
    ontology_graph.child_to_parents = {
        node: {parent for parent in parents if parent in ontology_graph.nodes}
        for node, parents in ontology_graph.child_to_parents.items()
        if node in ontology_graph.nodes
    }
    ontology_graph.parent_to_children = {
        node: {child for child in children if child in ontology_graph.nodes}
        for node, children in ontology_graph.parent_to_children.items()
        if node in ontology_graph.nodes
    }
    for node in ontology_graph.nodes:
        ontology_graph.adjacency.setdefault(node, set())
        ontology_graph.child_to_parents.setdefault(node, set())
        ontology_graph.parent_to_children.setdefault(node, set())


def keep_components_with_dataset_terms(ontology_graph: OntologyGraph, dataset_terms: Set[str]) -> int:
    components = connected_components(ontology_graph)
    if not components:
        return 0

    keep_nodes: Set[str] = set()
    removed_components = 0
    for component in components:
        if component & dataset_terms:
            keep_nodes.update(component)
        else:
            removed_components += 1

    if not keep_nodes:
        return 0

    for node in list(ontology_graph.nodes):
        if node not in keep_nodes:
            remove_ontology_node(ontology_graph, node)
    prune_unreferenced_maps(ontology_graph)
    return removed_components


def get_dataset_cell_type_counts(graph_data: Data) -> Dict[str, int]:
    obs = graph_data.obs.sort_values("graph_index")
    counter: Counter[str] = Counter()
    for value in obs["cell_type_ontology_term_id"].astype(str):
        if value.startswith("CL:"):
            counter[str(value)] += 1
    return dict(counter)


def get_obs_field_by_graph_index(graph_data: Data, field: str) -> np.ndarray:
    obs = graph_data.obs.sort_values("graph_index")
    graph_indices = obs["graph_index"].to_numpy(dtype=np.int64)
    values = obs[field].astype(str).to_numpy()
    mapped = np.empty(int(graph_data.num_nodes), dtype=object)
    mapped[graph_indices] = values
    return mapped


def get_ontology_ancestors(ontology_graph: OntologyGraph, term: str) -> List[str]:
    ordered: List[str] = []
    visited: Set[str] = {term}
    queue: deque[str] = deque([term])
    while queue:
        current = queue.popleft()
        for parent in sorted(ontology_graph.child_to_parents.get(current, set())):
            if parent in visited:
                continue
            visited.add(parent)
            ordered.append(parent)
            queue.append(parent)
    return ordered


def get_subtree_nodes(ontology_graph: OntologyGraph, root_term: str) -> Set[str]:
    subtree_nodes: Set[str] = set()
    queue: deque[str] = deque([root_term])
    while queue:
        current = queue.popleft()
        if current in subtree_nodes or current not in ontology_graph.nodes:
            continue
        subtree_nodes.add(current)
        for child in ontology_graph.parent_to_children.get(current, set()):
            if child not in subtree_nodes:
                queue.append(child)
    return subtree_nodes


def select_term_missing_terms(dataset_terms: Sequence[str], rate: float, rng: random.Random) -> Set[str]:
    if rate <= 0 or not dataset_terms:
        return set()
    n_remove = min(len(dataset_terms), max(1, int(round(rate * len(dataset_terms)))))
    return set(rng.sample(list(dataset_terms), n_remove))


def apply_random_edge_drop(
    ontology_graph: OntologyGraph,
    *,
    rate: float,
    rng: random.Random,
) -> Dict[str, Any]:
    undirected_edges = list(iter_undirected_ontology_edges(ontology_graph))
    if rate <= 0 or not undirected_edges:
        return {"removed_edges": 0}

    n_remove = min(len(undirected_edges), max(1, int(round(rate * len(undirected_edges)))))
    for edge in rng.sample(undirected_edges, n_remove):
        remove_ontology_edge(ontology_graph, edge[0], edge[1])
    prune_unreferenced_maps(ontology_graph)
    return {"removed_edges": int(n_remove)}


def apply_node_drop(
    ontology_graph: OntologyGraph,
    *,
    dataset_terms: Set[str],
    rate: float,
    rng: random.Random,
) -> Dict[str, Any]:
    if rate <= 0 or not ontology_graph.nodes:
        return {"removed_nodes": 0, "removed_dataset_terms": []}

    total_nodes = len(ontology_graph.nodes)
    n_remove = min(total_nodes, max(1, int(round(rate * total_nodes))))
    non_dataset_nodes = sorted(node for node in ontology_graph.nodes if node not in dataset_terms)
    dataset_nodes = sorted(node for node in ontology_graph.nodes if node in dataset_terms)
    rng.shuffle(non_dataset_nodes)
    rng.shuffle(dataset_nodes)

    selected_nodes = (non_dataset_nodes + dataset_nodes)[:n_remove]
    removed_dataset_terms = sorted(node for node in selected_nodes if node in dataset_terms)
    for node in selected_nodes:
        remove_ontology_node(ontology_graph, node)
    prune_unreferenced_maps(ontology_graph)
    return {
        "removed_nodes": int(len(selected_nodes)),
        "removed_node_ids": sorted(selected_nodes),
        "removed_dataset_terms": removed_dataset_terms,
    }


def choose_subtree_for_anchor(
    ontology_graph: OntologyGraph,
    anchor_term: str,
    *,
    remaining_target: int,
    total_nodes_before: int,
) -> Tuple[str | None, Set[str]]:
    max_subtree_size = max(1, int(total_nodes_before * 0.8))
    candidate_terms = [anchor_term] + get_ontology_ancestors(ontology_graph, anchor_term)
    best_subtree: Set[str] = set()
    best_root: str | None = None
    best_key: Tuple[int, int, str] | None = None

    for candidate in candidate_terms:
        subtree_nodes = get_subtree_nodes(ontology_graph, candidate)
        if not subtree_nodes:
            continue
        subtree_size = len(subtree_nodes)
        if subtree_size > max_subtree_size:
            continue
        key = (abs(subtree_size - remaining_target), subtree_size, candidate)
        if best_key is None or key < best_key:
            best_key = key
            best_root = candidate
            best_subtree = subtree_nodes
    return best_root, best_subtree


def apply_subtree_drop(
    ontology_graph: OntologyGraph,
    *,
    dataset_term_counts: Dict[str, int],
    rate: float,
    rng: random.Random,
) -> Dict[str, Any]:
    if rate <= 0 or not ontology_graph.nodes:
        return {
            "removed_nodes": 0,
            "removed_dataset_terms": [],
            "selected_subtree_roots": [],
        }

    total_nodes_before = len(ontology_graph.nodes)
    target_remove = min(total_nodes_before, max(1, int(round(rate * total_nodes_before))))
    removed_nodes: Set[str] = set()
    removed_dataset_terms: Set[str] = set()
    selected_roots: List[str] = []

    anchors = [
        term
        for term, _ in sorted(dataset_term_counts.items(), key=lambda item: (item[1], item[0]))
        if term in ontology_graph.nodes
    ]

    while len(removed_nodes) < target_remove and anchors:
        anchor_index = rng.randrange(len(anchors))
        anchor_term = anchors.pop(anchor_index)
        if anchor_term not in ontology_graph.nodes:
            continue

        selected_root, subtree_nodes = choose_subtree_for_anchor(
            ontology_graph,
            anchor_term,
            remaining_target=max(1, target_remove - len(removed_nodes)),
            total_nodes_before=total_nodes_before,
        )
        if not subtree_nodes:
            continue

        selected_roots.append(selected_root or anchor_term)
        removed_nodes.update(subtree_nodes)
        removed_dataset_terms.update(node for node in subtree_nodes if node in dataset_term_counts)
        for node in list(subtree_nodes):
            remove_ontology_node(ontology_graph, node)
        prune_unreferenced_maps(ontology_graph)

    if len(removed_nodes) < target_remove:
        fallback_result = apply_node_drop(
            ontology_graph,
            dataset_terms=set(dataset_term_counts),
            rate=float(target_remove - len(removed_nodes)) / max(1, len(ontology_graph.nodes)),
            rng=rng,
        )
        removed_nodes.update(fallback_result.get("removed_node_ids", []))
        removed_dataset_terms.update(fallback_result.get("removed_dataset_terms", []))

    return {
        "removed_nodes": int(len(removed_nodes)),
        "removed_dataset_terms": sorted(removed_dataset_terms),
        "selected_subtree_roots": selected_roots,
    }


def maybe_apply_ontology_perturbation(
    ontology_graph: OntologyGraph,
    graph_data: Data,
    *,
    mode: str = "none",
    rate: float = 0.0,
    seed: int = 42,
    keep_connected_component: bool = True,
) -> Tuple[OntologyGraph, Dict[str, Any], Set[str]]:
    dataset_term_counts = get_dataset_cell_type_counts(graph_data)
    dataset_terms = set(dataset_term_counts)
    pre_stats = compute_ontology_graph_stats(ontology_graph, dataset_terms=dataset_terms)
    excluded_terms: Set[str] = set()
    perturbation_graph = clone_ontology_graph(ontology_graph)
    rng = random.Random(seed)

    details: Dict[str, Any] = {}
    if mode == "none" or rate <= 0:
        details["applied"] = False
    elif mode == "random_edge_drop":
        details["applied"] = True
        details.update(apply_random_edge_drop(perturbation_graph, rate=rate, rng=rng))
    elif mode == "node_drop":
        details["applied"] = True
        details.update(apply_node_drop(perturbation_graph, dataset_terms=dataset_terms, rate=rate, rng=rng))
    elif mode == "subtree_drop":
        details["applied"] = True
        details.update(apply_subtree_drop(perturbation_graph, dataset_term_counts=dataset_term_counts, rate=rate, rng=rng))
    elif mode == "term_missing":
        details["applied"] = True
        excluded_terms = select_term_missing_terms(sorted(dataset_terms), rate, rng)
        details["excluded_dataset_terms"] = sorted(excluded_terms)
    else:
        raise ValueError(f"Unknown ontology perturbation mode: {mode}")

    removed_components = 0
    if keep_connected_component and mode != "term_missing":
        removed_components = keep_components_with_dataset_terms(perturbation_graph, dataset_terms - excluded_terms)

    post_stats = compute_ontology_graph_stats(
        perturbation_graph,
        dataset_terms=dataset_terms,
        excluded_terms=excluded_terms,
    )

    report = {
        "mode": mode,
        "rate": float(rate),
        "seed": int(seed),
        "keep_connected_component": bool(keep_connected_component),
        "pre": pre_stats,
        "post": post_stats,
        "details": details,
        "removed_non_dataset_components": int(removed_components),
    }
    return perturbation_graph, report, excluded_terms


def load_ontology_graph(owl_path: Path) -> OntologyGraph:
    if not owl_path.exists():
        raise FileNotFoundError(f"Ontology file not found: {owl_path}")

    rdf_ns = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
    owl_ns = "http://www.w3.org/2002/07/owl#"
    rdfs_ns = "http://www.w3.org/2000/01/rdf-schema#"
    ns = {"owl": owl_ns, "rdfs": rdfs_ns}

    tree = ET.parse(owl_path)
    root = tree.getroot()

    adjacency: Dict[str, Set[str]] = defaultdict(set)
    child_to_parents: Dict[str, Set[str]] = defaultdict(set)
    parent_to_children: Dict[str, Set[str]] = defaultdict(set)
    nodes: Set[str] = set()

    for cls in root.findall(".//owl:Class", ns):
        child_raw = cls.attrib.get(f"{{{rdf_ns}}}about")
        child_id = normalize_ontology_id(child_raw)
        if not child_id:
            continue

        nodes.add(child_id)
        adjacency.setdefault(child_id, set())
        child_to_parents.setdefault(child_id, set())
        parent_to_children.setdefault(child_id, set())

        for parent in cls.findall("rdfs:subClassOf", ns):
            parent_raw = parent.attrib.get(f"{{{rdf_ns}}}resource")
            parent_id = normalize_ontology_id(parent_raw)
            if not parent_id:
                continue
            nodes.add(parent_id)
            adjacency.setdefault(parent_id, set())
            child_to_parents.setdefault(parent_id, set())
            parent_to_children.setdefault(parent_id, set())
            adjacency[child_id].add(parent_id)
            adjacency[parent_id].add(child_id)
            child_to_parents[child_id].add(parent_id)
            parent_to_children[parent_id].add(child_id)

    return OntologyGraph(
        adjacency=dict(adjacency),
        nodes=nodes,
        child_to_parents=dict(child_to_parents),
        parent_to_children=dict(parent_to_children),
    )


def find_terms_within_distance(
    ontology_graph: OntologyGraph,
    source_term: str,
    *,
    min_distance: int,
    max_distance: int,
) -> Dict[str, int]:
    if source_term not in ontology_graph.nodes:
        return {}
    if max_distance < min_distance:
        return {}

    results: Dict[str, int] = {}
    visited = {source_term}
    queue: deque[Tuple[str, int]] = deque([(source_term, 0)])

    while queue:
        current, distance = queue.popleft()
        if distance >= max_distance:
            continue

        for neighbor in ontology_graph.adjacency.get(current, set()):
            if neighbor in visited:
                continue
            visited.add(neighbor)
            next_distance = distance + 1
            if min_distance <= next_distance <= max_distance:
                results[neighbor] = next_distance
            queue.append((neighbor, next_distance))

    return results


def resolve_ontology_edge_budget(
    total_candidate_edges: int,
    *,
    top_k: int | None,
    sample_ratio: float | None,
) -> Dict[str, Any]:
    if total_candidate_edges <= 0:
        return {
            "selection_strategy": "global_pca_top_k",
            "requested_top_k": int(top_k) if top_k is not None else None,
            "resolved_top_k": 0,
            "legacy_sample_ratio": float(sample_ratio) if sample_ratio is not None else None,
            "used_legacy_sample_ratio": bool(top_k is None and sample_ratio is not None),
        }

    if top_k is not None:
        requested_top_k = max(0, int(top_k))
        return {
            "selection_strategy": "global_pca_top_k",
            "requested_top_k": int(top_k),
            "resolved_top_k": int(min(total_candidate_edges, requested_top_k)),
            "legacy_sample_ratio": None,
            "used_legacy_sample_ratio": False,
        }

    if sample_ratio is None:
        raise ValueError("Either ontology_top_k or ontology_sample_ratio must be provided")

    legacy_sample_ratio = float(sample_ratio)
    if legacy_sample_ratio <= 0:
        resolved_top_k = 0
    else:
        resolved_top_k = min(total_candidate_edges, max(1, int(round(total_candidate_edges * legacy_sample_ratio))))

    return {
        "selection_strategy": "global_pca_top_k",
        "requested_top_k": None,
        "resolved_top_k": int(resolved_top_k),
        "legacy_sample_ratio": legacy_sample_ratio,
        "used_legacy_sample_ratio": True,
    }


def collect_pair_top_similarity_candidates(
    normalized_features: np.ndarray,
    cells_a: Sequence[int],
    cells_b: Sequence[int],
    *,
    keep_top_k: int,
    pair_key: str,
) -> Tuple[List[Tuple[float, int, int, str]], Dict[str, Any]]:
    if keep_top_k <= 0 or not cells_a or not cells_b:
        return [], {
            "local_top_k_considered": 0,
            "local_max_similarity": None,
            "local_min_similarity": None,
        }

    cells_a_arr = np.asarray(cells_a, dtype=np.int64)
    cells_b_arr = np.asarray(cells_b, dtype=np.int64)
    pair_scores = normalized_features[cells_a_arr] @ normalized_features[cells_b_arr].T
    flat_scores = pair_scores.reshape(-1)
    actual_keep = min(int(keep_top_k), int(flat_scores.size))
    if actual_keep <= 0:
        return [], {
            "local_top_k_considered": 0,
            "local_max_similarity": None,
            "local_min_similarity": None,
        }

    if actual_keep < flat_scores.size:
        top_indices = np.argpartition(flat_scores, -actual_keep)[-actual_keep:]
        top_scores = flat_scores[top_indices]
        order = np.argsort(-top_scores, kind="stable")
        top_indices = top_indices[order]
        top_scores = top_scores[order]
    else:
        top_indices = np.arange(flat_scores.size, dtype=np.int64)
        order = np.argsort(-flat_scores, kind="stable")
        top_indices = top_indices[order]
        top_scores = flat_scores[top_indices]

    n_cols = int(len(cells_b_arr))
    candidates: List[Tuple[float, int, int, str]] = []
    for score, flat_idx in zip(top_scores.tolist(), top_indices.tolist()):
        row = int(flat_idx // n_cols)
        col = int(flat_idx % n_cols)
        src = int(cells_a_arr[row])
        dst = int(cells_b_arr[col])
        if src == dst:
            continue
        edge = (src, dst) if src < dst else (dst, src)
        candidates.append((float(score), int(edge[0]), int(edge[1]), pair_key))

    return candidates, {
        "local_top_k_considered": int(len(candidates)),
        "local_max_similarity": float(top_scores[0]) if top_scores.size else None,
        "local_min_similarity": float(top_scores[-1]) if top_scores.size else None,
    }


def build_ontology_edges(
    graph_data: Data,
    ontology_graph: OntologyGraph,
    *,
    feature_matrix: np.ndarray,
    top_k: int | None,
    sample_ratio: float | None,
    min_distance: int,
    max_distance: int,
    max_degree_per_node: int | None,
    excluded_terms: Set[str] | None = None,
) -> Tuple[List[Tuple[int, int]], Dict[str, Any]]:
    excluded_terms = set(excluded_terms or set())
    obs = graph_data.obs.sort_values("graph_index")
    organ_by_graph_index = get_obs_field_by_graph_index(graph_data, "organ")
    graph_indices = obs["graph_index"].to_numpy(dtype=np.int64)
    cell_types = obs["cell_type_ontology_term_id"].astype(str).to_numpy()

    all_celltype_to_cells: Dict[str, List[int]] = defaultdict(list)
    for graph_index, cell_type in zip(graph_indices, cell_types):
        if str(cell_type).startswith("CL:"):
            all_celltype_to_cells[str(cell_type)].append(int(graph_index))

    dataset_terms = sorted(all_celltype_to_cells.keys())
    active_terms = sorted(term for term in dataset_terms if term not in excluded_terms)
    celltype_to_cells = {term: all_celltype_to_cells[term] for term in active_terms}
    valid_terms = sorted(term for term in active_terms if term in ontology_graph.nodes)
    terms_missing_from_graph = sorted(term for term in active_terms if term not in ontology_graph.nodes)

    distance_cache: Dict[str, Dict[str, int]] = {}
    normalized_features = l2_normalize_rows(feature_matrix)
    pair_stats: Dict[str, Dict[str, Any]] = {}
    pair_records: List[Dict[str, Any]] = []
    total_candidate_edges = 0

    for term in valid_terms:
        distance_cache[term] = find_terms_within_distance(
            ontology_graph,
            term,
            min_distance=min_distance,
            max_distance=max_distance,
        )

    for term_a in valid_terms:
        nearby_terms = distance_cache.get(term_a, {})
        for term_b, distance in nearby_terms.items():
            if term_b not in celltype_to_cells or term_a >= term_b:
                continue

            cells_a = celltype_to_cells[term_a]
            cells_b = celltype_to_cells[term_b]
            potential_connections = len(cells_a) * len(cells_b)
            if potential_connections <= 0:
                continue

            pair_key = f"{term_a}|{term_b}"
            pair_stats[pair_key] = {
                "distance": int(distance),
                "cells_a": int(len(cells_a)),
                "cells_b": int(len(cells_b)),
                "potential_connections": int(potential_connections),
                "local_top_k_considered": 0,
                "selected_connections": 0,
                "organs_touched": [],
                "local_max_similarity": None,
                "local_min_similarity": None,
            }
            pair_records.append(
                {
                    "pair_key": pair_key,
                    "term_a": term_a,
                    "term_b": term_b,
                    "cells_a": cells_a,
                    "cells_b": cells_b,
                    "potential_connections": int(potential_connections),
                }
            )
            total_candidate_edges += int(potential_connections)

    budget_config = resolve_ontology_edge_budget(
        total_candidate_edges,
        top_k=top_k,
        sample_ratio=sample_ratio,
    )
    resolved_top_k = int(budget_config["resolved_top_k"])

    heap: List[Tuple[float, int, int, str]] = []
    if resolved_top_k > 0:
        for pair_record in pair_records:
            pair_key = str(pair_record["pair_key"])
            local_keep = min(resolved_top_k, int(pair_record["potential_connections"]))
            candidates, local_stats = collect_pair_top_similarity_candidates(
                normalized_features,
                pair_record["cells_a"],
                pair_record["cells_b"],
                keep_top_k=local_keep,
                pair_key=pair_key,
            )
            pair_stats[pair_key]["local_top_k_considered"] = int(local_stats["local_top_k_considered"])
            pair_stats[pair_key]["local_max_similarity"] = local_stats["local_max_similarity"]
            pair_stats[pair_key]["local_min_similarity"] = local_stats["local_min_similarity"]
            for candidate in candidates:
                if len(heap) < resolved_top_k:
                    heapq.heappush(heap, candidate)
                elif candidate > heap[0]:
                    heapq.heapreplace(heap, candidate)

    selected_items = sorted(heap, key=lambda item: (-item[0], item[1], item[2], item[3]))
    selected_edges: List[Tuple[int, int]] = [(int(src), int(dst)) for _, src, dst, _ in selected_items]
    selected_scores = [float(score) for score, _, _, _ in selected_items]
    pair_selected_counts: Counter[str] = Counter()
    pair_organs: Dict[str, Set[str]] = defaultdict(set)
    ontology_degree_counter: Dict[int, int] = defaultdict(int)
    for score, src, dst, pair_key in selected_items:
        pair_selected_counts[pair_key] += 1
        pair_organs[pair_key].add(str(organ_by_graph_index[src]))
        pair_organs[pair_key].add(str(organ_by_graph_index[dst]))
        ontology_degree_counter[int(src)] += 1
        ontology_degree_counter[int(dst)] += 1

    for pair_key, stats_record in pair_stats.items():
        stats_record["selected_connections"] = int(pair_selected_counts.get(pair_key, 0))
        stats_record["organs_touched"] = sorted(pair_organs.get(pair_key, set()))

    selected_pair_count = sum(1 for count in pair_selected_counts.values() if count > 0)

    stats = {
        "n_dataset_cell_types": int(len(dataset_terms)),
        "n_dataset_cell_types_active": int(len(active_terms)),
        "n_valid_cell_types": int(len(valid_terms)),
        "dataset_terms_missing_from_graph": terms_missing_from_graph,
        "dataset_terms_excluded": sorted(excluded_terms),
        "dataset_term_coverage": float(len(valid_terms) / len(active_terms)) if active_terms else 0.0,
        "selection_strategy": str(budget_config["selection_strategy"]),
        "requested_top_k": budget_config["requested_top_k"],
        "resolved_top_k": int(len(selected_edges)),
        "legacy_sample_ratio": budget_config["legacy_sample_ratio"],
        "used_legacy_sample_ratio": bool(budget_config["used_legacy_sample_ratio"]),
        "deprecated_requested_max_degree_per_node": (
            int(max_degree_per_node) if max_degree_per_node is not None else None
        ),
        "n_candidate_cell_type_pairs": int(len(pair_records)),
        "n_candidate_cell_edges": int(total_candidate_edges),
        "n_selected_cell_type_pairs": int(selected_pair_count),
        "min_distance": int(min_distance),
        "max_distance": int(max_distance),
        "top_similarity": {
            "max": float(max(selected_scores, default=0.0)),
            "min": float(min(selected_scores, default=0.0)),
            "mean": float(np.mean(selected_scores)) if selected_scores else 0.0,
        },
        "ontology_edge_degree": {
            "max": int(max(ontology_degree_counter.values(), default=0)),
            "mean_nonzero": float(np.mean(list(ontology_degree_counter.values()))) if ontology_degree_counter else 0.0,
            "num_nodes_with_ontology_edges": int(len(ontology_degree_counter)),
        },
        "pair_stats": pair_stats,
    }
    return selected_edges, stats


def canonical_pair(label_a: str, label_b: str) -> Tuple[str, str]:
    return tuple(sorted((str(label_a), str(label_b))))


def randomize_edges_by_double_edge_swaps(
    undirected_edges: Sequence[Tuple[int, int]],
    *,
    seed: int,
    n_swap_multiplier: int = 10,
) -> Tuple[List[Tuple[int, int]], Dict[str, Any]]:
    edge_set: Set[Tuple[int, int]] = {
        (int(min(src, dst)), int(max(src, dst)))
        for src, dst in undirected_edges
        if src != dst
    }
    if len(edge_set) < 2:
        return list(edge_set), {
            "performed_swaps": 0,
            "requested_swaps": 0,
            "edge_count": int(len(edge_set)),
        }

    rng = random.Random(seed)
    edges = list(edge_set)
    requested_swaps = max(1, len(edges) * max(1, n_swap_multiplier))
    performed_swaps = 0
    attempts = 0
    max_attempts = requested_swaps * 20

    while performed_swaps < requested_swaps and attempts < max_attempts:
        attempts += 1
        idx_a, idx_b = rng.sample(range(len(edges)), 2)
        a, b = edges[idx_a]
        c, d = edges[idx_b]
        if len({a, b, c, d}) < 4:
            continue

        if rng.random() < 0.5:
            candidate_1 = (min(a, d), max(a, d))
            candidate_2 = (min(c, b), max(c, b))
        else:
            candidate_1 = (min(a, c), max(a, c))
            candidate_2 = (min(b, d), max(b, d))

        if candidate_1[0] == candidate_1[1] or candidate_2[0] == candidate_2[1]:
            continue
        if candidate_1 == candidate_2:
            continue

        old_edge_1 = edges[idx_a]
        old_edge_2 = edges[idx_b]
        if candidate_1 in edge_set and candidate_1 not in {old_edge_1, old_edge_2}:
            continue
        if candidate_2 in edge_set and candidate_2 not in {old_edge_1, old_edge_2}:
            continue

        edge_set.remove(old_edge_1)
        edge_set.remove(old_edge_2)
        edge_set.add(candidate_1)
        edge_set.add(candidate_2)
        edges[idx_a] = candidate_1
        edges[idx_b] = candidate_2
        performed_swaps += 1

    randomized_edges = sorted(edge_set)
    return randomized_edges, {
        "performed_swaps": int(performed_swaps),
        "requested_swaps": int(requested_swaps),
        "edge_count": int(len(randomized_edges)),
    }


def assemble_edge_bundle(
    graph_data: Data,
    *,
    intra_edges: Sequence[Tuple[int, int]],
    intra_stats: Dict[str, Dict[str, int]],
    ontology_edges: Sequence[Tuple[int, int]],
    ontology_stats: Dict[str, Any],
) -> Dict[str, Any]:
    organ_by_graph_index = get_obs_field_by_graph_index(graph_data, "organ")

    undirected_edges: List[Tuple[int, int]] = []
    edge_type_ids: List[int] = []
    edge_organ_pair_ids: List[int] = []
    organ_pair_mapping: Dict[int, str] = {}
    pair_to_id: Dict[str, int] = {}

    def get_organ_pair_id(label: str) -> int:
        if label not in pair_to_id:
            next_id = len(pair_to_id)
            pair_to_id[label] = next_id
            organ_pair_mapping[next_id] = label
        return pair_to_id[label]

    for src, dst in intra_edges:
        pair_label = f"{organ_by_graph_index[src]}|{organ_by_graph_index[dst]}"
        undirected_edges.append((int(src), int(dst)))
        edge_type_ids.append(EDGE_TYPE_TO_ID["intra_organ_mnn"])
        edge_organ_pair_ids.append(get_organ_pair_id(pair_label))

    for src, dst in ontology_edges:
        organ_pair = canonical_pair(organ_by_graph_index[src], organ_by_graph_index[dst])
        pair_label = f"{organ_pair[0]}|{organ_pair[1]}"
        undirected_edges.append((int(src), int(dst)))
        edge_type_ids.append(EDGE_TYPE_TO_ID["cell_type_ontology"])
        edge_organ_pair_ids.append(get_organ_pair_id(pair_label))

    directed_edges: List[Tuple[int, int]] = []
    directed_type_ids: List[int] = []
    directed_organ_pair_ids: List[int] = []
    for (src, dst), edge_type_id, pair_id in zip(undirected_edges, edge_type_ids, edge_organ_pair_ids):
        directed_edges.append((src, dst))
        directed_edges.append((dst, src))
        directed_type_ids.extend((edge_type_id, edge_type_id))
        directed_organ_pair_ids.extend((pair_id, pair_id))

    if directed_edges:
        edge_index = torch.tensor(directed_edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    edge_type_tensor = torch.tensor(directed_type_ids, dtype=torch.long)
    edge_organ_pair_tensor = torch.tensor(directed_organ_pair_ids, dtype=torch.long)
    edge_stats = {
        "num_nodes": int(graph_data.num_nodes),
        "total_undirected_edges": int(len(undirected_edges)),
        "total_directed_edges": int(edge_index.shape[1]),
        "intra_organ": intra_stats,
        "ontology": ontology_stats,
        "edge_type_counts": {
            "intra_organ_mnn_undirected": int(len(intra_edges)),
            "cell_type_ontology_undirected": int(len(ontology_edges)),
        },
    }

    edge_metadata = {
        "undirected_edges": undirected_edges,
        "undirected_edge_type_ids": edge_type_ids,
        "undirected_edge_organ_pair_ids": edge_organ_pair_ids,
        "intra_organ_undirected_edges": list(intra_edges),
        "ontology_undirected_edges": list(ontology_edges),
        "edge_type_mapping": {value: key for key, value in EDGE_TYPE_TO_ID.items()},
        "edge_organ_pair_mapping": organ_pair_mapping,
    }

    return {
        "edge_index": edge_index,
        "edge_type": edge_type_tensor,
        "edge_organ_pair_id": edge_organ_pair_tensor,
        "edge_stats": edge_stats,
        "edge_metadata": edge_metadata,
        "edge_organ_pair_mapping": organ_pair_mapping,
    }


def build_edge_bundle(
    graph_data: Data,
    organ_cells_map: Dict[str, OrganCells],
    args: argparse.Namespace,
    ontology_graph: OntologyGraph,
    *,
    ontology_excluded_terms: Set[str] | None = None,
    ontology_graph_report: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    base_feature_tensor = graph_data.pca_x if hasattr(graph_data, "pca_x") else graph_data.x
    x = base_feature_tensor.detach().cpu().numpy().astype(np.float32, copy=False)

    intra_edges: List[Tuple[int, int]] = []
    intra_stats: Dict[str, Dict[str, int]] = {}
    for organ, organ_cells in organ_cells_map.items():
        features = x[organ_cells.graph_indices]
        edges = find_intra_organ_mnn(
            features=features,
            global_indices=organ_cells.graph_indices,
            k=args.intra_organ_k,
        )
        intra_edges.extend(edges)
        intra_stats[organ] = {
            "nodes": int(len(organ_cells.graph_indices)),
            "undirected_mnn_edges": int(len(edges)),
        }

    ontology_edges, ontology_stats = build_ontology_edges(
        graph_data=graph_data,
        ontology_graph=ontology_graph,
        feature_matrix=x,
        top_k=(
            int(args.ontology_top_k)
            if getattr(args, "ontology_top_k", None) is not None
            else None
        ),
        sample_ratio=(
            float(args.ontology_sample_ratio)
            if getattr(args, "ontology_sample_ratio", None) is not None
            else None
        ),
        min_distance=int(args.ontology_min_distance),
        max_distance=int(args.ontology_max_distance),
        max_degree_per_node=(
            int(args.max_ontology_degree_per_node)
            if getattr(args, "max_ontology_degree_per_node", None) is not None
            else None
        ),
        excluded_terms=ontology_excluded_terms,
    )
    if ontology_graph_report is not None:
        ontology_stats["perturbation"] = ontology_graph_report

    bundle = assemble_edge_bundle(
        graph_data,
        intra_edges=intra_edges,
        intra_stats=intra_stats,
        ontology_edges=ontology_edges,
        ontology_stats=ontology_stats,
    )
    bundle["intra_edges"] = list(intra_edges)
    bundle["ontology_edges"] = list(ontology_edges)
    if ontology_excluded_terms:
        bundle["edge_metadata"]["ontology_excluded_terms"] = sorted(ontology_excluded_terms)
    return bundle


def resolve_ontology_report_path(args: argparse.Namespace) -> Path:
    if args.ontology_report_path is not None:
        return args.ontology_report_path
    return get_output_paths(args.output_dir)["ontology_report"]


def write_summary(path: Path, stats: Dict[str, Any], args: argparse.Namespace) -> None:
    lines = [
        "Graph2 Edge Construction Summary",
        "=" * 80,
        f"Generated at: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Input graph: {args.graph_pt}",
        f"Ontology file: {args.ontology_owl_path}",
        f"Output directory: {args.output_dir}",
        "",
        "Parameters:",
        f"  - intra_organ_k: {args.intra_organ_k}",
        f"  - ontology_top_k: {args.ontology_top_k}",
        f"  - ontology_sample_ratio (legacy fallback): {args.ontology_sample_ratio}",
        f"  - ontology_min_distance: {args.ontology_min_distance}",
        f"  - ontology_max_distance: {args.ontology_max_distance}",
        f"  - max_ontology_degree_per_node (legacy ignored): {args.max_ontology_degree_per_node}",
        f"  - ontology_perturbation_mode: {args.ontology_perturbation_mode}",
        f"  - ontology_perturbation_rate: {args.ontology_perturbation_rate}",
        f"  - ontology_perturbation_seed: {args.ontology_perturbation_seed}",
        "",
        "Edge counts:",
        f"  - total_undirected_edges: {stats['total_undirected_edges']}",
        f"  - total_directed_edges: {stats['total_directed_edges']}",
        f"  - intra_organ_mnn_undirected: {stats['edge_type_counts']['intra_organ_mnn_undirected']}",
        f"  - cell_type_ontology_undirected: {stats['edge_type_counts']['cell_type_ontology_undirected']}",
        "",
        "Intra-organ stats:",
    ]

    for organ, organ_stats in stats["intra_organ"].items():
        lines.append(f"  - {organ}: nodes={organ_stats['nodes']}, mnn_edges={organ_stats['undirected_mnn_edges']}")

    ontology_degree = stats["ontology"]["ontology_edge_degree"]
    lines.extend(
        [
            "",
            "Ontology stats:",
            f"  - dataset_cell_types: {stats['ontology']['n_dataset_cell_types']}",
            f"  - active_dataset_cell_types: {stats['ontology']['n_dataset_cell_types_active']}",
            f"  - valid_cell_types: {stats['ontology']['n_valid_cell_types']}",
            f"  - dataset_term_coverage: {stats['ontology']['dataset_term_coverage']:.4f}",
            f"  - selection_strategy: {stats['ontology']['selection_strategy']}",
            f"  - resolved_top_k: {stats['ontology']['resolved_top_k']}",
            f"  - candidate_cell_edges: {stats['ontology']['n_candidate_cell_edges']}",
            f"  - candidate_pairs: {stats['ontology']['n_candidate_cell_type_pairs']}",
            f"  - selected_pairs: {stats['ontology']['n_selected_cell_type_pairs']}",
            f"  - degree_max: {ontology_degree['max']}",
            f"  - degree_mean_nonzero: {ontology_degree['mean_nonzero']:.4f}",
            f"  - nodes_with_ontology_edges: {ontology_degree['num_nodes_with_ontology_edges']}",
        ]
    )

    perturbation = stats["ontology"].get("perturbation")
    if perturbation:
        lines.extend(
            [
                "",
                "Ontology perturbation:",
                f"  - mode: {perturbation['mode']}",
                f"  - rate: {perturbation['rate']}",
                f"  - seed: {perturbation['seed']}",
                f"  - nodes_before: {perturbation['pre']['nodes']}",
                f"  - nodes_after: {perturbation['post']['nodes']}",
                f"  - edges_before: {perturbation['pre']['undirected_edges']}",
                f"  - edges_after: {perturbation['post']['undirected_edges']}",
                f"  - dataset_coverage_after: {perturbation['post']['dataset_term_coverage']:.4f}",
            ]
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    validate_output_dir(args.output_dir, args.overwrite)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = get_output_paths(args.output_dir)
    ontology_report_path = resolve_ontology_report_path(args)
    ontology_report_path.parent.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    print("=" * 80)
    print("Loading graph2 edgeless graph")
    print(f"Graph path: {args.graph_pt}")
    print("=" * 80)

    graph_data = load_graph(args.graph_pt)
    print("Collecting sampled cells grouped by organ...")
    organ_cells_map = collect_organ_cells(graph_data)
    for organ, cells in organ_cells_map.items():
        print(f"  {organ}: sampled_cells={len(cells.graph_indices)}, source_file={cells.source_file}")

    print("\nLoading ontology graph...")
    ontology_graph = load_ontology_graph(args.ontology_owl_path)
    print(f"  ontology nodes: {len(ontology_graph.nodes)}")
    print(f"  ontology edges: {ontology_edge_count(ontology_graph)}")

    print("\nApplying ontology perturbation...")
    perturbed_ontology_graph, perturbation_report, excluded_terms = maybe_apply_ontology_perturbation(
        ontology_graph,
        graph_data,
        mode=args.ontology_perturbation_mode,
        rate=float(args.ontology_perturbation_rate),
        seed=int(args.ontology_perturbation_seed),
        keep_connected_component=bool(args.ontology_keep_connected_component),
    )
    print(
        "  "
        f"{perturbation_report['mode']} "
        f"(rate={perturbation_report['rate']}, seed={perturbation_report['seed']}): "
        f"nodes {perturbation_report['pre']['nodes']} -> {perturbation_report['post']['nodes']}, "
        f"edges {perturbation_report['pre']['undirected_edges']} -> {perturbation_report['post']['undirected_edges']}"
    )

    print("\nConstructing intra-organ and ontology edges...")
    edge_bundle = build_edge_bundle(
        graph_data=graph_data,
        organ_cells_map=organ_cells_map,
        args=args,
        ontology_graph=perturbed_ontology_graph,
        ontology_excluded_terms=excluded_terms,
        ontology_graph_report=perturbation_report,
    )

    edge_bundle["edge_stats"]["runtime_seconds"] = float(time.time() - start_time)

    graph_data.edge_index = edge_bundle["edge_index"]
    graph_data.edge_type = edge_bundle["edge_type"]
    graph_data.edge_organ_pair_id = edge_bundle["edge_organ_pair_id"]
    graph_data.edge_type_mapping = {value: key for key, value in EDGE_TYPE_TO_ID.items()}
    graph_data.edge_organ_pair_mapping = edge_bundle["edge_organ_pair_mapping"]
    graph_data.edge_build_params = {
        "graph_pt": str(args.graph_pt),
        "ontology_owl_path": str(args.ontology_owl_path),
        "intra_organ_k": args.intra_organ_k,
        "ontology_top_k": args.ontology_top_k,
        "ontology_sample_ratio": args.ontology_sample_ratio,
        "ontology_min_distance": args.ontology_min_distance,
        "ontology_max_distance": args.ontology_max_distance,
        "max_ontology_degree_per_node": args.max_ontology_degree_per_node,
        "random_state": args.random_state,
        "edge_design": "intra_organ_mnn_plus_hcao_cell_type_ontology_pca_global_top_k",
        "ontology_perturbation_mode": args.ontology_perturbation_mode,
        "ontology_perturbation_rate": args.ontology_perturbation_rate,
        "ontology_perturbation_seed": args.ontology_perturbation_seed,
        "ontology_keep_connected_component": args.ontology_keep_connected_component,
        "ontology_report_path": str(ontology_report_path),
    }
    graph_data.edge_build_stats = edge_bundle["edge_stats"]
    graph_data.ontology_perturbation_report = perturbation_report

    print("\nSaving outputs...")
    torch.save(graph_data, output_paths["graph_pt"])
    with output_paths["edge_metadata"].open("wb") as handle:
        pickle.dump(edge_bundle["edge_metadata"], handle)
    with output_paths["stats_json"].open("w", encoding="utf-8") as handle:
        json.dump(edge_bundle["edge_stats"], handle, ensure_ascii=False, indent=2)
    with ontology_report_path.open("w", encoding="utf-8") as handle:
        json.dump(perturbation_report, handle, ensure_ascii=False, indent=2)
    write_summary(output_paths["summary"], edge_bundle["edge_stats"], args)

    elapsed = edge_bundle["edge_stats"]["runtime_seconds"]
    print("\nDone.")
    print(f"Output graph: {output_paths['graph_pt']}")
    print(f"Undirected edges: {edge_bundle['edge_stats']['total_undirected_edges']}")
    print(f"Directed edges: {edge_bundle['edge_stats']['total_directed_edges']}")
    print(f"Ontology report: {ontology_report_path}")
    print(f"Runtime: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
