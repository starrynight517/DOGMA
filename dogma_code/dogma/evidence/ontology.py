"""Parse ontology relationships and score local term compatibility."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from pathlib import Path


def normalize_ontology_id(value: str | None) -> str | None:
    """Convert common ontology URI and underscore forms to prefix:id form."""

    if not value:
        return None
    value = value.rsplit("/", 1)[-1].rsplit("#", 1)[-1]
    if "_" in value:
        prefix, suffix = value.split("_", 1)
        if prefix and suffix.isdigit():
            return f"{prefix}:{suffix}"
    return value if ":" in value else None


class OntologyIndex:
    """Cell-ontology compatibility index.

    ``subClassOf`` is intentionally treated as an undirected compatibility
    relation. It is never interpreted as developmental direction.
    """

    def __init__(self, adjacency: dict[str, set[str]], nodes: set[str], source: Path):
        self.adjacency = adjacency
        self.nodes = nodes
        self.source = source
        self._distance_cache: dict[tuple[str, int], dict[str, int]] = {}

    @classmethod
    def from_owl(cls, path: Path) -> "OntologyIndex":
        """Build an undirected subclass adjacency index from an OWL document."""

        if not path.exists():
            raise FileNotFoundError(path)
        rdf_ns = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
        owl_ns = "http://www.w3.org/2002/07/owl#"
        rdfs_ns = "http://www.w3.org/2000/01/rdf-schema#"
        ns = {"owl": owl_ns, "rdfs": rdfs_ns}
        root = ET.parse(path).getroot()
        adjacency: dict[str, set[str]] = defaultdict(set)
        nodes: set[str] = set()
        for ontology_class in root.findall(".//owl:Class", ns):
            child = normalize_ontology_id(
                ontology_class.attrib.get(f"{{{rdf_ns}}}about")
            )
            if child is None:
                continue
            nodes.add(child)
            adjacency.setdefault(child, set())
            for relation in ontology_class.findall("rdfs:subClassOf", ns):
                parent = normalize_ontology_id(
                    relation.attrib.get(f"{{{rdf_ns}}}resource")
                )
                if parent is None:
                    continue
                nodes.add(parent)
                # Compatibility uses proximity only, so store both directions.
                adjacency[child].add(parent)
                adjacency[parent].add(child)
        return cls(dict(adjacency), nodes, path)

    def distances_from(self, source: str, max_distance: int) -> dict[str, int]:
        """Return breadth-first distances up to the requested ontology radius."""

        key = (source, max_distance)
        if key in self._distance_cache:
            return self._distance_cache[key]
        if source not in self.nodes:
            return {}
        distances = {source: 0}
        queue: deque[str] = deque([source])
        while queue:
            current = queue.popleft()
            distance = distances[current]
            if distance >= max_distance:
                continue
            for neighbor in self.adjacency.get(current, set()):
                if neighbor in distances:
                    continue
                distances[neighbor] = distance + 1
                queue.append(neighbor)
        self._distance_cache[key] = distances
        return distances

    def distance(self, source: str, target: str, max_distance: int) -> int | None:
        return self.distances_from(source, max_distance).get(target)

    def compatibility(self, source: str, target: str, max_distance: int) -> float:
        distance = self.distance(source, target, max_distance)
        if distance is None:
            return 0.0
        return float(math.exp(-0.7 * distance))
