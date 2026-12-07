from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET


def normalize_term(value: str | None) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if not text or text.lower() in {"nan", "na", "none"}:
        return ""
    tail = text.rsplit("/", 1)[-1].rsplit("#", 1)[-1]
    if "_" in tail and ":" not in tail:
        prefix, suffix = tail.split("_", 1)
        if prefix and suffix:
            return f"{prefix}:{suffix}"
    return tail


@dataclass(eq=False)
class Ontology:
    adjacency: dict[str, set[str]]
    parents: dict[str, set[str]]

    @lru_cache(maxsize=None)
    def ancestors(self, term: str) -> frozenset[str]:
        term = normalize_term(term)
        if term not in self.adjacency:
            return frozenset({term}) if term else frozenset()
        result = {term}
        queue = deque([term])
        while queue:
            current = queue.popleft()
            for parent in self.parents.get(current, set()):
                if parent not in result:
                    result.add(parent)
                    queue.append(parent)
        return frozenset(result)

    @lru_cache(maxsize=None)
    def distance(self, first: str, second: str) -> int | None:
        first, second = normalize_term(first), normalize_term(second)
        if first == second and first:
            return 0
        if first not in self.adjacency or second not in self.adjacency:
            return None
        visited = {first}
        queue = deque([(first, 0)])
        while queue:
            current, depth = queue.popleft()
            for neighbor in self.adjacency.get(current, set()):
                if neighbor == second:
                    return depth + 1
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, depth + 1))
        return None


def load_owl(path: Path) -> Ontology:
    rdf_about = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}about"
    rdf_resource = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}resource"
    owl_class = "{http://www.w3.org/2002/07/owl#}Class"
    subclass = "{http://www.w3.org/2000/01/rdf-schema#}subClassOf"
    adjacency: dict[str, set[str]] = defaultdict(set)
    parents: dict[str, set[str]] = defaultdict(set)

    for _, element in ET.iterparse(path, events=("end",)):
        if element.tag != owl_class:
            continue
        child = normalize_term(element.attrib.get(rdf_about))
        if child:
            adjacency.setdefault(child, set())
            parents.setdefault(child, set())
            for relation in element.findall(subclass):
                parent = normalize_term(relation.attrib.get(rdf_resource))
                if not parent:
                    continue
                adjacency[child].add(parent)
                adjacency[parent].add(child)
                parents[child].add(parent)
                parents.setdefault(parent, set())
        element.clear()
    return Ontology(dict(adjacency), dict(parents))


def hierarchical_f1(ontology: Ontology, truth: str, prediction: str) -> float:
    truth_ancestors = ontology.ancestors(truth)
    prediction_ancestors = ontology.ancestors(prediction)
    if not truth_ancestors or not prediction_ancestors:
        return float(truth == prediction)
    overlap = len(truth_ancestors & prediction_ancestors)
    precision = overlap / len(prediction_ancestors)
    recall = overlap / len(truth_ancestors)
    return 2.0 * precision * recall / max(precision + recall, 1e-12)
