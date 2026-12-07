from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Pathway:
    stable_id: str
    name: str
    top_level_id: str
    top_level_name: str
    genes: frozenset[str]


def read_gmt(path: Path, gene_universe: set[str]) -> dict[str, tuple[str, frozenset[str]]]:
    pathways: dict[str, tuple[str, frozenset[str]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.rstrip().split("\t")
        if len(fields) < 3:
            continue
        genes = frozenset(gene.upper() for gene in fields[2:] if gene.upper() in gene_universe)
        pathways[fields[1]] = (fields[0], genes)
    return pathways


def select_reactome_panel(
    *,
    gmt_path: Path,
    relations_path: Path,
    names_path: Path,
    gene_universe: set[str],
    pathways_per_root: int = 2,
    min_genes: int = 15,
    max_genes: int = 80,
    target_size: int = 40,
    max_jaccard: float = 0.25,
) -> list[Pathway]:
    names: dict[str, str] = {}
    for line in names_path.read_text(encoding="utf-8").splitlines():
        fields = line.rstrip().split("\t")
        if len(fields) >= 3 and fields[2] == "Homo sapiens":
            names[fields[0]] = fields[1]

    children: dict[str, set[str]] = defaultdict(set)
    parent_nodes: set[str] = set()
    child_nodes: set[str] = set()
    for line in relations_path.read_text(encoding="utf-8").splitlines():
        fields = line.rstrip().split("\t")
        if len(fields) != 2 or not all(field.startswith("R-HSA-") for field in fields):
            continue
        parent, child = fields
        children[parent].add(child)
        parent_nodes.add(parent)
        child_nodes.add(child)

    gmt = read_gmt(gmt_path, gene_universe)
    excluded_roots = {"Disease", "Drug ADME"}
    selected: list[Pathway] = []
    for root in sorted(parent_nodes - child_nodes):
        root_name = names.get(root, root)
        if root_name in excluded_roots:
            continue
        descendants: set[str] = set()
        queue = deque([root])
        while queue:
            current = queue.popleft()
            for child in children.get(current, set()):
                if child not in descendants:
                    descendants.add(child)
                    queue.append(child)
        candidates = [
            stable_id
            for stable_id in descendants
            if not children.get(stable_id)
            and stable_id in gmt
            and min_genes <= len(gmt[stable_id][1]) <= max_genes
        ]
        candidates.sort(key=lambda stable_id: (abs(len(gmt[stable_id][1]) - target_size), stable_id))
        chosen: list[str] = []
        for stable_id in candidates:
            genes = gmt[stable_id][1]
            if all(
                len(genes & gmt[other][1]) / max(len(genes | gmt[other][1]), 1) <= max_jaccard
                for other in chosen
            ):
                chosen.append(stable_id)
            if len(chosen) == pathways_per_root:
                break
        for stable_id in chosen:
            name, genes = gmt[stable_id]
            selected.append(Pathway(stable_id, name, root, root_name, genes))
    return selected
