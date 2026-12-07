#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import scanpy as sc

GENE_SYMBOL_PRIORITY: Tuple[str, ...] = (
    "feature_name",
    "gene_short_name",
    "gene_name",
    "symbol",
    "gene_symbol",
)

SPECIES_TO_TAXON_ID: Dict[str, int] = {
    "Homo_sapiens": 9606,
    "Pan_troglodytes": 9598,
    "Macaca_mulatta": 9544,
    "Mus_musculus": 10090,
    "Callithrix_jacchus": 9483,
}

GO_ROOT_TERMS = {
    "GO:0008150",
    "GO:0003674",
    "GO:0005575",
}


@dataclass
class GOFeatureResources:
    go_parents: Dict[str, Tuple[str, ...]]
    go_names: Dict[str, str]
    symbol_to_gene_ids_by_taxid: Dict[int, Dict[str, Tuple[int, ...]]]
    gene_id_to_go_terms_by_taxid: Dict[int, Dict[int, Tuple[str, ...]]]
    ancestor_cache: Dict[str, Tuple[str, ...]]


def register_go_feature_args(
    parser: argparse.ArgumentParser,
    *,
    default_go_obo: Path,
    default_gene_info: Path,
    default_gene2go: Path,
) -> None:
    parser.add_argument("--go-hvg", type=int, default=200)
    parser.add_argument("--go-feature-dim", type=int, default=200)
    parser.add_argument(
        "--go-obo-path",
        type=Path,
        default=default_go_obo,
        help="Path to go-basic.obo used to propagate GO annotations over the ontology graph",
    )
    parser.add_argument(
        "--gene-info-path",
        type=Path,
        default=default_gene_info,
        help="Path to NCBI gene_info(.gz) for symbol-to-gene-id mapping",
    )
    parser.add_argument(
        "--gene2go-path",
        type=Path,
        default=default_gene2go,
        help="Path to NCBI gene2go(.gz) for gene-to-GO mapping",
    )


def normalize_gene_symbol(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().upper()
    if not text or text in {"NAN", "NONE"}:
        return ""
    if text.startswith("ENS"):
        return ""
    return text


def get_gene_symbol_series(var: pd.DataFrame) -> pd.Series:
    for column in GENE_SYMBOL_PRIORITY:
        if column in var.columns and var[column].notna().any():
            return var[column].astype(str)
    return pd.Series(var.index.astype(str), index=var.index)


def _open_text_maybe_gzip(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def parse_go_obo(obo_path: Path) -> tuple[Dict[str, Tuple[str, ...]], Dict[str, str]]:
    if not obo_path.exists():
        raise FileNotFoundError(
            f"GO ontology file not found: {obo_path}. "
            "Please provide --go-obo-path or place go-basic.obo there."
        )

    parents: Dict[str, Set[str]] = defaultdict(set)
    names: Dict[str, str] = {}
    current: Dict[str, Any] = {}

    def finalize_term() -> None:
        term_id = str(current.get("id", "")).strip()
        if not term_id.startswith("GO:"):
            current.clear()
            return
        if bool(current.get("is_obsolete")):
            current.clear()
            return
        names[term_id] = str(current.get("name", term_id)).strip()
        parents[term_id].update(current.get("parents", set()))
        current.clear()

    with obo_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line == "[Term]":
                finalize_term()
                current = {"parents": set(), "is_obsolete": False}
                continue
            if not line:
                finalize_term()
                continue
            if not current:
                continue
            if line.startswith("id:"):
                current["id"] = line.split(":", 1)[1].strip()
            elif line.startswith("name:"):
                current["name"] = line.split(":", 1)[1].strip()
            elif line.startswith("is_a:"):
                parent_id = line.split(":", 1)[1].split("!")[0].strip()
                if parent_id.startswith("GO:"):
                    current["parents"].add(parent_id)
            elif line.startswith("is_obsolete:"):
                current["is_obsolete"] = line.split(":", 1)[1].strip().lower() == "true"
    finalize_term()

    return (
        {term_id: tuple(sorted(parent_ids)) for term_id, parent_ids in parents.items()},
        names,
    )


def load_symbol_to_gene_ids(gene_info_path: Path, allowed_taxids: Set[int]) -> Dict[int, Dict[str, Tuple[int, ...]]]:
    if not gene_info_path.exists():
        raise FileNotFoundError(
            f"NCBI gene_info file not found: {gene_info_path}. "
            "Please provide --gene-info-path or download gene_info.gz first."
        )

    symbol_to_gene_ids: Dict[int, Dict[str, Set[int]]] = {taxid: defaultdict(set) for taxid in allowed_taxids}
    with _open_text_maybe_gzip(gene_info_path) as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            taxid = int(parts[0])
            if taxid not in allowed_taxids:
                continue
            gene_id = int(parts[1])
            symbol = normalize_gene_symbol(parts[2])
            if symbol:
                symbol_to_gene_ids[taxid][symbol].add(gene_id)
            synonyms = parts[4].split("|") if parts[4] and parts[4] != "-" else []
            for synonym in synonyms:
                normalized = normalize_gene_symbol(synonym)
                if normalized:
                    symbol_to_gene_ids[taxid][normalized].add(gene_id)

    return {
        taxid: {symbol: tuple(sorted(gene_ids)) for symbol, gene_ids in mapping.items()}
        for taxid, mapping in symbol_to_gene_ids.items()
    }


def load_gene_to_go_terms(gene2go_path: Path, allowed_taxids: Set[int]) -> Dict[int, Dict[int, Tuple[str, ...]]]:
    if not gene2go_path.exists():
        raise FileNotFoundError(
            f"NCBI gene2go file not found: {gene2go_path}. "
            "Please provide --gene2go-path or download gene2go.gz first."
        )

    gene_to_terms: Dict[int, Dict[int, Set[str]]] = {taxid: defaultdict(set) for taxid in allowed_taxids}
    with _open_text_maybe_gzip(gene2go_path) as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            taxid = int(parts[0])
            if taxid not in allowed_taxids:
                continue
            gene_id = int(parts[1])
            go_id = parts[2].strip()
            if go_id.startswith("GO:"):
                gene_to_terms[taxid][gene_id].add(go_id)

    return {
        taxid: {gene_id: tuple(sorted(terms)) for gene_id, terms in mapping.items()}
        for taxid, mapping in gene_to_terms.items()
    }


def load_go_feature_resources(go_obo_path: Path, gene_info_path: Path, gene2go_path: Path) -> GOFeatureResources:
    allowed_taxids = set(SPECIES_TO_TAXON_ID.values())
    go_parents, go_names = parse_go_obo(go_obo_path)
    symbol_to_gene_ids_by_taxid = load_symbol_to_gene_ids(gene_info_path, allowed_taxids)
    gene_id_to_go_terms_by_taxid = load_gene_to_go_terms(gene2go_path, allowed_taxids)
    return GOFeatureResources(
        go_parents=go_parents,
        go_names=go_names,
        symbol_to_gene_ids_by_taxid=symbol_to_gene_ids_by_taxid,
        gene_id_to_go_terms_by_taxid=gene_id_to_go_terms_by_taxid,
        ancestor_cache={},
    )


def get_go_ancestor_closure(term_id: str, resources: GOFeatureResources) -> Tuple[str, ...]:
    cached = resources.ancestor_cache.get(term_id)
    if cached is not None:
        return cached

    visited: Set[str] = {term_id}
    stack = list(resources.go_parents.get(term_id, ()))
    while stack:
        parent = stack.pop()
        if parent in visited:
            continue
        visited.add(parent)
        stack.extend(resources.go_parents.get(parent, ()))

    closure = tuple(sorted(visited))
    resources.ancestor_cache[term_id] = closure
    return closure


def compute_go_features_for_species(
    adata: sc.AnnData,
    sampled_adata: sc.AnnData,
    species_label: str,
    *,
    go_hvg: int,
    go_feature_dim: int,
    resources: GOFeatureResources | None,
) -> tuple[np.ndarray, Dict[str, Any]]:
    go_dim = int(max(0, go_feature_dim))
    if go_dim == 0:
        return np.zeros((sampled_adata.n_obs, 0), dtype=np.float32), {
            "enabled": False,
            "selected_terms": [],
            "selected_term_names": [],
            "selected_term_gene_symbols": {},
            "hvg_symbols": [],
            "annotated_hvg_symbols": [],
            "feature_dim": 0,
        }

    if resources is None:
        raise ValueError("GO feature resources are required when go_feature_dim > 0")

    taxid = SPECIES_TO_TAXON_ID.get(species_label)
    if taxid is None:
        raise KeyError(f"Unsupported species for GO features: {species_label}")

    symbol_to_gene_ids = resources.symbol_to_gene_ids_by_taxid.get(taxid, {})
    gene_id_to_go_terms = resources.gene_id_to_go_terms_by_taxid.get(taxid, {})

    effective_go_hvg = min(max(1, int(go_hvg)), max(1, adata.n_vars))
    hvg_df = sc.pp.highly_variable_genes(adata, n_top_genes=effective_go_hvg, inplace=False)
    hvg_indices = np.flatnonzero(hvg_df["highly_variable"].to_numpy(dtype=bool))

    symbol_series = get_gene_symbol_series(adata.var)
    unique_hvg_symbols: List[str] = []
    symbol_to_col_index: Dict[str, int] = {}
    for col_idx in hvg_indices.tolist():
        symbol = normalize_gene_symbol(symbol_series.iloc[col_idx])
        if not symbol or symbol in symbol_to_col_index:
            continue
        symbol_to_col_index[symbol] = int(col_idx)
        unique_hvg_symbols.append(symbol)

    symbol_to_terms: Dict[str, Set[str]] = {}
    term_to_symbols: Dict[str, Set[str]] = defaultdict(set)
    for symbol in unique_hvg_symbols:
        gene_ids = symbol_to_gene_ids.get(symbol, ())
        terms: Set[str] = set()
        for gene_id in gene_ids:
            for go_id in gene_id_to_go_terms.get(gene_id, ()):
                terms.update(get_go_ancestor_closure(go_id, resources))
        terms.difference_update(GO_ROOT_TERMS)
        if not terms:
            continue
        symbol_to_terms[symbol] = terms
        for term_id in terms:
            term_to_symbols[term_id].add(symbol)

    annotated_symbols = sorted(symbol_to_terms.keys())
    n_annotated_symbols = len(annotated_symbols)
    if n_annotated_symbols == 0:
        zero = np.zeros((sampled_adata.n_obs, go_dim), dtype=np.float32)
        return zero, {
            "enabled": True,
            "selected_terms": [],
            "selected_term_names": [],
            "selected_term_gene_symbols": {},
            "hvg_symbols": unique_hvg_symbols,
            "annotated_hvg_symbols": [],
            "feature_dim": go_dim,
        }

    ranked_terms: List[Tuple[float, int, str]] = []
    for term_id, genes in term_to_symbols.items():
        gene_count = len(genes)
        if gene_count == 0:
            continue
        specificity = float(-np.log((gene_count + 1.0) / (n_annotated_symbols + 1.0)))
        ranking_score = float(gene_count * specificity)
        ranked_terms.append((ranking_score, gene_count, term_id))

    ranked_terms.sort(key=lambda item: (-item[0], -item[1], item[2]))
    multi_gene_terms = [term_id for _, gene_count, term_id in ranked_terms if gene_count >= 2]
    single_gene_terms = [term_id for _, gene_count, term_id in ranked_terms if gene_count == 1]
    selected_terms = (multi_gene_terms + single_gene_terms)[:go_dim]

    selected_term_gene_symbols = {
        term_id: sorted(term_to_symbols[term_id])
        for term_id in selected_terms
    }
    selected_term_names = [resources.go_names.get(term_id, term_id) for term_id in selected_terms]

    used_col_indices = sorted(
        {
            symbol_to_col_index[symbol]
            for term_id in selected_terms
            for symbol in selected_term_gene_symbols[term_id]
            if symbol in symbol_to_col_index
        }
    )
    if used_col_indices:
        sampled_gene_matrix = sampled_adata[:, used_col_indices].X
        if hasattr(sampled_gene_matrix, "toarray"):
            sampled_gene_matrix = sampled_gene_matrix.toarray()
        sampled_gene_matrix = np.asarray(sampled_gene_matrix, dtype=np.float32)
        local_col_lookup = {col_idx: local_idx for local_idx, col_idx in enumerate(used_col_indices)}
    else:
        sampled_gene_matrix = np.zeros((sampled_adata.n_obs, 0), dtype=np.float32)
        local_col_lookup = {}

    go_features = np.zeros((sampled_adata.n_obs, go_dim), dtype=np.float32)
    for feature_idx, term_id in enumerate(selected_terms):
        local_cols = [
            local_col_lookup[symbol_to_col_index[symbol]]
            for symbol in selected_term_gene_symbols[term_id]
            if symbol in symbol_to_col_index and symbol_to_col_index[symbol] in local_col_lookup
        ]
        if not local_cols:
            continue
        go_features[:, feature_idx] = sampled_gene_matrix[:, local_cols].mean(axis=1)

    if go_features.shape[1] > 0:
        mean = go_features.mean(axis=0, keepdims=True)
        std = go_features.std(axis=0, keepdims=True)
        std[std < 1e-6] = 1.0
        go_features = ((go_features - mean) / std).astype(np.float32, copy=False)

    return go_features, {
        "enabled": True,
        "selected_terms": selected_terms,
        "selected_term_names": selected_term_names,
        "selected_term_gene_symbols": selected_term_gene_symbols,
        "hvg_symbols": unique_hvg_symbols,
        "annotated_hvg_symbols": annotated_symbols,
        "feature_dim": go_dim,
    }
