#!/usr/bin/env python3
"""Check downloaded DOGMA resources before graph construction begins."""

from __future__ import annotations

import argparse
import gzip
import sqlite3
from collections import defaultdict
from pathlib import Path

import h5py


TAX_IDS = (9606, 9598, 10090, 9483, 9544)


def validate_exports(data_root: Path) -> None:
    """Cross-check exported rows, sort order, and resumable database state."""
    info_path = data_root / "resources/go/gene_info.gz"
    go_path = data_root / "resources/go/gene2go.gz"
    database = data_root / "resources/go/ncbi-datasets/ncbi-gene-subset.sqlite3"

    tax_order = {tax_id: index for index, tax_id in enumerate(TAX_IDS)}
    gene_counts: dict[int, int] = defaultdict(int)
    previous_gene_key: tuple[int, int] | None = None
    with gzip.open(info_path, "rt", encoding="utf-8") as handle:
        if handle.readline().rstrip("\n") != "#tax_id\tGeneID\tSymbol\tLocusTag\tSynonyms":
            raise ValueError("Unexpected gene_info header")
        for line_number, line in enumerate(handle, start=2):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 5:
                raise ValueError(f"Malformed gene_info row {line_number}")
            tax_id, gene_id = int(fields[0]), int(fields[1])
            if tax_id not in tax_order:
                raise ValueError(f"Unexpected tax_id {tax_id} in gene_info")
            gene_key = (tax_order[tax_id], gene_id)
            if previous_gene_key is not None and gene_key <= previous_gene_key:
                raise ValueError(f"Duplicate gene_info key: {(tax_id, gene_id)}")
            previous_gene_key = gene_key
            gene_counts[tax_id] += 1

    go_counts: dict[int, int] = defaultdict(int)
    previous_go_key: tuple[int, int, str] | None = None
    with gzip.open(go_path, "rt", encoding="utf-8") as handle:
        if handle.readline().rstrip("\n") != "#tax_id\tGeneID\tGO_ID":
            raise ValueError("Unexpected gene2go header")
        for line_number, line in enumerate(handle, start=2):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 3 or not fields[2].startswith("GO:"):
                raise ValueError(f"Malformed gene2go row {line_number}")
            tax_id, gene_id, go_id = int(fields[0]), int(fields[1]), fields[2]
            if tax_id not in tax_order:
                raise ValueError(f"Unexpected tax_id {tax_id} in gene2go")
            key = (tax_order[tax_id], gene_id, go_id)
            if previous_go_key is not None and key <= previous_go_key:
                raise ValueError(f"Duplicate or unsorted gene2go key: {(tax_id, gene_id, go_id)}")
            previous_go_key = key
            go_counts[tax_id] += 1

    with sqlite3.connect(database) as connection:
        unknown_go_genes = connection.execute(
            "SELECT COUNT(*) FROM gene_go AS gg LEFT JOIN genes AS g "
            "ON g.tax_id=gg.tax_id AND g.gene_id=gg.gene_id WHERE g.gene_id IS NULL"
        ).fetchone()[0]
        if unknown_go_genes:
            raise ValueError(f"Database has {unknown_go_genes} GO rows with unknown GeneIDs")
        progress = connection.execute(
            "SELECT COUNT(*), SUM(done), COUNT(DISTINCT api_version) FROM progress"
        ).fetchone()
        if progress != (10, 10, 1):
            raise ValueError(f"Incomplete or mixed-version NCBI progress: {progress}")
        for tax_id in TAX_IDS:
            progress_rows = connection.execute(
                "SELECT mode,page_count,total_count FROM progress WHERE tax_id=?",
                (tax_id,),
            ).fetchall()
            for mode, pages, total in progress_rows:
                expected_pages = (int(total) + 999) // 1000
                if pages != expected_pages:
                    raise ValueError(
                        f"Page count mismatch for {tax_id}/{mode}: {pages}/{expected_pages}"
                    )
            expected_genes = connection.execute(
                "SELECT COUNT(*) FROM genes WHERE tax_id=?", (tax_id,)
            ).fetchone()[0]
            reported_genes = next(
                int(total) for mode, _, total in progress_rows if mode == "gene_info"
            )
            if reported_genes - expected_genes > max(100, reported_genes // 1000):
                raise ValueError(
                    f"Too many blank gene records for {tax_id}: "
                    f"{reported_genes - expected_genes}"
                )
            expected_go = connection.execute(
                "SELECT COUNT(*) FROM gene_go WHERE tax_id=?", (tax_id,)
            ).fetchone()[0]
            if gene_counts[tax_id] != expected_genes or go_counts[tax_id] != expected_go:
                raise ValueError(
                    f"Export/database mismatch for {tax_id}: "
                    f"genes={gene_counts[tax_id]}/{expected_genes}, "
                    f"GO={go_counts[tax_id]}/{expected_go}"
                )
            print(
                f"export tax_id={tax_id}: genes={expected_genes}, gene_go_pairs={expected_go}"
            )


def normalize_gene_symbol(value: object) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    text = str(value).strip().upper()
    if not text or text in {"NAN", "NONE"} or text.startswith("ENS"):
        return ""
    return text


def h5ad_feature_names(path: Path) -> set[str]:
    """Read feature symbols without loading the full expression matrix."""
    with h5py.File(path, "r") as handle:
        obj = handle["var/feature_name"]
        if isinstance(obj, h5py.Dataset):
            values = obj[()]
        elif obj.attrs.get("encoding-type") == "categorical":
            categories = obj["categories"][()]
            values = [categories[int(code)] for code in obj["codes"][()] if int(code) >= 0]
        elif "values" in obj:
            values = obj["values"][()]
        else:
            raise ValueError(f"Unsupported H5AD feature_name encoding in {path}")
    symbols = {normalize_gene_symbol(value) for value in values}
    symbols.discard("")
    return symbols


def validate_feature_coverage(project_root: Path) -> None:
    """Reject incomplete ontology or gene mappings using conservative coverage bounds."""
    data_root = project_root / "data"
    obo_path = data_root / "dogma_code/graph2/go-basic.obo"
    with obo_path.open(encoding="utf-8") as handle:
        ontology_ids = {
            line.split(":", 1)[1].strip()
            for line in handle
            if line.startswith("id: GO:")
        }
    required_roots = {"GO:0008150", "GO:0003674", "GO:0005575"}
    if len(ontology_ids) < 40000 or not required_roots.issubset(ontology_ids):
        raise ValueError(f"Incomplete GO ontology: {len(ontology_ids)} terms")

    datasets = (
        (data_root / "datasets/graph1/Chimpanzee.h5ad", 9598),
        (data_root / "datasets/graph1/Mus musculus.h5ad", 10090),
        (data_root / "datasets/graph1/sources/Marmoset_dlPFC.h5ad", 9483),
        (data_root / "datasets/graph1/sources/Marmoset_M1_non_neuron.h5ad", 9483),
        (data_root / "datasets/graph2/Lung.h5ad", 9606),
        (data_root / "datasets/graph2/Small Intestine.h5ad", 9606),
        (data_root / "datasets/graph2/Tongue.h5ad", 9606),
        (data_root / "datasets/graph3/Mouse_thymus.h5ad", 10090),
        (data_root / "datasets/graph3/Macaque.h5ad", 9544),
        (data_root / "datasets/graph3/Marmoset.h5ad", 9483),
        (data_root / "datasets/graph3/Human_blood.h5ad", 9606),
    )

    dataset_symbols = [(path, tax_id, h5ad_feature_names(path)) for path, tax_id in datasets]
    target_symbols: dict[int, set[str]] = {tax_id: set() for tax_id in TAX_IDS}
    for _, tax_id, symbols in dataset_symbols:
        target_symbols[tax_id].update(symbols)

    symbol_map: dict[int, dict[str, set[int]]] = {
        tax_id: defaultdict(set) for tax_id in TAX_IDS
    }
    with gzip.open(data_root / "resources/go/gene_info.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            tax_id, gene_id = int(fields[0]), int(fields[1])
            aliases = [fields[2], *fields[4].split("|")]
            for alias in aliases:
                normalized = normalize_gene_symbol(alias)
                if normalized in target_symbols[tax_id]:
                    symbol_map[tax_id][normalized].add(gene_id)

    relevant_gene_ids = {
        tax_id: {gene_id for ids in mapping.values() for gene_id in ids}
        for tax_id, mapping in symbol_map.items()
    }
    annotated_gene_ids: dict[int, set[int]] = {tax_id: set() for tax_id in TAX_IDS}
    with gzip.open(data_root / "resources/go/gene2go.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            tax_id, gene_id = int(fields[0]), int(fields[1])
            if gene_id in relevant_gene_ids[tax_id]:
                annotated_gene_ids[tax_id].add(gene_id)

    for path, tax_id, symbols in dataset_symbols:
        tax_symbol_map = symbol_map[tax_id]
        matched = {symbol for symbol in symbols if symbol in tax_symbol_map}
        annotated = {
            symbol
            for symbol in matched
            if tax_symbol_map[symbol] & annotated_gene_ids[tax_id]
        }
        matched_ratio = len(matched) / max(1, len(symbols))
        annotated_ratio = len(annotated) / max(1, len(symbols))
        if len(matched) < 1000 or matched_ratio < 0.05:
            raise ValueError(
                f"Suspiciously low NCBI coverage for {path}: "
                f"{len(matched)}/{len(symbols)}"
            )
        if len(annotated) < 100 or annotated_ratio < 0.005:
            raise ValueError(
                f"Suspiciously low GO coverage for {path}: "
                f"{len(annotated)}/{len(symbols)}"
            )
        print(
            f"coverage {path.name}: features={len(symbols)}, "
            f"NCBI_matches={len(matched)}, GO_annotated={len(annotated)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("project_root", type=Path)
    args = parser.parse_args()
    validate_exports(args.project_root / "data")
    validate_feature_coverage(args.project_root)
    print("DOGMA knowledge resources validated.")


if __name__ == "__main__":
    main()
