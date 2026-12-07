#!/usr/bin/env python3
"""Download reproducible NCBI Gene and GO subsets required by DOGMA."""

from __future__ import annotations

import argparse
import csv
import fcntl
import gzip
import io
import os
import random
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests


API_URL = "https://api.ncbi.nlm.nih.gov/datasets/v2/gene/dataset_report"
TAX_IDS = (9606, 9598, 10090, 9483, 9544)
MODES = ("gene_info", "gene_ontology")
PAGE_SIZE = 1000
DB_LOCK = threading.Lock()
RATE_LOCK = threading.Lock()
THREAD_LOCAL = threading.local()
NEXT_REQUEST_AT = 0.0
REQUEST_INTERVAL_SECONDS = 0.25


def session() -> requests.Session:
    current = getattr(THREAD_LOCAL, "session", None)
    if current is None:
        current = requests.Session()
        current.headers.update(
            {
                "Accept": "text/tab-separated-values",
                "Accept-Encoding": "gzip",
                "Content-Type": "application/json",
                "User-Agent": "DOGMA-resource-setup/1.0",
            }
        )
        THREAD_LOCAL.session = current
    return current


def wait_for_rate_slot() -> None:
    global NEXT_REQUEST_AT
    with RATE_LOCK:
        now = time.monotonic()
        scheduled = max(now, NEXT_REQUEST_AT)
        NEXT_REQUEST_AT = scheduled + REQUEST_INTERVAL_SECONDS
    delay = scheduled - now
    if delay > 0:
        time.sleep(delay)


def connect(database: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(database, timeout=120)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute("PRAGMA busy_timeout=120000")
    return connection


def initialize(database: Path) -> None:
    database.parent.mkdir(parents=True, exist_ok=True)
    with connect(database) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS genes (
                tax_id INTEGER NOT NULL,
                gene_id INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                synonyms TEXT NOT NULL,
                PRIMARY KEY (tax_id, gene_id)
            );
            CREATE TABLE IF NOT EXISTS gene_go (
                tax_id INTEGER NOT NULL,
                gene_id INTEGER NOT NULL,
                go_id TEXT NOT NULL,
                PRIMARY KEY (tax_id, gene_id, go_id)
            );
            CREATE TABLE IF NOT EXISTS progress (
                tax_id INTEGER NOT NULL,
                mode TEXT NOT NULL,
                next_token TEXT NOT NULL DEFAULT '',
                page_count INTEGER NOT NULL DEFAULT 0,
                total_count INTEGER NOT NULL DEFAULT 0,
                api_version TEXT NOT NULL DEFAULT '',
                done INTEGER NOT NULL DEFAULT 0,
                updated_at_utc TEXT NOT NULL,
                PRIMARY KEY (tax_id, mode)
            );
            """
        )


def request_page(tax_id: int, mode: str, page_token: str) -> tuple[str, str, int, str]:
    """Fetch one rate-limited API page with bounded retry and version checks."""
    body: dict[str, object] = {
        "taxon": str(tax_id),
        "page_size": PAGE_SIZE,
        "include_tabular_header": "INCLUDE_TABULAR_HEADER_FIRST_PAGE_ONLY",
    }
    if mode == "gene_info":
        body["table_fields"] = ["tax-id", "gene-id", "symbol", "synonyms"]
    elif mode == "gene_ontology":
        body["table_format"] = "gene-ontology"
    else:
        raise ValueError(f"Unknown mode: {mode}")
    if page_token:
        body["page_token"] = page_token

    last_error: Exception | None = None
    for attempt in range(1, 16):
        try:
            wait_for_rate_slot()
            response = session().post(API_URL, json=body, timeout=(30, 120))
            if response.status_code == 429 or 500 <= response.status_code < 600:
                retry_after = response.headers.get("Retry-After")
                delay = float(retry_after) if retry_after else min(60.0, 2 ** min(attempt, 5))
                raise requests.HTTPError(
                    f"retryable HTTP {response.status_code}; waiting {delay:.1f}s",
                    response=response,
                )
            response.raise_for_status()
            if response.headers.get("Content-Type", "").split(";", 1)[0] != "text/tab-separated-values":
                raise ValueError(f"Unexpected Content-Type: {response.headers.get('Content-Type')}")
            total = int(response.headers["X-Ncbi-Total-Count"])
            next_token = response.headers.get("X-Ncbi-Next-Page-Token", "")
            version = response.headers.get("X-Datasets-Version", "")
            return response.text, next_token, total, version
        except (requests.RequestException, ValueError, KeyError) as error:
            last_error = error
            if attempt == 15:
                break
            retry_after = None
            if isinstance(error, requests.HTTPError) and error.response is not None:
                retry_after = error.response.headers.get("Retry-After")
            delay = float(retry_after) if retry_after else min(60.0, 2 ** min(attempt, 5))
            delay += random.uniform(0.0, 1.0)
            print(
                f"[retry] tax_id={tax_id} mode={mode} attempt={attempt}: {error}; "
                f"sleep={delay:.1f}s",
                flush=True,
            )
            time.sleep(delay)
    raise RuntimeError(f"NCBI request failed for tax_id={tax_id}, mode={mode}") from last_error


def parse_gene_info(text: str, expected_tax_id: int) -> list[tuple[int, int, str, str]]:
    records: list[tuple[int, int, str, str]] = []
    for fields in csv.reader(io.StringIO(text), delimiter="\t"):
        if not fields or not any(field.strip() for field in fields) or fields[0] == "Taxonomic ID":
            continue
        if len(fields) < 4:
            raise ValueError(f"Malformed gene-info TSV row: {fields!r}")
        tax_id = int(fields[0])
        if tax_id != expected_tax_id:
            raise ValueError(f"Expected tax_id {expected_tax_id}, received {tax_id}")
        gene_id = int(fields[1])
        symbol = fields[2].strip() or "-"
        synonyms = "|".join(item.strip() for item in fields[3].split(",") if item.strip()) or "-"
        records.append((tax_id, gene_id, symbol, synonyms))
    return records


def parse_gene_ontology(text: str, tax_id: int) -> list[tuple[int, int, str]]:
    records: list[tuple[int, int, str]] = []
    for fields in csv.reader(io.StringIO(text), delimiter="\t"):
        if not fields or not any(field.strip() for field in fields) or fields[0] == "NCBI GeneID":
            continue
        if len(fields) < 5:
            raise ValueError(f"Malformed gene-ontology TSV row: {fields!r}")
        gene_id = int(fields[0])
        go_id = fields[4].strip()
        if go_id.startswith("GO:"):
            records.append((tax_id, gene_id, go_id))
    return records


def download_mode(database: Path, tax_id: int, mode: str) -> tuple[int, str, int]:
    """Resume one taxon/resource stream and checkpoint every page in SQLite."""
    connection = connect(database)
    try:
        row = connection.execute(
            "SELECT next_token, page_count, total_count, api_version, done "
            "FROM progress WHERE tax_id=? AND mode=?",
            (tax_id, mode),
        ).fetchone()
        if row and row[4]:
            print(f"[skip] tax_id={tax_id} mode={mode} pages={row[1]}", flush=True)
            return tax_id, mode, int(row[1])

        page_token = str(row[0]) if row else ""
        page_count = int(row[1]) if row else 0
        expected_total = int(row[2]) if row and row[2] else 0
        expected_version = str(row[3]) if row else ""

        while True:
            payload, next_token, total_count, api_version = request_page(
                tax_id, mode, page_token
            )
            if expected_total and total_count != expected_total:
                raise RuntimeError(
                    f"NCBI total changed during pagination for tax_id={tax_id}, mode={mode}: "
                    f"{expected_total} -> {total_count}"
                )
            if expected_version and api_version != expected_version:
                raise RuntimeError(
                    f"NCBI API version changed during pagination for tax_id={tax_id}, mode={mode}: "
                    f"{expected_version} -> {api_version}"
                )
            expected_total = total_count
            expected_version = api_version
            page_count += 1

            if mode == "gene_info":
                records = parse_gene_info(payload, tax_id)
                insert_sql = (
                    "INSERT INTO genes(tax_id,gene_id,symbol,synonyms) VALUES(?,?,?,?) "
                    "ON CONFLICT(tax_id,gene_id) DO UPDATE SET "
                    "symbol=excluded.symbol,synonyms=excluded.synonyms"
                )
            else:
                records = parse_gene_ontology(payload, tax_id)
                insert_sql = "INSERT OR IGNORE INTO gene_go(tax_id,gene_id,go_id) VALUES(?,?,?)"

            with DB_LOCK:
                with connection:
                    connection.executemany(insert_sql, records)
                    connection.execute(
                        "INSERT INTO progress(tax_id,mode,next_token,page_count,total_count,"
                        "api_version,done,updated_at_utc) VALUES(?,?,?,?,?,?,?,?) "
                        "ON CONFLICT(tax_id,mode) DO UPDATE SET "
                        "next_token=excluded.next_token,page_count=excluded.page_count,"
                        "total_count=excluded.total_count,api_version=excluded.api_version,"
                        "done=excluded.done,updated_at_utc=excluded.updated_at_utc",
                        (
                            tax_id,
                            mode,
                            next_token,
                            page_count,
                            total_count,
                            api_version,
                            int(not next_token),
                            datetime.now(timezone.utc).isoformat(),
                        ),
                    )

            if page_count == 1 or page_count % 10 == 0 or not next_token:
                print(
                    f"[page] tax_id={tax_id} mode={mode} page={page_count} "
                    f"rows={len(records)} total_genes={total_count}",
                    flush=True,
                )
            if not next_token:
                return tax_id, mode, page_count
            page_token = next_token
    finally:
        connection.close()


def deterministic_gzip_text(path: Path):
    raw = path.open("wb")
    compressed = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0)
    text = io.TextIOWrapper(compressed, encoding="utf-8", newline="")
    return raw, compressed, text


def export_resources(
    database: Path, gene_info: Path, gene2go: Path, provenance: Path
) -> None:
    """Write deterministic compatibility files plus snapshot provenance."""
    gene_info.parent.mkdir(parents=True, exist_ok=True)
    gene2go.parent.mkdir(parents=True, exist_ok=True)
    provenance.parent.mkdir(parents=True, exist_ok=True)
    info_tmp = gene_info.with_suffix(gene_info.suffix + ".tmp")
    go_tmp = gene2go.with_suffix(gene2go.suffix + ".tmp")

    connection = connect(database)
    try:
        progress = connection.execute(
            "SELECT tax_id,mode,page_count,total_count,api_version,done,updated_at_utc "
            "FROM progress ORDER BY tax_id,mode"
        ).fetchall()
        progress_map = {(int(row[0]), str(row[1])): row for row in progress}
        versions = {str(row[4]) for row in progress if row[5]}
        if len(versions) != 1 or not next(iter(versions), ""):
            raise RuntimeError(f"NCBI API version is not consistent across completed passes: {versions}")
        snapshot_completed_at = max(str(row[6]) for row in progress if row[5])
        for tax_id in TAX_IDS:
            for mode in MODES:
                row = progress_map.get((tax_id, mode))
                if row is None or not row[5]:
                    raise RuntimeError(f"Incomplete download: tax_id={tax_id}, mode={mode}")
                expected_pages = (int(row[3]) + PAGE_SIZE - 1) // PAGE_SIZE
                if int(row[2]) != expected_pages:
                    raise RuntimeError(
                        f"Page count mismatch for tax_id={tax_id}, mode={mode}: "
                        f"{row[2]} != {expected_pages}"
                    )
            actual_genes = connection.execute(
                "SELECT COUNT(*) FROM genes WHERE tax_id=?", (tax_id,)
            ).fetchone()[0]
            expected_genes = int(progress_map[(tax_id, "gene_info")][3])
            missing_genes = expected_genes - actual_genes
            if (
                actual_genes <= 0
                or missing_genes < 0
                or missing_genes > max(100, expected_genes // 1000)
            ):
                raise RuntimeError(
                    f"Invalid gene count for tax_id={tax_id}: {actual_genes} "
                    f"usable rows from {expected_genes} reported records"
                )
            if actual_genes != expected_genes:
                print(
                    f"[note] tax_id={tax_id}: NCBI returned {expected_genes - actual_genes} "
                    "blank TSV records without a GeneID; they cannot participate in DOGMA mapping",
                    flush=True,
                )
            go_pairs = connection.execute(
                "SELECT COUNT(*) FROM gene_go WHERE tax_id=?", (tax_id,)
            ).fetchone()[0]
            if go_pairs == 0:
                raise RuntimeError(f"No GO pairs downloaded for tax_id={tax_id}")

        raw, compressed, text_handle = deterministic_gzip_text(info_tmp)
        try:
            text_handle.write("#tax_id\tGeneID\tSymbol\tLocusTag\tSynonyms\n")
            for tax_id in TAX_IDS:
                for row in connection.execute(
                    "SELECT tax_id,gene_id,symbol,synonyms FROM genes "
                    "WHERE tax_id=? ORDER BY gene_id",
                    (tax_id,),
                ):
                    text_handle.write(f"{row[0]}\t{row[1]}\t{row[2]}\t-\t{row[3]}\n")
        finally:
            text_handle.close()
            compressed.close()
            raw.close()

        raw, compressed, text_handle = deterministic_gzip_text(go_tmp)
        try:
            text_handle.write("#tax_id\tGeneID\tGO_ID\n")
            for tax_id in TAX_IDS:
                for row in connection.execute(
                    "SELECT tax_id,gene_id,go_id FROM gene_go "
                    "WHERE tax_id=? ORDER BY gene_id,go_id",
                    (tax_id,),
                ):
                    text_handle.write(f"{row[0]}\t{row[1]}\t{row[2]}\n")
        finally:
            text_handle.close()
            compressed.close()
            raw.close()

        os.replace(info_tmp, gene_info)
        os.replace(go_tmp, gene2go)

        provenance_tmp = provenance.with_suffix(provenance.suffix + ".tmp")
        with provenance_tmp.open("w", encoding="utf-8", newline="") as handle:
            handle.write(f"generated_at_utc\t{snapshot_completed_at}\n")
            handle.write(f"source\t{API_URL}\n")
            handle.write("method\tNCBI Datasets v2 paged TSV field projection\n")
            handle.write("scope\tDOGMA taxids 9606,9598,10090,9483,9544\n")
            handle.write(
                "tax_id\tusable_genes\treported_gene_records\tgene_go_pairs\t"
                "base_pages\tgo_pages\tapi_version\n"
            )
            for tax_id in TAX_IDS:
                genes = connection.execute(
                    "SELECT COUNT(*) FROM genes WHERE tax_id=?", (tax_id,)
                ).fetchone()[0]
                pairs = connection.execute(
                    "SELECT COUNT(*) FROM gene_go WHERE tax_id=?", (tax_id,)
                ).fetchone()[0]
                base = progress_map[(tax_id, "gene_info")]
                ontology = progress_map[(tax_id, "gene_ontology")]
                handle.write(
                    f"{tax_id}\t{genes}\t{base[3]}\t{pairs}\t{base[2]}\t"
                    f"{ontology[2]}\t{base[4]}\n"
                )
        os.replace(provenance_tmp, provenance)
    finally:
        connection.close()
        info_tmp.unlink(missing_ok=True)
        go_tmp.unlink(missing_ok=True)
        provenance.with_suffix(provenance.suffix + ".tmp").unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download the current NCBI gene and GO fields required by DOGMA."
    )
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--gene-info", type=Path, required=True)
    parser.add_argument("--gene2go", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Discard the resumable cache and fetch a new current NCBI snapshot.",
    )
    parser.add_argument(
        "--refresh-complete",
        action="store_true",
        help="Refresh a completed cache, but resume it when any pass is incomplete.",
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= 5:
        raise SystemExit("--workers must be between 1 and 5 (NCBI default limit is 5 rps)")

    args.database.parent.mkdir(parents=True, exist_ok=True)
    lock_path = args.database.with_suffix(args.database.suffix + ".lock")
    with lock_path.open("a+") as lock_handle:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit(f"Another NCBI downloader is using {args.database}") from error

        initialize(args.database)
        refresh_cache = args.refresh
        if args.refresh_complete and not refresh_cache:
            with connect(args.database) as connection:
                complete = connection.execute(
                    "SELECT COUNT(*), COALESCE(SUM(done),0) FROM progress"
                ).fetchone()
            expected_passes = len(TAX_IDS) * len(MODES)
            refresh_cache = complete == (expected_passes, expected_passes)
        if refresh_cache:
            with connect(args.database) as connection:
                connection.executescript(
                    "DELETE FROM progress; DELETE FROM gene_go; DELETE FROM genes;"
                )
            print("[refresh] discarded the completed NCBI cache", flush=True)

        jobs = [(tax_id, mode) for tax_id in TAX_IDS for mode in MODES]
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(download_mode, args.database, tax_id, mode): (tax_id, mode)
                for tax_id, mode in jobs
            }
            for future in as_completed(futures):
                tax_id, mode = futures[future]
                result = future.result()
                print(
                    f"[complete] tax_id={tax_id} mode={mode} pages={result[2]}",
                    flush=True,
                )

        with connect(args.database) as connection:
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        export_resources(args.database, args.gene_info, args.gene2go, args.provenance)
        print(f"[done] {args.gene_info} ({args.gene_info.stat().st_size} bytes)")
        print(f"[done] {args.gene2go} ({args.gene2go.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
