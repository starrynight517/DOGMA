#!/usr/bin/env python3
"""Audit GSE121708/scNMT-seq assets without opening molecular outcomes."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METADATA = PROJECT_ROOT / "external_data/GSE121708/sample_metadata.txt.gz"
DEFAULT_PROTOCOL = (
    PROJECT_ROOT / "protocols/scnmt_gastrulation_embryo_holdout_v1.FROZEN.json"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "runs/scnmt_gastrulation_asset_audit_20260727"

REQUIRED_COLUMNS = {
    "sample",
    "id_rna",
    "id_met",
    "id_acc",
    "embryo",
    "plate",
    "pass_rnaQC",
    "pass_metQC",
    "pass_accQC",
    "stage",
    "lineage10x",
    "lineage10x_2",
}
STAGE_ORDER = ("E4.5", "E5.5", "E6.5", "E7.5")
PREVIOUS_STAGE = {"E5.5": "E4.5", "E6.5": "E5.5", "E7.5": "E6.5"}

OFFICIAL_ASSETS = {
    "metadata": {
        "url": (
            "https://raw.githubusercontent.com/rargelaguet/scnmt_gastrulation/"
            "8227df3b58ca3c9703f6c719ebdcbc3dadebe6d8/sample_metadata.txt.gz"
        ),
        "bytes": 38_736,
        "sha256": "beb17d0460ad890ec27e709aff2e0ebd47138096fa59a730c3a10b029bee6467",
    },
    "parsed_full_archive": {
        "url": (
            "https://ftp.ebi.ac.uk/pub/databases/scnmt_gastrulation/"
            "scnmt_gastrulation.tar.gz"
        ),
        "bytes": 35_585_065_935,
        "format": "single outer gzip stream around tar",
    },
    "rna_first_batch": {
        "geo": "GSE121650",
        "url": (
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE121nnn/GSE121650/"
            "suppl/GSE121650_rna_counts.tsv.gz"
        ),
    },
    "rna_combined": {
        "geo": "GSE133725",
        "url": (
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE133nnn/GSE133725/"
            "suppl/GSE133725_embryo_cell_counts_matrix_030719.tsv.gz"
        ),
        "reported_cells": 2_971,
    },
    "met_acc_first_batch": {
        "geo": "GSE121690",
        "url": (
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE121nnn/GSE121690/"
            "suppl/GSE121690_RAW.tar"
        ),
    },
    "met_acc_second_batch": {
        "geo": "GSE133688",
        "url": (
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE133nnn/GSE133688/"
            "suppl/GSE133688_RAW.tar"
        ),
    },
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-triple-cells", type=int, default=8)
    args = parser.parse_args(argv)
    if args.min_triple_cells < 1:
        parser.error("--min-triple-cells must be positive")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_uncompressed_gzip(path: Path) -> str:
    digest = hashlib.sha256()
    with gzip.open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_metadata(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t", compression="gzip", dtype=str)
    missing = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required metadata columns: {missing}")
    if frame["sample"].duplicated().any():
        raise ValueError("sample is not unique")
    unknown_stages = sorted(set(frame["stage"].dropna()) - set(STAGE_ORDER))
    if unknown_stages:
        raise ValueError(f"Unexpected stages: {unknown_stages}")
    return frame


def qc_pass(series: pd.Series) -> pd.Series:
    return series.fillna("").str.upper().eq("TRUE")


def annotate_metadata(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["triple_qc"] = (
        qc_pass(result["pass_rnaQC"])
        & qc_pass(result["pass_metQC"])
        & qc_pass(result["pass_accQC"])
    )
    result["unit_type"] = result["embryo"].map(
        lambda value: "pooled_embryos" if "mixed" in str(value).lower() else "individual_embryo"
    )
    return result


def build_unit_table(frame: pd.DataFrame, min_triple_cells: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (stage, embryo), group in frame.groupby(["stage", "embryo"], sort=True):
        triple = group.loc[group["triple_qc"]]
        unit_types = group["unit_type"].unique().tolist()
        if len(unit_types) != 1:
            raise AssertionError(f"Inconsistent unit type for {embryo}")
        rows.append(
            {
                "stage": stage,
                "embryo_or_pool": embryo,
                "unit_type": unit_types[0],
                "n_profiled_cells": int(len(group)),
                "n_triple_qc_cells": int(len(triple)),
                "n_plates": int(group["plate"].nunique()),
                "eligible_collection": bool(len(triple) >= min_triple_cells),
                "eligible_primary_individual": bool(
                    unit_types[0] == "individual_embryo"
                    and len(triple) >= min_triple_cells
                ),
            }
        )
    result = pd.DataFrame(rows)
    result["stage"] = pd.Categorical(result["stage"], STAGE_ORDER, ordered=True)
    return result.sort_values(["stage", "embryo_or_pool"]).reset_index(drop=True)


def _units(
    units: pd.DataFrame,
    stage: str,
    *,
    primary_only: bool,
) -> list[str]:
    eligibility = "eligible_primary_individual" if primary_only else "eligible_collection"
    subset = units.loc[(units["stage"] == stage) & units[eligibility]]
    return sorted(subset["embryo_or_pool"].astype(str).tolist())


def build_split_manifest(units: pd.DataFrame) -> pd.DataFrame:
    eligible = units.loc[units["eligible_primary_individual"]].copy()
    rows: list[dict[str, Any]] = []
    all_primary = sorted(eligible["embryo_or_pool"].astype(str).tolist())
    for row in eligible.itertuples(index=False):
        target = str(row.embryo_or_pool)
        stage = str(row.stage)
        same_stage = [value for value in _units(units, stage, primary_only=True) if value != target]
        previous = PREVIOUS_STAGE.get(stage)
        temporal_sources = (
            _units(units, previous, primary_only=True) if previous is not None else []
        )
        calibration = [value for value in all_primary if value != target]
        if target in same_stage or target in calibration or target in temporal_sources:
            raise AssertionError("Outer target leaked into an allowed training unit list")
        if len(same_stage) < 2:
            raise ValueError(f"Fewer than two same-stage references for {target}")
        rows.append(
            {
                "outer_fold": f"LOEO::{target}",
                "target_stage": stage,
                "target_embryo": target,
                "target_triple_cells": int(row.n_triple_qc_cells),
                "same_stage_reference_units": "|".join(same_stage),
                "n_same_stage_reference_units": len(same_stage),
                "previous_stage": previous or "NA",
                "temporal_source_units": "|".join(temporal_sources),
                "n_temporal_source_units": len(temporal_sources),
                "calibration_units_excluding_target": "|".join(calibration),
                "n_calibration_units": len(calibration),
            }
        )
    result = pd.DataFrame(rows)
    result["target_stage"] = pd.Categorical(
        result["target_stage"], STAGE_ORDER, ordered=True
    )
    return result.sort_values(["target_stage", "target_embryo"]).reset_index(drop=True)


def summary_payload(
    frame: pd.DataFrame,
    units: pd.DataFrame,
    splits: pd.DataFrame,
    metadata_path: Path,
    protocol_path: Path,
    min_triple_cells: int,
) -> dict[str, Any]:
    triple = frame.loc[frame["triple_qc"]]
    triple_units = units.loc[units["n_triple_qc_cells"] > 0]
    stage_rows = []
    for stage in STAGE_ORDER:
        stage_triple = triple.loc[triple["stage"] == stage]
        stage_units = units.loc[units["stage"] == stage]
        stage_rows.append(
            {
                "stage": stage,
                "triple_qc_cells": int(len(stage_triple)),
                "individual_cells": int(
                    (stage_triple["unit_type"] == "individual_embryo").sum()
                ),
                "pooled_cells": int((stage_triple["unit_type"] == "pooled_embryos").sum()),
                "individual_unit_labels": int(
                    (stage_units["unit_type"] == "individual_embryo").sum()
                ),
                "pooled_unit_labels": int(
                    (stage_units["unit_type"] == "pooled_embryos").sum()
                ),
                "eligible_primary_individual_units": int(
                    stage_units["eligible_primary_individual"].sum()
                ),
                "eligible_collections_including_pools": int(
                    stage_units["eligible_collection"].sum()
                ),
            }
        )

    archive_bytes = OFFICIAL_ASSETS["parsed_full_archive"]["bytes"]
    benchmark_speed = 309_100
    return {
        "schema_version": 1,
        "audit_scope": "metadata_and_asset_availability_only_no_molecular_outcome_opened",
        "dataset": {
            "accession": "GSE121708",
            "publication": "https://doi.org/10.1038/s41586-019-1825-8",
            "source_code_commit": "8227df3b58ca3c9703f6c719ebdcbc3dadebe6d8",
        },
        "metadata": {
            "path": str(metadata_path.resolve()),
            "bytes": metadata_path.stat().st_size,
            "sha256_gzip": sha256_file(metadata_path),
            "sha256_uncompressed": sha256_uncompressed_gzip(metadata_path),
            "profiled_cells": int(len(frame)),
            "triple_qc_cells": int(len(triple)),
            "unit_labels": int(units["embryo_or_pool"].nunique()),
            "individual_embryo_labels": int(
                units.loc[units["unit_type"] == "individual_embryo", "embryo_or_pool"].nunique()
            ),
            "pooled_embryo_labels": int(
                units.loc[units["unit_type"] == "pooled_embryos", "embryo_or_pool"].nunique()
            ),
            "triple_qc_unit_labels": int(triple_units["embryo_or_pool"].nunique()),
            "triple_qc_individual_embryo_labels": int(
                triple_units.loc[
                    triple_units["unit_type"] == "individual_embryo",
                    "embryo_or_pool",
                ].nunique()
            ),
            "triple_qc_pooled_embryo_labels": int(
                triple_units.loc[
                    triple_units["unit_type"] == "pooled_embryos",
                    "embryo_or_pool",
                ].nunique()
            ),
            "min_triple_cells": min_triple_cells,
            "eligible_primary_individual_units": int(
                units["eligible_primary_individual"].sum()
            ),
            "outer_folds": int(len(splits)),
            "by_stage": stage_rows,
        },
        "official_assets": OFFICIAL_ASSETS,
        "download_observation": {
            "date_utc": "2026-07-27",
            "range_benchmark_bytes": 10_485_760,
            "range_benchmark_seconds": 33.923445,
            "range_benchmark_bytes_per_second": benchmark_speed,
            "estimated_full_archive_hours_at_observed_rate": round(
                archive_bytes / benchmark_speed / 3600.0, 2
            ),
            "first_tar_member_seen_in_partial_stream": (
                "acc/gpc_level/PS_VE_Plate5_H07.tsv.gz"
            ),
            "first_tar_member_uncompressed_bytes": 28_271_045,
            "ncbi_geo_http_status": (
                "shared egress IP redirected to misuse.ncbi.nlm.nih.gov; child-file "
                "sizes and range extraction unavailable during this audit"
            ),
        },
        "protocol": {
            "path": str(protocol_path.resolve()),
            "exists": protocol_path.exists(),
            "sha256": sha256_file(protocol_path) if protocol_path.exists() else None,
        },
        "readiness": {
            "embryo_holdout_metadata": "pass",
            "same_cell_triple_qc_count": "pass",
            "primary_individual_outer_units": "pass_with_stage_imbalance",
            "molecular_matrices_local": "fail",
            "method_pilot": "blocked_before_outcome_by_missing_parsed_matrices",
            "biological_result": "not_run",
        },
        "critical_caveats": [
            "Three embryo labels contain 'mixed' and are pooled collections, not individual embryos.",
            "The primary analysis excludes pooled collections; a pool-inclusive analysis is sensitivity only.",
            "E5.5 and E6.5 each retain only three eligible individual embryos at the eight-cell cutoff.",
            "lineage10x labels were mapped from RNA to an external atlas and are never an independent endpoint.",
            "No seed, cell, edge, feature, or posterior draw is counted as biological replication.",
        ],
    }


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def render_report(payload: dict[str, Any]) -> str:
    metadata = payload["metadata"]
    lines = [
        "# GSE121708 scNMT-seq asset and embryo-holdout audit",
        "",
        "## Outcome",
        "",
        (
            f"The design is biologically usable: {metadata['triple_qc_cells']} same-cell "
            "RNA/accessibility/methylation profiles pass all three QC flags. The metadata "
            f"contains {metadata['unit_labels']} unit labels overall; triple-QC cells span "
            f"{metadata['triple_qc_individual_embryo_labels']} individual-embryo labels and "
            f"{metadata['triple_qc_pooled_embryo_labels']} pooled labels. "
            f"{metadata['eligible_primary_individual_units']} individual units pass the "
            f">={metadata['min_triple_cells']}-cell primary cutoff."
        ),
        "",
        (
            "No biological DOGMA comparison was run. The complete parsed molecular archive "
            "is not local, and the method pilot stopped before opening an outcome matrix."
        ),
        "",
        "## Stage audit",
        "",
        "| stage | triple-QC cells | individual cells | pooled cells | eligible individual units | eligible collections incl. pools |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in metadata["by_stage"]:
        lines.append(
            f"| {row['stage']} | {row['triple_qc_cells']} | {row['individual_cells']} | "
            f"{row['pooled_cells']} | {row['eligible_primary_individual_units']} | "
            f"{row['eligible_collections_including_pools']} |"
        )
    observation = payload["download_observation"]
    full = payload["official_assets"]["parsed_full_archive"]
    lines.extend(
        [
            "",
            "## Official files and blocker",
            "",
            f"- Metadata: `{payload['official_assets']['metadata']['url']}` (38,736 bytes).",
            f"- Full author-parsed archive: `{full['url']}` ({full['bytes']:,} bytes; about 33.14 GiB).",
            "- RNA: GSE121650 first batch and GSE133725 combined 2,971-cell count matrix.",
            "- Methylation/accessibility: GSE121690 first batch and GSE133688 second-batch raw tar files.",
            "",
            (
                "A 10 MiB HTTP-range benchmark from the EBI archive transferred at "
                f"{observation['range_benchmark_bytes_per_second'] / 1e6:.3f} MB/s, implying "
                f"about {observation['estimated_full_archive_hours_at_observed_rate']:.2f} hours "
                "for the complete archive. The archive is a single outer gzip stream, so the "
                "small feature-level matrices cannot be range-extracted independently."
            ),
            "",
            (
                "NCBI GEO child-file requests were redirected to its abuse page for the shared "
                "egress IP. This is an acquisition blocker, not a negative method result."
            ),
            "",
            "Reproducible acquisition commands:",
            "",
            "```bash",
            "curl -L --continue-at - -o external_data/GSE121708/scnmt_gastrulation.tar.gz \\",
            f"  '{full['url']}'",
            "sha256sum external_data/GSE121708/scnmt_gastrulation.tar.gz",
            "tar -xzf external_data/GSE121708/scnmt_gastrulation.tar.gz \\",
            "  -C external_data/GSE121708/parsed",
            "```",
            "",
            "## Frozen analysis boundary",
            "",
            f"Protocol: `{payload['protocol']['path']}`  ",
            f"Protocol SHA256: `{payload['protocol']['sha256']}`",
            "",
            "The primary unit is an individual embryo. Labels containing `mixed` are excluded "
            "from primary inference and may enter only a pool-level sensitivity. Candidate edges "
            "are fixed from RNA; one epigenetic view is evidence and the other is a sealed "
            "endpoint. `lineage10x` is RNA-derived and cannot serve as independent truth.",
            "",
            "## Current decision",
            "",
            "- Asset/metadata feasibility: pass.",
            "- Real molecular pilot: blocked before outcome opening.",
            "- DOGMA-minus-MNN biological conclusion: unavailable.",
            "- Next action: resume the official archive download or provide a verified parsed mirror; then execute the frozen protocol once.",
            "",
        ]
    )
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict[str, Any]:
    metadata_path = args.metadata.resolve()
    protocol_path = args.protocol.resolve()
    output_dir = args.output_dir.resolve()
    frame = annotate_metadata(read_metadata(metadata_path))
    units = build_unit_table(frame, args.min_triple_cells)
    splits = build_split_manifest(units)
    payload = summary_payload(
        frame,
        units,
        splits,
        metadata_path,
        protocol_path,
        args.min_triple_cells,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    units.to_csv(output_dir / "biological_units.csv", index=False)
    splits.to_csv(output_dir / "outer_splits.csv", index=False)
    atomic_text(
        output_dir / "asset_audit.json",
        json.dumps(_json_ready(payload), indent=2, sort_keys=True, ensure_ascii=True) + "\n",
    )
    atomic_text(output_dir / "REPORT.md", render_report(payload))
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    payload = run(args)
    print(
        "GSE121708 audit complete: "
        f"triple_qc={payload['metadata']['triple_qc_cells']}; "
        f"primary_units={payload['metadata']['eligible_primary_individual_units']}; "
        f"pilot={payload['readiness']['method_pilot']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
