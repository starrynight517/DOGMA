from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from audit_scnmt_gastrulation_assets import (
    annotate_metadata,
    build_split_manifest,
    build_unit_table,
)


def _metadata() -> pd.DataFrame:
    rows = []
    for stage, embryos in {
        "E4.5": ("e45_a", "e45_b", "e45_c"),
        "E5.5": ("e55_a", "e55_b", "e55_c", "e55_mixed"),
    }.items():
        for embryo in embryos:
            for cell in range(3):
                sample = f"{embryo}_{cell}"
                rows.append(
                    {
                        "sample": sample,
                        "id_rna": f"rna_{sample}",
                        "id_met": f"met_{sample}",
                        "id_acc": f"acc_{sample}",
                        "embryo": embryo,
                        "plate": f"plate_{embryo}",
                        "pass_rnaQC": "TRUE",
                        "pass_metQC": "TRUE",
                        "pass_accQC": "TRUE",
                        "stage": stage,
                        "lineage10x": "RNA-derived-label",
                        "lineage10x_2": "RNA-derived-label",
                    }
                )
    return pd.DataFrame(rows)


def test_pooled_unit_never_enters_primary_individual_analysis() -> None:
    units = build_unit_table(annotate_metadata(_metadata()), min_triple_cells=3)

    pooled = units.loc[units["embryo_or_pool"] == "e55_mixed"].iloc[0]
    assert pooled["unit_type"] == "pooled_embryos"
    assert bool(pooled["eligible_collection"])
    assert not bool(pooled["eligible_primary_individual"])


def test_outer_target_is_absent_from_all_training_lists() -> None:
    units = build_unit_table(annotate_metadata(_metadata()), min_triple_cells=3)
    splits = build_split_manifest(units)

    for row in splits.itertuples(index=False):
        target = row.target_embryo
        same_stage = set(filter(None, row.same_stage_reference_units.split("|")))
        temporal = set(filter(None, row.temporal_source_units.split("|")))
        calibration = set(filter(None, row.calibration_units_excluding_target.split("|")))
        assert target not in same_stage
        assert target not in temporal
        assert target not in calibration
        assert row.n_same_stage_reference_units >= 2


def test_triple_qc_requires_all_three_assays() -> None:
    frame = _metadata()
    frame.loc[0, "pass_accQC"] = "FALSE"
    frame.loc[1, "pass_metQC"] = pd.NA
    annotated = annotate_metadata(frame)

    assert not bool(annotated.loc[0, "triple_qc"])
    assert not bool(annotated.loc[1, "triple_qc"])
    assert bool(annotated.loc[2, "triple_qc"])
