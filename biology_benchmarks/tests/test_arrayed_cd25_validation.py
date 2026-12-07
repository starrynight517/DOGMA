from __future__ import annotations

import numpy as np
import pandas as pd

from dogma_bio_bench.arrayed_cd25_validation import (
    _arrayed_effects,
    _bootstrap_indices,
    _rowwise_spearman,
    summarize_comparison,
)


def test_arrayed_effects_use_matched_aavs1_controls() -> None:
    rows = []
    for donor in ("D1", "D2"):
        for time in (0, 48):
            for guide, mfi in (("A1", 9.0), ("A2", 9.0)):
                rows.append(
                    {
                        "Donor": donor,
                        "Cell Type": "Teff",
                        "Time": time,
                        "experiment": "Arrayed_Validation",
                        "Gene": "AAVS1",
                        "sgrna": guide,
                        "CD4+ CD25 MFI": mfi,
                    }
                )
            rows.append(
                {
                    "Donor": donor,
                    "Cell Type": "Teff",
                    "Time": time,
                    "experiment": "Arrayed_Validation",
                    "Gene": "G1",
                    "sgrna": "G1_1",
                    "CD4+ CD25 MFI": 19.0,
                }
            )
    donor_effects, effects = _arrayed_effects(pd.DataFrame(rows))
    assert len(donor_effects) == 4
    assert set(effects.state) == {"Resting-Teff", "Stimulated-Teff"}
    assert np.allclose(effects.arrayed_log1p_mfi_effect, np.log(2.0))
    assert effects.n_arrayed_donors.tolist() == [2, 2]


def test_vectorized_cluster_bootstrap_preserves_perfect_ranking() -> None:
    frame = pd.DataFrame(
        {
            "target": np.repeat(["G1", "G2", "G3"], 2),
            "state": ["A", "B"] * 3,
        }
    )
    indices = _bootstrap_indices(frame, replicates=100, seed=42)
    values = np.arange(len(frame), dtype=float)
    correlations = _rowwise_spearman(values, values, indices)
    assert np.allclose(correlations, 1.0)


def test_arrayed_summary_reports_paired_cognate_difference() -> None:
    rows = []
    for target_index, target in enumerate(("G1", "G2", "G3")):
        for state_index, state in enumerate(("rest", "stim")):
            truth = float(2 * target_index + state_index + 1)
            for method, prediction in (
                ("gse278572_measured_adt", truth),
                ("cognate_mrna", truth),
                ("rna_direct_ridge", -truth),
            ):
                rows.append(
                    {
                        "method": method,
                        "target": target,
                        "state": state,
                        "arrayed_log1p_mfi_effect": truth,
                        "predicted_effect": prediction,
                    }
                )
    summary = summarize_comparison(
        pd.DataFrame(rows), bootstrap_replicates=100, seed=42
    )
    scope = summary["scopes"]["all_targets"]
    assert scope["methods"]["cognate_mrna"]["spearman"] == 1.0
    assert scope["methods"]["rna_direct_ridge"]["spearman"] == -1.0
    assert scope["paired_cognate_minus_direct_spearman"][
        "mean_point_difference"
    ] == 2.0
