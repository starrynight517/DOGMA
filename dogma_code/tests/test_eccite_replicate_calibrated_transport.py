from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_eccite_replicate_calibrated_transport import (
    BASE_METHODS,
    GENERIC_SHRINKAGE,
    METHODS,
    PRIMARY_METHOD,
    _conformal_multiplier,
    _json_safe,
    _replicate_beta_reliability,
    apply_calibration_model,
    fit_calibration_model,
)


def _synthetic_training() -> tuple[dict[str, np.ndarray], np.ndarray, pd.DataFrame]:
    rows = []
    truth_rows = []
    for gene_index in range(8):
        for replicate_index in range(2):
            rows.append(
                {"gene": f"g{gene_index}", "replicate": f"r{replicate_index}"}
            )
            base = 0.1 * (gene_index - 3) + 0.02 * replicate_index
            truth_rows.append([base, -base, 0.5 * base, -0.5 * base])
    truth = np.asarray(truth_rows, dtype=float)
    base_predictions = {
        "training_mean": np.repeat(truth.mean(axis=0, keepdims=True), len(truth), axis=0),
        "cognate_rna_ridge": truth + 0.03,
        "pca_ridge": truth + 0.05,
        "ordinary_rna_ridge": truth + 0.02,
    }
    return base_predictions, truth, pd.DataFrame(rows)


def test_replicate_reliability_requires_replicate_pairs() -> None:
    prediction = np.asarray([[0.3], [0.2], [-0.4], [-0.3]])
    truth = np.asarray([[0.4], [0.3], [-0.5], [-0.2]])
    paired = pd.DataFrame(
        {"gene": ["a", "a", "b", "b"], "replicate": ["r1", "r2", "r1", "r2"]}
    )
    alpha, beta, count = _replicate_beta_reliability(
        prediction, truth, paired, 0.2
    )
    assert (alpha, beta, count) == (4.0, 2.0, 2)

    unpaired = paired.iloc[[0, 2]].reset_index(drop=True)
    alpha, beta, count = _replicate_beta_reliability(
        prediction[[0, 2]], truth[[0, 2]], unpaired, 0.2
    )
    assert (alpha, beta, count) == (2.0, 2.0, 0)


def test_adapter_uses_core_reliability_and_is_finite() -> None:
    base, truth, samples = _synthetic_training()
    model = fit_calibration_model(base, truth, samples, 0.2)
    query = {method: values[0] for method, values in base.items()}
    predictions, uncertainties, diagnostics = apply_calibration_model(model, query)

    assert set(predictions) == set(METHODS)
    assert set(uncertainties) == set(METHODS)
    assert np.isfinite(predictions[PRIMARY_METHOD]).all()
    assert np.all(uncertainties[PRIMARY_METHOD] > 0)
    assert all(len(item["evidence"]) == 2 for item in diagnostics)
    assert np.all(
        np.abs(predictions[GENERIC_SHRINKAGE])
        <= np.abs(predictions["ordinary_rna_ridge"]) + 1e-12
    )


def test_conformal_multiplier_uses_finite_sample_rank() -> None:
    scores = np.arange(1.0, 11.0)
    assert _conformal_multiplier(scores, 0.9) == 10.0


def test_json_safe_converts_paths() -> None:
    assert _json_safe({"path": Path("relative/file")}) == {
        "path": "relative/file"
    }


def test_base_method_contract_is_stable() -> None:
    assert BASE_METHODS == (
        "training_mean",
        "cognate_rna_ridge",
        "pca_ridge",
        "ordinary_rna_ridge",
    )
