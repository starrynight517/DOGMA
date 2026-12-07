from __future__ import annotations

import math

import numpy as np
from scipy.stats import beta as beta_distribution

from dogma.evidence.base import EvidenceRecord


def _legacy_probability(
    record: EvidenceRecord,
    reliability: float | np.ndarray,
) -> float | np.ndarray:
    """Temper a positive evidence score and mix in the outlier prior."""

    trusted = float(np.clip(record.normalized_score, 0.01, 0.999))
    return (
        (1.0 - record.outlier_prior) * np.power(trusted, reliability)
        + record.outlier_prior * 0.5
    )


def _signed_probability(
    record: EvidenceRecord,
    reliability: float | np.ndarray,
) -> float | np.ndarray:
    """Scale evidence in log-odds space so reliability can preserve its sign."""

    trusted = float(np.clip(record.normalized_score, 0.01, 0.999))
    trusted_logit = math.log(trusted / (1.0 - trusted))
    tempered = 1.0 / (1.0 + np.exp(-np.asarray(reliability) * trusted_logit))
    return (1.0 - record.outlier_prior) * tempered + record.outlier_prior * 0.5


def evidence_fusion_contribution(
    record: EvidenceRecord,
    reliability: float | np.ndarray,
    mode: str,
) -> float | np.ndarray:
    """Convert one evidence record into its configured fusion contribution."""

    if mode == "legacy":
        probability = _legacy_probability(record, reliability)
        result = np.log(np.maximum(probability, 1e-12))
    elif mode == "signed_logit":
        probability = np.clip(_signed_probability(record, reliability), 1e-6, 1.0 - 1e-6)
        result = np.log(probability / (1.0 - probability))
    else:
        raise ValueError(f"Unsupported evidence fusion mode: {mode}")
    if np.ndim(result) == 0:
        return float(result)
    return result


def evidence_log_likelihood(record: EvidenceRecord, reliability: float) -> float:
    """Return the legacy log-likelihood contribution for one record."""

    return float(evidence_fusion_contribution(record, reliability, "legacy"))


def evidence_diagnostics(
    record: EvidenceRecord,
    fusion_mode: str = "legacy",
) -> dict[str, float]:
    """Summarize reliability uncertainty, contribution, and outlier risk."""

    mean = record.reliability_mean
    # The beta posterior supplies a compact reliability interval.
    q05, q95 = beta_distribution.ppf(
        [0.05, 0.95], record.reliability_alpha, record.reliability_beta
    )
    trusted = float(np.clip(record.normalized_score, 0.01, 0.999))
    numerator = record.outlier_prior * 0.5
    denominator = (1.0 - record.outlier_prior) * trusted + numerator
    outlier_probability = numerator / max(denominator, 1e-12)
    return {
        "reliability_mean": float(mean),
        "reliability_q05": float(q05),
        "reliability_q95": float(q95),
        "log_likelihood_contribution": float(
            evidence_fusion_contribution(record, mean, fusion_mode)
        ),
        "outlier_probability": float(outlier_probability),
    }
