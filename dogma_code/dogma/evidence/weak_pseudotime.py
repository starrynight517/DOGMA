"""Calibrate weak pseudotime evidence and score forward-time transitions."""

from __future__ import annotations

import numpy as np


def infer_weak_pseudotime_reliability(
    times: np.ndarray,
    undirected_pairs: np.ndarray,
    seed: int,
) -> dict[str, float]:
    """Estimate reliability from local smoothness against a shuffled null."""

    finite = np.isfinite(times)
    if finite.sum() < 20 or undirected_pairs.size == 0:
        return {"mean": 0.10, "alpha": 2.0, "beta": 18.0, "signal": 0.0}
    src = undirected_pairs[:, 0]
    dst = undirected_pairs[:, 1]
    valid = finite[src] & finite[dst]
    if valid.sum() < 20:
        return {"mean": 0.10, "alpha": 2.0, "beta": 18.0, "signal": 0.0}
    local_difference = float(np.median(np.abs(times[src[valid]] - times[dst[valid]])))
    # Permutation removes graph-time alignment while preserving time values.
    rng = np.random.default_rng(seed)
    shuffled = times.copy()
    shuffled[finite] = rng.permutation(shuffled[finite])
    null_difference = float(
        np.median(np.abs(shuffled[src[valid]] - shuffled[dst[valid]]))
    )
    signal = max(0.0, 1.0 - local_difference / max(null_difference, 1e-8))
    # Keep weak pseudotime explicitly below majority reliability.
    mean = float(np.clip(0.10 + 0.35 * signal, 0.10, 0.45))
    concentration = 20.0
    return {
        "mean": mean,
        "alpha": mean * concentration,
        "beta": (1.0 - mean) * concentration,
        "signal": signal,
        "local_median_difference": local_difference,
        "permuted_median_difference": null_difference,
    }


def forward_score(source_time: float, target_time: float, scale: float) -> float:
    """Map a scaled time difference to a bounded forward-direction score."""

    delta = (target_time - source_time) / max(scale, 1e-8)
    delta = float(np.clip(delta, -30.0, 30.0))
    return float(1.0 / (1.0 + np.exp(-delta)))
