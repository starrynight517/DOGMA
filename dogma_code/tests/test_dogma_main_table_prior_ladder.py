from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from run_dogma_main_table_prior_ladder import (
    active_row_mean,
    evaluate_transition,
    stage_prior_transition,
)
from main_table_aligned_prior_adapter import PriorViews


def test_active_row_mean_averages_only_available_views() -> None:
    go = sp.csr_matrix(
        np.asarray(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
            ]
        )
    )
    ontology = sp.csr_matrix(
        np.asarray(
            [
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        )
    )
    observed = active_row_mean({"go": go, "ontology": ontology}, ("go", "ontology"))
    np.testing.assert_allclose(
        observed.toarray(),
        np.asarray(
            [
                [0.0, 0.5, 0.5],
                [0.0, 0.0, 1.0],
                [0.5, 0.5, 0.0],
            ]
        ),
    )


def test_base_stage_is_identity_and_native_stage_is_unchanged() -> None:
    native = sp.csr_matrix(np.asarray([[0.0, 1.0], [1.0, 0.0]]))
    views = PriorViews(
        graphs={"go": native, "ontology": native}, packet_hash="test", audit={}
    )
    np.testing.assert_array_equal(
        stage_prior_transition("base", views, native, 2).toarray(), np.eye(2)
    )
    np.testing.assert_array_equal(
        stage_prior_transition("native_all", views, native, 2).toarray(),
        native.toarray(),
    )


def test_diffusion_keeps_locked_local_mixture_and_clamping() -> None:
    initial = np.asarray([[1.0, 0.0], [0.2, 0.8], [0.7, 0.3]], dtype=np.float32)
    local = sp.csr_matrix(
        np.asarray([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    )
    prior = sp.eye(3, format="csr")
    inputs = {
        "labels": np.asarray(["seen", "u0", "u1"]),
        "seen": np.asarray([0]),
        "clamped": np.asarray([[1.0, 0.0]], dtype=np.float32),
        "initial": initial,
        "local": local,
        "unseen_test": np.asarray([1, 2]),
        "unseen_all": np.asarray([1, 2]),
    }
    params = {"local_mix": 0.25, "alpha": 0.5, "steps": 2, "clamp_seen": True}
    result = evaluate_transition(inputs, prior, params)
    assert set(result) == {"test", "all"}
    assert result["test"] == result["all"]
