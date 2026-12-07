from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from run_celltag_multi_clone_transport_pilot import (
    CandidateSet,
    clone_balanced_weights,
    endpoint_free_subsample,
    replicate_from_ids,
    select_edges,
)


def test_replicate_parser_requires_explicit_cell_id_token() -> None:
    parsed = replicate_from_ids(["D12-r1-RNA-cellA", "D21-r2-ATAC-cellB"])
    assert parsed.tolist() == ["r1", "r2"]


def test_endpoint_free_subsample_depends_only_on_cell_id() -> None:
    ids = np.asarray(["z", "b", "a", "q"])
    selected = endpoint_free_subsample(np.asarray([0, 1, 2, 3]), ids, 2)
    assert ids[selected].tolist() == ["a", "b"]


def test_clone_balancing_equalizes_classes_within_each_clone() -> None:
    clones = np.asarray(["A", "A", "A", "A", "B", "B", "B"])
    labels = np.asarray([1, 0, 0, 0, 1, 1, 0])
    weights = clone_balanced_weights(clones, labels)
    for clone in ("A", "B"):
        local = clones == clone
        assert np.isclose(weights[local & (labels == 1)].sum(), weights[local & (labels == 0)].sum())


def test_edge_selection_has_equal_budget_and_stable_tie_breaking() -> None:
    candidates = CandidateSet(
        replicate="r1",
        source_ids=np.asarray(["source_a", "source_b"]),
        target_ids=np.asarray(["target_c", "target_a", "target_b"]),
        source_assay=np.asarray(["RNA", "RNA"]),
        target_assay=np.asarray(["RNA", "RNA", "RNA"]),
        row=np.asarray([0, 0, 0, 1, 1, 1]),
        col=np.asarray([0, 1, 2, 0, 1, 2]),
        features=np.zeros((6, 2), dtype=np.float32),
        base_kernel=np.ones(6, dtype=np.float32),
        equal_view_score=np.ones(6, dtype=np.float32),
        view_taus=np.ones(1, dtype=np.float32),
    )
    selected = select_edges(
        candidates,
        {"first": np.ones(6), "second": np.arange(6, dtype=float)},
        edges_per_source=2,
    )
    assert (selected.groupby(["method", "source_cell"]).size() == 2).all()
    tied = selected[selected.method.eq("first")]
    assert tied.groupby("source_cell").target_cell.apply(list).tolist() == [
        ["target_a", "target_b"],
        ["target_a", "target_b"],
    ]
