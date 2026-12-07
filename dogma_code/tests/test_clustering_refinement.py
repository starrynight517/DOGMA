from __future__ import annotations

import igraph as ig
import numpy as np
import scipy.sparse as sp

from dogma.downstream.clustering import (
    aligned_partition_consensus,
    partition_agreement_matrix,
    partition_medoid,
)
from run_label_free_clustering_refinement import (
    original_variant,
    symmetric_normalized_adjacency,
    topk_rows,
)
from run_clustering_ensemble_screen import refined_intersection
from run_clustering_spectral_screen import spectral_view
from run_spectral_leiden_screen import knn_graph


def test_normalized_adjacency_is_symmetric_and_has_no_self_edges() -> None:
    graph = ig.Graph(n=3, edges=[(0, 1), (1, 2)], directed=False)
    normalized = symmetric_normalized_adjacency(
        graph, np.asarray([1.0, 3.0], dtype=np.float64)
    )

    np.testing.assert_allclose(normalized.toarray(), normalized.T.toarray())
    np.testing.assert_allclose(normalized.diagonal(), 0.0)
    assert np.isfinite(normalized.data).all()


def test_topk_rows_drops_self_edges_and_symmetrizes_selected_neighbors() -> None:
    matrix = sp.csr_matrix(
        np.asarray(
            [
                [4.0, 1.0, 3.0],
                [2.0, 5.0, 1.0],
                [3.0, 2.0, 6.0],
            ]
        )
    )
    selected = topk_rows(matrix, k=1)

    np.testing.assert_allclose(selected.diagonal(), 0.0)
    np.testing.assert_allclose(selected.toarray(), selected.T.toarray())
    assert selected[0, 2] == 3.0


def test_original_variant_prunes_only_below_the_requested_quantile() -> None:
    graph = ig.Graph(n=4, edges=[(0, 1), (1, 2), (2, 3)], directed=False)
    weights = np.asarray([0.1, 0.5, 0.9], dtype=np.float64)

    pruned_graph, pruned_weights = original_variant(graph, weights, 0.5)

    assert pruned_graph.ecount() == 2
    np.testing.assert_allclose(pruned_weights, [0.5, 0.9])


def test_partition_medoid_is_label_invariant_and_rejects_outlier() -> None:
    reference = np.asarray([0, 0, 1, 1, 2, 2])
    relabeled = np.asarray([7, 7, 3, 3, 9, 9])
    near_reference = np.asarray([0, 0, 1, 1, 1, 2])
    outlier = np.asarray([0, 1, 0, 1, 0, 1])

    agreement = partition_agreement_matrix(
        [reference, relabeled, near_reference, outlier]
    )
    medoid, index, scores = partition_medoid(
        [reference, relabeled, near_reference, outlier]
    )

    np.testing.assert_allclose(agreement, agreement.T)
    assert agreement[0, 1] == 1.0
    assert index in {0, 1}
    assert scores[index] > scores[3]
    np.testing.assert_array_equal(medoid, [reference, relabeled][index])


def test_partition_medoid_validates_input_shapes() -> None:
    try:
        partition_medoid([])
    except ValueError as error:
        assert "At least one" in str(error)
    else:
        raise AssertionError("Expected an empty-partition error")

    try:
        partition_medoid([np.zeros(2), np.zeros(3)])
    except ValueError as error:
        assert "same number" in str(error)
    else:
        raise AssertionError("Expected a partition-size error")


def test_spectral_knn_kernels_return_finite_undirected_graphs() -> None:
    neighbors = np.asarray(
        [
            [1, 2, 3],
            [0, 2, 3],
            [1, 0, 3],
            [2, 1, 0],
        ],
        dtype=np.int64,
    )
    similarities = np.asarray(
        [
            [0.9, 0.8, 0.1],
            [0.9, 0.7, 0.2],
            [0.8, 0.7, 0.3],
            [0.3, 0.2, 0.1],
        ],
        dtype=np.float64,
    )

    for kernel in ("softmax", "self_tuning", "snn"):
        graph, weights = knn_graph(
            neighbors,
            similarities,
            k=2,
            temperature=0.5,
            sym_mode="sum",
            edge_kernel=kernel,
        )
        assert not graph.is_directed()
        assert graph.ecount() == len(weights)
        assert graph.ecount() > 0
        assert np.isfinite(weights).all()
        assert bool((weights > 0).all())


def test_aligned_partition_consensus_uses_medoid_to_break_vote_ties() -> None:
    reference = np.asarray([0, 0, 1, 1, 2, 2])
    relabeled = np.asarray([7, 7, 3, 3, 9, 9])
    perturbed = np.asarray([0, 0, 1, 2, 2, 2])

    consensus, medoid_index, scores, confidence = aligned_partition_consensus(
        [reference, relabeled, perturbed]
    )

    assert medoid_index in {0, 1}
    np.testing.assert_array_equal(consensus, reference)
    assert scores[medoid_index] == scores.max()
    assert bool((confidence >= 2.0 / 3.0).all())


def test_spectral_view_applies_component_slice_and_ontology_scale() -> None:
    eigenvalues = np.asarray([1.0, 0.8, 0.5, 0.2])
    eigenvectors = np.asarray(
        [
            [1.0, 0.2, 0.4, 0.1],
            [0.8, 0.3, 0.1, 0.4],
            [0.2, 0.9, 0.3, 0.5],
        ]
    )
    ontology = np.asarray([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])

    embedding = spectral_view(
        eigenvalues,
        eigenvectors,
        ontology,
        {
            "drop_first": 1,
            "components": 2,
            "diffusion_time": 2.0,
            "ontology_scale": 0.25,
        },
    )

    assert embedding.shape == (3, 4)
    np.testing.assert_allclose(np.linalg.norm(embedding, axis=1), 1.0, atol=1e-6)


def test_refined_intersection_merges_only_small_secondary_fragments() -> None:
    primary = np.asarray([0, 0, 0, 0, 1, 1, 1, 1])
    secondary = np.asarray([5, 5, 5, 6, 7, 7, 8, 8])

    membership = refined_intersection(
        primary, secondary, minimum_size=2, minimum_fraction=0.4
    )

    assert membership[0] == membership[1] == membership[2] == membership[3]
    assert membership[4] == membership[5]
    assert membership[6] == membership[7]
    assert membership[4] != membership[6]
