import numpy as np
import scipy.sparse as sp

from dogma_bio_bench.propagation import propagate_classification, propagate_regression


def path_adjacency(nodes: int) -> sp.csr_matrix:
    rows = np.r_[np.arange(nodes - 1), np.arange(1, nodes)]
    cols = np.r_[np.arange(1, nodes), np.arange(nodes - 1)]
    return sp.coo_matrix((np.ones(rows.size), (rows, cols)), shape=(nodes, nodes)).tocsr()


def test_clamped_regression_is_monotone_between_endpoint_labels():
    matrix = path_adjacency(7)
    targets = np.asarray([0.0, np.nan, np.nan, np.nan, np.nan, np.nan, 6.0])
    labeled = np.asarray([True, False, False, False, False, False, True])
    prediction, _ = propagate_regression(matrix, targets, labeled, max_iter=2000)
    assert np.all(np.diff(prediction) > 0)
    assert np.allclose(prediction[[0, -1]], [0.0, 6.0])


def test_clamped_classification_respects_training_nodes():
    matrix = path_adjacency(5)
    labels = np.asarray(["left", "", "", "", "right"], dtype=object)
    labeled = np.asarray([True, False, False, False, True])
    prediction, _, _ = propagate_classification(matrix, labels, labeled, max_iter=1000)
    assert prediction[0] == "left"
    assert prediction[-1] == "right"
