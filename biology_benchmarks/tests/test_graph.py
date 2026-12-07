import numpy as np
import torch
from torch_geometric.data import Data

from dogma_bio_bench.graph import adjacency


def test_query_ontology_edges_are_removed_and_duplicates_coalesced():
    graph = Data(
        x=torch.zeros((4, 2)),
        edge_index=torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]]),
        edge_type=torch.tensor([0, 0, 1, 1, 0, 0]),
        num_nodes=4,
    )
    graph.edge_type_mapping = {0: "intra_species_mnn", 1: "cell_type_ontology"}
    matrix = adjacency(graph, query_nodes=np.asarray([2]), hide_query_ontology=True)
    assert matrix[1, 2] == 0
    assert matrix[2, 1] == 0
    assert matrix[2, 3] == 1
    assert matrix[3, 2] == 1
    assert set(matrix.data.tolist()) == {1.0}
