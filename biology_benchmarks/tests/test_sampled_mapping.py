import importlib.util
from pathlib import Path
import sys

import torch


def load_builder():
    root = Path(__file__).resolve().parents[2]
    path = root / "core" / "dogma_code" / "graph1" / "build_graph1_edges.py"
    spec = importlib.util.spec_from_file_location("dogma_core_graph1_edges_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_sampled_graph_uses_sampled_rows_not_original_rows():
    root = Path(__file__).resolve().parents[2]
    builder = load_builder()
    graph = torch.load(
        root / "data" / "datasets_sampled_leiden" / "graph_pt" / "graph3.pt",
        weights_only=False,
        map_location="cpu",
    )
    mapping = builder.collect_species_cells(
        graph,
        root / "data" / "datasets_sampled_leiden" / "graph3",
    )
    assert set(mapping) == {"Mus_musculus", "Macaca_mulatta", "Callithrix_jacchus", "Homo_sapiens"}
    for cells in mapping.values():
        assert cells.raw_path.exists()
        assert cells.original_row_indices.min() == 0
        assert cells.original_row_indices.max() == 2499
