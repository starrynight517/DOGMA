from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

GRAPH3_CODE_DIR = Path(__file__).resolve().parent
DOGMA_CODE_DIR = GRAPH3_CODE_DIR.parent
DOGMA_ROOT = DOGMA_CODE_DIR.parent
GRAPH1_CODE_DIR = DOGMA_CODE_DIR / "graph1"
GRAPH3_DATASET_DIR = DOGMA_ROOT / "datasets" / "graph3"
GRAPH3_ROOT = DOGMA_ROOT / "graph3"
GRAPH3_EDGELESS_DIR = GRAPH3_ROOT / "graph_from_h5ad"
GRAPH3_EDGE_DIR = GRAPH3_ROOT / "graph_with_species_prior_edges"
GRAPH3_OPTUNA_DIR = GRAPH3_ROOT / "optuna_optimization_results"
WORKSPACE_ROOT = DOGMA_ROOT.parent
LOCAL_GENE_INFO_PATH = WORKSPACE_ROOT / "gene_info.gz"
LOCAL_GENE2GO_PATH = WORKSPACE_ROOT / "gene2go.gz"

GRAPH3_DATASET_SPECS = (
    ("923309a3-7264-4387-b544-d6e451fba142.h5ad", "Mus_musculus", "Mus musculus"),
    ("Macaque.h5ad", "Macaca_mulatta", "Macaque"),
    ("Marmoset.h5ad", "Callithrix_jacchus", "Marmoset"),
    ("b225ee37-5e06-4e49-9c25-c3d7b5008dab.h5ad", "Homo_sapiens", "Homo sapiens"),
)

GRAPH3_DIVERGENCE_TIMES_MYA = {
    tuple(sorted(("Homo_sapiens", "Macaca_mulatta"))): 25.0,
    tuple(sorted(("Homo_sapiens", "Callithrix_jacchus"))): 43.0,
    tuple(sorted(("Homo_sapiens", "Mus_musculus"))): 90.0,
    tuple(sorted(("Macaca_mulatta", "Callithrix_jacchus"))): 43.0,
    tuple(sorted(("Macaca_mulatta", "Mus_musculus"))): 90.0,
    tuple(sorted(("Callithrix_jacchus", "Mus_musculus"))): 91.0,
}


def _ensure_sys_path() -> None:
    desired_order = (str(GRAPH3_CODE_DIR), str(GRAPH1_CODE_DIR))
    for path_str in reversed(desired_order):
        if path_str in sys.path:
            sys.path.remove(path_str)
        sys.path.insert(0, path_str)


def _load_module(module_name: str, module_path: Path) -> Any:
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached

    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module '{module_name}' from {module_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_go_feature_module() -> Any:
    _ensure_sys_path()
    module = _load_module(
        "_graph3_graph1_go_feature_utils",
        GRAPH1_CODE_DIR / "go_feature_utils.py",
    )
    module.SPECIES_TO_TAXON_ID = dict(module.SPECIES_TO_TAXON_ID)
    module.SPECIES_TO_TAXON_ID["Macaca_mulatta"] = 9544
    return module


def load_build_edges_module() -> Any:
    _ensure_sys_path()
    module = _load_module(
        "_graph3_graph1_build_edges",
        GRAPH1_CODE_DIR / "build_graph1_edges.py",
    )
    module.DEFAULT_INPUT_DIR = GRAPH3_DATASET_DIR
    module.DEFAULT_GRAPH_PT = GRAPH3_EDGELESS_DIR / "edgeless_cell_graph.pt"
    module.DEFAULT_OUTPUT_DIR = GRAPH3_EDGE_DIR
    module.DEFAULT_DIVERGENCE_TIMES_MYA = dict(GRAPH3_DIVERGENCE_TIMES_MYA)
    return module


def load_build_edgeless_module() -> Any:
    _ensure_sys_path()
    module = _load_module(
        "_graph3_graph1_build_edgeless",
        GRAPH1_CODE_DIR / "build_graph1_edgeless_graph.py",
    )
    dataset_spec_cls = module.DatasetSpec
    module.DEFAULT_INPUT_DIR = GRAPH3_DATASET_DIR
    module.DEFAULT_OUTPUT_DIR = GRAPH3_EDGELESS_DIR
    if LOCAL_GENE_INFO_PATH.exists():
        module.DEFAULT_GENE_INFO_PATH = LOCAL_GENE_INFO_PATH
    if LOCAL_GENE2GO_PATH.exists():
        module.DEFAULT_GENE2GO_PATH = LOCAL_GENE2GO_PATH
    module.DATASET_SPECS = tuple(
        dataset_spec_cls(file_name, species_label, display_name)
        for file_name, species_label, display_name in GRAPH3_DATASET_SPECS
    )
    return module


def load_optuna_module() -> Any:
    _ensure_sys_path()
    module = _load_module(
        "_graph3_graph1_optuna",
        GRAPH1_CODE_DIR / "optuna_graph1_optimization.py",
    )
    module.GRAPH1_ROOT = GRAPH3_ROOT
    module.DEFAULT_RESULTS_DIR = GRAPH3_OPTUNA_DIR
    module.DEFAULT_INPUT_DIR = GRAPH3_DATASET_DIR
    module.DEFAULT_GRAPH_PT = GRAPH3_EDGELESS_DIR / "edgeless_cell_graph.pt"
    return module
