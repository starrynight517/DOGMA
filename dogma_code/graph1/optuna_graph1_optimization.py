#!/usr/bin/env python3
"""
Graph1 Optuna optimizer.

This adapts the graph2 optimization pattern to graph1's current graph-building
logic:
- intra-species MNN edges in each species-specific PCA space
- cross-species expression bridge edges built in a shared gene-symbol space
- divergence time controls only the cross-species edge budget

The optimizer can score clustering, classification, zero-shot, or all tasks.
To keep graph1 practical, the default mode is clustering only.
"""

from __future__ import annotations

import argparse
import gc
import json
import pickle
import random
import sys
import warnings
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence, Tuple

import igraph as ig
import leidenalg
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import torch
from optuna.samplers import TPESampler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.preprocessing import LabelEncoder
from torch_geometric.data import Data

DOGMA_CODE_DIR = Path(__file__).resolve().parents[1]
if str(DOGMA_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(DOGMA_CODE_DIR))

from build_graph1_edges import (
    DEFAULT_GRAPH_PT,
    DEFAULT_INPUT_DIR,
    DEFAULT_ONTOLOGY_OWL,
    EDGE_TYPE_TO_ID,
    build_edge_bundle,
    collect_species_cells,
    load_divergence_times,
    load_graph,
    load_ontology_graph,
    prepare_graph_build_cache,
)
from classification_ontology_edges import build_split_safe_ontology_edge_index
from fixed_optuna_protocol import (
    FixedOptunaProtocol,
    load_fixed_optuna_protocol,
    write_fixed_protocol_audit,
)

warnings.filterwarnings("ignore")


SCRIPT_PATH = Path(__file__).resolve()
GRAPH1_ROOT = SCRIPT_PATH.parents[2] / "graph1"
DEFAULT_RESULTS_DIR = GRAPH1_ROOT / "optuna_optimization_results"
GRAPH2_CODE_DIR = SCRIPT_PATH.parents[1] / "graph2"
if str(GRAPH2_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(GRAPH2_CODE_DIR))

from gcn_cell_classification import CellGraphClassifier  # noqa: E402
from zero_shot_cell_prediction import TrueZeroShotPredictor  # noqa: E402


FIXED_RANDOM_SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize graph1 edge parameters with Optuna")
    parser.add_argument("--graph-pt", type=Path, default=DEFAULT_GRAPH_PT)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--ontology-owl-path", type=Path, default=DEFAULT_ONTOLOGY_OWL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--n-trials", type=int, default=500)
    parser.add_argument(
        "--single-task",
        type=str,
        default="clustering",
        choices=["classification", "zero_shot", "clustering", "all"],
        help="Optimization target. 'all' means multi-task mode.",
    )
    parser.add_argument("--classification-test-size", type=float, default=0.3)
    parser.add_argument("--classification-val-size", type=float, default=0.3)
    parser.add_argument("--zero-shot-seen-ratio", type=float, default=0.6)
    parser.add_argument(
        "--fixed-artifact-dir",
        type=Path,
        default=None,
        help="Reuse the exact cells, paper split, zero-shot classes, and label visibility from a frozen artifact.",
    )
    parser.add_argument(
        "--classification-selection-split",
        type=str,
        default="test",
        choices=["validation", "test"],
        help="Split scored by Optuna. Use validation for leakage-safe model/graph selection.",
    )
    parser.add_argument(
        "--clustering-selection-split",
        type=str,
        default="all",
        choices=["validation", "test", "all"],
        help="Cells scored by the clustering objective. Use validation during graph selection.",
    )
    parser.add_argument(
        "--zero-shot-selection-split",
        type=str,
        default="all",
        choices=["validation", "test", "all"],
        help="Unseen cells scored by the zero-shot objective. Use validation during graph selection.",
    )
    parser.add_argument("--classification-epochs", type=int, default=None)
    parser.add_argument("--zero-shot-epochs", type=int, default=None)
    parser.add_argument(
        "--classification-objective-mode",
        type=str,
        default="average",
        choices=["average", "constraint"],
        help="Classification objective used for Optuna ranking. 'constraint' keeps the four-task mean while applying threshold terms.",
    )
    parser.add_argument(
        "--classification-average-threshold",
        type=float,
        default=None,
        help="If set with constraint objective, penalize four-task classification average below this threshold.",
    )
    parser.add_argument(
        "--classification-average-threshold-weight",
        type=float,
        default=20.0,
        help="Penalty weight for the four-task average threshold margin.",
    )
    parser.add_argument("--stage2-top-k", type=int, default=20)
    parser.add_argument("--stage2-repeats", type=int, default=3)
    parser.add_argument("--stage3-top-k", type=int, default=5)
    parser.add_argument("--stage3-repeats", type=int, default=10)
    parser.add_argument(
        "--stage1-repeats",
        type=int,
        default=None,
        help="Override Stage1 repeated evaluation seeds. Default preserves task-specific behavior.",
    )
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--divergence-times-json", type=Path, default=None)
    parser.add_argument(
        "--fixed-leiden-resolution",
        type=float,
        default=None,
        help="If set, evaluate clustering with this single Leiden resolution instead of label-selecting over a grid.",
    )
    parser.add_argument(
        "--wide-search",
        action="store_true",
        help="Use a moderately expanded clustering search space around the previous tight Optuna ranges.",
    )
    parser.add_argument(
        "--target-search",
        action="store_true",
        help="Use a focused clustering search space around high-scoring fixed-resolution trials.",
    )
    parser.add_argument(
        "--ari-ami-search",
        action="store_true",
        help="Use a graph3-focused search space tuned for directly maximizing ARI+AMI.",
    )
    parser.add_argument(
        "--clustering-score-mode",
        type=str,
        default="kmeans_improvement",
        choices=["kmeans_improvement", "target", "ari_ami", "ari"],
        help="How to score clustering trials. 'ari' directly maximizes Leiden ARI only.",
    )
    parser.add_argument(
        "--ari-profile",
        type=str,
        default="balanced",
        choices=["tight", "balanced", "explore"],
        help="Graph3-only pure-ARI search profile: tight, balanced, or explore.",
    )
    parser.add_argument(
        "--zero-shot-score-mode",
        type=str,
        default="ari",
        choices=["ari", "ari_ami", "target"],
        help="How to score zero-shot trials. 'target' optimizes ARI/AMI with threshold penalties.",
    )
    parser.add_argument("--target-ari", type=float, default=None)
    parser.add_argument("--target-ami", type=float, default=None)
    parser.add_argument("--stretch-ari", type=float, default=None)
    parser.add_argument("--stretch-ami", type=float, default=None)
    parser.add_argument("--clustering-ari-weight", type=float, default=1.0)
    parser.add_argument("--clustering-ami-weight", type=float, default=1.0)
    parser.add_argument("--target-penalty-weight", type=float, default=1000.0)
    parser.add_argument("--target-bonus-weight", type=float, default=100.0)
    parser.add_argument("--stretch-penalty-weight", type=float, default=100.0)
    parser.add_argument(
        "--cell-type-threshold",
        type=float,
        default=None,
        help="If set in classification mode, add a score component based on best cell_type accuracy minus this threshold.",
    )
    parser.add_argument(
        "--cell-type-threshold-weight",
        type=float,
        default=5.0,
        help="Weight for the cell_type threshold margin component.",
    )
    parser.add_argument("--seed", type=int, default=FIXED_RANDOM_SEED)
    parser.add_argument("--quick-eval", action="store_true")
    return parser.parse_args()


def metadata_from_obs(obs: pd.DataFrame) -> Dict[str, List[Any]]:
    return {column: obs[column].tolist() for column in obs.columns}


def set_global_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Graph1CellGraphClassifier(CellGraphClassifier):
    def __init__(self, cell_metadata: Dict[str, List[Any]]):
        self._provided_metadata = cell_metadata
        super().__init__(data_dir=str(GRAPH1_ROOT))

    def load_metadata(self):
        print("Loading graph1 cell metadata...")
        self.cell_metadata = self._provided_metadata
        print(f"Metadata fields: {list(self.cell_metadata.keys())}")
        print(f"Number of cells: {len(self.cell_metadata['species'])}")
        self.analyze_labels()


class Graph1ZeroShotPredictor(TrueZeroShotPredictor):
    def __init__(self, cell_metadata: Dict[str, List[Any]]):
        self._provided_metadata = cell_metadata
        super().__init__(data_dir=str(GRAPH1_ROOT))

    def load_metadata(self):
        print("Loading graph1 cell metadata...")
        self.cell_metadata = self._provided_metadata
        print(f"Metadata fields: {list(self.cell_metadata.keys())}")
        print(f"Number of cells: {len(self.cell_metadata['species'])}")
        self.analyze_labels()


class Graph1Optimizer:
    def __init__(
        self,
        graph_pt: Path,
        input_dir: Path,
        output_dir: Path,
        classification_test_size: float = 0.3,
        classification_val_size: float = 0.3,
        zero_shot_seen_ratio: float = 0.6,
        classification_epochs: int | None = None,
        zero_shot_epochs: int | None = None,
        classification_objective_mode: str = "average",
        classification_average_threshold: float | None = None,
        classification_average_threshold_weight: float = 20.0,
        single_task: str | None = "clustering",
        divergence_times_json: Path | None = None,
        ontology_owl_path: Path = DEFAULT_ONTOLOGY_OWL,
        random_state: int = 42,
        quick_eval: bool = False,
        fixed_leiden_resolution: float | None = None,
        wide_search: bool = False,
        target_search: bool = False,
        ari_ami_search: bool = False,
        clustering_score_mode: str = "kmeans_improvement",
        ari_profile: str = "balanced",
        zero_shot_score_mode: str = "ari",
        target_ari: float | None = None,
        target_ami: float | None = None,
        stretch_ari: float | None = None,
        stretch_ami: float | None = None,
        clustering_ari_weight: float = 1.0,
        clustering_ami_weight: float = 1.0,
        target_penalty_weight: float = 1000.0,
        target_bonus_weight: float = 100.0,
        stretch_penalty_weight: float = 100.0,
        cell_type_threshold: float | None = None,
        cell_type_threshold_weight: float = 5.0,
        stage1_repeats: int | None = None,
        fixed_artifact_dir: Path | None = None,
        classification_selection_split: str = "test",
        clustering_selection_split: str = "all",
        zero_shot_selection_split: str = "all",
    ):
        self.graph_pt = graph_pt
        self.input_dir = input_dir
        self.ontology_owl_path = ontology_owl_path
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.random_state = random_state
        self.current_eval_seed = random_state
        self.quick_eval = quick_eval
        self.fixed_leiden_resolution = fixed_leiden_resolution
        self.wide_search = wide_search
        self.target_search = target_search
        self.ari_ami_search = ari_ami_search
        self.clustering_score_mode = clustering_score_mode
        self.ari_profile = ari_profile
        self.zero_shot_score_mode = zero_shot_score_mode
        self.target_ari = target_ari
        self.target_ami = target_ami
        self.stretch_ari = stretch_ari
        self.stretch_ami = stretch_ami
        self.clustering_ari_weight = clustering_ari_weight
        self.clustering_ami_weight = clustering_ami_weight
        self.target_penalty_weight = target_penalty_weight
        self.target_bonus_weight = target_bonus_weight
        self.stretch_penalty_weight = stretch_penalty_weight
        self.classification_objective_mode = classification_objective_mode
        self.classification_average_threshold = classification_average_threshold
        self.classification_average_threshold_weight = classification_average_threshold_weight
        self.cell_type_threshold = cell_type_threshold
        self.cell_type_threshold_weight = cell_type_threshold_weight
        self.stage1_repeats = stage1_repeats
        self.classification_selection_split = classification_selection_split
        self.clustering_selection_split = clustering_selection_split
        self.zero_shot_selection_split = zero_shot_selection_split
        self._last_fixed_clustering_key: str | None = None
        self._last_fixed_clustering_edges: torch.Tensor | None = None

        if single_task == "all":
            single_task = None
        self.single_task = single_task if single_task not in (None, "", "None") else None

        print("=" * 80)
        print("Graph1 Optimizer initialization")
        print("=" * 80)
        print(f"Graph file: {graph_pt}")
        print(f"Raw data directory: {input_dir}")
        print(f"Ontology file: {ontology_owl_path}")
        print(f"Output directory: {output_dir}")
        print(f"Device: {self.device}")
        print(f"Single-task mode: {self.single_task}")
        print(f"Quick evaluation: {self.quick_eval}")
        print(f"Fixed Leiden resolution: {self.fixed_leiden_resolution}")
        print(f"Wide search space: {self.wide_search}")
        print(f"Target search space: {self.target_search}")
        if self.ari_ami_search:
            print(f"ARI+AMI search space: {self.ari_ami_search}")
        if self.single_task == "clustering" and self.clustering_score_mode == "ari" and GRAPH1_ROOT.name == "graph3":
            print(f"ARI search profile: {self.ari_profile}")
        print(f"Clustering score mode: {self.clustering_score_mode}")
        print(f"Zero-shot score mode: {self.zero_shot_score_mode}")
        print(f"Classification objective mode: {self.classification_objective_mode}")
        if self.classification_average_threshold is not None:
            print(
                "Classification average threshold score: "
                f"threshold={self.classification_average_threshold}, "
                f"weight={self.classification_average_threshold_weight}"
            )
        if self.cell_type_threshold is not None:
            print(
                "Cell type threshold score: "
                f"threshold={self.cell_type_threshold}, weight={self.cell_type_threshold_weight}"
            )
        if self.clustering_score_mode == "target":
            print(
                "Target score: "
                f"target_ari={self.target_ari}, target_ami={self.target_ami}, "
                f"stretch_ari={self.stretch_ari}, stretch_ami={self.stretch_ami}"
            )

        self.base_graph = load_graph(graph_pt)
        self.base_graph.edge_index = torch.empty((2, 0), dtype=torch.long)
        self.base_graph_data = Data(
            x=self.base_graph.x.detach().cpu(),
            edge_index=torch.empty((2, 0), dtype=torch.long),
            num_nodes=int(self.base_graph.num_nodes),
        )
        self.cell_metadata = metadata_from_obs(self.base_graph.obs)
        self.species_cells_map = collect_species_cells(self.base_graph, input_dir)
        self.divergence_lookup = load_divergence_times(divergence_times_json)
        self.ontology_graph = load_ontology_graph(ontology_owl_path)
        self.fixed_protocol: FixedOptunaProtocol | None = None
        if fixed_artifact_dir is not None:
            self.fixed_protocol = load_fixed_optuna_protocol(self.base_graph.obs, fixed_artifact_dir)
            audit_path = write_fixed_protocol_audit(self.fixed_protocol, self.output_dir)
            print(f"Fixed evaluation protocol: {self.fixed_protocol.artifact_dir}")
            print(f"Fixed protocol audit: {audit_path}")
            print(json.dumps(self.fixed_protocol.audit, ensure_ascii=False, indent=2))

        print("\nGraph and species information:")
        print(f"  Node count: {self.base_graph.num_nodes}")
        print(f"  Feature dimension: {self.base_graph.x.shape[1]}")
        print(f"  Species distribution: {Counter(self.cell_metadata['species'])}")
        print(f"  Ontology node count: {len(self.ontology_graph.nodes)}")

        self.task_types = {
            "cell_type": "cell_type_ontology_term_id",
            "development_stage": "development_stage_ontology_term_id",
            "tissue": "tissue_ontology_term_id",
            "sex": "sex_ontology_term_id",
        }
        self.classification_test_size = classification_test_size
        self.classification_val_size = classification_val_size
        self.zero_shot_seen_ratio = zero_shot_seen_ratio
        self.classification_epochs = classification_epochs
        self.zero_shot_epochs = zero_shot_epochs

        self.cell_classifier = None
        self.zero_shot_predictor = None
        self.classification_cache: Dict[str, Dict[str, Any]] = {}
        self.zero_shot_cache: Dict[str, Dict[str, Any]] = {}
        if self.single_task in (None, "classification"):
            self.cell_classifier = Graph1CellGraphClassifier(self.cell_metadata)
        if self.single_task in (None, "zero_shot"):
            self.zero_shot_predictor = Graph1ZeroShotPredictor(self.cell_metadata)

        if self.single_task == "clustering" and self.clustering_score_mode == "ari":
            self.kmeans_baseline = {"ari": 0.0, "ami": 0.0, "n_clusters": 0}
        else:
            print("\nComputing k-means baseline...")
            self.kmeans_baseline = self._compute_kmeans_baseline()

        self.search_space = self.build_task_specific_search_space()
        print("\nTask-specific search space:")
        print(json.dumps(self.describe_search_space(), ensure_ascii=False, indent=2))
        self.edge_build_cache = prepare_graph_build_cache(
            self.base_graph,
            self.species_cells_map,
            graph_pt=self.graph_pt,
            max_bridge_genes_limit=max(4000, self.resolve_search_space_upper_bound("max_bridge_genes", fallback=4000)),
            max_intra_species_k=max(30, self.resolve_search_space_upper_bound("intra_species_k", fallback=30)),
        )
        print(f"Bridge cache directory: {self.edge_build_cache.pair_cache_dir}")

        if self.single_task in (None, "classification"):
            self.precompute_classification_splits()
        if self.single_task in (None, "zero_shot"):
            self.precompute_zero_shot_mlp_baselines()
        print("=" * 80)

    def build_task_specific_search_space(self) -> Dict[str, Any]:
        # Search-space format notes:
        # 1. Integer/float parameters are written as (low, high)
        # 2. cross_species_edges_per_node is written as (low, high, use_log), where use_log=False
        node_count = int(self.base_graph.num_nodes)
        default_space: Dict[str, Any] = {
            # Number of neighbors for intra-species MNN edge building; larger values usually make same-species subgraphs denser.
            "intra_species_k": (5, 30),
            # Top-k candidate counterpart clusters retained for cross-species cluster matching.
            "cluster_match_top_k": (1, 4),
            # Number of marker genes extracted per cluster for cross-species marker-overlap scoring.
            "cluster_marker_top_n": (30, 200),
            # Minimum combined similarity threshold for accepting cross-species cluster pairs; higher is stricter.
            "cluster_similarity_threshold": (0.05, 0.4),
            # Expression-similarity weight in cross-species cluster matching; marker weight is 1 minus this value.
            "cluster_expression_weight": (0.55, 0.95),
            # Neighbor count used to find cross-species bridge neighbors for each cell in the shared gene bridge space.
            "bridge_k": (2, 10),
            # Upper bound on retained neighbors for candidate cross-species edges; constrained to be at least bridge_k.
            "candidate_k": (5, 25),
            # Maximum number of shared genes used to build the cross-species bridge space, controlling bridge dimensionality.
            "max_bridge_genes": (500, 4000),
            # Expected cross-species edge budget per node, later modulated by divergence time.
            "cross_species_edges_per_node": (0.2, 2.0, False),
            # Maximum retained cross-species degree per node to limit hubs.
            "max_cross_degree_per_node": (2, 12),
            # Temperature coefficient for divergence time; larger values allocate relatively more edge budget to distant species.
            "divergence_tau": (20.0, 120.0),
            # Global top-k retained by PCA similarity among candidates filtered by cell type ontology distance.
            "ontology_top_k": (100, max(2000, int(node_count * 3)), True),
            # Maximum search distance on the CL graph.
            "ontology_max_distance": (1, 3),
        }
        if self.single_task == "classification" and self.wide_search:
            if GRAPH1_ROOT.name == "graph3":
                return {
                    "intra_species_k": (12, 24),
                    "cluster_match_top_k": (1, 4),
                    "cluster_marker_top_n": (20, 180),
                    "cluster_similarity_threshold": (0.30, 0.62),
                    "cluster_expression_weight": (0.48, 0.86),
                    "bridge_k": (3, 12),
                    "candidate_k": (12, 32),
                    "max_bridge_genes": (1800, 7000),
                    "cross_species_edges_per_node": (0.25, 2.80, False),
                    "max_cross_degree_per_node": (12, 20),
                    "divergence_tau": (15.0, 120.0),
                    "ontology_top_k": (0, 120, False),
                    "ontology_max_distance": {"choices": [3]},
                }
            return {
                "intra_species_k": (18, 32),
                "cluster_match_top_k": (1, 5),
                "cluster_marker_top_n": (20, 90),
                "cluster_similarity_threshold": (0.38, 0.62),
                "cluster_expression_weight": (0.45, 0.70),
                "bridge_k": (6, 12),
                "candidate_k": (8, 24),
                "max_bridge_genes": (4500, 7000),
                "cross_species_edges_per_node": (0.03, 0.70, False),
                "max_cross_degree_per_node": (3, 9),
                "divergence_tau": (110.0, 220.0),
                "ontology_top_k": (8000, max(20000, int(node_count * 4)), False),
                "ontology_max_distance": {"choices": [1]},
            }
        if self.single_task == "zero_shot":
            if self.target_search:
                # Strict zero-shot target search. Keep ontology edges enabled, but widen
                # structural graph params to cover previous high-ARI zero-shot regions.
                return {
                    "intra_species_k": (28, 30),
                    "cluster_match_top_k": (1, 1),
                    "cluster_marker_top_n": (65, 120),
                    "cluster_similarity_threshold": (0.20, 0.285),
                    "cluster_expression_weight": (0.58, 0.88),
                    "bridge_k": (4, 7),
                    "candidate_k": (20, 23),
                    "max_bridge_genes": (2650, 3550),
                    "cross_species_edges_per_node": (1.15, 1.67, False),
                    "max_cross_degree_per_node": (9, 12),
                    "divergence_tau": (52.0, 82.0),
                    "ontology_top_k": (9000, max(12500, int(node_count * 2)), False),
                    "ontology_max_distance": {"choices": [2]},
                }
            # Further narrowed based on the 2026-04-25 graph1 zero-shot 500-trial tight run:
            # - Stage3 final best: mean=0.5079, 95% CI [0.4847, 0.5311]
            # - Stable candidates concentrate around cluster_match_top_k=1 and ontology_distance=2.
            # - This round focuses more on low marker_top_n, lower expression weight, and medium-high cross-species edge density.
            return {
                "intra_species_k": (28, 29),
                "cluster_match_top_k": (1, 1),
                "cluster_marker_top_n": (84, 96),
                "cluster_similarity_threshold": (0.246, 0.258),
                "cluster_expression_weight": (0.74, 0.84),
                "bridge_k": (6, 7),
                "candidate_k": (21, 22),
                "max_bridge_genes": (2660, 2820),
                "cross_species_edges_per_node": (1.49, 1.64, False),
                "max_cross_degree_per_node": (10, 10),
                "divergence_tau": (65.0, 79.0),
                "ontology_top_k": (10600, max(12100, int(node_count * 2)), True),
                "ontology_max_distance": {"choices": [2]},
            }
        if self.single_task == "clustering":
            if self.clustering_score_mode == "ari":
                if GRAPH1_ROOT.name == "graph3":
                    return self.get_graph3_ari_search_space()

                # Focused around graph1 DOGMA clustering runs with the highest
                # repeated Leiden-grid ARI in existing logs.
                return {
                    "intra_species_k": (27, 31),
                    "cluster_match_top_k": (2, 4),
                    "cluster_marker_top_n": (45, 140),
                    "cluster_similarity_threshold": (0.20, 0.30),
                    "cluster_expression_weight": (0.62, 0.90),
                    "bridge_k": (2, 6),
                    "candidate_k": (18, 28),
                    "max_bridge_genes": (850, 2100),
                    "cross_species_edges_per_node": (1.20, 2.30, False),
                    "max_cross_degree_per_node": (4, 10),
                    "divergence_tau": (16.0, 28.0),
                    "ontology_top_k": (0, 4500, False),
                    "ontology_max_distance": {"choices": [1]},
                }

            if self.ari_ami_search:
                if GRAPH1_ROOT.name == "graph3":
                    return {
                        # Expanded around the 2026-05-06 graph3 ARI/AMI high-scoring band:
                        # k=24, top_k~=7.1k, distance=2, ARI~=0.596, AMI~=0.776.
                        "intra_species_k": (22, 28),
                        "cluster_match_top_k": (2, 4),
                        "cluster_marker_top_n": (80, 110),
                        "cluster_similarity_threshold": (0.165, 0.205),
                        "cluster_expression_weight": (0.70, 0.82),
                        "bridge_k": (3, 7),
                        "candidate_k": (14, 22),
                        "max_bridge_genes": (1400, 2000),
                        "cross_species_edges_per_node": (2.35, 2.90, False),
                        "max_cross_degree_per_node": (11, 14),
                        "divergence_tau": (28.0, 38.0),
                        "ontology_top_k": (6600, 7800, False),
                        "ontology_max_distance": {"choices": [1, 2]},
                    }

                return {
                    # Expanded around the 2026-05-06 graph1 ARI/AMI high-scoring band:
                    # k=28, top_k~=3.7k-4.2k, ARI~=0.537, AMI~=0.785.
                    "intra_species_k": (26, 30),
                    "cluster_match_top_k": (2, 4),
                    "cluster_marker_top_n": (90, 155),
                    "cluster_similarity_threshold": (0.20, 0.31),
                    "cluster_expression_weight": (0.72, 0.84),
                    "bridge_k": (4, 7),
                    "candidate_k": (16, 30),
                    "max_bridge_genes": (1000, 1750),
                    "cross_species_edges_per_node": (1.35, 1.85, False),
                    "max_cross_degree_per_node": (4, 7),
                    "divergence_tau": (16.0, 24.0),
                    "ontology_top_k": (3000, 5400, False),
                    "ontology_max_distance": {"choices": [1, 2]},
                }

            if self.target_search:
                if GRAPH1_ROOT.name == "graph3":
                    return {
                        # Target search should pursue both ARI and AMI, not only the older
                        # distance=1 pocket. Keep the current ARI-high distance=2 region.
                        "intra_species_k": (22, 29),
                        "cluster_match_top_k": (2, 4),
                        "cluster_marker_top_n": (80, 115),
                        "cluster_similarity_threshold": (0.165, 0.210),
                        "cluster_expression_weight": (0.70, 0.83),
                        "bridge_k": (3, 7),
                        "candidate_k": (14, 23),
                        "max_bridge_genes": (1400, 2050),
                        "cross_species_edges_per_node": (2.35, 2.95, False),
                        "max_cross_degree_per_node": (11, 14),
                        "divergence_tau": (28.0, 38.0),
                        "ontology_top_k": (6500, 8000, False),
                        "ontology_max_distance": {"choices": [1, 2]},
                    }

                return {
                    "intra_species_k": (26, 30),
                    "cluster_match_top_k": (2, 4),
                    "cluster_marker_top_n": (90, 160),
                    "cluster_similarity_threshold": (0.20, 0.32),
                    "cluster_expression_weight": (0.72, 0.85),
                    "bridge_k": (4, 7),
                    "candidate_k": (16, 30),
                    "max_bridge_genes": (950, 1800),
                    "cross_species_edges_per_node": (1.30, 1.90, False),
                    "max_cross_degree_per_node": (4, 8),
                    "divergence_tau": (15.0, 25.0),
                    "ontology_top_k": (2800, 5600, False),
                    "ontology_max_distance": {"choices": [1, 2]},
                }

            if self.wide_search:
                if GRAPH1_ROOT.name == "graph3":
                    return {
                        "intra_species_k": (18, 32),
                        "cluster_match_top_k": (1, 4),
                        "cluster_marker_top_n": (50, 150),
                        "cluster_similarity_threshold": (0.12, 0.26),
                        "cluster_expression_weight": (0.60, 0.82),
                        "bridge_k": (2, 10),
                        "candidate_k": (12, 28),
                        "max_bridge_genes": (700, 2200),
                        "cross_species_edges_per_node": (1.0, 2.6, False),
                        "max_cross_degree_per_node": (8, 16),
                        "divergence_tau": (18.0, 60.0),
                        "ontology_top_k": (3000, 14000, True),
                        "ontology_max_distance": {"choices": [1, 2, 3]},
                    }

                return {
                    "intra_species_k": (20, 36),
                    "cluster_match_top_k": (1, 4),
                    "cluster_marker_top_n": (25, 220),
                    "cluster_similarity_threshold": (0.18, 0.38),
                    "cluster_expression_weight": (0.65, 0.98),
                    "bridge_k": (2, 9),
                    "candidate_k": (12, 32),
                    "max_bridge_genes": (700, 2500),
                    "cross_species_edges_per_node": (0.7, 2.3, False),
                    "max_cross_degree_per_node": (3, 10),
                    "divergence_tau": (15.0, 55.0),
                    "ontology_top_k": (600, 10000, True),
                    "ontology_max_distance": {"choices": [1, 2]},
                }

            if GRAPH1_ROOT.name == "graph3":
                # 2026-04-21 graph3 clustering 1000-trial cluster-focus run:
                # top-30 trials concentrate around intra_species_k=24,
                # cluster_match_top_k=2, high cross-species edge density,
                # and ontology distance 1/2.
                return {
                    "intra_species_k": (24, 24),
                    "cluster_match_top_k": (2, 2),
                    "cluster_marker_top_n": (80, 105),
                    "cluster_similarity_threshold": (0.17, 0.205),
                    "cluster_expression_weight": (0.69, 0.735),
                    "bridge_k": (2, 7),
                    "candidate_k": (17, 20),
                    "max_bridge_genes": (1050, 1350),
                    "cross_species_edges_per_node": (1.75, 1.98, False),
                    "max_cross_degree_per_node": (11, 12),
                    "divergence_tau": (27.0, 39.0),
                    "ontology_top_k": (5600, 10500, True),
                    "ontology_max_distance": {"choices": [1, 2]},
                }

            # 2026-04-21 graph1 clustering 1000-trial cluster-focus run:
            # top-30 trials concentrate around cluster_match_top_k=2,
            # ontology distance=1, low divergence_tau, and compact bridge-gene
            # budgets near 1.0k-1.4k.
            return {
                "intra_species_k": (28, 30),
                "cluster_match_top_k": (2, 2),
                "cluster_marker_top_n": (45, 160),
                "cluster_similarity_threshold": (0.245, 0.31),
                "cluster_expression_weight": (0.78, 0.92),
                "bridge_k": (3, 6),
                "candidate_k": (19, 25),
                "max_bridge_genes": (1000, 1400),
                "cross_species_edges_per_node": (1.25, 1.72, False),
                "max_cross_degree_per_node": (5, 6),
                "divergence_tau": (20.0, 30.0),
                "ontology_top_k": (1200, 6000, True),
                "ontology_max_distance": {"choices": [1]},
            }
        return default_space

    def get_graph3_ari_profile(self) -> str:
        profile = str(self.ari_profile or "balanced").strip().lower()
        if profile not in {"tight", "balanced", "explore"}:
            profile = "balanced"
        return profile

    def get_graph3_ari_search_space(self) -> Dict[str, Any]:
        profile = self.get_graph3_ari_profile()
        if profile == "tight":
            # Narrow band around the strongest current graph3 ARI/Stage3 band.
            return {
                "intra_species_k": (24, 25),
                "cluster_match_top_k": (3, 3),
                "cluster_marker_top_n": (88, 100),
                "cluster_similarity_threshold": (0.172, 0.190),
                "cluster_expression_weight": (0.73, 0.82),
                "bridge_k": (5, 6),
                "candidate_k": (17, 20),
                "max_bridge_genes": (1450, 1750),
                "cross_species_edges_per_node": (2.45, 2.80, False),
                "max_cross_degree_per_node": (12, 13),
                "divergence_tau": (30.5, 33.5),
                "ontology_top_k": (6900, 7400, False),
                "ontology_max_distance": {"choices": [2]},
            }

        if profile == "balanced":
            # Slightly broader band that keeps the known ARI peak and lets TPE
            # move between the current best Stage1 and Stage3 neighborhoods.
            return {
                "intra_species_k": (23, 26),
                "cluster_match_top_k": (2, 4),
                "cluster_marker_top_n": (80, 110),
                "cluster_similarity_threshold": (0.165, 0.200),
                "cluster_expression_weight": (0.70, 0.84),
                "bridge_k": (4, 7),
                "candidate_k": (15, 22),
                "max_bridge_genes": (1300, 2000),
                "cross_species_edges_per_node": (2.20, 2.95, False),
                "max_cross_degree_per_node": (11, 14),
                "divergence_tau": (28.0, 38.0),
                "ontology_top_k": (6500, 7800, False),
                "ontology_max_distance": {"choices": [1, 2]},
            }

        # explore
        return {
            # Wider search to probe whether a nearby but not identical region can
            # beat the current graph3 ARI peak.
            "intra_species_k": (22, 28),
            "cluster_match_top_k": (2, 4),
            "cluster_marker_top_n": (70, 120),
            "cluster_similarity_threshold": (0.155, 0.210),
            "cluster_expression_weight": (0.68, 0.86),
            "bridge_k": (3, 8),
            "candidate_k": (13, 23),
            "max_bridge_genes": (1100, 2400),
            "cross_species_edges_per_node": (1.90, 3.00, False),
            "max_cross_degree_per_node": (10, 14),
            "divergence_tau": (26.0, 40.0),
            "ontology_top_k": (5800, 9000, False),
            "ontology_max_distance": {"choices": [1, 2, 3]},
        }

    def describe_search_space(self) -> Dict[str, Any]:
        readable: Dict[str, Any] = {}
        for key, value in self.search_space.items():
            if isinstance(value, dict) and "choices" in value:
                readable[key] = value["choices"]
            else:
                readable[key] = value
        return readable

    def resolve_search_space_upper_bound(self, key: str, fallback: int) -> int:
        spec = self.search_space.get(key)
        if spec is None:
            return int(fallback)
        if isinstance(spec, dict) and "choices" in spec:
            return int(max(spec["choices"]))
        if isinstance(spec, tuple) and len(spec) >= 2:
            return int(spec[1])
        return int(fallback)

    def get_classification_epochs(self) -> int:
        return self.classification_epochs if self.classification_epochs is not None else (60 if self.quick_eval else 100)

    def get_zero_shot_epochs(self) -> int:
        return self.zero_shot_epochs if self.zero_shot_epochs is not None else (60 if self.quick_eval else 100)

    def get_classification_hidden_dim(self) -> int:
        return 32 if self.quick_eval else 128

    def clone_graph(self, graph_data: Data) -> Data:
        clone = Data(
            x=graph_data.x.clone(),
            edge_index=graph_data.edge_index.clone() if graph_data.edge_index is not None else torch.empty((2, 0), dtype=torch.long),
            num_nodes=graph_data.num_nodes,
        )
        if hasattr(graph_data, "edge_type"):
            clone.edge_type = graph_data.edge_type.clone()
        if hasattr(graph_data, "edge_species_pair_id"):
            clone.edge_species_pair_id = graph_data.edge_species_pair_id.clone()
        if hasattr(graph_data, "edge_build_params"):
            clone.edge_build_params = dict(graph_data.edge_build_params)
        if hasattr(graph_data, "edge_build_stats"):
            clone.edge_build_stats = dict(graph_data.edge_build_stats)
        if hasattr(graph_data, "obs"):
            clone.obs = graph_data.obs
        return clone

    def score_clustering_results(self, clustering_results: Dict[str, float]) -> Tuple[float, Dict[str, float]]:
        ari = float(clustering_results["ari"])
        ami = float(clustering_results["ami"])
        if self.clustering_score_mode == "ari":
            details = {
                "ari": ari,
                "ami": ami,
                "ari_plus_ami": ari + ami,
                "score_mode": 3.0,
            }
            return ari, details

        if self.clustering_score_mode == "ari_ami":
            ari_ami = ari + ami
            details = {
                "ari": ari,
                "ami": ami,
                "ari_plus_ami": ari_ami,
                "score_mode": 2.0,
            }
            return 100.0 * ari_ami, details

        if self.clustering_score_mode == "target":
            weighted_sum = self.clustering_ari_weight * ari + self.clustering_ami_weight * ami
            target_penalty = 0.0
            target_bonus = 0.0
            stretch_penalty = 0.0

            for metric, target in ((ari, self.target_ari), (ami, self.target_ami)):
                if target is None:
                    continue
                delta = metric - float(target)
                if delta < 0:
                    target_penalty += self.target_penalty_weight * (-delta)
                else:
                    target_bonus += self.target_bonus_weight * delta

            for metric, stretch in ((ari, self.stretch_ari), (ami, self.stretch_ami)):
                if stretch is None:
                    continue
                stretch_penalty += self.stretch_penalty_weight * max(0.0, float(stretch) - metric)

            final_score = 100.0 * weighted_sum - target_penalty + target_bonus - stretch_penalty
            details = {
                "ari": ari,
                "ami": ami,
                "ari_plus_ami": ari + ami,
                "weighted_ari_ami": weighted_sum,
                "target_penalty": target_penalty,
                "target_bonus": target_bonus,
                "stretch_penalty": stretch_penalty,
                "score_mode": 1.0,
            }
            return final_score, details

        current_sum = ari + ami
        baseline_sum = self.kmeans_baseline["ari"] + self.kmeans_baseline["ami"]
        improvement = ((current_sum - baseline_sum) / baseline_sum * 100.0) if baseline_sum > 0 else current_sum * 100.0
        details = {
            "ari": ari,
            "ami": ami,
            "ari_plus_ami": current_sum,
            "kmeans_baseline_sum": baseline_sum,
            "score_mode": 0.0,
        }
        return improvement, details

    def score_zero_shot_metrics(self, metrics: Dict[str, float]) -> Tuple[float, Dict[str, float]]:
        ari = float(metrics.get("ari", 0.0))
        ami = float(metrics.get("ami", 0.0))
        nmi = float(metrics.get("nmi", 0.0))

        if self.zero_shot_score_mode == "ari_ami":
            score = 0.5 * (ari + ami)
            return score, {
                "ari": ari,
                "ami": ami,
                "nmi": nmi,
                "ari_plus_ami": ari + ami,
                "score_mode": 1.0,
            }

        if self.zero_shot_score_mode == "target":
            weighted_sum = self.clustering_ari_weight * ari + self.clustering_ami_weight * ami
            target_penalty = 0.0
            target_bonus = 0.0
            stretch_penalty = 0.0

            target_ari_met = self.target_ari is None or ari > float(self.target_ari)
            target_ami_met = self.target_ami is None or ami > float(self.target_ami)
            target_met = target_ari_met and target_ami_met

            target_margins: List[float] = []
            for metric, target in ((ari, self.target_ari), (ami, self.target_ami)):
                if target is None:
                    continue
                margin = metric - float(target)
                target_margins.append(margin)
                if margin < 0:
                    target_penalty += self.target_penalty_weight * (-margin)

            if target_met:
                target_bonus = self.target_bonus_weight * sum(max(0.0, margin) for margin in target_margins)

            for metric, stretch in ((ari, self.stretch_ari), (ami, self.stretch_ami)):
                if stretch is None:
                    continue
                stretch_penalty += self.stretch_penalty_weight * max(0.0, float(stretch) - metric)

            final_score = weighted_sum - target_penalty + target_bonus - stretch_penalty
            return final_score, {
                "ari": ari,
                "ami": ami,
                "nmi": nmi,
                "ari_plus_ami": ari + ami,
                "weighted_ari_ami": weighted_sum,
                "target_penalty": target_penalty,
                "target_bonus": target_bonus,
                "stretch_penalty": stretch_penalty,
                "target_ari_met": target_ari_met,
                "target_ami_met": target_ami_met,
                "target_met": target_met,
                "score_mode": 2.0,
            }

        return ari, {
            "ari": ari,
            "ami": ami,
            "nmi": nmi,
            "ari_plus_ami": ari + ami,
            "score_mode": 0.0,
        }

    def make_edge_args(self, params: Dict[str, Any]) -> SimpleNamespace:
        cluster_expression_weight = float(params["cluster_expression_weight"])
        cluster_marker_weight = float(max(0.0, 1.0 - cluster_expression_weight))
        bridge_k = int(params["bridge_k"])
        candidate_k = max(int(params["candidate_k"]), bridge_k)
        return SimpleNamespace(
            graph_pt=self.graph_pt,
            input_dir=self.input_dir,
            ontology_owl_path=self.ontology_owl_path,
            output_dir=self.output_dir,
            intra_species_k=int(params["intra_species_k"]),
            cluster_min_cells=10,
            cluster_match_top_k=int(params["cluster_match_top_k"]),
            cluster_marker_top_n=int(params["cluster_marker_top_n"]),
            cluster_similarity_threshold=float(params["cluster_similarity_threshold"]),
            cluster_expression_weight=cluster_expression_weight,
            cluster_marker_weight=cluster_marker_weight,
            bridge_k=bridge_k,
            candidate_k=candidate_k,
            max_bridge_genes=int(params["max_bridge_genes"]),
            min_shared_genes=1000,
            cross_species_total_edges=None,
            cross_species_edges_per_node=float(params["cross_species_edges_per_node"]),
            max_cross_degree_per_node=int(params["max_cross_degree_per_node"]),
            divergence_tau=float(params["divergence_tau"]),
            ontology_top_k=(int(params["ontology_top_k"]) if params.get("ontology_top_k") is not None else None),
            ontology_sample_ratio=(
                float(params["ontology_sample_ratio"]) if params.get("ontology_sample_ratio") is not None else None
            ),
            ontology_min_distance=1,
            ontology_max_distance=int(params["ontology_max_distance"]) if params.get("ontology_max_distance") is not None else 3,
            max_ontology_degree_per_node=None,
            divergence_times_json=None,
            random_state=self.random_state,
            overwrite=True,
        )

    def build_edges_with_params(self, params: Dict[str, Any]) -> Tuple[Data, Dict[str, Any]]:
        edge_args = self.make_edge_args(params)
        edge_bundle = build_edge_bundle(
            graph_data=self.base_graph,
            species_cells_map=self.species_cells_map,
            args=edge_args,
            divergence_lookup=self.divergence_lookup,
            ontology_graph=(
                self.ontology_graph
                if edge_args.ontology_top_k is not None or edge_args.ontology_sample_ratio is not None
                else None
            ),
            build_cache=self.edge_build_cache,
        )
        temp_graph = self.create_temp_graph(edge_bundle)
        temp_graph.edge_build_params = edge_args.__dict__
        temp_graph.edge_build_stats = edge_bundle["edge_stats"]
        return temp_graph, edge_bundle["edge_stats"]

    def create_temp_graph(self, edge_bundle: Dict[str, Any]) -> Data:
        temp_graph = Data(
            x=self.base_graph_data.x.clone(),
            edge_index=edge_bundle["edge_index"].clone(),
            num_nodes=self.base_graph_data.num_nodes,
        )
        temp_graph.edge_type = edge_bundle["edge_type"].clone()
        temp_graph.edge_species_pair_id = edge_bundle["edge_species_pair_id"].clone()
        temp_graph.edge_type_mapping = {value: key for key, value in EDGE_TYPE_TO_ID.items()}
        temp_graph.obs = self.base_graph.obs
        return temp_graph

    def precompute_classification_splits(self) -> None:
        if self.cell_classifier is None:
            return
        print("\nPrecomputing classification labels and train/val/test splits without running the MLP baseline...")

        for task_name in self.task_types.keys():
            try:
                labels, label_encoder = self.cell_classifier.prepare_labels(task_name)
                num_classes = len(label_encoder.classes_)
                if self.fixed_protocol is not None:
                    train_idx = self.fixed_protocol.train_indices.copy()
                    val_idx = self.fixed_protocol.validation_indices.copy()
                    test_idx = self.fixed_protocol.test_indices.copy()
                else:
                    train_idx, val_idx, test_idx = self.cell_classifier.create_train_test_split(
                        labels.numpy(),
                        test_size=self.classification_test_size,
                        val_size=self.classification_val_size,
                    )

                self.classification_cache[task_name] = {
                    "labels": labels,
                    "label_encoder": label_encoder,
                    "train_idx": train_idx,
                    "val_idx": val_idx,
                    "test_idx": test_idx,
                    "num_classes": num_classes,
                }
                print(f"  {task_name}: classes={num_classes}, train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
            except Exception as exc:
                print(f"  {task_name}: precomputation failed: {exc}")
                self.classification_cache[task_name] = {
                    "labels": None,
                    "label_encoder": None,
                    "train_idx": None,
                    "val_idx": None,
                    "test_idx": None,
                    "num_classes": 0,
                }
            finally:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

    def precompute_zero_shot_mlp_baselines(self) -> None:
        if self.zero_shot_predictor is None:
            return
        print("\nPrecomputing zero-shot MLP baseline once...")
        epochs = self.get_zero_shot_epochs()

        for offset, task_type in enumerate(["cell_type"]):
            try:
                set_global_seed(self.random_state + 500 + offset)
                if self.fixed_protocol is not None:
                    ontology_labels = self.cell_metadata["cell_type_ontology_term_id"]
                    split_info = self.fixed_protocol.make_zero_shot_split(
                        ontology_labels,
                        evaluation_split=self.zero_shot_selection_split,
                    )
                else:
                    split_info = self.zero_shot_predictor.create_zero_shot_split(
                        task_type=task_type,
                        seen_ratio=self.zero_shot_seen_ratio,
                    )
                mlp_acc = 0.0
                valid = (
                    len(split_info["seen_indices"]) > 0
                    and len(split_info["unseen_indices"]) > 0
                    and len(split_info["seen_classes"]) >= 3
                    and len(split_info["unseen_classes"]) >= 2
                )
                if valid:
                    base_graph = Data(
                        x=self.base_graph_data.x.clone(),
                        edge_index=torch.empty((2, 0), dtype=torch.long),
                        num_nodes=self.base_graph_data.num_nodes,
                    )
                    set_global_seed(self.random_state + 700 + offset)
                    mlp_metrics = self.zero_shot_predictor.train_and_evaluate_metrics(
                        base_graph,
                        split_info,
                        "MLP",
                        epochs=epochs,
                    )
                    mlp_acc = float(mlp_metrics.get("ari", 0.0))
                else:
                    mlp_metrics = {"ari": 0.0, "ami": 0.0, "nmi": 0.0}
                self.zero_shot_cache[task_type] = {
                    "split_info": split_info,
                    "mlp_acc": mlp_acc,
                    "mlp_metrics": mlp_metrics,
                    "valid": valid,
                }
                print(
                    f"  {task_type}: MLP ARI={mlp_acc:.4f}, "
                    f"AMI={float(mlp_metrics.get('ami', 0.0)):.4f}, "
                    f"NMI={float(mlp_metrics.get('nmi', 0.0)):.4f}"
                )
            except Exception as exc:
                print(f"  {task_type}: precomputation failed: {exc}")
                self.zero_shot_cache[task_type] = {"split_info": None, "mlp_acc": 0.0, "valid": False}
            finally:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

    def evaluate_multi_task_classification_performance(self, graph_data: Data) -> Dict[str, Dict[str, float]]:
        if self.single_task == "clustering":
            print("Single task mode is 'clustering' - skip classification evaluation completely.")
            return {}
        if self.cell_classifier is None:
            return {}

        results: Dict[str, Dict[str, float]] = {}
        if graph_data.edge_index is None:
            graph_data.edge_index = torch.empty((2, 0), dtype=torch.long)
        shared_fixed_ontology_edges = None
        if self.fixed_protocol is not None:
            shared_fixed_ontology_edges = build_split_safe_ontology_edge_index(
                graph_data,
                self.fixed_protocol.ontology_reference_indices,
                self.ontology_graph,
            )

        for task_name in self.task_types.keys():
            print(f"\n--- Evaluating {task_name} classification ---")
            task_results: Dict[str, float] = {}
            try:
                cache = self.classification_cache.get(task_name)
                if cache is None:
                    results[task_name] = {"GCN": 0.0, "GAT": 0.0}
                    continue
                labels = cache["labels"]
                label_encoder = cache["label_encoder"]
                num_classes = int(cache["num_classes"])
                if num_classes < 2:
                    task_results = {"GCN": 0.0, "GAT": 0.0}
                    results[task_name] = task_results
                    continue

                train_idx = cache["train_idx"]
                val_idx = cache["val_idx"]
                test_idx = cache["test_idx"]
                epochs = self.get_classification_epochs()
                hidden_dim = self.get_classification_hidden_dim()
                task_results = {"GCN": 0.0, "GAT": 0.0}
                if shared_fixed_ontology_edges is not None:
                    split_safe_edge_index, ontology_guard_stats = shared_fixed_ontology_edges
                else:
                    split_safe_edge_index, ontology_guard_stats = build_split_safe_ontology_edge_index(
                        graph_data,
                        train_idx,
                        self.ontology_graph,
                    )
                print(
                    "  split-safe ontology edges: "
                    f"removed_directed={ontology_guard_stats['removed_directed_edges']}, "
                    f"rebuilt_undirected={ontology_guard_stats['ontology_undirected_edges']}, "
                    f"final_directed_edges={split_safe_edge_index.shape[1]}"
                )

                if split_safe_edge_index.size(1) == 0:
                    results[task_name] = task_results
                else:
                    task_offset = list(self.task_types.keys()).index(task_name) * 10
                    for model_idx, model_type in enumerate(["GCN", "GAT"], start=1):
                        set_global_seed(self.current_eval_seed + task_offset + model_idx)
                        model = self.cell_classifier.get_model(
                            "biological",
                            model_type,
                            input_dim=graph_data.x.shape[1],
                            output_dim=num_classes,
                            hidden_dim=hidden_dim,
                        )
                        eval_graph = self.clone_graph(graph_data)
                        eval_graph.edge_index = split_safe_edge_index.clone()
                        trained_model, _, _ = self.cell_classifier.train_model(
                            eval_graph,
                            labels,
                            train_idx,
                            val_idx,
                            model,
                            epochs=epochs,
                            lr=0.01,
                            verbose=False,
                        )
                        evaluation_idx = (
                            val_idx if self.classification_selection_split == "validation" else test_idx
                        )
                        test_acc, _, _, _ = self.cell_classifier.evaluate_model(
                            trained_model, eval_graph, labels, evaluation_idx, label_encoder
                        )
                        task_results[model_type] = test_acc
                    results[task_name] = task_results
                print(f"  {task_results}")
            except Exception as exc:
                print(f"Evaluating {task_name} classification failed: {exc}")
                results[task_name] = {"GCN": 0.0, "GAT": 0.0}
        return results

    def evaluate_multi_task_zero_shot_performance(self, graph_data: Data) -> Dict[str, Dict[str, float]]:
        if self.single_task == "clustering":
            print("Single task mode is 'clustering' - skip zero-shot evaluation completely.")
            return {}
        if self.zero_shot_predictor is None:
            return {}

        set_global_seed(self.current_eval_seed)

        print("\n=== Evaluating zero-shot performance ===")
        task_types = ["cell_type"]
        results: Dict[str, Dict[str, float]] = {}

        for task_type in task_types:
            print(f"\n--- Evaluating {task_type} zero-shot ---")
            try:
                cache = self.zero_shot_cache.get(task_type)
                if cache is None or not cache.get("valid", False):
                    mlp_metrics = (
                        cache.get("mlp_metrics", {"ari": float(cache["mlp_acc"]), "ami": 0.0, "nmi": 0.0})
                        if cache
                        else {"ari": 0.0, "ami": 0.0, "nmi": 0.0}
                    )
                    results[task_type] = {
                        "MLP": float(mlp_metrics.get("ari", 0.0)),
                        "GCN": 0.0,
                        "GAT": 0.0,
                        "MLP_metrics": mlp_metrics,
                        "GCN_metrics": {"ari": 0.0, "ami": 0.0, "nmi": 0.0},
                        "GAT_metrics": {"ari": 0.0, "ami": 0.0, "nmi": 0.0},
                    }
                    continue
                split_info = cache["split_info"]

                if graph_data.edge_index is None:
                    graph_data.edge_index = torch.empty((2, 0), dtype=torch.long)

                epochs = self.get_zero_shot_epochs()
                task_results = {
                    "MLP": float(cache["mlp_acc"]),
                    "GCN": 0.0,
                    "GAT": 0.0,
                    "MLP_metrics": cache.get("mlp_metrics", {"ari": float(cache["mlp_acc"]), "ami": 0.0, "nmi": 0.0}),
                    "GCN_metrics": {"ari": 0.0, "ami": 0.0, "nmi": 0.0},
                    "GAT_metrics": {"ari": 0.0, "ami": 0.0, "nmi": 0.0},
                }
                ontology_reference_idx = (
                    self.fixed_protocol.ontology_reference_indices
                    if self.fixed_protocol is not None
                    else split_info["seen_indices"]
                )
                split_safe_edge_index, ontology_guard_stats = build_split_safe_ontology_edge_index(
                    graph_data,
                    ontology_reference_idx,
                    self.ontology_graph,
                )
                print(
                    "  split-safe zero-shot ontology edges: "
                    f"reference_nodes={len(ontology_reference_idx)}, "
                    f"removed_directed={ontology_guard_stats['removed_directed_edges']}, "
                    f"rebuilt_undirected={ontology_guard_stats['ontology_undirected_edges']}, "
                    f"final_directed_edges={split_safe_edge_index.shape[1]}"
                )
                if split_safe_edge_index.size(1) > 0:
                    eval_graph = self.clone_graph(graph_data)
                    eval_graph.edge_index = split_safe_edge_index.clone()
                    set_global_seed(self.current_eval_seed + 1000)
                    gcn_metrics = self.zero_shot_predictor.train_and_evaluate_metrics(
                        eval_graph, split_info, "GCN", epochs=epochs, verbose=False
                    )
                    task_results["GCN_metrics"] = gcn_metrics
                    task_results["GCN"] = float(gcn_metrics.get("ari", 0.0))
                    set_global_seed(self.current_eval_seed + 1001)
                    gat_metrics = self.zero_shot_predictor.train_and_evaluate_metrics(
                        eval_graph, split_info, "GAT", epochs=epochs, verbose=False
                    )
                    task_results["GAT_metrics"] = gat_metrics
                    task_results["GAT"] = float(gat_metrics.get("ari", 0.0))
                results[task_type] = task_results
                print(f"  {task_results}")
            except Exception as exc:
                print(f"Evaluating {task_type} zero-shot failed: {exc}")
                mlp_acc = float(self.zero_shot_cache.get(task_type, {}).get("mlp_acc", 0.0))
                mlp_metrics = self.zero_shot_cache.get(task_type, {}).get(
                    "mlp_metrics",
                    {"ari": mlp_acc, "ami": 0.0, "nmi": 0.0},
                )
                results[task_type] = {
                    "MLP": mlp_acc,
                    "GCN": 0.0,
                    "GAT": 0.0,
                    "MLP_metrics": mlp_metrics,
                    "GCN_metrics": {"ari": 0.0, "ami": 0.0, "nmi": 0.0},
                    "GAT_metrics": {"ari": 0.0, "ami": 0.0, "nmi": 0.0},
                }

        return results

    def _run_leiden_clustering(
        self,
        graph_ig: ig.Graph,
        true_labels_encoded: np.ndarray,
        evaluation_indices: np.ndarray,
    ) -> Tuple[float, float]:
        if graph_ig.ecount() == 0:
            return 0.0, 0.0

        resolution_candidates = (
            [float(self.fixed_leiden_resolution)]
            if self.fixed_leiden_resolution is not None
            else [0.6, 0.8, 1.0, 1.2, 1.5, 1.8]
        )
        best_ari = -1.0
        best_ami = -1.0
        best_resolution = None

        for resolution in resolution_candidates:
            try:
                partition = leidenalg.find_partition(
                    graph_ig,
                    leidenalg.RBConfigurationVertexPartition,
                    resolution_parameter=resolution,
                    seed=self.current_eval_seed,
                )
                labels = np.asarray(partition.membership)[evaluation_indices]
                n_clusters = len(np.unique(labels))
                if n_clusters == 1:
                    continue
                ari = adjusted_rand_score(true_labels_encoded[evaluation_indices], labels)
                ami = adjusted_mutual_info_score(true_labels_encoded[evaluation_indices], labels)
                if best_ari < 0 or (ari + ami) > (best_ari + best_ami):
                    best_ari = ari
                    best_ami = ami
                    best_resolution = resolution
            except Exception:
                continue

        if best_resolution is not None:
            if self.fixed_leiden_resolution is not None:
                print(f"Leiden resolution fixed at {best_resolution} (ARI={best_ari:.4f}, AMI={best_ami:.4f})")
            else:
                print(f"Best Leiden resolution: {best_resolution} (ARI={best_ari:.4f}, AMI={best_ami:.4f})")

        return max(best_ari, 0.0), max(best_ami, 0.0)

    def evaluate_clustering_performance(self, graph_data: Data) -> Dict[str, float]:
        print("\n=== Evaluating clustering performance (Leiden only) ===")
        try:
            true_labels = self.cell_metadata["cell_type_ontology_term_id"]
            label_encoder = LabelEncoder()
            true_labels_encoded = label_encoder.fit_transform(true_labels)

            evaluation_indices = (
                self.fixed_protocol.indices_for_split(self.clustering_selection_split)
                if self.fixed_protocol is not None
                else np.arange(int(graph_data.num_nodes), dtype=np.int64)
            )
            edge_index_tensor = graph_data.edge_index
            if self.fixed_protocol is not None:
                cache_key = json.dumps(
                    getattr(graph_data, "edge_build_params", {}) or {},
                    sort_keys=True,
                    default=str,
                )
                if cache_key != self._last_fixed_clustering_key:
                    edge_index_tensor, guard = build_split_safe_ontology_edge_index(
                        graph_data,
                        self.fixed_protocol.ontology_reference_indices,
                        self.ontology_graph,
                    )
                    self._last_fixed_clustering_key = cache_key
                    self._last_fixed_clustering_edges = edge_index_tensor
                    print(
                        "  split-safe clustering ontology edges: "
                        f"reference_nodes={len(self.fixed_protocol.ontology_reference_indices)}, "
                        f"removed_directed={guard['removed_directed_edges']}, "
                        f"rebuilt_undirected={guard['ontology_undirected_edges']}, "
                        f"selection_split={self.clustering_selection_split}"
                    )
                else:
                    edge_index_tensor = self._last_fixed_clustering_edges

            graph_ig = ig.Graph()
            graph_ig.add_vertices(int(graph_data.num_nodes))
            if edge_index_tensor is None or edge_index_tensor.size(1) == 0:
                return {
                    "ari": 0.0,
                    "ami": 0.0,
                    "best_algorithm": "leiden",
                    "leiden_ari": 0.0,
                    "leiden_ami": 0.0,
                }

            edge_index = edge_index_tensor.cpu().numpy()
            edges = [(int(edge_index[0, i]), int(edge_index[1, i])) for i in range(edge_index.shape[1])]
            graph_ig.add_edges(edges)
            leiden_ari, leiden_ami = self._run_leiden_clustering(
                graph_ig,
                true_labels_encoded,
                evaluation_indices,
            )
            return {
                "ari": leiden_ari,
                "ami": leiden_ami,
                "best_algorithm": "leiden",
                "leiden_ari": leiden_ari,
                "leiden_ami": leiden_ami,
                "evaluation_nodes": int(len(evaluation_indices)),
                "evaluation_split": self.clustering_selection_split,
            }
        except Exception as exc:
            print(f"Clustering evaluation failed: {exc}")
            return {
                "ari": 0.0,
                "ami": 0.0,
                "best_algorithm": "leiden",
                "leiden_ari": 0.0,
                "leiden_ami": 0.0,
            }

    def _compute_kmeans_baseline(self) -> Dict[str, float]:
        labels = self.cell_metadata["cell_type_ontology_term_id"]
        label_encoder = LabelEncoder()
        true_labels_encoded = label_encoder.fit_transform(labels)
        n_clusters = len(np.unique(true_labels_encoded))
        features = self.base_graph.x.numpy()
        kmeans = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=10)
        kmeans_labels = kmeans.fit_predict(features)
        ari = adjusted_rand_score(true_labels_encoded, kmeans_labels)
        ami = adjusted_mutual_info_score(true_labels_encoded, kmeans_labels)
        print(f"K-means baseline - ARI: {ari:.4f}, AMI: {ami:.4f}")
        return {"ari": ari, "ami": ami, "n_clusters": n_clusters}

    def evaluate_graph_quality_multi_task(self, graph_data: Data, edge_stats: Dict[str, Any]) -> Dict[str, Any]:
        try:
            if self.single_task == "clustering":
                clustering_results = self.evaluate_clustering_performance(graph_data)
                clustering_score, clustering_details = self.score_clustering_results(clustering_results)
                return {
                    "final_score": clustering_score,
                    "decomposed_scores": {
                        "classification_weighted": 0.0,
                        "zero_shot_weighted": 0.0,
                        "clustering_weighted": clustering_score,
                        "classification_avg": 0.0,
                        "zero_shot_avg": 0.0,
                        "clustering_avg": clustering_score,
                        **clustering_details,
                    },
                    "task_counts": {
                        "classification_count": 0,
                        "zero_shot_count": 0,
                        "clustering_count": 1,
                    },
                    "weights": {
                        "classification": 0.0,
                        "zero_shot": 0.0,
                        "clustering": 1.0,
                    },
                }

            classification_results = None
            zero_shot_results = None
            clustering_results = None

            if self.single_task in (None, "classification"):
                classification_results = self.evaluate_multi_task_classification_performance(graph_data)
            if self.single_task in (None, "zero_shot"):
                zero_shot_results = self.evaluate_multi_task_zero_shot_performance(graph_data)
            if self.single_task is None:
                clustering_results = self.evaluate_clustering_performance(graph_data)

            if self.single_task == "classification":
                weight_classification, weight_zero_shot, weight_clustering = 1.0, 0.0, 0.0
            elif self.single_task == "zero_shot":
                weight_classification, weight_zero_shot, weight_clustering = 0.0, 1.0, 0.0
            else:
                weight_classification, weight_zero_shot, weight_clustering = 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0

            classification_total = 0.0
            zero_shot_total = 0.0
            clustering_total = 0.0
            classification_count = 0
            zero_shot_count = 0
            clustering_count = 0
            classification_best_by_task: Dict[str, float] = {}
            zero_shot_best_by_task: Dict[str, Dict[str, float]] = {}

            has_edges = graph_data.edge_index is not None and graph_data.edge_index.size(1) > 0
            if classification_results is not None:
                for task_name in self.task_types.keys():
                    task_results = classification_results.get(task_name, {})
                    best_graph_score = max(
                        float(task_results.get("GCN", 0.0)),
                        float(task_results.get("GAT", 0.0)),
                    )
                    classification_best_by_task[task_name] = best_graph_score
                    classification_total += best_graph_score
                    classification_count += 1

            if has_edges and zero_shot_results is not None:
                for task_name, task_results in zero_shot_results.items():
                    candidates: List[Tuple[str, float, Dict[str, float], Dict[str, float]]] = []
                    for model_name in ["GCN", "GAT"]:
                        metrics = task_results.get(
                            f"{model_name}_metrics",
                            {"ari": float(task_results.get(model_name, 0.0)), "ami": 0.0, "nmi": 0.0},
                        )
                        score, score_details = self.score_zero_shot_metrics(metrics)
                        candidates.append((model_name, float(score), metrics, score_details))
                    best_model, best_graph_score, best_metrics, best_score_details = max(
                        candidates,
                        key=lambda item: item[1],
                    )
                    zero_shot_total += best_graph_score
                    zero_shot_count += 1
                    zero_shot_best_by_task[task_name] = {
                        "best_model": best_model,
                        "score": best_graph_score,
                        **{f"best_{key}": float(value) for key, value in best_metrics.items() if isinstance(value, (int, float))},
                        **{f"score_{key}": float(value) for key, value in best_score_details.items() if isinstance(value, (int, float, bool))},
                    }

            if clustering_results is not None:
                current_sum = clustering_results["ari"] + clustering_results["ami"]
                baseline_sum = self.kmeans_baseline["ari"] + self.kmeans_baseline["ami"]
                improvement = ((current_sum - baseline_sum) / baseline_sum * 100.0) if baseline_sum > 0 else current_sum * 100.0
                clustering_total += improvement
                clustering_count += 1

            avg_classification = classification_total / classification_count if classification_count > 0 else 0.0
            avg_zero_shot = zero_shot_total / zero_shot_count if zero_shot_count > 0 else 0.0
            avg_clustering = clustering_total / clustering_count if clustering_count > 0 else 0.0

            cell_type_best = float(classification_best_by_task.get("cell_type", 0.0))
            classification_objective_score = avg_classification

            weighted_classification = weight_classification * classification_objective_score
            weighted_zero_shot = weight_zero_shot * avg_zero_shot
            weighted_clustering = weight_clustering * avg_clustering
            final_score = weighted_classification + weighted_zero_shot + weighted_clustering

            classification_average_threshold_component = 0.0
            classification_average_threshold_margin = 0.0
            classification_average_threshold_met = False
            if (
                self.single_task == "classification"
                and self.classification_objective_mode == "constraint"
                and self.classification_average_threshold is not None
            ):
                classification_average_threshold_margin = (
                    avg_classification - float(self.classification_average_threshold)
                )
                classification_average_threshold_met = classification_average_threshold_margin > 0.0
                classification_average_threshold_component = (
                    float(self.classification_average_threshold_weight)
                    * min(0.0, classification_average_threshold_margin)
                )
                final_score += classification_average_threshold_component

            cell_type_threshold_component = 0.0
            cell_type_threshold_margin = 0.0
            cell_type_threshold_met = False
            if self.cell_type_threshold is not None:
                cell_type_threshold_margin = cell_type_best - float(self.cell_type_threshold)
                cell_type_threshold_met = cell_type_threshold_margin > 0.0
                cell_type_threshold_component = float(self.cell_type_threshold_weight) * cell_type_threshold_margin
                final_score += cell_type_threshold_component

            return {
                "final_score": final_score,
                "decomposed_scores": {
                    "classification_weighted": weighted_classification,
                    "zero_shot_weighted": weighted_zero_shot,
                    "clustering_weighted": weighted_clustering,
                    "classification_objective_mode": self.classification_objective_mode,
                    "classification_objective_score": classification_objective_score,
                    "classification_avg": avg_classification,
                    "classification_average_threshold": (
                        float(self.classification_average_threshold)
                        if self.classification_average_threshold is not None
                        else None
                    ),
                    "classification_average_threshold_margin": classification_average_threshold_margin,
                    "classification_average_threshold_component": classification_average_threshold_component,
                    "classification_average_threshold_met": classification_average_threshold_met,
                    "zero_shot_avg": avg_zero_shot,
                    "zero_shot_best_by_task": zero_shot_best_by_task,
                    "clustering_avg": avg_clustering,
                    "cell_type_best": cell_type_best,
                    "cell_type_threshold": (
                        float(self.cell_type_threshold) if self.cell_type_threshold is not None else None
                    ),
                    "cell_type_threshold_margin": cell_type_threshold_margin,
                    "cell_type_threshold_component": cell_type_threshold_component,
                    "cell_type_threshold_met": cell_type_threshold_met,
                },
                "task_counts": {
                    "classification_count": classification_count,
                    "zero_shot_count": zero_shot_count,
                    "clustering_count": clustering_count,
                },
                "weights": {
                    "classification": weight_classification,
                    "zero_shot": weight_zero_shot,
                    "clustering": weight_clustering,
                },
            }
        except Exception as exc:
            print(f"Graph-quality evaluation failed: {exc}")
            return {
                "final_score": 0.0,
                "decomposed_scores": {
                    "classification_weighted": 0.0,
                    "zero_shot_weighted": 0.0,
                    "clustering_weighted": 0.0,
                    "classification_avg": 0.0,
                    "zero_shot_avg": 0.0,
                    "clustering_avg": 0.0,
                },
                "task_counts": {
                    "classification_count": 0,
                    "zero_shot_count": 0,
                    "clustering_count": 0,
                },
                "weights": {
                    "classification": 0.0,
                    "zero_shot": 0.0,
                    "clustering": 0.0,
                },
            }

    def sample_params(self, trial: optuna.trial.Trial) -> Dict[str, Any]:
        per_node_low, per_node_high, per_node_log = self.search_space["cross_species_edges_per_node"]
        if per_node_log:
            cross_species_edges_per_node = trial.suggest_float(
                "cross_species_edges_per_node", per_node_low, per_node_high, log=True
            )
        else:
            cross_species_edges_per_node = trial.suggest_float(
                "cross_species_edges_per_node", per_node_low, per_node_high
            )

        ontology_top_k_low, ontology_top_k_high, ontology_top_k_log = self.search_space["ontology_top_k"]
        if ontology_top_k_log:
            ontology_top_k = trial.suggest_int("ontology_top_k", ontology_top_k_low, ontology_top_k_high, log=True)
        else:
            ontology_top_k = trial.suggest_int("ontology_top_k", ontology_top_k_low, ontology_top_k_high)

        ontology_distance_spec = self.search_space["ontology_max_distance"]
        if isinstance(ontology_distance_spec, dict) and "choices" in ontology_distance_spec:
            ontology_max_distance = trial.suggest_categorical("ontology_max_distance", ontology_distance_spec["choices"])
        else:
            ontology_max_distance = trial.suggest_int("ontology_max_distance", *ontology_distance_spec)

        params = {
            "intra_species_k": trial.suggest_int("intra_species_k", *self.search_space["intra_species_k"]),
            "cluster_match_top_k": trial.suggest_int("cluster_match_top_k", *self.search_space["cluster_match_top_k"]),
            "cluster_marker_top_n": trial.suggest_int("cluster_marker_top_n", *self.search_space["cluster_marker_top_n"]),
            "cluster_similarity_threshold": trial.suggest_float(
                "cluster_similarity_threshold", *self.search_space["cluster_similarity_threshold"]
            ),
            "cluster_expression_weight": trial.suggest_float(
                "cluster_expression_weight", *self.search_space["cluster_expression_weight"]
            ),
            "bridge_k": trial.suggest_int("bridge_k", *self.search_space["bridge_k"]),
            "candidate_k": trial.suggest_int("candidate_k", *self.search_space["candidate_k"]),
            "max_bridge_genes": trial.suggest_int("max_bridge_genes", *self.search_space["max_bridge_genes"]),
            "cross_species_edges_per_node": cross_species_edges_per_node,
            "max_cross_degree_per_node": trial.suggest_int(
                "max_cross_degree_per_node", *self.search_space["max_cross_degree_per_node"]
            ),
            "divergence_tau": trial.suggest_float("divergence_tau", *self.search_space["divergence_tau"]),
            "ontology_top_k": int(ontology_top_k),
            "ontology_max_distance": int(ontology_max_distance),
        }
        params["candidate_k"] = max(params["candidate_k"], params["bridge_k"])
        params["cluster_marker_weight"] = 1.0 - params["cluster_expression_weight"]
        return params

    def objective_function(self, trial: optuna.trial.Trial) -> float:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            initial_memory = torch.cuda.memory_allocated() / 1024**2
            print(f"Trial {trial.number}: GPU memory before: {initial_memory:.1f}MB")

        try:
            self.current_eval_seed = self.random_state
            set_global_seed(self.current_eval_seed)
            params = self.sample_params(trial)
            print(f"\n=== Trial {trial.number} ===")
            print(json.dumps(params, ensure_ascii=False, indent=2))

            temp_graph, edge_statistics = self.build_edges_with_params(params)
            stage1_eval_seeds = self.get_stage1_eval_seeds()
            if len(stage1_eval_seeds) == 1:
                self.current_eval_seed = stage1_eval_seeds[0]
                set_global_seed(self.current_eval_seed)
                quality_results = self.evaluate_graph_quality_multi_task(temp_graph, edge_statistics)
                quality_score = float(quality_results["final_score"])
            else:
                print(f"Stage1 zero-shot fixed seeds={stage1_eval_seeds}")
                repeated_results = self.evaluate_graph_repeated(
                    temp_graph,
                    edge_statistics,
                    eval_seeds=stage1_eval_seeds,
                    stage_name="Stage1",
                    candidate_rank=trial.number + 1,
                )
                quality_score = float(repeated_results["mean_score"])
                quality_results = {
                    "selection_stage": "Stage1",
                    "final_score": quality_score,
                    "mean_score": repeated_results["mean_score"],
                    "std_score": repeated_results["std_score"],
                    "ci95_half_width": repeated_results["ci95_half_width"],
                    "ci95_interval": repeated_results["ci95_interval"],
                    "repeat_scores": repeated_results["repeat_scores"],
                    "repeat_details": repeated_results["repeat_details"],
                    "eval_seeds": repeated_results["eval_seeds"],
                    "n_repeats": repeated_results["n_repeats"],
                }
                print(
                    f"Trial {trial.number} Stage1 repeated evaluation: "
                    f"mean={quality_score:.4f}, std={repeated_results['std_score']:.4f}"
                )

            trial.set_user_attr("params", params)
            trial.set_user_attr("edge_statistics", edge_statistics)
            trial.set_user_attr("quality_details", quality_results)

            print(f"Trial {trial.number} quality score: {quality_score:.4f}")
            return quality_score
        except Exception as exc:
            print(f"Trial {trial.number} failed: {exc}")
            return 0.0
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

    def get_eval_seeds(self, n_repeats: int) -> List[int]:
        return [FIXED_RANDOM_SEED + repeat_idx for repeat_idx in range(n_repeats)]

    def get_stage1_eval_seeds(self) -> List[int]:
        if self.stage1_repeats is not None:
            return self.get_eval_seeds(max(1, int(self.stage1_repeats)))
        if self.single_task == "zero_shot":
            return self.get_eval_seeds(3)
        return [FIXED_RANDOM_SEED]

    def get_stage1_stratum_label(self, params: Dict[str, Any]) -> str | None:
        if self.single_task != "zero_shot":
            return None
        return f"cluster_match_top_k={int(params['cluster_match_top_k'])}"

    def evaluate_graph_repeated(
        self,
        template_graph: Data,
        edge_stats: Dict[str, Any],
        eval_seeds: Sequence[int],
        stage_name: str,
        candidate_rank: int,
    ) -> Dict[str, Any]:
        scores: List[float] = []
        details: List[Dict[str, Any]] = []

        for repeat_idx, eval_seed in enumerate(eval_seeds):
            self.current_eval_seed = eval_seed
            set_global_seed(eval_seed)
            graph_instance = self.clone_graph(template_graph)
            quality = self.evaluate_graph_quality_multi_task(graph_instance, edge_stats)
            scores.append(float(quality["final_score"]))
            details.append(
                {
                    "repeat_index": repeat_idx,
                    "seed": eval_seed,
                    "score": float(quality["final_score"]),
                    "decomposed_scores": quality.get("decomposed_scores", {}),
                }
            )

        scores_arr = np.asarray(scores, dtype=np.float64)
        mean_score = float(scores_arr.mean()) if scores else 0.0
        std_score = float(scores_arr.std(ddof=1)) if len(scores) > 1 else 0.0
        sem = std_score / np.sqrt(len(scores)) if len(scores) > 0 else 0.0
        ci95 = 1.96 * sem
        return {
            "edge_statistics": edge_stats,
            "repeat_scores": scores,
            "repeat_details": details,
            "eval_seeds": list(eval_seeds),
            "stage_name": stage_name,
            "candidate_rank": candidate_rank,
            "mean_score": mean_score,
            "std_score": std_score,
            "ci95_half_width": float(ci95),
            "ci95_interval": [mean_score - ci95, mean_score + ci95],
            "n_repeats": len(eval_seeds),
        }

    def count_finished_trials(self, study: optuna.study.Study) -> int:
        return sum(1 for trial in study.trials if trial.state.is_finished())

    def count_completed_trials(self, study: optuna.study.Study) -> int:
        return sum(1 for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE)

    def get_study_storage_url(self) -> str:
        return f"sqlite:///{(self.output_dir / 'optuna_study.db').resolve()}"

    def get_zero_shot_initial_trials(self) -> List[Dict[str, Any]]:
        """Historical graph1 zero-shot high-score params used to warm-start TPE."""
        if self.single_task != "zero_shot":
            return []
        return [
            {
                "intra_species_k": 29,
                "cluster_match_top_k": 1,
                "cluster_marker_top_n": 73,
                "cluster_similarity_threshold": 0.2158054109295708,
                "cluster_expression_weight": 0.6237722095891728,
                "bridge_k": 6,
                "candidate_k": 21,
                "max_bridge_genes": 2824,
                "cross_species_edges_per_node": 1.3181790711724124,
                "max_cross_degree_per_node": 10,
                "divergence_tau": 55.75231216302709,
                "ontology_top_k": 11000,
                "ontology_max_distance": 2,
            },
            {
                "intra_species_k": 29,
                "cluster_match_top_k": 1,
                "cluster_marker_top_n": 110,
                "cluster_similarity_threshold": 0.2392149280436047,
                "cluster_expression_weight": 0.7580782284984521,
                "bridge_k": 4,
                "candidate_k": 20,
                "max_bridge_genes": 3481,
                "cross_species_edges_per_node": 1.194037094137994,
                "max_cross_degree_per_node": 11,
                "divergence_tau": 62.61525126643931,
                "ontology_top_k": 10590,
                "ontology_max_distance": 2,
            },
            {
                "intra_species_k": 28,
                "cluster_match_top_k": 1,
                "cluster_marker_top_n": 110,
                "cluster_similarity_threshold": 0.2657059470081653,
                "cluster_expression_weight": 0.7923386461372414,
                "bridge_k": 6,
                "candidate_k": 21,
                "max_bridge_genes": 2704,
                "cross_species_edges_per_node": 1.5131174868306347,
                "max_cross_degree_per_node": 9,
                "divergence_tau": 78.38616920171472,
                "ontology_top_k": 10590,
                "ontology_max_distance": 2,
            },
            {
                "intra_species_k": 28,
                "cluster_match_top_k": 1,
                "cluster_marker_top_n": 88,
                "cluster_similarity_threshold": 0.2529102288604818,
                "cluster_expression_weight": 0.7664693997980576,
                "bridge_k": 7,
                "candidate_k": 21,
                "max_bridge_genes": 2744,
                "cross_species_edges_per_node": 1.5826450306982947,
                "max_cross_degree_per_node": 10,
                "divergence_tau": 68.39378901071119,
                "ontology_top_k": 11536,
                "ontology_max_distance": 2,
            },
            {
                "intra_species_k": 29,
                "cluster_match_top_k": 1,
                "cluster_marker_top_n": 91,
                "cluster_similarity_threshold": 0.2452415361792498,
                "cluster_expression_weight": 0.8145395029141239,
                "bridge_k": 7,
                "candidate_k": 22,
                "max_bridge_genes": 2684,
                "cross_species_edges_per_node": 1.5113164266155203,
                "max_cross_degree_per_node": 10,
                "divergence_tau": 78.04276699971106,
                "ontology_top_k": 10682,
                "ontology_max_distance": 2,
            },
            {
                "intra_species_k": 28,
                "cluster_match_top_k": 1,
                "cluster_marker_top_n": 92,
                "cluster_similarity_threshold": 0.251,
                "cluster_expression_weight": 0.79,
                "bridge_k": 7,
                "candidate_k": 21,
                "max_bridge_genes": 2720,
                "cross_species_edges_per_node": 1.60,
                "max_cross_degree_per_node": 10,
                "divergence_tau": 70.0,
                "ontology_top_k": 11800,
                "ontology_max_distance": 2,
            },
            {
                "intra_species_k": 28,
                "cluster_match_top_k": 1,
                "cluster_marker_top_n": 86,
                "cluster_similarity_threshold": 0.254,
                "cluster_expression_weight": 0.76,
                "bridge_k": 7,
                "candidate_k": 21,
                "max_bridge_genes": 2760,
                "cross_species_edges_per_node": 1.62,
                "max_cross_degree_per_node": 10,
                "divergence_tau": 65.5,
                "ontology_top_k": 11950,
                "ontology_max_distance": 2,
            },
            {
                "intra_species_k": 29,
                "cluster_match_top_k": 1,
                "cluster_marker_top_n": 94,
                "cluster_similarity_threshold": 0.248,
                "cluster_expression_weight": 0.82,
                "bridge_k": 6,
                "candidate_k": 22,
                "max_bridge_genes": 2690,
                "cross_species_edges_per_node": 1.54,
                "max_cross_degree_per_node": 10,
                "divergence_tau": 75.5,
                "ontology_top_k": 11050,
                "ontology_max_distance": 2,
            },
            {
                "intra_species_k": 28,
                "cluster_match_top_k": 1,
                "cluster_marker_top_n": 90,
                "cluster_similarity_threshold": 0.256,
                "cluster_expression_weight": 0.78,
                "bridge_k": 6,
                "candidate_k": 21,
                "max_bridge_genes": 2800,
                "cross_species_edges_per_node": 1.57,
                "max_cross_degree_per_node": 10,
                "divergence_tau": 72.0,
                "ontology_top_k": 11250,
                "ontology_max_distance": 2,
            },
        ]

    def get_clustering_initial_trials(self) -> List[Dict[str, Any]]:
        """Historical clustering params used to warm-start TPE."""
        if self.single_task != "clustering" or self.clustering_score_mode not in {"ari", "ari_ami", "target"}:
            return []
        if GRAPH1_ROOT.name == "graph3":
            if self.clustering_score_mode == "ari":
                return self.get_graph3_ari_initial_trials()
            return [
                {
                    "intra_species_k": 24,
                    "cluster_match_top_k": 2,
                    "cluster_marker_top_n": 95,
                    "cluster_similarity_threshold": 0.18777133757703193,
                    "cluster_expression_weight": 0.7270973672800372,
                    "bridge_k": 7,
                    "candidate_k": 18,
                    "max_bridge_genes": 1221,
                    "cross_species_edges_per_node": 1.9482296336034663,
                    "max_cross_degree_per_node": 12,
                    "divergence_tau": 32.25984195291173,
                    "ontology_top_k": 6868,
                    "ontology_max_distance": 2,
                },
                {
                    "intra_species_k": 31,
                    "cluster_match_top_k": 4,
                    "cluster_marker_top_n": 70,
                    "cluster_similarity_threshold": 0.17037659353460685,
                    "cluster_expression_weight": 0.7841247881978579,
                    "bridge_k": 3,
                    "candidate_k": 13,
                    "max_bridge_genes": 1925,
                    "cross_species_edges_per_node": 2.4886058574504437,
                    "max_cross_degree_per_node": 13,
                    "divergence_tau": 36.23556140812194,
                    "ontology_top_k": 6919,
                    "ontology_max_distance": 1,
                },
                {
                    "intra_species_k": 31,
                    "cluster_match_top_k": 4,
                    "cluster_marker_top_n": 68,
                    "cluster_similarity_threshold": 0.16068680026764623,
                    "cluster_expression_weight": 0.7877536469788454,
                    "bridge_k": 4,
                    "candidate_k": 13,
                    "max_bridge_genes": 2001,
                    "cross_species_edges_per_node": 2.590559043447774,
                    "max_cross_degree_per_node": 11,
                    "divergence_tau": 31.687734759500636,
                    "ontology_top_k": 6546,
                    "ontology_max_distance": 1,
                },
            ]

        if self.clustering_score_mode in {"ari_ami", "target"}:
            return [
                {
                    "intra_species_k": 28,
                    "cluster_match_top_k": 3,
                    "cluster_marker_top_n": 121,
                    "cluster_similarity_threshold": 0.23713197259488175,
                    "cluster_expression_weight": 0.7610258612399078,
                    "bridge_k": 5,
                    "candidate_k": 18,
                    "max_bridge_genes": 1328,
                    "cross_species_edges_per_node": 1.556100865439549,
                    "max_cross_degree_per_node": 5,
                    "divergence_tau": 19.153136076419507,
                    "ontology_top_k": 3804,
                    "ontology_max_distance": 1,
                },
                {
                    "intra_species_k": 28,
                    "cluster_match_top_k": 3,
                    "cluster_marker_top_n": 134,
                    "cluster_similarity_threshold": 0.23529529531385826,
                    "cluster_expression_weight": 0.7806406289186953,
                    "bridge_k": 5,
                    "candidate_k": 27,
                    "max_bridge_genes": 1307,
                    "cross_species_edges_per_node": 1.5290718137318022,
                    "max_cross_degree_per_node": 5,
                    "divergence_tau": 19.640780302586755,
                    "ontology_top_k": 3692,
                    "ontology_max_distance": 1,
                },
                {
                    "intra_species_k": 28,
                    "cluster_match_top_k": 3,
                    "cluster_marker_top_n": 126,
                    "cluster_similarity_threshold": 0.27212182206062835,
                    "cluster_expression_weight": 0.778725957738093,
                    "bridge_k": 6,
                    "candidate_k": 19,
                    "max_bridge_genes": 1320,
                    "cross_species_edges_per_node": 1.5726593922380026,
                    "max_cross_degree_per_node": 5,
                    "divergence_tau": 19.48737762282296,
                    "ontology_top_k": 3863,
                    "ontology_max_distance": 1,
                },
            ]

        return [
            {
                "intra_species_k": 31,
                "cluster_match_top_k": 4,
                "cluster_marker_top_n": 60,
                "cluster_similarity_threshold": 0.17398789094855482,
                "cluster_expression_weight": 0.7664887377242762,
                "bridge_k": 3,
                "candidate_k": 18,
                "max_bridge_genes": 2105,
                "cross_species_edges_per_node": 2.7000002411428676,
                "max_cross_degree_per_node": 12,
                "divergence_tau": 30.801759442119486,
                "ontology_top_k": 6839,
                "ontology_max_distance": 1,
            },
            {
                "intra_species_k": 31,
                "cluster_match_top_k": 4,
                "cluster_marker_top_n": 60,
                "cluster_similarity_threshold": 0.17414771387649572,
                "cluster_expression_weight": 0.7724257383102768,
                "bridge_k": 3,
                "candidate_k": 16,
                "max_bridge_genes": 2126,
                "cross_species_edges_per_node": 2.701326219976475,
                "max_cross_degree_per_node": 12,
                "divergence_tau": 31.596439834110395,
                "ontology_top_k": 6882,
                "ontology_max_distance": 1,
            },
            {
                "intra_species_k": 31,
                "cluster_match_top_k": 4,
                "cluster_marker_top_n": 60,
                "cluster_similarity_threshold": 0.1734699341781939,
                "cluster_expression_weight": 0.7687996504645985,
                "bridge_k": 3,
                "candidate_k": 18,
                "max_bridge_genes": 2095,
                "cross_species_edges_per_node": 2.7000016257741404,
                "max_cross_degree_per_node": 12,
                "divergence_tau": 31.45043456792864,
                "ontology_top_k": 6822,
                "ontology_max_distance": 1,
            },
            {
                "intra_species_k": 31,
                "cluster_match_top_k": 4,
                "cluster_marker_top_n": 60,
                "cluster_similarity_threshold": 0.1758922010832875,
                "cluster_expression_weight": 0.787697606667342,
                "bridge_k": 3,
                "candidate_k": 18,
                "max_bridge_genes": 2110,
                "cross_species_edges_per_node": 2.715690156433566,
                "max_cross_degree_per_node": 12,
                "divergence_tau": 31.66156952255601,
                "ontology_top_k": 6900,
                "ontology_max_distance": 1,
            },
            {
                "intra_species_k": 31,
                "cluster_match_top_k": 4,
                "cluster_marker_top_n": 60,
                "cluster_similarity_threshold": 0.1733636267941877,
                "cluster_expression_weight": 0.770765362847583,
                "bridge_k": 3,
                "candidate_k": 16,
                "max_bridge_genes": 2126,
                "cross_species_edges_per_node": 2.7085725200716184,
                "max_cross_degree_per_node": 12,
                "divergence_tau": 31.884871997855136,
                "ontology_top_k": 6952,
                "ontology_max_distance": 1,
            },
            {
                "intra_species_k": 31,
                "cluster_match_top_k": 4,
                "cluster_marker_top_n": 60,
                "cluster_similarity_threshold": 0.17393477491989293,
                "cluster_expression_weight": 0.7673331121457545,
                "bridge_k": 3,
                "candidate_k": 15,
                "max_bridge_genes": 2097,
                "cross_species_edges_per_node": 2.7101744888954276,
                "max_cross_degree_per_node": 12,
                "divergence_tau": 31.103317699652997,
                "ontology_top_k": 6829,
                "ontology_max_distance": 1,
            },
            {
                "intra_species_k": 31,
                "cluster_match_top_k": 4,
                "cluster_marker_top_n": 60,
                "cluster_similarity_threshold": 0.17433157818004275,
                "cluster_expression_weight": 0.7673331875049549,
                "bridge_k": 3,
                "candidate_k": 17,
                "max_bridge_genes": 2102,
                "cross_species_edges_per_node": 2.7062608767647136,
                "max_cross_degree_per_node": 12,
                "divergence_tau": 31.0,
                "ontology_top_k": 6902,
                "ontology_max_distance": 1,
            },
            {
                "intra_species_k": 31,
                "cluster_match_top_k": 4,
                "cluster_marker_top_n": 60,
                "cluster_similarity_threshold": 0.17412439690346718,
                "cluster_expression_weight": 0.7741757039549907,
                "bridge_k": 3,
                "candidate_k": 18,
                "max_bridge_genes": 2102,
                "cross_species_edges_per_node": 2.7088158541615597,
                "max_cross_degree_per_node": 12,
                "divergence_tau": 31.55688681170425,
                "ontology_top_k": 6902,
                "ontology_max_distance": 1,
            },
            {
                "intra_species_k": 31,
                "cluster_match_top_k": 4,
                "cluster_marker_top_n": 60,
                "cluster_similarity_threshold": 0.17386355602911993,
                "cluster_expression_weight": 0.7640087366499582,
                "bridge_k": 3,
                "candidate_k": 16,
                "max_bridge_genes": 2091,
                "cross_species_edges_per_node": 2.711302983493735,
                "max_cross_degree_per_node": 12,
                "divergence_tau": 31.832935774798813,
                "ontology_top_k": 6829,
                "ontology_max_distance": 1,
            },
            {
                "intra_species_k": 31,
                "cluster_match_top_k": 4,
                "cluster_marker_top_n": 60,
                "cluster_similarity_threshold": 0.17886728189435083,
                "cluster_expression_weight": 0.7702481820859145,
                "bridge_k": 3,
                "candidate_k": 17,
                "max_bridge_genes": 2076,
                "cross_species_edges_per_node": 2.5974890859281725,
                "max_cross_degree_per_node": 12,
                "divergence_tau": 30.676699404558782,
                "ontology_top_k": 6904,
                "ontology_max_distance": 1,
            },
            {
                "intra_species_k": 31,
                "cluster_match_top_k": 4,
                "cluster_marker_top_n": 59,
                "cluster_similarity_threshold": 0.1784445865779301,
                "cluster_expression_weight": 0.7713001494580544,
                "bridge_k": 3,
                "candidate_k": 18,
                "max_bridge_genes": 2076,
                "cross_species_edges_per_node": 2.59168042248693,
                "max_cross_degree_per_node": 12,
                "divergence_tau": 30.723216400819958,
                "ontology_top_k": 6900,
                "ontology_max_distance": 1,
            },
            {
                "intra_species_k": 31,
                "cluster_match_top_k": 4,
                "cluster_marker_top_n": 60,
                "cluster_similarity_threshold": 0.1827614675177937,
                "cluster_expression_weight": 0.771704714963667,
                "bridge_k": 5,
                "candidate_k": 13,
                "max_bridge_genes": 2076,
                "cross_species_edges_per_node": 2.59401784013997,
                "max_cross_degree_per_node": 12,
                "divergence_tau": 32.03732574335791,
                "ontology_top_k": 7044,
                "ontology_max_distance": 1,
            },
            {
                "intra_species_k": 31,
                "cluster_match_top_k": 4,
                "cluster_marker_top_n": 59,
                "cluster_similarity_threshold": 0.1793692004527155,
                "cluster_expression_weight": 0.7701065911312119,
                "bridge_k": 3,
                "candidate_k": 17,
                "max_bridge_genes": 2064,
                "cross_species_edges_per_node": 2.6507377918190858,
                "max_cross_degree_per_node": 12,
                "divergence_tau": 31.68513556059418,
                "ontology_top_k": 7030,
                "ontology_max_distance": 1,
            },
            {
                "intra_species_k": 29,
                "cluster_match_top_k": 3,
                "cluster_marker_top_n": 53,
                "cluster_similarity_threshold": 0.2500393530150537,
                "cluster_expression_weight": 0.7238728635723299,
                "bridge_k": 2,
                "candidate_k": 24,
                "max_bridge_genes": 1124,
                "cross_species_edges_per_node": 1.509916381042451,
                "max_cross_degree_per_node": 5,
                "divergence_tau": 20.06526099521591,
                "ontology_top_k": 3797,
                "ontology_max_distance": 1,
            },
            {
                "intra_species_k": 30,
                "cluster_match_top_k": 2,
                "cluster_marker_top_n": 132,
                "cluster_similarity_threshold": 0.2539375488637648,
                "cluster_expression_weight": 0.8999752857673701,
                "bridge_k": 6,
                "candidate_k": 23,
                "max_bridge_genes": 1059,
                "cross_species_edges_per_node": 1.5342405781632291,
                "max_cross_degree_per_node": 5,
                "divergence_tau": 21.114393948434543,
                "ontology_top_k": 3797,
                "ontology_max_distance": 1,
            },
        ]

    def get_graph3_ari_initial_trials(self) -> List[Dict[str, Any]]:
        profile = self.get_graph3_ari_profile()
        stage1_best = {
            "intra_species_k": 24,
            "cluster_match_top_k": 3,
            "cluster_marker_top_n": 93,
            "cluster_similarity_threshold": 0.17781631858088928,
            "cluster_expression_weight": 0.7372583468431367,
            "bridge_k": 6,
            "candidate_k": 18,
            "max_bridge_genes": 1680,
            "cross_species_edges_per_node": 2.5325428298878716,
            "max_cross_degree_per_node": 13,
            "divergence_tau": 31.580930709320935,
            "ontology_top_k": 7134,
            "ontology_max_distance": 2,
        }
        stage3_best = {
            "intra_species_k": 24,
            "cluster_match_top_k": 3,
            "cluster_marker_top_n": 93,
            "cluster_similarity_threshold": 0.1899722736637029,
            "cluster_expression_weight": 0.808104793697569,
            "bridge_k": 5,
            "candidate_k": 20,
            "max_bridge_genes": 1518,
            "cross_species_edges_per_node": 2.603736747846994,
            "max_cross_degree_per_node": 13,
            "divergence_tau": 31.890837522971953,
            "ontology_top_k": 7029,
            "ontology_max_distance": 2,
        }
        stage3_band = {
            "intra_species_k": 24,
            "cluster_match_top_k": 3,
            "cluster_marker_top_n": 88,
            "cluster_similarity_threshold": 0.1850195392623343,
            "cluster_expression_weight": 0.7841417821078144,
            "bridge_k": 6,
            "candidate_k": 18,
            "max_bridge_genes": 1663,
            "cross_species_edges_per_node": 2.605224215562388,
            "max_cross_degree_per_node": 12,
            "divergence_tau": 33.54447327026888,
            "ontology_top_k": 7267,
            "ontology_max_distance": 2,
        }
        explore_distance1 = {
            "intra_species_k": 25,
            "cluster_match_top_k": 4,
            "cluster_marker_top_n": 100,
            "cluster_similarity_threshold": 0.196,
            "cluster_expression_weight": 0.76,
            "bridge_k": 6,
            "candidate_k": 19,
            "max_bridge_genes": 1800,
            "cross_species_edges_per_node": 2.30,
            "max_cross_degree_per_node": 12,
            "divergence_tau": 35.0,
            "ontology_top_k": 7600,
            "ontology_max_distance": 1,
        }
        explore_broader = {
            "intra_species_k": 26,
            "cluster_match_top_k": 3,
            "cluster_marker_top_n": 108,
            "cluster_similarity_threshold": 0.171,
            "cluster_expression_weight": 0.80,
            "bridge_k": 5,
            "candidate_k": 18,
            "max_bridge_genes": 1900,
            "cross_species_edges_per_node": 2.80,
            "max_cross_degree_per_node": 13,
            "divergence_tau": 32.0,
            "ontology_top_k": 6900,
            "ontology_max_distance": 2,
        }

        if profile == "tight":
            return [stage1_best, stage3_best, stage3_band]
        if profile == "balanced":
            return [stage1_best, stage3_band, stage3_best]
        return [stage1_best, stage3_best, explore_distance1, explore_broader]

    def enqueue_initial_trials(self, study: optuna.study.Study) -> None:
        initial_trials = self.get_zero_shot_initial_trials() + self.get_clustering_initial_trials()
        if not initial_trials or len(study.trials) > 0:
            return
        for params in initial_trials:
            study.enqueue_trial(params)
        print(f"Added {len(initial_trials)} historical high-scoring initial parameter sets.")

    def write_stage1_progress(
        self,
        study: optuna.study.Study,
        *,
        target_trials: int,
        status: str,
        force_csv: bool = False,
    ) -> None:
        finished_trials = self.count_finished_trials(study)
        completed_trials = self.count_completed_trials(study)
        progress_payload = {
            "status": status,
            "target_trials": int(target_trials),
            "finished_trials": int(finished_trials),
            "completed_trials": int(completed_trials),
            "checkpoint_every": int(getattr(self, "checkpoint_every", 1)),
            "storage_path": str((self.output_dir / "optuna_study.db").resolve()),
            "updated_at_utc": pd.Timestamp.utcnow().isoformat(),
        }
        if completed_trials > 0:
            best_trial = study.best_trial
            best_params = best_trial.user_attrs.get("params", dict(best_trial.params))
            progress_payload["best_value"] = float(best_trial.value)
            progress_payload["best_params"] = best_params
            with (self.output_dir / "stage1_best_trial.json").open("w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "best_params": best_params,
                        "best_value": float(best_trial.value),
                        "edge_statistics": best_trial.user_attrs.get("edge_statistics", {}),
                        "quality_details": best_trial.user_attrs.get("quality_details", {}),
                    },
                    handle,
                    ensure_ascii=False,
                    indent=2,
                )
        with (self.output_dir / "progress.json").open("w", encoding="utf-8") as handle:
            json.dump(progress_payload, handle, ensure_ascii=False, indent=2)

        checkpoint_every = max(1, int(getattr(self, "checkpoint_every", 1)))
        if force_csv or (finished_trials > 0 and finished_trials % checkpoint_every == 0):
            study.trials_dataframe().to_csv(self.output_dir / "trials.csv", index=False)

    def stage1_checkpoint_callback(self, study: optuna.study.Study, trial: optuna.trial.Trial) -> None:
        self.write_stage1_progress(
            study,
            target_trials=int(getattr(self, "target_stage1_trials", 0)),
            status="stage1_running",
            force_csv=False,
        )

    def evaluate_params_repeated(
        self,
        params: Dict[str, Any],
        eval_seeds: Sequence[int],
        stage_name: str,
        candidate_rank: int,
    ) -> Dict[str, Any]:
        template_graph, edge_stats = self.build_edges_with_params(params)
        repeated_result = self.evaluate_graph_repeated(
            template_graph,
            edge_stats,
            eval_seeds=eval_seeds,
            stage_name=stage_name,
            candidate_rank=candidate_rank,
        )
        return {
            "params": params,
            **repeated_result,
        }

    def rerank_stage1_candidates(
        self,
        candidates: Sequence[Tuple[int, Dict[str, Any], float]],
        top_k: int,
    ) -> List[Tuple[int, Dict[str, Any], float]]:
        stratum_groups: Dict[str, List[Tuple[int, Dict[str, Any], float]]] = {}
        for item in candidates:
            stratum_label = self.get_stage1_stratum_label(item[1])
            if stratum_label is None:
                return list(candidates[:top_k])
            stratum_groups.setdefault(stratum_label, []).append(item)

        if len(stratum_groups) <= 1:
            return list(candidates[:top_k])

        ordered_groups = sorted(
            stratum_groups.items(),
            key=lambda entry: (-float(entry[1][0][2]), entry[0]),
        )

        print("\nStage1 candidate stratified rerank:")
        for stratum_label, items in ordered_groups:
            print(f"  {stratum_label}: {len(items)} unique trials, best={items[0][2]:.4f}")

        next_index = {stratum_label: 0 for stratum_label, _ in ordered_groups}
        reranked: List[Tuple[int, Dict[str, Any], float]] = []
        while len(reranked) < top_k:
            added = False
            for stratum_label, items in ordered_groups:
                cursor = next_index[stratum_label]
                if cursor >= len(items):
                    continue
                reranked.append(items[cursor])
                next_index[stratum_label] = cursor + 1
                added = True
                if len(reranked) >= top_k:
                    break
            if not added:
                break

        selected_counts: Dict[str, int] = {}
        for _, params, _ in reranked:
            stratum_label = self.get_stage1_stratum_label(params)
            if stratum_label is None:
                continue
            selected_counts[stratum_label] = selected_counts.get(stratum_label, 0) + 1
        print(f"  Number selected for Stage2 by stratum: {selected_counts}")
        return reranked

    def collect_top_unique_trials(
        self,
        study: optuna.study.Study,
        top_k: int,
    ) -> List[Tuple[int, Dict[str, Any], float]]:
        completed_trials = [trial for trial in study.trials if trial.value is not None and trial.state == optuna.trial.TrialState.COMPLETE]
        completed_trials.sort(key=lambda trial: float(trial.value), reverse=True)

        unique_candidates: List[Tuple[int, Dict[str, Any], float]] = []
        seen = set()
        for trial in completed_trials:
            params = trial.user_attrs.get("params", dict(trial.params))
            key = json.dumps(params, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            unique_candidates.append((trial.number, params, float(trial.value)))
            if self.single_task != "zero_shot" and len(unique_candidates) >= top_k:
                break
        if self.single_task == "zero_shot":
            return self.rerank_stage1_candidates(unique_candidates, top_k=top_k)
        return unique_candidates[:top_k]

    def evaluate_candidate_pool(
        self,
        candidates: Sequence[Tuple[int, Dict[str, Any], float]],
        eval_seeds: Sequence[int],
        stage_name: str,
    ) -> List[Dict[str, Any]]:
        print(
            f"\n=== {stage_name}: repeating evaluation for the top {len(candidates)} parameter sets "
            f"(fixed seeds={list(eval_seeds)}) ==="
        )
        repeated_results: List[Dict[str, Any]] = []
        for rank, (trial_number, params, source_score) in enumerate(candidates, start=1):
            print(f"\n{stage_name} Candidate {rank}: from trial {trial_number}, input score={source_score:.4f}")
            result = self.evaluate_params_repeated(
                params,
                eval_seeds=eval_seeds,
                stage_name=stage_name,
                candidate_rank=rank,
            )
            result["trial_number"] = trial_number
            result["source_score"] = source_score
            repeated_results.append(result)
            print(
                f"  mean={result['mean_score']:.4f}, std={result['std_score']:.4f}, "
                f"95% CI=[{result['ci95_interval'][0]:.4f}, {result['ci95_interval'][1]:.4f}]"
            )

        repeated_results.sort(key=lambda item: item["mean_score"], reverse=True)
        return repeated_results

    def reevaluate_top_trials(
        self,
        study: optuna.study.Study,
        stage2_top_k: int = 20,
        stage2_repeats: int = 3,
        stage3_top_k: int = 5,
        stage3_repeats: int = 10,
    ) -> Dict[str, Any]:
        stage1_candidates = self.collect_top_unique_trials(study, top_k=stage2_top_k)
        stage2_eval_seeds = self.get_eval_seeds(stage2_repeats)
        stage2_results = self.evaluate_candidate_pool(
            stage1_candidates,
            eval_seeds=stage2_eval_seeds,
            stage_name="Stage2",
        )

        stage3_candidates = [
            (
                int(item["trial_number"]),
                item["params"],
                float(item["mean_score"]),
            )
            for item in stage2_results[:stage3_top_k]
        ]
        stage3_eval_seeds = self.get_eval_seeds(stage3_repeats)
        stage3_results = self.evaluate_candidate_pool(
            stage3_candidates,
            eval_seeds=stage3_eval_seeds,
            stage_name="Stage3",
        )
        return {
            "stage1_candidates": stage1_candidates,
            "stage2_eval_seeds": stage2_eval_seeds,
            "stage2_results": stage2_results,
            "stage3_eval_seeds": stage3_eval_seeds,
            "stage3_results": stage3_results,
        }

    def build_graph_for_best_params(self, best_params: Dict[str, Any]) -> Tuple[Data, Dict[str, Any]]:
        graph_data, edge_stats = self.build_edges_with_params(best_params)
        graph_data.obs = self.base_graph.obs
        graph_data.cell_ids = getattr(self.base_graph, "cell_ids", self.base_graph.obs.index.tolist())
        graph_data.edge_build_stats = edge_stats
        graph_data.edge_build_params = self.make_edge_args(best_params).__dict__
        if self.fixed_protocol is not None:
            safe_edge_index, guard = build_split_safe_ontology_edge_index(
                graph_data,
                self.fixed_protocol.ontology_reference_indices,
                self.ontology_graph,
            )
            graph_data.edge_index = safe_edge_index
            for attribute in ("edge_type", "edge_species_pair_id", "edge_type_mapping"):
                if attribute in graph_data:
                    del graph_data[attribute]
            graph_data.edge_build_params = dict(graph_data.edge_build_params)
            graph_data.edge_build_params["ontology_rebuild_disabled"] = True
            edge_stats = dict(edge_stats)
            edge_stats["fixed_visibility_guard"] = guard
            graph_data.edge_build_stats = edge_stats
        return graph_data, edge_stats

    def optimize(
        self,
        n_trials: int = 500,
        stage2_top_k: int = 20,
        stage2_repeats: int = 3,
        stage3_top_k: int = 5,
        stage3_repeats: int = 10,
        checkpoint_every: int = 10,
    ) -> Dict[str, Any]:
        print(f"\n=== Starting Graph1 optimization ({n_trials} trials) ===")
        stage1_eval_seeds = self.get_stage1_eval_seeds()
        stage1_desc = (
            f"fixed seeds={stage1_eval_seeds}"
            if len(stage1_eval_seeds) > 1
            else f"fixed seed={stage1_eval_seeds[0]}"
        )
        print(
            "Three-stage strategy:\n"
            f"  Stage1: Optuna {n_trials} trials, {stage1_desc}\n"
            f"  Stage2: top-{stage2_top_k} parameters, fixed seeds={self.get_eval_seeds(stage2_repeats)}\n"
            f"  Stage3: top-{stage3_top_k} parameters, fixed seeds={self.get_eval_seeds(stage3_repeats)}"
        )

        self.checkpoint_every = max(1, int(checkpoint_every))
        self.target_stage1_trials = int(n_trials)
        study = optuna.create_study(
            direction="maximize",
            sampler=TPESampler(seed=self.random_state),
            storage=self.get_study_storage_url(),
            study_name="graph1_optuna",
            load_if_exists=True,
        )
        self.enqueue_initial_trials(study)

        finished_before = self.count_finished_trials(study)
        remaining_trials = max(0, int(n_trials) - int(finished_before))
        self.write_stage1_progress(study, target_trials=n_trials, status="stage1_ready", force_csv=finished_before > 0)

        try:
            if remaining_trials > 0:
                print(f"Stage1 currently completed/finished {finished_before} trials, continuing to fill remaining {remaining_trials} trials.")
                study.optimize(
                    self.objective_function,
                    n_trials=remaining_trials,
                    callbacks=[self.stage1_checkpoint_callback],
                )
            else:
                print(f"Stage1 already has {finished_before} completed/finished trials; skipping new trials.")
            self.write_stage1_progress(study, target_trials=n_trials, status="stage1_complete", force_csv=True)
        except BaseException as exc:
            self.write_stage1_progress(
                study,
                target_trials=n_trials,
                status=f"stage1_failed:{type(exc).__name__}",
                force_csv=True,
            )
            raise

        if self.count_completed_trials(study) == 0:
            raise RuntimeError("Stage1 has no successful trials, so later stages cannot continue.")

        best_trial = study.best_trial
        optuna_best_params = best_trial.user_attrs.get("params", dict(best_trial.params))
        stage_results = self.reevaluate_top_trials(
            study,
            stage2_top_k=stage2_top_k,
            stage2_repeats=stage2_repeats,
            stage3_top_k=stage3_top_k,
            stage3_repeats=stage3_repeats,
        )
        stage2_results = stage_results["stage2_results"]
        stage3_results = stage_results["stage3_results"]
        if stage3_results:
            final_selection = stage3_results[0]
            best_params = final_selection["params"]
            best_edge_statistics = final_selection["edge_statistics"]
            best_quality_details = {
                "selection_stage": final_selection["stage_name"],
                "trial_number": final_selection["trial_number"],
                "mean_score": final_selection["mean_score"],
                "std_score": final_selection["std_score"],
                "ci95_half_width": final_selection["ci95_half_width"],
                "ci95_interval": final_selection["ci95_interval"],
                "repeat_scores": final_selection["repeat_scores"],
                "eval_seeds": final_selection["eval_seeds"],
            }
        else:
            final_selection = None
            best_params = optuna_best_params
            best_edge_statistics = best_trial.user_attrs.get("edge_statistics", {})
            best_quality_details = best_trial.user_attrs.get("quality_details", {})

        results = {
            "best_params": best_params,
            "best_value": float(final_selection["mean_score"]) if final_selection is not None else float(best_trial.value),
            "best_edge_statistics": best_edge_statistics,
            "best_quality_details": best_quality_details,
            "optuna_best_params": optuna_best_params,
            "optuna_best_value": float(best_trial.value),
            "stage1_candidates": stage_results["stage1_candidates"],
            "stage2_eval_seeds": stage_results["stage2_eval_seeds"],
            "stage2_results": stage2_results,
            "stage3_eval_seeds": stage_results["stage3_eval_seeds"],
            "top_repeated_results": stage3_results,
            "study": study,
            "n_trials": n_trials,
        }

        best_graph, best_edge_stats = self.build_graph_for_best_params(best_params)
        best_graph_path = self.output_dir / "best_cell_graph.pt"
        torch.save(best_graph, best_graph_path)

        with (self.output_dir / "best_params.json").open("w", encoding="utf-8") as handle:
            json.dump(best_params, handle, ensure_ascii=False, indent=2)
        with (self.output_dir / "best_edge_statistics.json").open("w", encoding="utf-8") as handle:
            json.dump(best_edge_stats, handle, ensure_ascii=False, indent=2)
        with (self.output_dir / "best_quality_details.json").open("w", encoding="utf-8") as handle:
            json.dump(results["best_quality_details"], handle, ensure_ascii=False, indent=2)
        with (self.output_dir / "stage1_candidates.json").open("w", encoding="utf-8") as handle:
            json.dump(
                [
                    {"trial_number": trial_number, "params": params, "score": score}
                    for trial_number, params, score in stage_results["stage1_candidates"]
                ],
                handle,
                ensure_ascii=False,
                indent=2,
            )
        with (self.output_dir / "stage2_results.json").open("w", encoding="utf-8") as handle:
            json.dump(stage2_results, handle, ensure_ascii=False, indent=2)
        with (self.output_dir / "stage3_results.json").open("w", encoding="utf-8") as handle:
            json.dump(stage3_results, handle, ensure_ascii=False, indent=2)
        with (self.output_dir / "top_repeated_results.json").open("w", encoding="utf-8") as handle:
            json.dump(stage3_results, handle, ensure_ascii=False, indent=2)
        with (self.output_dir / "optuna_best_trial.json").open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "best_params": optuna_best_params,
                    "best_value": float(best_trial.value),
                    "edge_statistics": best_trial.user_attrs.get("edge_statistics", {}),
                    "quality_details": best_trial.user_attrs.get("quality_details", {}),
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )
        with (self.output_dir / "study.pkl").open("wb") as handle:
            pickle.dump(study, handle)
        study.trials_dataframe().to_csv(self.output_dir / "trials.csv", index=False)
        self.write_stage1_progress(study, target_trials=n_trials, status="completed", force_csv=True)

        print(f"\nBest single Optuna score: {best_trial.value:.4f}")
        print(f"Stage3 final best mean after repeated evaluation: {results['best_value']:.4f}")
        print("Final selected best parameters:")
        for key, value in best_params.items():
            print(f"  - {key}: {value}")
        if final_selection is not None:
            ci_lo, ci_hi = final_selection["ci95_interval"]
            print(f"95% CI: [{ci_lo:.4f}, {ci_hi:.4f}]")
        print(f"Best graph saved to: {best_graph_path}")
        return results

    def visualize_results(self, study: optuna.study.Study):
        results_dir = self.output_dir
        if len(study.trials) < 2:
            print("Not enough trials; skipping visualization")
            return

        print("\n=== Creating visualization outputs ===")
        try:
            from optuna.visualization.matplotlib import plot_optimization_history

            fig = plot_optimization_history(study)
            plt.title("Graph1 Optimization History")
            plt.savefig(results_dir / "optimization_history.png", dpi=300, bbox_inches="tight")
            plt.close()
        except Exception as exc:
            print(f"Could not create optimization history plot: {exc}")

        try:
            values = [trial.value for trial in study.trials if trial.value is not None]
            if len(set(values)) > 1:
                from optuna.visualization.matplotlib import plot_param_importances

                fig = plot_param_importances(study)
                plt.title("Graph1 Parameter Importance")
                plt.savefig(results_dir / "parameter_importance.png", dpi=300, bbox_inches="tight")
                plt.close()
        except Exception as exc:
            print(f"Could not create parameter importance plot: {exc}")


def main():
    args = parse_args()
    if args.seed != FIXED_RANDOM_SEED:
        print(f"Current implementation uses fixed seed={FIXED_RANDOM_SEED}, ignoring provided seed={args.seed}")
    args.seed = FIXED_RANDOM_SEED

    print("=" * 80)
    print("Graph1 Optuna graph optimization")
    print("=" * 80)
    if args.single_task == "clustering":
        print("- Single-task mode: clustering")
    elif args.single_task == "classification":
        print("- Single-task mode: classification")
    elif args.single_task == "zero_shot":
        print("- Single-task mode: zero-shot")
    else:
        print("- Multi-task mode: classification + zero_shot + clustering")
    print(f"- Optuna trials: {args.n_trials}")
    print(f"- Fixed reference seed: {args.seed}")
    print(
        f"- 3-stage strategy: Stage1={args.n_trials} trials / "
        f"Stage2 top-{args.stage2_top_k} x {args.stage2_repeats} seeds / "
        f"Stage3 top-{args.stage3_top_k} x {args.stage3_repeats} seeds"
    )
    print(f"- Checkpoint every: {args.checkpoint_every} trials")
    print(f"- Ontology file: {args.ontology_owl_path}")
    print(f"- Output directory: {args.output_dir}")
    print(f"- Fixed Leiden resolution: {args.fixed_leiden_resolution}")
    print(f"- Wide search space: {args.wide_search}")
    print(f"- Target search space: {args.target_search}")
    if args.ari_ami_search:
        print(f"- ARI+AMI search space: {args.ari_ami_search}")
    if args.single_task == "clustering" and args.clustering_score_mode == "ari" and GRAPH1_ROOT.name == "graph3":
        print(f"- ARI profile: {args.ari_profile}")
    print(f"- Clustering score mode: {args.clustering_score_mode}")
    print(f"- Zero-shot score mode: {args.zero_shot_score_mode}")
    print(f"- Classification objective mode: {args.classification_objective_mode}")
    print(f"- Classification average threshold: {args.classification_average_threshold}")
    print(f"- Cell type threshold: {args.cell_type_threshold}")
    print(f"- Fixed artifact protocol: {args.fixed_artifact_dir}")
    print(f"- Classification selection split: {args.classification_selection_split}")
    print(f"- Clustering selection split: {args.clustering_selection_split}")
    print(f"- Zero-shot selection split: {args.zero_shot_selection_split}")

    optimizer = Graph1Optimizer(
        graph_pt=args.graph_pt,
        input_dir=args.input_dir,
        ontology_owl_path=args.ontology_owl_path,
        output_dir=args.output_dir,
        classification_test_size=args.classification_test_size,
        classification_val_size=args.classification_val_size,
        zero_shot_seen_ratio=args.zero_shot_seen_ratio,
        classification_epochs=args.classification_epochs,
        zero_shot_epochs=args.zero_shot_epochs,
        classification_objective_mode=args.classification_objective_mode,
        classification_average_threshold=args.classification_average_threshold,
        classification_average_threshold_weight=args.classification_average_threshold_weight,
        single_task=args.single_task,
        divergence_times_json=args.divergence_times_json,
        random_state=args.seed,
        quick_eval=args.quick_eval,
        fixed_leiden_resolution=args.fixed_leiden_resolution,
        wide_search=args.wide_search,
        target_search=args.target_search,
        ari_ami_search=args.ari_ami_search,
        clustering_score_mode=args.clustering_score_mode,
        ari_profile=args.ari_profile,
        zero_shot_score_mode=args.zero_shot_score_mode,
        target_ari=args.target_ari,
        target_ami=args.target_ami,
        stretch_ari=args.stretch_ari,
        stretch_ami=args.stretch_ami,
        clustering_ari_weight=args.clustering_ari_weight,
        clustering_ami_weight=args.clustering_ami_weight,
        target_penalty_weight=args.target_penalty_weight,
        target_bonus_weight=args.target_bonus_weight,
        stretch_penalty_weight=args.stretch_penalty_weight,
        cell_type_threshold=args.cell_type_threshold,
        cell_type_threshold_weight=args.cell_type_threshold_weight,
        stage1_repeats=args.stage1_repeats,
        fixed_artifact_dir=args.fixed_artifact_dir,
        classification_selection_split=args.classification_selection_split,
        clustering_selection_split=args.clustering_selection_split,
        zero_shot_selection_split=args.zero_shot_selection_split,
    )
    results = optimizer.optimize(
        n_trials=args.n_trials,
        stage2_top_k=args.stage2_top_k,
        stage2_repeats=args.stage2_repeats,
        stage3_top_k=args.stage3_top_k,
        stage3_repeats=args.stage3_repeats,
        checkpoint_every=args.checkpoint_every,
    )
    optimizer.visualize_results(results["study"])

    print("\nOptimization finished")
    print(f"Best score: {results['best_value']:.4f}")
    print(f"Result directory: {args.output_dir}")


if __name__ == "__main__":
    main()
