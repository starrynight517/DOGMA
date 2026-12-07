#!/usr/bin/env python3
"""
Graph2 Optuna edge-building optimizer.

The evaluation framework follows graph1 multi-task scoring, while graph2 searches these edge-building parameters:
1. Neighbor count for intra-organ MNN
2. Global top-k count for cell type ontology edges based on hcao.owl
3. Maximum ontology search distance, fixed to the range [1, 3]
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

from build_graph2_edges import (
    DEFAULT_GRAPH_PT,
    EDGE_TYPE_TO_ID,
    build_edge_bundle,
    collect_organ_cells,
    load_graph,
    load_ontology_graph,
)
from classification_ontology_edges import build_split_safe_ontology_edge_index
from fixed_optuna_protocol import (
    FixedOptunaProtocol,
    load_fixed_optuna_protocol,
    write_fixed_protocol_audit,
)

warnings.filterwarnings("ignore")


SCRIPT_PATH = Path(__file__).resolve()
GRAPH2_ROOT = SCRIPT_PATH.parents[2] / "graph2"
DEFAULT_RESULTS_DIR = GRAPH2_ROOT / "optuna_optimization_results"
GRAPH2_CODE_DIR = SCRIPT_PATH.parents[1] / "graph2"
if str(GRAPH2_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(GRAPH2_CODE_DIR))

from gcn_cell_classification import CellGraphClassifier  # noqa: E402
from zero_shot_cell_prediction import TrueZeroShotPredictor  # noqa: E402


FIXED_RANDOM_SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Use Optuna to optimize graph2 edge-building parameters")
    parser.add_argument("--graph-pt", type=Path, default=DEFAULT_GRAPH_PT)
    parser.add_argument("--ontology-owl-path", type=Path, default=SCRIPT_PATH.parents[2] / "hcao.owl")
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
        help="Classification objective used for Optuna ranking. 'average' keeps the four-task mean; 'constraint' keeps the four-task mean while applying threshold penalties/bonuses.",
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
        help="Override Stage1 repeated evaluation seeds; use 1 for one stochastic evaluation per Optuna trial.",
    )
    parser.add_argument("--checkpoint-every", type=int, default=10)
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
        help="Use a focused search space around high-scoring trials for the selected task.",
    )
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
    parser.add_argument(
        "--clustering-score-mode",
        type=str,
        default="kmeans_improvement",
        choices=["kmeans_improvement", "target", "ari_ami", "ari"],
        help="How to score clustering trials. 'ari' directly maximizes Leiden ARI only.",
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


class Graph2CellGraphClassifier(CellGraphClassifier):
    def __init__(self, cell_metadata: Dict[str, List[Any]]):
        self._provided_metadata = cell_metadata
        super().__init__(data_dir=str(GRAPH2_ROOT))

    def load_metadata(self):
        print("Loading graph2 cell metadata...")
        self.cell_metadata = self._provided_metadata
        print(f"Metadata fields: {list(self.cell_metadata.keys())}")
        print(f"Number of cells: {len(self.cell_metadata['species'])}")
        self.analyze_labels()


class Graph2ZeroShotPredictor(TrueZeroShotPredictor):
    def __init__(self, cell_metadata: Dict[str, List[Any]]):
        self._provided_metadata = cell_metadata
        super().__init__(data_dir=str(GRAPH2_ROOT))

    def load_metadata(self):
        print("Loading graph2 cell metadata...")
        self.cell_metadata = self._provided_metadata
        print(f"Metadata fields: {list(self.cell_metadata.keys())}")
        print(f"Number of cells: {len(self.cell_metadata['species'])}")
        self.analyze_labels()


class Graph2Optimizer:
    def __init__(
        self,
        graph_pt: Path,
        ontology_owl_path: Path,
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
        random_state: int = 42,
        quick_eval: bool = False,
        fixed_leiden_resolution: float | None = None,
        wide_search: bool = False,
        target_search: bool = False,
        clustering_score_mode: str = "kmeans_improvement",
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
        fixed_artifact_dir: Path | None = None,
        classification_selection_split: str = "test",
        clustering_selection_split: str = "all",
        zero_shot_selection_split: str = "all",
        stage1_repeats: int | None = None,
    ):
        self.graph_pt = graph_pt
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
        self.clustering_score_mode = clustering_score_mode
        self.target_ari = target_ari
        self.target_ami = target_ami
        self.stretch_ari = stretch_ari
        self.stretch_ami = stretch_ami
        self.clustering_ari_weight = clustering_ari_weight
        self.clustering_ami_weight = clustering_ami_weight
        self.target_penalty_weight = target_penalty_weight
        self.target_bonus_weight = target_bonus_weight
        self.stretch_penalty_weight = stretch_penalty_weight
        self.cell_type_threshold = cell_type_threshold
        self.cell_type_threshold_weight = cell_type_threshold_weight
        self.classification_objective_mode = classification_objective_mode
        self.classification_average_threshold = classification_average_threshold
        self.classification_average_threshold_weight = classification_average_threshold_weight
        self.classification_selection_split = classification_selection_split
        self.clustering_selection_split = clustering_selection_split
        self.zero_shot_selection_split = zero_shot_selection_split
        self._last_fixed_clustering_key: str | None = None
        self._last_fixed_clustering_edges: torch.Tensor | None = None
        self.stage1_repeats = stage1_repeats

        if single_task == "all":
            single_task = None
        self.single_task = single_task if single_task not in (None, "", "None") else None

        print("=" * 80)
        print("Graph2 Optimizer initialization")
        print("=" * 80)
        print(f"Graph file: {graph_pt}")
        print(f"Ontology file: {ontology_owl_path}")
        print(f"Output directory: {output_dir}")
        print(f"Device: {self.device}")
        print(f"Single-task mode: {self.single_task}")
        print(f"Quick evaluation: {self.quick_eval}")
        print(f"Fixed Leiden resolution: {self.fixed_leiden_resolution}")
        print(f"Wide search space: {self.wide_search}")
        print(f"Target search space: {self.target_search}")
        print(f"Clustering score mode: {self.clustering_score_mode}")
        if self.cell_type_threshold is not None:
            print(
                "Cell type threshold score: "
                f"threshold={self.cell_type_threshold}, weight={self.cell_type_threshold_weight}"
            )
        print(f"Classification objective mode: {self.classification_objective_mode}")
        if self.classification_average_threshold is not None:
            print(
                "Classification average threshold score: "
                f"threshold={self.classification_average_threshold}, "
                f"weight={self.classification_average_threshold_weight}"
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
        self.organ_cells_map = collect_organ_cells(self.base_graph)
        self.ontology_graph = load_ontology_graph(ontology_owl_path)
        self.fixed_protocol: FixedOptunaProtocol | None = None
        if fixed_artifact_dir is not None:
            self.fixed_protocol = load_fixed_optuna_protocol(self.base_graph.obs, fixed_artifact_dir)
            audit_path = write_fixed_protocol_audit(self.fixed_protocol, self.output_dir)
            print(f"Fixed evaluation protocol: {self.fixed_protocol.artifact_dir}")
            print(f"Fixed protocol audit: {audit_path}")
            print(json.dumps(self.fixed_protocol.audit, ensure_ascii=False, indent=2))

        print("\nGraph and organ information:")
        print(f"  Node count: {self.base_graph.num_nodes}")
        print(f"  Feature dimension: {self.base_graph.x.shape[1]}")
        print(f"  Organ distribution: {Counter(self.cell_metadata['organ'])}")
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
            self.cell_classifier = Graph2CellGraphClassifier(self.cell_metadata)
        if self.single_task in (None, "zero_shot"):
            self.zero_shot_predictor = Graph2ZeroShotPredictor(self.cell_metadata)

        if self.single_task == "clustering" and self.clustering_score_mode == "ari":
            self.kmeans_baseline = {"ari": 0.0, "ami": 0.0, "n_clusters": 0}
        else:
            print("\nComputing k-means baseline...")
            self.kmeans_baseline = self._compute_kmeans_baseline()

        self.search_space = self.build_task_specific_search_space()
        print("\nTask-specific search space:")
        print(json.dumps(self.describe_search_space(), ensure_ascii=False, indent=2))

        if self.single_task in (None, "classification"):
            self.precompute_classification_splits()
        if self.single_task in (None, "zero_shot"):
            self.precompute_zero_shot_mlp_baselines()
        print("=" * 80)

    def build_task_specific_search_space(self) -> Dict[str, Any]:
        """Set more focused search spaces for different tasks based on historical results."""
        # All-task mode keeps a wider search space, while single-task mode narrows around historical best regions.
        node_count = int(self.base_graph.num_nodes)
        default_space: Dict[str, Any] = {
            "intra_organ_k": (5, 30),
            "ontology_top_k": (100, max(1000, int(node_count * 5)), True),
            "ontology_max_distance": (1, 3),
        }
        if self.single_task == "classification":
            if self.target_search:
                return {
                    "intra_organ_k": {"choices": [1, 2, 3, 4, 5, 6, 7, 8]},
                    "ontology_top_k": (0, 120, False),
                    "ontology_max_distance": {"choices": [1, 2]},
                }
            if self.wide_search:
                return {
                    "intra_organ_k": (1, 20),
                    "ontology_top_k": (0, max(1000, int(node_count * 2)), False),
                    "ontology_max_distance": {"choices": [1, 2, 3]},
                }
            return {
                "intra_organ_k": (5, 10),
                "ontology_top_k": (50, max(200, int(node_count * 0.5)), True),
                "ontology_max_distance": {"choices": [1]},
            }
        if self.single_task == "zero_shot":
            return {
                "intra_organ_k": (25, 29),
                "ontology_top_k": (500, max(2000, int(node_count * 2)), True),
                "ontology_max_distance": {"choices": [1]},
            }
        if self.single_task == "clustering":
            if self.clustering_score_mode == "ari_ami":
                # Expanded around the 2026-05-06 graph2 ARI/AMI high-scoring band:
                # intra_organ_k=25/26 and ontology_top_k~=46.2k.
                return {
                    "intra_organ_k": (23, 29),
                    "ontology_top_k": (38000, 52000, False),
                    "ontology_max_distance": {"choices": [1, 2, 3]},
                }

            if self.clustering_score_mode == "ari":
                if self.target_search:
                    return {
                        "intra_organ_k": (26, 29),
                        "ontology_top_k": (40000, 45000, False),
                        "ontology_max_distance": {"choices": [2]},
                    }

                if self.wide_search:
                    return {
                        "intra_organ_k": (20, 32),
                        "ontology_top_k": (30000, 47000, False),
                        "ontology_max_distance": {"choices": [1, 2, 3]},
                    }

                # Narrowed to high-ARI regions based on existing graph2 clustering logs:
                # - intra_organ_k mainly concentrated in 24-30
                # - ontology_top_k is more stable in the 3.6e4-4.7e4 range
                # - ontology_max_distance mainly uses 2
                return {
                    "intra_organ_k": (24, 30),
                    "ontology_top_k": (36000, 47000, False),
                    "ontology_max_distance": {"choices": [2]},
                }

            if self.target_search:
                return {
                    # Pursue both ARI and AMI around the current graph2 best region,
                    # with enough room to test whether denser ontology links help AMI.
                    "intra_organ_k": (23, 29),
                    "ontology_top_k": (38000, 52000, False),
                    "ontology_max_distance": {"choices": [1, 2, 3]},
                }

            if self.wide_search:
                return {
                    "intra_organ_k": (15, 40),
                    "ontology_top_k": (8000, max(45000, int(node_count * 8)), True),
                    "ontology_max_distance": {"choices": [1, 2, 3]},
                }

            # 2026-04-20 graph2 clustering 1000-trial top-k run:
            # top-30 trials all used ontology_max_distance=2 and
            # ontology_top_k around 2.1e4-3.4e4, with intra_organ_k
            # concentrated at 23/26/27/30.
            return {
                "intra_organ_k": {"choices": [23, 26, 27, 30]},
                "ontology_top_k": (21000, max(35000, int(node_count * 6)), True),
                "ontology_max_distance": {"choices": [2]},
            }
        return default_space

    def describe_search_space(self) -> Dict[str, Any]:
        readable: Dict[str, Any] = {}
        for key, value in self.search_space.items():
            if isinstance(value, dict) and "choices" in value:
                readable[key] = value["choices"]
            else:
                readable[key] = value
        return readable

    def get_classification_epochs(self) -> int:
        return self.classification_epochs if self.classification_epochs is not None else (60 if self.quick_eval else 100)

    def get_zero_shot_epochs(self) -> int:
        return self.zero_shot_epochs if self.zero_shot_epochs is not None else (60 if self.quick_eval else 100)

    def get_classification_hidden_dim(self) -> int:
        return 32 if self.quick_eval else 128

    def get_classification_task_names(self) -> List[str]:
        return list(self.task_types.keys())

    def clone_graph(self, graph_data: Data) -> Data:
        clone = Data(
            x=graph_data.x.clone(),
            edge_index=graph_data.edge_index.clone() if graph_data.edge_index is not None else torch.empty((2, 0), dtype=torch.long),
            num_nodes=graph_data.num_nodes,
        )
        if hasattr(graph_data, "edge_type"):
            clone.edge_type = graph_data.edge_type.clone()
        if hasattr(graph_data, "edge_organ_pair_id"):
            clone.edge_organ_pair_id = graph_data.edge_organ_pair_id.clone()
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

    def make_edge_args(self, params: Dict[str, Any]) -> SimpleNamespace:
        return SimpleNamespace(
            graph_pt=self.graph_pt,
            ontology_owl_path=self.ontology_owl_path,
            output_dir=self.output_dir,
            intra_organ_k=int(params["intra_organ_k"]),
            ontology_top_k=int(params["ontology_top_k"]),
            ontology_sample_ratio=None,
            ontology_min_distance=1,
            ontology_max_distance=int(params["ontology_max_distance"]),
            max_ontology_degree_per_node=None,
            random_state=self.random_state,
            overwrite=True,
        )

    def build_edges_with_params(self, params: Dict[str, Any]) -> Tuple[Data, Dict[str, Any]]:
        edge_args = self.make_edge_args(params)
        edge_bundle = build_edge_bundle(
            graph_data=self.base_graph,
            organ_cells_map=self.organ_cells_map,
            args=edge_args,
            ontology_graph=self.ontology_graph,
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
        temp_graph.edge_organ_pair_id = edge_bundle["edge_organ_pair_id"].clone()
        temp_graph.edge_type_mapping = {value: key for key, value in EDGE_TYPE_TO_ID.items()}
        temp_graph.obs = self.base_graph.obs
        return temp_graph

    def precompute_classification_splits(self) -> None:
        if self.cell_classifier is None:
            return
        print("\nPrecomputing classification labels and train/val/test splits without running the MLP baseline...")

        for task_name in self.get_classification_task_names():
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
                    mlp_acc = self.zero_shot_predictor.train_and_evaluate(
                        base_graph,
                        split_info,
                        "MLP",
                        epochs=epochs,
                    )
                self.zero_shot_cache[task_type] = {
                    "split_info": split_info,
                    "mlp_acc": mlp_acc,
                    "valid": valid,
                }
                print(f"  {task_type}: MLP={mlp_acc:.4f}")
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

        for task_name in self.get_classification_task_names():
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
                            eval_graph, labels, train_idx, val_idx, model, epochs=epochs, lr=0.01, verbose=False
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
                    results[task_type] = {"MLP": float(cache["mlp_acc"]) if cache else 0.0, "GCN": 0.0, "GAT": 0.0}
                    continue
                split_info = cache["split_info"]

                if graph_data.edge_index is None:
                    graph_data.edge_index = torch.empty((2, 0), dtype=torch.long)

                epochs = self.get_zero_shot_epochs()
                task_results = {
                    "MLP": float(cache["mlp_acc"]),
                    "GCN": 0.0,
                    "GAT": 0.0,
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
                    task_results["GCN"] = self.zero_shot_predictor.train_and_evaluate(
                        eval_graph, split_info, "GCN", epochs=epochs, verbose=False
                    )
                    set_global_seed(self.current_eval_seed + 1001)
                    task_results["GAT"] = self.zero_shot_predictor.train_and_evaluate(
                        eval_graph, split_info, "GAT", epochs=epochs, verbose=False
                    )
                results[task_type] = task_results
                print(f"  {task_results}")
            except Exception as exc:
                print(f"Evaluating {task_type} zero-shot failed: {exc}")
                mlp_acc = float(self.zero_shot_cache.get(task_type, {}).get("mlp_acc", 0.0))
                results[task_type] = {"MLP": mlp_acc, "GCN": 0.0, "GAT": 0.0}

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

            has_edges = graph_data.edge_index is not None and graph_data.edge_index.size(1) > 0
            if classification_results is not None:
                for task_name in self.get_classification_task_names():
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
                    best_graph_score = max(
                        float(task_results.get("GCN", 0.0)),
                        float(task_results.get("GAT", 0.0)),
                    )
                    zero_shot_total += best_graph_score
                    zero_shot_count += 1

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
                cell_type_threshold_component = (
                    float(self.cell_type_threshold_weight) * cell_type_threshold_margin
                )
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
        intra_organ_spec = self.search_space["intra_organ_k"]
        if isinstance(intra_organ_spec, dict) and "choices" in intra_organ_spec:
            intra_organ_k = trial.suggest_categorical("intra_organ_k", intra_organ_spec["choices"])
        else:
            intra_organ_k = trial.suggest_int("intra_organ_k", *intra_organ_spec)

        top_k_low, top_k_high, top_k_log = self.search_space["ontology_top_k"]
        if top_k_log:
            ontology_top_k = trial.suggest_int("ontology_top_k", top_k_low, top_k_high, log=True)
        else:
            ontology_top_k = trial.suggest_int("ontology_top_k", top_k_low, top_k_high)

        distance_spec = self.search_space["ontology_max_distance"]
        if isinstance(distance_spec, dict) and "choices" in distance_spec:
            ontology_max_distance = trial.suggest_categorical("ontology_max_distance", distance_spec["choices"])
        else:
            ontology_max_distance = trial.suggest_int("ontology_max_distance", *distance_spec)

        return {
            "intra_organ_k": int(intra_organ_k),
            "ontology_top_k": int(ontology_top_k),
            "ontology_max_distance": ontology_max_distance,
        }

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
        return f"ontology_max_distance={int(params['ontology_max_distance'])}"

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

    def get_clustering_initial_trials(self) -> List[Dict[str, Any]]:
        """Historical graph2 clustering params used to warm-start TPE."""
        if self.single_task != "clustering" or self.clustering_score_mode not in {"ari", "ari_ami", "target"}:
            return []
        if self.clustering_score_mode in {"ari_ami", "target"}:
            return [
                {
                    "intra_organ_k": 26,
                    "ontology_top_k": 46198,
                    "ontology_max_distance": 2,
                },
                {
                    "intra_organ_k": 25,
                    "ontology_top_k": 46308,
                    "ontology_max_distance": 2,
                },
                {
                    "intra_organ_k": 27,
                    "ontology_top_k": 42801,
                    "ontology_max_distance": 2,
                },
                {
                    "intra_organ_k": 27,
                    "ontology_top_k": 29011,
                    "ontology_max_distance": 2,
                },
            ]
        return [
            {
                "intra_organ_k": 27,
                "ontology_top_k": 42801,
                "ontology_max_distance": 2,
            },
            {
                "intra_organ_k": 26,
                "ontology_top_k": 40500,
                "ontology_max_distance": 2,
            },
            {
                "intra_organ_k": 28,
                "ontology_top_k": 43800,
                "ontology_max_distance": 2,
            },
            {
                "intra_organ_k": 29,
                "ontology_top_k": 42000,
                "ontology_max_distance": 2,
            },
        ]

    def enqueue_initial_trials(self, study: optuna.study.Study) -> None:
        initial_trials = self.get_clustering_initial_trials()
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
            "checkpoint_every": int(getattr(self, 'checkpoint_every', 1)),
            "storage_path": str((self.output_dir / 'optuna_study.db').resolve()),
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

        if force_csv or (finished_trials > 0 and finished_trials % int(getattr(self, 'checkpoint_every', 1)) == 0):
            study.trials_dataframe().to_csv(self.output_dir / "trials.csv", index=False)

    def stage1_checkpoint_callback(self, study: optuna.study.Study, trial: optuna.trial.Trial) -> None:
        self.write_stage1_progress(
            study,
            target_trials=int(getattr(self, 'target_stage1_trials', 0)),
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
            for attribute in ("edge_type", "edge_organ_pair_id", "edge_type_mapping"):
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
        print(f"\n=== Starting Graph2 optimization ({n_trials} trials) ===")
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
            study_name="graph2_optuna",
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
            plt.title("Graph2 Optimization History")
            plt.savefig(results_dir / "optimization_history.png", dpi=300, bbox_inches="tight")
            plt.close()
        except Exception as exc:
            print(f"Could not create optimization history plot: {exc}")

        try:
            values = [trial.value for trial in study.trials if trial.value is not None]
            if len(set(values)) > 1:
                from optuna.visualization.matplotlib import plot_param_importances

                fig = plot_param_importances(study)
                plt.title("Graph2 Parameter Importance")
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
    print("Graph2 Optuna graph optimization")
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
    print(f"- Output directory: {args.output_dir}")
    print(f"- Fixed reference seed: {args.seed}")
    print(
        f"- 3-stage strategy: Stage1={args.n_trials} trials / "
        f"Stage2 top-{args.stage2_top_k} x {args.stage2_repeats} seeds / "
        f"Stage3 top-{args.stage3_top_k} x {args.stage3_repeats} seeds"
    )
    print(f"- Checkpoint every: {args.checkpoint_every} trials")
    print(f"- Fixed Leiden resolution: {args.fixed_leiden_resolution}")
    print(f"- Wide search space: {args.wide_search}")
    print(f"- Target search space: {args.target_search}")
    print(f"- Clustering score mode: {args.clustering_score_mode}")
    print(f"- Classification objective mode: {args.classification_objective_mode}")
    print(f"- Classification average threshold: {args.classification_average_threshold}")
    print(f"- Cell type threshold: {args.cell_type_threshold}")
    print(f"- Fixed artifact protocol: {args.fixed_artifact_dir}")
    print(f"- Classification selection split: {args.classification_selection_split}")
    print(f"- Clustering selection split: {args.clustering_selection_split}")
    print(f"- Zero-shot selection split: {args.zero_shot_selection_split}")

    optimizer = Graph2Optimizer(
        graph_pt=args.graph_pt,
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
        random_state=args.seed,
        quick_eval=args.quick_eval,
        fixed_leiden_resolution=args.fixed_leiden_resolution,
        wide_search=args.wide_search,
        target_search=args.target_search,
        clustering_score_mode=args.clustering_score_mode,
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
        fixed_artifact_dir=args.fixed_artifact_dir,
        classification_selection_split=args.classification_selection_split,
        clustering_selection_split=args.clustering_selection_split,
        zero_shot_selection_split=args.zero_shot_selection_split,
        stage1_repeats=args.stage1_repeats,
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
