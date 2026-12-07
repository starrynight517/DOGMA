from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


DOGMA_ROOT = Path(__file__).resolve().parents[3] / "data"
DEFAULT_GO_OBO_PATH = DOGMA_ROOT / "dogma_code" / "graph2" / "go-basic.obo"
DEFAULT_GENE_INFO_PATH = DOGMA_ROOT / "resources" / "go" / "gene_info.gz"
DEFAULT_GENE2GO_PATH = DOGMA_ROOT / "resources" / "go" / "gene2go.gz"


@dataclass(frozen=True)
class PipelineConfig:
    data_root: Path
    ontology_path: Path
    output_root: Path
    seed: int = 42
    mnn_k: int = 15
    support_k: int = 20
    cross_k: int = 8
    ontology_k: int = 8
    ontology_max_distance: int = 2
    max_bridge_genes: int = 1200
    bridge_components: int = 40
    bridge_gene_min_cells: int = 3
    divergence_tau_mya: float = 45.0
    posterior_samples: int = 96
    posterior_temperature: float = 0.7
    outlier_prior: float = 0.08
    posterior_mass_keep: float = 0.995
    min_edges_per_source: int = 3
    zero_shot_seen_ratio: float = 0.60
    # Fraction of the eligible paper-training references whose labels may be
    # consumed by ontology construction.  A value of 1.0 preserves the full
    # paper training split; lower values are used by the Figure 4 data audit.
    reference_cell_ratio: float = 1.0
    ontology_visibility_protocol: str = "shared_strict"
    ontology_edge_dropout: float = 0.0
    ontology_dropout_seed: int = 2401
    pca_feature_dim: int = 100
    go_hvg: int = 200
    go_feature_dim: int = 200
    go_obo_path: Path = DEFAULT_GO_OBO_PATH
    gene_info_path: Path = DEFAULT_GENE_INFO_PATH
    gene2go_path: Path = DEFAULT_GENE2GO_PATH
    cross_control_mode: str = "none"
    cross_budget_rho: float = 4.0
    cross_max_degree: int = 8
    cross_cluster_top_k: int = 2
    cross_cluster_min_score: float = 0.0
    cross_cluster_min_support: int = 1
    cross_pair_budget_mode: str = "uniform"
    cross_selection_strategy: str = "score"
    cross_ontology_selection_weight: float = 0.0
    posterior_fusion_mode: str = "signed_logit"
    posterior_null_logit: float = 0.0
    posterior_evidence_family_mode: str = "independent"
    ontology_min_permutation_gap: float = 0.0
    soft_ontology_mode: str = "none"
    soft_ontology_temperature: float = 0.15
    soft_ontology_top_k: int = 5
    soft_ontology_min_accuracy_gap: float = 0.02
    directional_pseudotime_relations: bool = False
    pseudotime_relation_threshold: float = 0.70

    def __post_init__(self) -> None:
        if self.mnn_k < 1 or self.support_k < self.mnn_k:
            raise ValueError("support_k must be >= mnn_k >= 1")
        if not 0 < self.posterior_mass_keep <= 1:
            raise ValueError("posterior_mass_keep must be in (0, 1]")
        if self.posterior_temperature <= 0:
            raise ValueError("posterior_temperature must be positive")
        if not 0 < self.zero_shot_seen_ratio < 1:
            raise ValueError("zero_shot_seen_ratio must be in (0, 1)")
        if not 0 < self.reference_cell_ratio <= 1:
            raise ValueError("reference_cell_ratio must be in (0, 1]")
        if self.ontology_visibility_protocol not in {
            "shared_strict",
            "paper_zero_shot",
            "paper_supervised",
        }:
            raise ValueError("Unsupported ontology_visibility_protocol")
        if not 0 <= self.ontology_edge_dropout <= 1:
            raise ValueError("ontology_edge_dropout must be in [0, 1]")
        if not 1 <= self.pca_feature_dim <= 100:
            raise ValueError("pca_feature_dim must be in [1, 100]")
        if self.go_hvg < 1:
            raise ValueError("go_hvg must be positive")
        if self.go_feature_dim < 0:
            raise ValueError("go_feature_dim must be non-negative")
        if self.cross_control_mode not in {
            "none",
            "budget",
            "cluster_budget",
            "annotate_budget",
        }:
            raise ValueError("Unsupported cross_control_mode")
        if self.cross_budget_rho <= 0:
            raise ValueError("cross_budget_rho must be positive")
        if self.cross_max_degree < 1:
            raise ValueError("cross_max_degree must be positive")
        if self.cross_cluster_top_k < 1:
            raise ValueError("cross_cluster_top_k must be positive")
        if not 0 <= self.cross_cluster_min_score <= 1:
            raise ValueError("cross_cluster_min_score must be in [0, 1]")
        if self.cross_cluster_min_support < 1:
            raise ValueError("cross_cluster_min_support must be positive")
        if self.cross_pair_budget_mode not in {"uniform", "availability", "divergence"}:
            raise ValueError("Unsupported cross_pair_budget_mode")
        if self.cross_selection_strategy not in {"score", "balanced"}:
            raise ValueError("Unsupported cross_selection_strategy")
        if self.cross_ontology_selection_weight < 0:
            raise ValueError("cross_ontology_selection_weight must be non-negative")
        if self.posterior_fusion_mode not in {"legacy", "signed_logit"}:
            raise ValueError("Unsupported posterior_fusion_mode")
        if self.posterior_evidence_family_mode not in {"independent", "family_max"}:
            raise ValueError("Unsupported posterior_evidence_family_mode")
        if self.ontology_min_permutation_gap < 0:
            raise ValueError("ontology_min_permutation_gap must be non-negative")
        if self.soft_ontology_mode not in {"none", "prototype"}:
            raise ValueError("Unsupported soft_ontology_mode")
        if self.soft_ontology_temperature <= 0:
            raise ValueError("soft_ontology_temperature must be positive")
        if self.soft_ontology_top_k < 1:
            raise ValueError("soft_ontology_top_k must be positive")
        if not 0 <= self.soft_ontology_min_accuracy_gap <= 1:
            raise ValueError("soft_ontology_min_accuracy_gap must be in [0, 1]")
        if not 0.5 <= self.pseudotime_relation_threshold < 1:
            raise ValueError("pseudotime_relation_threshold must be in [0.5, 1)")

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        for key, value in list(result.items()):
            if isinstance(value, Path):
                result[key] = str(value.resolve())
        return result


DEFAULT_DIVERGENCE_TIMES_MYA: dict[tuple[str, str], float] = {
    tuple(sorted(("Homo_sapiens", "Pan_troglodytes"))): 6.5,
    tuple(sorted(("Homo_sapiens", "Macaca_mulatta"))): 29.0,
    tuple(sorted(("Homo_sapiens", "Callithrix_jacchus"))): 43.0,
    tuple(sorted(("Homo_sapiens", "Mus_musculus"))): 90.0,
    tuple(sorted(("Pan_troglodytes", "Callithrix_jacchus"))): 43.0,
    tuple(sorted(("Pan_troglodytes", "Mus_musculus"))): 94.0,
    tuple(sorted(("Macaca_mulatta", "Callithrix_jacchus"))): 14.0,
    tuple(sorted(("Macaca_mulatta", "Mus_musculus"))): 91.0,
    tuple(sorted(("Callithrix_jacchus", "Mus_musculus"))): 91.0,
}


def divergence_time(species_a: str, species_b: str) -> float:
    if species_a == species_b:
        return 0.0
    return DEFAULT_DIVERGENCE_TIMES_MYA.get(tuple(sorted((species_a, species_b))), 100.0)
