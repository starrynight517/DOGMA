"""Command-line entry points for building, validating, and auditing DOGMA artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dogma.config import (
    DEFAULT_GENE2GO_PATH,
    DEFAULT_GENE_INFO_PATH,
    DEFAULT_GO_OBO_PATH,
    PipelineConfig,
)
from dogma.data.qc import scan_capabilities
from dogma.freeze.artifact import FrozenTransportGraph
from dogma.freeze.validator import validate_artifact
from dogma.pipeline import build_benchmark_artifact


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOGMA_PROJECT_ROOT = PROJECT_ROOT.parent
DEFAULT_DATA_ROOT = DOGMA_PROJECT_ROOT / "data" / "datasets_sampled_leiden"
DEFAULT_ONTOLOGY = DOGMA_PROJECT_ROOT / "data" / "cl.owl"
DEFAULT_GRAPH2_ONTOLOGY = DOGMA_PROJECT_ROOT / "data" / "hcao.owl"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs"


def _base_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build and inspect DOGMA transport graphs for sampled datasets"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan = subparsers.add_parser("scan", help="Audit local modality capabilities")
    scan.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    scan.add_argument("--output", type=Path)

    build = subparsers.add_parser("build", help="Build one frozen posterior artifact")
    build.add_argument("--benchmark", choices=("graph1", "graph2", "graph3"), required=True)
    _add_pipeline_arguments(build)
    build.add_argument("--output-dir", type=Path)

    run_all = subparsers.add_parser("run-all", help="Build all three DOGMA benchmark artifacts")
    _add_pipeline_arguments(run_all)

    validate = subparsers.add_parser("validate", help="Validate a frozen artifact")
    validate.add_argument("artifact", type=Path)
    validate.add_argument("--skip-hashes", action="store_true")

    audit = subparsers.add_parser("audit-edge", help="Print one edge and all evidence attribution")
    audit.add_argument("artifact", type=Path)
    audit.add_argument("edge_id")
    audit.add_argument("--skip-hashes", action="store_true")

    benchmark = subparsers.add_parser("benchmark", help="Run frozen DOGMA versus MNN evaluations")
    benchmark.add_argument("artifacts", nargs="+", type=Path)
    benchmark.add_argument("--output-dir", type=Path, required=True)
    benchmark.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    benchmark.add_argument("--epochs", type=int, default=100)
    benchmark.add_argument("--device", default="cuda:0")
    benchmark.add_argument(
        "--model-type",
        choices=(
            "gcn",
            "gatv2",
            "gatv2_relation",
            "transport",
            "transport_basis",
        ),
        default="gcn",
    )
    benchmark.add_argument(
        "--edge-mode",
        choices=("symmetric", "directed_scalar", "directed_relation", "directed_uncertainty"),
        default="symmetric",
    )
    benchmark.add_argument("--learning-rate", type=float, default=0.01)
    benchmark.add_argument("--cross-relation-scale", type=float, default=1.0)
    benchmark.add_argument("--bridge-relation-scale", type=float, default=1.0)
    benchmark.add_argument(
        "--metadata-loss",
        choices=(
            "cross_entropy",
            "balanced_cross_entropy",
            "label_smoothing",
            "balanced_label_smoothing",
            "balanced_focal",
        ),
        default="cross_entropy",
    )
    return parser


def _add_pipeline_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--ontology", type=Path, default=DEFAULT_ONTOLOGY)
    parser.add_argument(
        "--graph2-ontology",
        type=Path,
        default=DEFAULT_GRAPH2_ONTOLOGY,
        help="HCA ontology used for graph2; graph1/graph3 use --ontology.",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mnn-k", type=int, default=15)
    parser.add_argument("--support-k", type=int, default=20)
    parser.add_argument("--cross-k", type=int, default=8)
    parser.add_argument("--posterior-samples", type=int, default=96)
    parser.add_argument("--pca-feature-dim", type=int, default=100)
    parser.add_argument("--go-hvg", type=int, default=200)
    parser.add_argument("--go-feature-dim", type=int, default=200)
    parser.add_argument("--reference-cell-ratio", type=float, default=1.0)
    parser.add_argument(
        "--ontology-visibility-protocol",
        choices=("shared_strict", "paper_zero_shot", "paper_supervised"),
        default="shared_strict",
    )
    parser.add_argument("--ontology-edge-dropout", type=float, default=0.0)
    parser.add_argument("--ontology-dropout-seed", type=int, default=2401)
    parser.add_argument("--go-obo-path", type=Path, default=DEFAULT_GO_OBO_PATH)
    parser.add_argument("--gene-info-path", type=Path, default=DEFAULT_GENE_INFO_PATH)
    parser.add_argument("--gene2go-path", type=Path, default=DEFAULT_GENE2GO_PATH)
    parser.add_argument(
        "--cross-control-mode",
        choices=("none", "budget", "cluster_budget", "annotate_budget"),
        default="none",
    )
    parser.add_argument("--cross-budget-rho", type=float, default=4.0)
    parser.add_argument("--cross-max-degree", type=int, default=8)
    parser.add_argument("--cross-cluster-top-k", type=int, default=2)
    parser.add_argument("--cross-cluster-min-score", type=float, default=0.0)
    parser.add_argument("--cross-cluster-min-support", type=int, default=1)
    parser.add_argument(
        "--cross-pair-budget-mode",
        choices=("uniform", "availability", "divergence"),
        default="uniform",
    )
    parser.add_argument(
        "--cross-selection-strategy",
        choices=("score", "balanced"),
        default="score",
    )
    parser.add_argument("--cross-ontology-selection-weight", type=float, default=0.0)
    parser.add_argument(
        "--posterior-fusion-mode",
        choices=("legacy", "signed_logit"),
        default="signed_logit",
    )
    parser.add_argument("--posterior-temperature", type=float, default=0.7)
    parser.add_argument("--posterior-null-logit", type=float, default=0.0)
    parser.add_argument("--posterior-mass-keep", type=float, default=0.995)
    parser.add_argument(
        "--posterior-evidence-family-mode",
        choices=("independent", "family_max"),
        default="independent",
    )
    parser.add_argument("--ontology-min-permutation-gap", type=float, default=0.0)
    parser.add_argument(
        "--soft-ontology-mode", choices=("none", "prototype"), default="none"
    )
    parser.add_argument("--soft-ontology-temperature", type=float, default=0.15)
    parser.add_argument("--soft-ontology-top-k", type=int, default=5)
    parser.add_argument("--soft-ontology-min-accuracy-gap", type=float, default=0.02)
    parser.add_argument("--directional-pseudotime-relations", action="store_true")
    parser.add_argument("--pseudotime-relation-threshold", type=float, default=0.70)


def _config(args: argparse.Namespace, benchmark: str) -> PipelineConfig:
    return PipelineConfig(
        data_root=args.data_root,
        ontology_path=(args.graph2_ontology if benchmark == "graph2" else args.ontology),
        output_root=args.output_root,
        seed=args.seed,
        mnn_k=args.mnn_k,
        support_k=args.support_k,
        cross_k=args.cross_k,
        posterior_samples=args.posterior_samples,
        pca_feature_dim=args.pca_feature_dim,
        go_hvg=args.go_hvg,
        go_feature_dim=args.go_feature_dim,
        reference_cell_ratio=args.reference_cell_ratio,
        ontology_visibility_protocol=args.ontology_visibility_protocol,
        ontology_edge_dropout=args.ontology_edge_dropout,
        ontology_dropout_seed=args.ontology_dropout_seed,
        go_obo_path=args.go_obo_path,
        gene_info_path=args.gene_info_path,
        gene2go_path=args.gene2go_path,
        cross_control_mode=args.cross_control_mode,
        cross_budget_rho=args.cross_budget_rho,
        cross_max_degree=args.cross_max_degree,
        cross_cluster_top_k=args.cross_cluster_top_k,
        cross_cluster_min_score=args.cross_cluster_min_score,
        cross_cluster_min_support=args.cross_cluster_min_support,
        cross_pair_budget_mode=args.cross_pair_budget_mode,
        cross_selection_strategy=args.cross_selection_strategy,
        cross_ontology_selection_weight=args.cross_ontology_selection_weight,
        posterior_fusion_mode=args.posterior_fusion_mode,
        posterior_temperature=args.posterior_temperature,
        posterior_null_logit=args.posterior_null_logit,
        posterior_mass_keep=args.posterior_mass_keep,
        posterior_evidence_family_mode=args.posterior_evidence_family_mode,
        ontology_min_permutation_gap=args.ontology_min_permutation_gap,
        soft_ontology_mode=args.soft_ontology_mode,
        soft_ontology_temperature=args.soft_ontology_temperature,
        soft_ontology_top_k=args.soft_ontology_top_k,
        soft_ontology_min_accuracy_gap=args.soft_ontology_min_accuracy_gap,
        directional_pseudotime_relations=args.directional_pseudotime_relations,
        pseudotime_relation_threshold=args.pseudotime_relation_threshold,
    )


def main() -> None:
    args = _base_parser().parse_args()
    if args.command == "scan":
        result = scan_capabilities(args.data_root).to_dict()
        text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
        print(text, end="")
        return
    if args.command == "validate":
        print(
            json.dumps(
                validate_artifact(args.artifact, verify_hashes=not args.skip_hashes),
                indent=2,
                sort_keys=True,
            )
        )
        return
    if args.command == "audit-edge":
        artifact = FrozenTransportGraph.load(
            args.artifact, verify_hashes=not args.skip_hashes
        )
        print(json.dumps(artifact.audit_edge(args.edge_id), indent=2, default=str))
        return
    if args.command == "benchmark":
        from dogma.downstream.evaluation import run_benchmarks

        result = run_benchmarks(
            args.artifacts,
            args.output_dir,
            seeds=args.seeds,
            epochs=args.epochs,
            device_name=args.device,
            model_type=args.model_type,
            metadata_loss=args.metadata_loss,
            learning_rate=args.learning_rate,
            edge_mode=args.edge_mode,
            cross_relation_scale=args.cross_relation_scale,
            bridge_relation_scale=args.bridge_relation_scale,
        )
        print(json.dumps(result["paper_table"], indent=2))
        return
    if args.command == "build":
        result = build_benchmark_artifact(
            args.benchmark, _config(args, args.benchmark), output_dir=args.output_dir
        )
        print(json.dumps(result["validation"], indent=2, sort_keys=True))
        return
    if args.command == "run-all":
        result = {
            benchmark: build_benchmark_artifact(
                benchmark, _config(args, benchmark)
            )["validation"]
            for benchmark in ("graph1", "graph2", "graph3")
        }
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
