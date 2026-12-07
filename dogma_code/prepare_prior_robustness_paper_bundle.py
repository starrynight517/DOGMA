#!/usr/bin/env python3
"""Prepare an audited, retention-free prior-robustness paper bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AGGREGATE_DIR = (
    PROJECT_ROOT / "runs" / "pca100_go200_multimask_robustness_v2" / "aggregate"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs" / "prior_robustness_paper_bundle_20260728"
EXPECTED_MASKS = (2401, 3401, 4401, 5401, 6401, 7401)
EXPECTED_SEEDS = tuple(range(42, 52))
BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 260_728
GRAPHS = ("graph1", "graph2", "graph3")
ACTIVE_PRIORS = {
    "graph1": ("cross_expression", "evolution", "ontology", "within_expression"),
    "graph2": ("cross_expression", "ontology", "within_expression"),
    "graph3": (
        "cross_expression",
        "evolution",
        "ontology",
        "pseudotime",
        "within_expression",
    ),
}
PRIOR_LABELS = {
    "cross_expression": "Cross-expression",
    "evolution": "Evolution",
    "ontology": "Ontology",
    "pseudotime": "Pseudotime",
    "within_expression": "Within-expression",
}


RUN_INVENTORY = (
    {
        "run": "runs/pca100_go200_multimask_robustness_v2",
        "protocol_family": "PCA100+GO200 fixed-retained-support stress",
        "coverage": "G1/G2/G3; clustering 6 masks x 10 seeds; neural endpoints 1 mask x 10 seeds",
        "status": "complete_mixed_scope",
        "paper_role": "PRIMARY_MAIN_TEXT_CLUSTERING_ONLY",
        "reason": "Current main-table representation; only clustering covers perturbation-mask uncertainty.",
    },
    {
        "run": "runs/dogma_comprehensive_ablation_prior_robustness_v1",
        "protocol_family": "PCA50+GO200 fixed-support comprehensive matrix",
        "coverage": "267 conditions; zero-shot 2670/2670; clustering 2130/2130; mask 2401",
        "status": "complete_single_mask",
        "paper_role": "DISCOVERY_APPENDIX",
        "reason": "Broad stress coverage but intervals omit perturbation-mask uncertainty.",
    },
    {
        "run": "runs/dogma_anomaly_recheck_v1/anomaly_recheck_analysis",
        "protocol_family": "Targeted anomaly replication",
        "coverage": "10 primary masks; 15 distinguishable evolution maps; model-seed holdout",
        "status": "audited_replication_complete",
        "paper_role": "NEGATIVE_REPLICATION_APPENDIX",
        "reason": "Five unusual composite claims were not supported; not a broad robustness matrix.",
    },
    {
        "run": "runs/fig4_paper_protocol_pca50_v3/results/robustness",
        "protocol_family": "PCA50 topology-changing ontology dropout",
        "coverage": "G1/G2/G3; dropout 0-80%; one nested mask; 10 model seeds; 150/150 fits",
        "status": "complete_single_mask",
        "paper_role": "SEPARATE_PROTOCOL_APPENDIX",
        "reason": "Rebuilds topology and recalibrates posterior; cannot be pooled with fixed-support stress.",
    },
    {
        "run": "runs/fig4_paper_protocol_pca50_v3/results/tau_sensitivity",
        "protocol_family": "PCA50 ontology-threshold sensitivity",
        "coverage": "G1/G3; tau 1/2/3; 10 clustering seeds; 60/60 fits",
        "status": "complete",
        "paper_role": "SENSITIVITY_APPENDIX",
        "reason": "Hyperparameter sensitivity rather than prior-corruption robustness.",
    },
    {
        "run": "runs/dogma_only_locked_ablation_20260726",
        "protocol_family": "Locked DOGMA-only ablation",
        "coverage": "G1/G2/G3 downstream endpoints",
        "status": "complete",
        "paper_role": "ABLATION_NOT_ROBUSTNESS",
        "reason": "Component/readout ablation, not a perturbation-mask robustness experiment.",
    },
    {
        "run": "runs/corrupted_reference_robustness_prefrozen_20260727",
        "protocol_family": "External reference-label contamination",
        "coverage": "Donor contamination curve; reliability-weighted annotation transfer",
        "status": "complete_all_decision_gates_failed",
        "paper_role": "SEPARATE_NEGATIVE_MECHANISM_APPENDIX",
        "reason": "Reliability estimator detects dirty donors but does not improve downstream prediction.",
    },
    {
        "run": "runs/dogma_main_table_prior_ladder_v1",
        "protocol_family": "Post-hoc cumulative prior ladder",
        "coverage": "Deterministic zero-shot; base/GO/GO+ontology/native-all",
        "status": "complete_post_hoc",
        "paper_role": "EXCLUDE_FROM_ROBUSTNESS",
        "reason": "Prior-access ablation, not corruption robustness; explicitly post-hoc.",
    },
    {
        "run": "runs/matched_prior_baseline_fairness_v1",
        "protocol_family": "Common-GCN prior-access fairness diagnostic",
        "coverage": "Matched baseline adapters",
        "status": "superseded",
        "paper_role": "EXCLUDE",
        "reason": "Artifact labels itself superseded and is not aligned with the headline table.",
    },
    {
        "run": "runs/corrected_main_table_prior_fairness_v1",
        "protocol_family": "Corrected main-table prior-access fairness",
        "coverage": "Eligible baseline methods and audited non-numeric methods",
        "status": "complete",
        "paper_role": "BASELINE_FAIRNESS_NOT_ROBUSTNESS",
        "reason": "Controls information access; does not apply matched corruption curves.",
    },
    {
        "run": "runs/pca100_go200_multimask_robustness_v1",
        "protocol_family": "Early PCA100 multimask attempt",
        "coverage": "Smoke/partial Graph1 artifacts; no formal aggregate",
        "status": "superseded_by_v2",
        "paper_role": "EXCLUDE",
        "reason": "Incomplete predecessor of the current v2 aggregate.",
    },
    {
        "run": "runs/fig4_paper_protocol_pca50_v1; runs/fig4_paper_protocol_pca50_v2; runs/fig4_robustness_data_efficiency",
        "protocol_family": "Early Figure 4 runs",
        "coverage": "Partial artifacts retained after code-hash guard failures",
        "status": "failed_code_hash_guard_superseded_by_pca50_v3",
        "paper_role": "EXCLUDE",
        "reason": "Concurrent source changes triggered code-hash guards; only the complete PCA50 v3 run is citable.",
    },
    {
        "run": "runs/dogma_comprehensive_ablation_prior_robustness_v1_aborted_*; runs/dogma_comprehensive_ablation_prior_robustness_v1_*smoke*; runs/dogma_comprehensive_ablation_prior_robustness_v1_quarantine_*",
        "protocol_family": "Aborted, quarantined, and smoke comprehensive runs",
        "coverage": "Protocol development only",
        "status": "invalid_or_nonformal",
        "paper_role": "EXCLUDE",
        "reason": "Runner mutation, late writer, smoke settings, or incomplete protocol.",
    },
    {
        "run": "runs/fig4_protocol_smoke_v2; runs/fig4_runner_smoke_validation",
        "protocol_family": "Figure 4 smoke validation",
        "coverage": "One graph/condition/seed smoke checks",
        "status": "smoke",
        "paper_role": "EXCLUDE",
        "reason": "Software validation only.",
    },
    {
        "run": "runs/pca100_go200_dogma_20260726",
        "protocol_family": "PCA100+GO200 canonical graph artifacts",
        "coverage": "Frozen G1/G2/G3 posterior artifacts used by multimask v2",
        "status": "complete_source_artifact",
        "paper_role": "SOURCE_NOT_INDEPENDENT_OUTCOME",
        "reason": "Supplies the full-condition artifacts; it is not a separate robustness experiment.",
    },
    {
        "run": "runs/evolutionary_heldout_gene_transport_formal_20260726",
        "protocol_family": "Held-out-gene evolutionary topology intervention",
        "coverage": "True tree, two exhaustive wrong trees, expression-only and flat controls; five seeds",
        "status": "complete_exploratory_overall_gate_failed",
        "paper_role": "SEPARATE_NEGATIVE_TOPOLOGY_APPENDIX",
        "reason": "Wrong-tree damage is mouse-driven and evolutionary evidence does not beat expression-only DOGMA.",
    },
    {
        "run": "runs/dogma_matched_cross_edge_semantics_canonical_20260726; runs/dogma_matched_cross_edge_semantics_ontology_free_20260726",
        "protocol_family": "Matched static semantic transfer with/without ontology access",
        "coverage": "Canonical and ontology-free candidate/evidence artifacts; crossed-donor intervals",
        "status": "complete",
        "paper_role": "CIRCULARITY_CONTROL_APPENDIX",
        "reason": "Ontology-access control for a static semantic endpoint, not a corruption curve.",
    },
    {
        "run": "runs/author_cross_species_endpoint_ontology_free_20260726",
        "protocol_family": "Ontology-free author-endpoint audit",
        "coverage": "Cross-species static endpoint with ontology removed from graph construction",
        "status": "complete",
        "paper_role": "CIRCULARITY_CONTROL_APPENDIX",
        "reason": "Tests endpoint leakage/circularity rather than prior-corruption robustness.",
    },
    {
        "run": "runs/biological_edge_calibration_pca100_graph3_20260726",
        "protocol_family": "Raw-protein biological edge calibration",
        "coverage": "Graph3, 17 donors, raw CITE protein endpoint",
        "status": "complete_mixed_result",
        "paper_role": "ORTHOGONAL_VALIDATION_APPENDIX",
        "reason": "Posterior does not beat MNN but beats PCA-kNN; it is an edge-validity audit, not stress robustness.",
    },
    {
        "run": "runs/graph3_rhesus_dlpfc_fixed_external_prefrozen_20260726/POSTHOC_CELLTYPE_ROBUSTNESS.md",
        "protocol_family": "Post-hoc Cell Ontology group robustness",
        "coverage": "Two cross-species scopes; leave-one-term-out driver audit",
        "status": "complete_post_hoc_descriptive",
        "paper_role": "POSTHOC_APPLICATION_APPENDIX",
        "reason": "Explicitly does not affect frozen gates and ontology terms are not independent biological replicates.",
    },
    {
        "run": "runs/graph2_full_paired_decontx_hardened_final_20260726",
        "protocol_family": "decontX preprocessing sensitivity",
        "coverage": "Graph2 ontology-free adapter; two donors; leakage-hardened seed 42",
        "status": "complete_authoritative_specialized_run",
        "paper_role": "PREPROCESSING_SENSITIVITY_APPENDIX",
        "reason": "Different endpoint and statistical unit; cannot be pooled with core graph-prior stress.",
    },
    {
        "run": "runs/graph2_full_paired_decontx_20260726; runs/graph2_full_paired_decontx_leakage_hardened_20260726; runs/graph2_full_paired_decontx_sensitivity_seed43_20260726; runs/graph2_full_paired_decontx_sensitivity_seed44_20260726",
        "protocol_family": "Earlier decontX and post-hoc technical repetitions",
        "coverage": "Pre-hardening runs and seed 43/44 computational sensitivity",
        "status": "superseded_or_nonconfirmatory",
        "paper_role": "EXCLUDE_OR_TECHNICAL_APPENDIX_ONLY",
        "reason": "Superseded by the hardened final run; two donors and technical seeds do not establish generalization.",
    },
    {
        "run": "runs/primate_brain_unmatched_state_v2_depthrobust_20260726",
        "protocol_family": "Primate-brain depth/open-state sensitivity",
        "coverage": "Five query donors; revised HVG2000 cosine protocol",
        "status": "complete_outcome_informed_revision",
        "paper_role": "SEPARATE_NONCONFIRMATORY_APPENDIX",
        "reason": "Protocol v2 followed the v1 failure and is not an independent replication; decision metadata retain a v1 identifier.",
    },
    {
        "run": "runs/primate_brain_unmatched_state_prefrozen_20260726",
        "protocol_family": "Original primate-brain unmatched-state protocol",
        "coverage": "Depth/open-state decision gates",
        "status": "complete_failed_predecessor",
        "paper_role": "NEGATIVE_AUDIT_APPENDIX",
        "reason": "Original five decision gates failed and motivated the later protocol revision.",
    },
    {
        "run": "runs/reference_calibrated_open_set_gse229169_v1_20260726; runs/gse156476_perturb_open_set_20260727",
        "protocol_family": "Application-specific open-set robustness",
        "coverage": "Reference calibration or perturbation open-set endpoints",
        "status": "separate_specialized_runs",
        "paper_role": "OPEN_SET_APPENDIX_NOT_CORE_PRIOR_ROBUSTNESS",
        "reason": "Different data-generating question and endpoint; cannot be pooled with graph-prior stress.",
    },
    {
        "run": "runs/cross_species_novel_subclass_prefrozen_20260727",
        "protocol_family": "Cross-species novel-subclass holdout",
        "coverage": "Depth/protocol-matched exhaustive subclass holdout",
        "status": "complete_all_gates_failed",
        "paper_role": "SEPARATE_OPEN_SET_APPENDIX",
        "reason": "Formal application-specific open-set test with negative gates; not core graph-prior stress.",
    },
    {
        "run": "runs/perturb_cite_evidence_calibration_20260726",
        "protocol_family": "Perturb-CITE evidence calibration",
        "coverage": "Two donors; calibrated fusion and selective uncertainty",
        "status": "complete_overall_advantage_false",
        "paper_role": "SEPARATE_NEGATIVE_CALIBRATION_APPENDIX",
        "reason": "Overall calibrated-fusion advantage is false; only selective uncertainty is positive.",
    },
    {
        "run": "runs/eccite_replicate_calibrated_loroto_20260726",
        "protocol_family": "Replicate-calibrated perturbation holdout",
        "coverage": "Strict replicate/target holdout and selective prediction",
        "status": "complete_application_and_selective_gates_failed",
        "paper_role": "SEPARATE_PERTURBATION_CALIBRATION_APPENDIX",
        "reason": "Independent application protocol with failed gates; cannot be pooled with graph-prior stress.",
    },
    {
        "run": "runs/graph2_decontx_cross_organ_sampled_20260726",
        "protocol_family": "Sampled cross-organ decontX audit",
        "coverage": "Graph2 preprocessing sensitivity on sampled cross-organ data",
        "status": "complete_exploratory_not_claim_capable",
        "paper_role": "SEPARATE_PREPROCESSING_SENSITIVITY_APPENDIX",
        "reason": "Exploratory sampled audit with a different endpoint and statistical unit.",
    },
    {
        "run": "runs/cross_protocol_blood_state_audit_20260726",
        "protocol_family": "Cross-protocol blood-state sensitivity",
        "coverage": "Protocol-pair application endpoint",
        "status": "complete_application_gate_failed",
        "paper_role": "OUT_OF_SCOPE_PROTOCOL_SENSITIVITY",
        "reason": "Formal protocol sensitivity with a failed application gate, not prior corruption.",
    },
    {
        "run": "runs/orthogonal_raw_adt_validation_corrected_20260726; runs/orthogonal_raw_adt_validation_corrected_repro_20260726",
        "protocol_family": "Corrected raw-ADT endpoint validation and reproduction",
        "coverage": "Genotype-block dependence sensitivity",
        "status": "complete_corrected_and_reproduced",
        "paper_role": "OUT_OF_SCOPE_ENDPOINT_SENSITIVITY",
        "reason": "Orthogonal endpoint validation, not a graph-prior intervention.",
    },
    {
        "run": "runs/clustering_spectral_robust_focused_20260726",
        "protocol_family": "Focused spectral clustering search",
        "coverage": "Optuna database only; 22 trials and no formal result report",
        "status": "no_citable_summary_or_provenance",
        "paper_role": "EXCLUDE",
        "reason": "Search database lacks a report, manifest, and aligned PCA/GO/support provenance.",
    },
    {
        "run": "runs/dogma_anomaly_recheck_v1/anomaly_recheck_analysis_preview_10masks; runs/dogma_anomaly_recheck_v1_aborted_runner_mutation_*",
        "protocol_family": "Anomaly preview and aborted runner-mutation attempts",
        "coverage": "Protocol-development artifacts",
        "status": "superseded_or_aborted",
        "paper_role": "EXCLUDE",
        "reason": "Superseded by the audited final analysis or invalidated by runner mutation.",
    },
    {
        "run": "runs/evolutionary_heldout_gene_transport_debug_20260726; runs/evolutionary_heldout_gene_transport_tree_debug_20260726; runs/dogma_matched_cross_edge_semantics_smoke*; runs/graph2_decontx_cross_organ_smoke_20260726; runs/dogma_only_ablation_smoke",
        "protocol_family": "Debug and smoke predecessors of specialized audits",
        "coverage": "Software/protocol validation only",
        "status": "debug_or_smoke",
        "paper_role": "EXCLUDE",
        "reason": "Nonformal predecessors of completed runs.",
    },
    {
        "run": "runs/dogma_main_table_prior_ladder_v1_failed_prior_input_mismatch",
        "protocol_family": "Failed prior-ladder attempt",
        "coverage": "Mismatched prior input",
        "status": "failed",
        "paper_role": "EXCLUDE",
        "reason": "Explicit prior-input mismatch; no valid outcome.",
    },
    {
        "run": "runs/saturn_official_prior_fairness_v1; runs/main_table_aligned_prior_fairness_v2*; runs/main_table_aligned_prior_fairness_v3_scpriorgraph; runs/matched_prior_baseline_fairness_v1_*",
        "protocol_family": "Prior-access and baseline-fairness lineages",
        "coverage": "Official/adapted baselines, pre-outcome gates, smoke and dry-run artifacts",
        "status": "mixed_formal_and_development_controls",
        "paper_role": "BASELINE_FAIRNESS_NOT_ROBUSTNESS",
        "reason": "These runs audit information access or baseline eligibility, not matched corruption robustness.",
    },
    {
        "run": "runs/graph3_expression_evolution_only_20260726",
        "protocol_family": "Expression/evolution-only Graph3 artifact",
        "coverage": "Artifact build without an evaluation report",
        "status": "artifact_only_no_evaluation",
        "paper_role": "EXCLUDE_FROM_EXPERIMENT_INVENTORY",
        "reason": "No independent evaluated robustness outcome.",
    },
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate-dir", type=Path, default=DEFAULT_AGGREGATE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--dpi", type=int, default=240)
    args = parser.parse_args(argv)
    if args.bootstrap_replicates < 1000:
        parser.error("--bootstrap-replicates must be at least 1000")
    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_sources(
    aggregate_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    raw_path = aggregate_dir / "paired_multimask_metrics.csv"
    summary_path = aggregate_dir / "hierarchical_summary.csv"
    manifest_path = aggregate_dir / "aggregate_manifest.json"
    raw = pd.read_csv(raw_path)
    summary = pd.read_csv(summary_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("complete"):
        raise ValueError("The PCA100 multimask aggregate is incomplete")
    if tuple(manifest.get("clustering_masks", ())) != EXPECTED_MASKS:
        raise ValueError("Unexpected clustering mask contract")
    if tuple(manifest.get("model_seeds", ())) != EXPECTED_SEEDS:
        raise ValueError("Unexpected clustering model-seed contract")
    required_raw = {
        "mask_seed",
        "benchmark",
        "condition_id",
        "target",
        "mode",
        "level",
        "endpoint",
        "seed",
        "delta",
    }
    required_summary = {
        "benchmark",
        "condition_id",
        "target",
        "mode",
        "level",
        "endpoint",
        "baseline_mean",
        "delta_mean",
        "delta_ci95_low",
        "delta_ci95_high",
        "mask_wins",
        "mask_losses",
        "mask_ties",
        "n_masks",
        "n_model_seeds",
        "mask_wilcoxon_q_global",
    }
    if missing := sorted(required_raw - set(raw.columns)):
        raise ValueError(f"Raw paired metrics lack columns: {missing}")
    if missing := sorted(required_summary - set(summary.columns)):
        raise ValueError(f"Hierarchical summary lacks columns: {missing}")

    full_summary = summary.copy()
    raw = raw.loc[raw["endpoint"].eq("clustering_all_ari")].copy()
    summary = summary.loc[summary["endpoint"].eq("clustering_all_ari")].copy()
    raw["mask_seed"] = raw["mask_seed"].astype(int)
    raw["seed"] = raw["seed"].astype(int)
    if tuple(sorted(raw["mask_seed"].unique())) != EXPECTED_MASKS:
        raise ValueError("Raw clustering rows do not contain exactly six expected masks")
    if tuple(sorted(raw["seed"].unique())) != EXPECTED_SEEDS:
        raise ValueError("Raw clustering rows do not contain exactly ten expected seeds")
    if raw.duplicated(["mask_seed", "benchmark", "condition_id", "seed"]).any():
        raise ValueError("Raw clustering rows contain duplicate paired keys")
    return raw, summary, full_summary, manifest


def _hierarchical_loss_interval(
    values: pd.DataFrame,
    *,
    replicates: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    matrix = values.pivot(index="mask_seed", columns="seed", values="downside_loss")
    matrix = matrix.loc[list(EXPECTED_MASKS), list(EXPECTED_SEEDS)].to_numpy(dtype=float)
    point = float(matrix.mean())
    boot = np.empty(replicates, dtype=float)
    for index in range(replicates):
        selected_masks = rng.integers(0, len(EXPECTED_MASKS), len(EXPECTED_MASKS))
        per_mask = []
        for mask_index in selected_masks:
            selected_seeds = rng.integers(0, len(EXPECTED_SEEDS), len(EXPECTED_SEEDS))
            per_mask.append(float(matrix[mask_index, selected_seeds].mean()))
        boot[index] = float(np.mean(per_mask))
    return point, float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def build_full_stress_table(
    raw: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    selected = summary.loc[
        summary["mode"].isin(("missing", "permutation"))
        & summary["level"].eq(1.0)
    ].copy()
    rows: list[dict[str, Any]] = []
    seed_sequence = np.random.SeedSequence(seed)
    child_seeds = iter(seed_sequence.spawn(len(selected)))
    for item in selected.sort_values(["benchmark", "target", "mode"]).itertuples(index=False):
        paired = raw.loc[
            raw["benchmark"].eq(item.benchmark)
            & raw["condition_id"].eq(item.condition_id),
            ["mask_seed", "seed", "delta"],
        ].copy()
        paired["downside_loss"] = (-paired["delta"].astype(float)).clip(lower=0.0)
        rng = np.random.default_rng(next(child_seeds))
        loss, loss_low, loss_high = _hierarchical_loss_interval(
            paired, replicates=replicates, rng=rng
        )
        rows.append(
            {
                "graph": item.benchmark,
                "prior": item.target,
                "mode": item.mode,
                "severity": float(item.level),
                "baseline_ari": float(item.baseline_mean),
                "stressed_ari": float(item.baseline_mean + item.delta_mean),
                "delta_ari": float(item.delta_mean),
                "delta_ci95_low": float(item.delta_ci95_low),
                "delta_ci95_high": float(item.delta_ci95_high),
                "mean_downside_loss": loss,
                "downside_loss_ci95_low": loss_low,
                "downside_loss_ci95_high": loss_high,
                "mask_wins": int(item.mask_wins),
                "mask_losses": int(item.mask_losses),
                "mask_ties": int(item.mask_ties),
                "n_masks": int(item.n_masks),
                "n_model_seeds": int(item.n_model_seeds),
                "global_bh_q": float(item.mask_wilcoxon_q_global),
            }
        )
    return pd.DataFrame(rows)


def build_single_mask_neural_appendix(summary: pd.DataFrame) -> pd.DataFrame:
    primary_endpoint = summary["endpoint"].isin(
        ("zero_shot_test_ari", "cell_type_accuracy")
    ) | summary["endpoint"].str.startswith("metadata_average_3_tasks_")
    selected = summary.loc[
        primary_endpoint
        & summary["mode"].isin(("missing", "permutation"))
        & summary["level"].eq(1.0)
    ].copy()
    if selected.empty:
        raise ValueError("No single-mask neural full-stress rows found")
    if not selected["n_masks"].eq(1).all() or not selected["n_model_seeds"].eq(10).all():
        raise ValueError("Unexpected neural appendix mask/seed scope")
    output = pd.DataFrame(
        {
            "graph": selected["benchmark"],
            "prior": selected["target"],
            "endpoint": selected["endpoint"],
            "mode": selected["mode"],
            "severity": selected["level"].astype(float),
            "baseline_score": selected["baseline_mean"].astype(float),
            "stressed_score": selected["baseline_mean"].astype(float)
            + selected["delta_mean"].astype(float),
            "delta_score": selected["delta_mean"].astype(float),
            "delta_ci95_low": selected["delta_ci95_low"].astype(float),
            "delta_ci95_high": selected["delta_ci95_high"].astype(float),
            "mask_wins": selected["mask_wins"].astype(int),
            "mask_losses": selected["mask_losses"].astype(int),
            "mask_ties": selected["mask_ties"].astype(int),
            "n_perturbation_masks": selected["n_masks"].astype(int),
            "n_model_seeds": selected["n_model_seeds"].astype(int),
            "global_bh_q": selected["mask_wilcoxon_q_global"].astype(float),
            "evidence_status": "single_mask_descriptive_appendix_only",
        }
    )
    return output.sort_values(["endpoint", "graph", "prior", "mode"]).reset_index(drop=True)


def build_main_text_table(full: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for graph, prior in _row_order():
        group = full.loc[full["graph"].eq(graph) & full["prior"].eq(prior)]
        missing = group.loc[group["mode"].eq("missing")].iloc[0]
        permutation = group.loc[group["mode"].eq("permutation")].iloc[0]
        if not np.isclose(missing["baseline_ari"], permutation["baseline_ari"]):
            raise ValueError(f"Full-condition baseline differs across modes: {graph}/{prior}")
        rows.append(
            {
                "graph": graph,
                "prior": prior,
                "full_ari": float(missing["baseline_ari"]),
                "missing_delta_ari": float(missing["delta_ari"]),
                "missing_ci95_low": float(missing["delta_ci95_low"]),
                "missing_ci95_high": float(missing["delta_ci95_high"]),
                "missing_masks_degraded": int(missing["mask_losses"]),
                "permutation_delta_ari": float(permutation["delta_ari"]),
                "permutation_ci95_low": float(permutation["delta_ci95_low"]),
                "permutation_ci95_high": float(permutation["delta_ci95_high"]),
                "permutation_masks_degraded": int(permutation["mask_losses"]),
                "n_masks": int(missing["n_masks"]),
                "n_model_seeds_per_mask": int(missing["n_model_seeds"]),
            }
        )
    return pd.DataFrame(rows)


def write_main_text_markdown(output_dir: Path, table: pd.DataFrame) -> Path:
    lines = [
        "# Main-text prior robustness table",
        "",
        "**Suggested caption.** Prior-specific DOGMA clustering sensitivity under complete prior removal or permutation.",
        "",
        "| Graph | Prior | Full ARI | Prior missing: Delta ARI [95% CI] | Masks degraded | Prior permutation: Delta ARI [95% CI] | Masks degraded |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for item in table.itertuples(index=False):
        lines.append(
            f"| G{int(item.graph[-1])} | {PRIOR_LABELS[item.prior]} | {item.full_ari:.4f} | "
            f"{_fmt(item.missing_delta_ari)} [{_fmt(item.missing_ci95_low)}, {_fmt(item.missing_ci95_high)}] | "
            f"{item.missing_masks_degraded}/{item.n_masks} | "
            f"{_fmt(item.permutation_delta_ari)} [{_fmt(item.permutation_ci95_low)}, {_fmt(item.permutation_ci95_high)}] | "
            f"{item.permutation_masks_degraded}/{item.n_masks} |"
        )
    lines.extend(
        [
            "",
            "Delta ARI is stressed minus matched full-condition ARI; negative values indicate degradation. Values are means across six perturbation masks and ten clustering seeds per mask; intervals are paired pointwise hierarchical 95% bootstrap CIs. `Masks degraded` counts masks whose seed-averaged Delta ARI is negative. GO200 is not listed because it has no clustering stress endpoint in this protocol. No listed clustering contrast survives the existing global BH correction (minimum q=0.3778), and no non-inferiority margin was preregistered.",
        ]
    )
    path = output_dir / "TABLE_MAIN_TEXT_PRIOR_ROBUSTNESS.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _descriptive_worst_case_for_scope(
    frame: pd.DataFrame,
    *,
    scope: str,
    modes: set[str],
) -> dict[str, Any]:
    scoped = frame.loc[frame["mode"].isin(modes)].copy()
    scoped["downside_loss"] = (-scoped["delta"].astype(float)).clip(lower=0.0)
    condition_losses = (
        scoped.groupby("condition_id", sort=True)["downside_loss"].mean().sort_index()
    )
    worst_condition = str(condition_losses.idxmax())
    selected = scoped.loc[scoped["condition_id"].eq(worst_condition)].copy()
    per_mask = (
        selected.groupby("mask_seed", sort=True)["downside_loss"]
        .mean()
        .reindex(EXPECTED_MASKS)
    )
    if per_mask.isna().any():
        raise ValueError(f"Selected worst condition lacks a mask: {worst_condition}")
    modes_observed = selected["mode"].drop_duplicates().tolist()
    levels_observed = selected["level"].drop_duplicates().tolist()
    if len(modes_observed) != 1 or len(levels_observed) != 1:
        raise ValueError(f"Selected condition metadata are not unique: {worst_condition}")
    result: dict[str, Any] = {
        "scope": scope,
        "selected_condition_id": worst_condition,
        "selected_mode": str(modes_observed[0]),
        "selected_level": float(levels_observed[0]),
        "selected_condition_delta_ari": float(selected["delta"].mean()),
        "mean_downside_loss": float(selected["downside_loss"].mean()),
        "min_mask_mean_downside_loss": float(per_mask.min()),
        "max_mask_mean_downside_loss": float(per_mask.max()),
        "conditions_in_scope": int(len(condition_losses)),
        "n_masks": int(selected["mask_seed"].nunique()),
        "n_model_seeds": int(selected["seed"].nunique()),
        "selection_status": "post_hoc_descriptive_no_ci",
    }
    result.update(
        {f"mask_{mask}_mean_downside_loss": float(per_mask.loc[mask]) for mask in EXPECTED_MASKS}
    )
    return result


def build_worst_case_table(
    raw: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    pairs = [(graph, prior) for graph in GRAPHS for prior in ACTIVE_PRIORS[graph]]
    for graph, prior in pairs:
        frame = raw.loc[raw["benchmark"].eq(graph) & raw["target"].eq(prior)].copy()
        for scope, modes in (
            ("missing_permutation", {"missing", "permutation"}),
            ("all_stress", {"missing", "permutation", "scale", "reverse"}),
        ):
            result: dict[str, Any] = {"graph": graph, "prior": prior}
            result.update(
                _descriptive_worst_case_for_scope(frame, scope=scope, modes=modes)
            )
            rows.append(result)
    return pd.DataFrame(rows)


def _row_order() -> list[tuple[str, str]]:
    return [(graph, prior) for graph in GRAPHS for prior in ACTIVE_PRIORS[graph]]


def plot_paper_figure(
    full: pd.DataFrame,
    worst: pd.DataFrame,
    path: Path,
    *,
    dpi: int,
) -> None:
    order = _row_order()
    labels = [f"G{int(graph[-1])}  {PRIOR_LABELS[prior]}" for graph, prior in order]
    y = np.arange(len(order), dtype=float)[::-1]
    lookup_y = {pair: position for pair, position in zip(order, y)}
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 7.3), gridspec_kw={"width_ratios": [1.28, 1.0]})
    fig.subplots_adjust(left=0.19, right=0.97, bottom=0.15, top=0.84, wspace=0.20)
    delta_ax, loss_ax = axes

    def draw_interval(
        ax: plt.Axes,
        *,
        point: float,
        low: float,
        high: float,
        position: float,
        marker: str,
        color: str,
    ) -> None:
        # Draw endpoints directly so the plotting code preserves the stored CI.
        cap = 0.055
        ax.plot([low, high], [position, position], color=color, linewidth=1.4, zorder=2)
        ax.plot([low, low], [position - cap, position + cap], color=color, linewidth=1.4, zorder=2)
        ax.plot([high, high], [position - cap, position + cap], color=color, linewidth=1.4, zorder=2)
        ax.plot(
            point,
            position,
            marker=marker,
            linestyle="none",
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=6.4,
            zorder=3,
        )

    mode_styles = {
        "missing": {"color": "#4E79A7", "marker": "o", "offset": 0.14, "label": "100% missing"},
        "permutation": {"color": "#F28E2B", "marker": "s", "offset": -0.14, "label": "100% permutation"},
    }
    for mode, style in mode_styles.items():
        subset = full.loc[full["mode"].eq(mode)]
        for item in subset.itertuples(index=False):
            position = lookup_y[(item.graph, item.prior)] + style["offset"]
            draw_interval(
                delta_ax,
                point=item.delta_ari,
                low=item.delta_ci95_low,
                high=item.delta_ci95_high,
                position=position,
                marker=style["marker"],
                color=style["color"],
            )

    scope_styles = {
        "missing_permutation": {"color": "#7B2E3B", "marker": "D", "offset": 0.11, "label": "Selected from missing/permutation"},
        "all_stress": {"color": "#6B7280", "marker": "^", "offset": -0.11, "label": "Selected from all stresses"},
    }
    for scope, style in scope_styles.items():
        subset = worst.loc[worst["scope"].eq(scope)]
        for item in subset.itertuples(index=False):
            point = item.mean_downside_loss
            position = lookup_y[(item.graph, item.prior)] + style["offset"]
            mask_values = np.asarray(
                [getattr(item, f"mask_{mask}_mean_downside_loss") for mask in EXPECTED_MASKS],
                dtype=float,
            )
            loss_ax.plot(
                [mask_values.min(), mask_values.max()],
                [position, position],
                color=style["color"],
                alpha=0.42,
                linewidth=1.1,
                zorder=1,
            )
            loss_ax.scatter(
                mask_values,
                np.full(len(mask_values), position),
                s=17,
                color=style["color"],
                alpha=0.30,
                edgecolors="none",
                zorder=2,
            )
            loss_ax.plot(
                point,
                position,
                marker=style["marker"],
                linestyle="none",
                color=style["color"],
                markeredgecolor="white",
                markeredgewidth=0.8,
                markersize=6.4,
                zorder=3,
            )

    boundaries = [len(ACTIVE_PRIORS["graph3"]) - 0.5, len(ACTIVE_PRIORS["graph3"]) + len(ACTIVE_PRIORS["graph2"]) - 0.5]
    for ax in axes:
        for boundary in boundaries:
            ax.axhline(boundary, color="#CFD8DC", linewidth=0.9, zorder=0)
        ax.grid(axis="x", color="#D7DCE1", linestyle=":", linewidth=0.8, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#90A4AE")
        ax.tick_params(axis="both", labelsize=9.4, colors="#455A64")
        ax.set_ylim(-0.7, len(order) - 0.3)
    delta_ax.axvline(0.0, color="#30363D", linewidth=1.1, zorder=1)
    loss_ax.axvline(0.0, color="#30363D", linewidth=1.1, zorder=1)
    delta_ax.set_yticks(y, labels)
    loss_ax.set_yticks(y, [""] * len(y))
    delta_ax.set_xlim(-0.09, 0.025)
    loss_ax.set_xlim(-0.002, 0.085)
    delta_ax.set_xlabel("Paired change at full stress, $\\Delta$ARI", fontsize=11.2, labelpad=8)
    loss_ax.set_xlabel("Downside ARI loss (improvements clipped at zero)", fontsize=11.2, labelpad=8)
    delta_ax.set_title("A  Signed full-stress effects", fontsize=13, fontweight="semibold", loc="left", pad=10)
    loss_ax.set_title("B  Post-hoc worst fixed condition", fontsize=13, fontweight="semibold", loc="left", pad=10)

    handles = [
        Line2D([0], [0], marker=style["marker"], color=style["color"], linestyle="none", markersize=7, label=style["label"])
        for style in (*mode_styles.values(), *scope_styles.values())
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.57, 0.91), ncol=4, frameon=False, fontsize=9.6)
    fig.suptitle("DOGMA clustering sensitivity to prior corruption", fontsize=16.5, fontweight="semibold", y=0.975)
    fig.text(
        0.19,
        0.055,
        "Six perturbation masks and ten clustering seeds per mask. Bars are hierarchical 95% CIs.\n"
        "Downside loss is max(0, -paired Delta ARI). Panel B selects one fixed condition post hoc across all masks; pale dots are mask means and no CI is claimed.",
        ha="left",
        va="bottom",
        fontsize=8.9,
        color="#4B5563",
    )
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _fmt(value: float) -> str:
    if round(value, 4) == 0:
        return "0.0000"
    return f"{value:+.4f}"


def write_report(
    output_dir: Path,
    full: pd.DataFrame,
    neural: pd.DataFrame,
    worst: pd.DataFrame,
    inventory: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> Path:
    lines = [
        "# Prior robustness paper bundle",
        "",
        "Status: **paper-ready descriptive bundle; not a universal robustness confirmation**.",
        "",
        "The primary evidence is the PCA100+GO200 six-mask clustering aggregate. Retention is deliberately not used as a headline metric. Positive signed deltas remain visible as sensitivity, while downside loss records only degradation.",
        "",
        "## Primary full-stress clustering results",
        "",
        "| Graph | Prior | Full-stress mode | Delta ARI [pointwise 95% CI] | Mean downside loss [pointwise 95% CI] | Mask W-L-T |",
        "|---|---|---|---:|---:|---:|",
    ]
    for graph, prior in _row_order():
        group = full.loc[full["graph"].eq(graph) & full["prior"].eq(prior)]
        for mode in ("missing", "permutation"):
            item = group.loc[group["mode"].eq(mode)].iloc[0]
            lines.append(
                f"| {graph} | {PRIOR_LABELS[prior]} | {item['mode']} | "
                f"{_fmt(item['delta_ari'])} [{_fmt(item['delta_ci95_low'])}, {_fmt(item['delta_ci95_high'])}] | "
                f"{item['mean_downside_loss']:.4f} [{item['downside_loss_ci95_low']:.4f}, {item['downside_loss_ci95_high']:.4f}] | "
                f"{int(item['mask_wins'])}-{int(item['mask_losses'])}-{int(item['mask_ties'])} |"
            )
    lines.extend(
        [
            "",
            "## Descriptive worst fixed-condition screen",
            "",
            "The condition below is selected post hoc by the largest mean per-run downside across all six masks and ten seeds. The mask range is descriptive; no confidence interval or non-inferiority decision is attached to this selected maximum.",
            "",
            "| Graph | Prior | Selected condition | Delta ARI | Mean downside loss | Six-mask range |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for graph, prior in _row_order():
        item = worst.loc[
            worst["graph"].eq(graph)
            & worst["prior"].eq(prior)
            & worst["scope"].eq("all_stress")
        ].iloc[0]
        lines.append(
            f"| {graph} | {PRIOR_LABELS[prior]} | {item['selected_condition_id']} | "
            f"{_fmt(item['selected_condition_delta_ari'])} | {item['mean_downside_loss']:.4f} | "
            f"[{item['min_mask_mean_downside_loss']:.4f}, {item['max_mask_mean_downside_loss']:.4f}] |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Graph1 and Graph2 show small full-stress clustering losses for most tested priors.",
            "- Graph3 evolution is the clear vulnerability: complete evolution permutation has Delta ARI -0.0683 and decreases performance in all six masks.",
            "- Positive changes after corruption are not counted as robustness gains. They indicate sensitivity, possible regularization, or prior miscalibration.",
            "- No clustering contrast survives the existing global BH correction (minimum q=0.3778). Absence of significance is not evidence of non-inferiority.",
            "- GO is absent from clustering stress because GO200 is a downstream node-feature prior in this protocol.",
            "",
            "## Evidence hierarchy",
            "",
            "Only rows marked `PRIMARY_MAIN_TEXT_CLUSTERING_ONLY` should support the main prior-corruption result. Single-mask neural endpoints and protocol-incompatible topology-changing experiments belong in the appendix and must not be pooled.",
            "",
            f"The neural appendix contains {len(neural)} full-stress rows for zero-shot ARI, cell-type accuracy, and the locked three-task metadata average. Every row uses perturbation mask 2401 only and is marked `single_mask_descriptive_appendix_only`.",
            "",
            "## Statistical contract",
            "",
            f"Fixed-condition signed-delta and downside intervals use a paired hierarchical bootstrap with {replicates} replicates and analysis seed {seed}: perturbation masks are resampled first and model seeds are resampled within masks, matching the source aggregate. These are pointwise intervals, not simultaneous bands. The post-hoc worst-condition screen has no interval because condition selection and estimation use the same data. A non-inferiority margin was not preregistered.",
            "",
            "## Outputs",
            "",
            "- `TABLE_MAIN_TEXT_PRIOR_ROBUSTNESS.md` / `clustering_main_text_table.csv`: the 12-row main-text table with both full-stress modes.",
            "- `clustering_full_stress_paper.csv`: signed full-stress effects plus downside risk.",
            "- `single_mask_neural_full_stress_appendix.csv`: retention-free neural endpoint effects, explicitly limited to one perturbation mask.",
            "- `clustering_worst_case_downside.csv`: post-hoc fixed-condition risk screen, including all six mask means and no inferential CI.",
            "- `robustness_run_inventory.csv`: inclusion/exclusion audit for robustness-related run families.",
            "- `prior_robustness_paper_figure.png` / `.pdf`: retention-free paper figure.",
            "- `bundle_manifest.json`: source and output hashes.",
            "",
            f"Inventory rows audited: {len(inventory)}.",
        ]
    )
    report_path = output_dir / "PAPER_READY_ROBUSTNESS.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def run(args: argparse.Namespace) -> dict[str, Any]:
    aggregate_dir = args.aggregate_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    raw, summary, full_summary, source_manifest = _validate_sources(aggregate_dir)

    full = build_full_stress_table(
        raw,
        summary,
        replicates=int(args.bootstrap_replicates),
        seed=int(args.bootstrap_seed),
    )
    neural = build_single_mask_neural_appendix(full_summary)
    main_text = build_main_text_table(full)
    worst = build_worst_case_table(raw)
    inventory = pd.DataFrame(RUN_INVENTORY)

    full_path = output_dir / "clustering_full_stress_paper.csv"
    main_text_csv_path = output_dir / "clustering_main_text_table.csv"
    neural_path = output_dir / "single_mask_neural_full_stress_appendix.csv"
    worst_path = output_dir / "clustering_worst_case_downside.csv"
    inventory_path = output_dir / "robustness_run_inventory.csv"
    full.to_csv(full_path, index=False)
    main_text.to_csv(main_text_csv_path, index=False)
    neural.to_csv(neural_path, index=False)
    worst.to_csv(worst_path, index=False)
    inventory.to_csv(inventory_path, index=False)
    main_text_markdown_path = write_main_text_markdown(output_dir, main_text)

    png_path = output_dir / "prior_robustness_paper_figure.png"
    pdf_path = output_dir / "prior_robustness_paper_figure.pdf"
    for path in (png_path, pdf_path):
        plot_paper_figure(full, worst, path, dpi=int(args.dpi))
    report_path = write_report(
        output_dir,
        full,
        neural,
        worst,
        inventory,
        replicates=int(args.bootstrap_replicates),
        seed=int(args.bootstrap_seed),
    )

    source_paths = {
        "paired_multimask_metrics.csv": aggregate_dir / "paired_multimask_metrics.csv",
        "hierarchical_summary.csv": aggregate_dir / "hierarchical_summary.csv",
        "aggregate_manifest.json": aggregate_dir / "aggregate_manifest.json",
        "paper_bundle_script": Path(__file__).resolve(),
    }
    output_paths = (
        full_path,
        main_text_csv_path,
        main_text_markdown_path,
        neural_path,
        worst_path,
        inventory_path,
        png_path,
        pdf_path,
        report_path,
    )
    manifest = {
        "schema_version": "prior-robustness-paper-bundle-v1",
        "status": "paper_ready_descriptive_not_confirmatory",
        "primary_endpoint": "clustering_all_ari",
        "primary_protocol": "pca100_go200_six_mask_fixed_retained_support",
        "masks": list(EXPECTED_MASKS),
        "model_seeds": list(EXPECTED_SEEDS),
        "bootstrap_replicates": int(args.bootstrap_replicates),
        "bootstrap_seed": int(args.bootstrap_seed),
        "source_aggregate_complete": bool(source_manifest["complete"]),
        "metric_contract": {
            "signed_delta": "stressed ARI - matched full ARI",
            "downside_loss": "max(0, matched full ARI - stressed ARI)",
            "positive_delta_interpretation": "sensitivity_not_robustness_gain",
            "retention_headline_used": False,
            "noninferiority_decision": "not_available_margin_not_preregistered",
            "worst_condition_screen": "post_hoc_fixed_condition_across_all_masks_no_ci",
        },
        "source_files": {
            name: {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for name, path in source_paths.items()
        },
        "output_files": {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in output_paths
        },
    }
    manifest_path = output_dir / "bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    print(json.dumps(run(args), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
