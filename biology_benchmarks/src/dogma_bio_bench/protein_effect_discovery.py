from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from .graph import load_graph
from .protein_transfer import (
    TECHNICAL_PROTEIN_PATTERNS,
    _clr,
    _finite_spearman,
    _protein_name,
    _strata_labels,
)
from .statistics import bootstrap_mean_ci


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replicate and rank held-genotype CITE-seq perturbation signatures"
    )
    parser.add_argument("--effects", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--mouse-h5ad", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method", default="pca_ridge")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--min-abs-effect", type=float, default=0.5)
    parser.add_argument("--min-cells", type=int, default=5)
    parser.add_argument(
        "--strata-column",
        default="cell_type",
        help="Observation column used to form query/control pseudobulks.",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _load_raw_panel(
    graph_path: Path,
    h5ad_path: Path,
    strata_column: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    graph = load_graph(str(graph_path))
    obs = graph.obs.sort_values("graph_index").reset_index(drop=True)
    mouse_nodes = np.flatnonzero(obs.species.astype(str).to_numpy() == "Mus_musculus")
    mouse_obs = obs.iloc[mouse_nodes].reset_index(drop=True)
    sampled_rows = mouse_obs.sampled_h5ad_row.to_numpy(dtype=np.int64)

    adata = ad.read_h5ad(h5ad_path, backed="r")
    try:
        raw = np.asarray(adata.obsm["protein_expression"])[sampled_rows]
        names = np.asarray([_protein_name(value) for value in adata.uns["protein_names"]], dtype=object)
    finally:
        adata.file.close()
    keep = np.asarray(
        [not any(pattern in name for pattern in TECHNICAL_PROTEIN_PATTERNS) for name in names],
        dtype=bool,
    )
    features = graph.x[mouse_nodes].detach().cpu().numpy().astype(np.float64)
    strata = _strata_labels(mouse_obs, features, strata_column, seed=seed)
    return (
        _clr(raw)[:, keep],
        names[keep],
        mouse_obs.donor_id.astype(str).to_numpy(),
        mouse_obs.genotype.astype(str).to_numpy(),
        mouse_obs.Experiment.astype(str).to_numpy(),
        strata,
    )


def _control_assignments(
    donors: np.ndarray,
    genotypes: np.ndarray,
    experiments: np.ndarray,
) -> dict[str, tuple[str, ...]]:
    assignments: dict[str, tuple[str, ...]] = {}
    for genotype in sorted(set(genotypes.tolist()) - {"B6"}):
        genotype_donors = sorted(np.unique(donors[genotypes == genotype]).tolist())
        by_experiment: dict[str, list[str]] = {}
        for donor in genotype_donors:
            experiment = str(experiments[donors == donor][0])
            by_experiment.setdefault(experiment, []).append(donor)
        for experiment, query_donors in by_experiment.items():
            controls = sorted(
                np.unique(donors[(genotypes == "B6") & (experiments == experiment)]).tolist()
            )
            if not controls:
                controls = sorted(np.unique(donors[genotypes == "B6"]).tolist())
            if len(query_donors) > 1 and len(controls) >= len(query_donors):
                for query_donor, control in zip(sorted(query_donors), controls, strict=False):
                    assignments[query_donor] = (control,)
            else:
                for query_donor in query_donors:
                    assignments[query_donor] = tuple(controls)
    return assignments


def _disjoint_control_masks(
    donors: np.ndarray,
    genotypes: np.ndarray,
    experiments: np.ndarray,
    strata: np.ndarray,
    *,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    rng = np.random.default_rng(seed)
    masks: dict[str, np.ndarray] = {}
    descriptions: dict[str, str] = {}
    for genotype in sorted(set(genotypes.tolist()) - {"B6"}):
        genotype_donors = sorted(np.unique(donors[genotypes == genotype]).tolist())
        by_experiment: dict[str, list[str]] = {}
        for donor in genotype_donors:
            experiment = str(experiments[donors == donor][0])
            by_experiment.setdefault(experiment, []).append(donor)
        for experiment, query_donors in sorted(by_experiment.items()):
            control_pool = (genotypes == "B6") & (experiments == experiment)
            if not control_pool.any():
                control_pool = genotypes == "B6"
            control_names = sorted(np.unique(donors[control_pool]).tolist())
            query_donors = sorted(query_donors)
            if len(query_donors) == 1:
                masks[query_donors[0]] = control_pool.copy()
                descriptions[query_donors[0]] = ";".join(control_names)
                continue

            donor_masks = {
                donor: np.zeros(len(donors), dtype=bool) for donor in query_donors
            }
            for stratum in sorted(np.unique(strata[control_pool]).tolist()):
                indices = np.flatnonzero(control_pool & (strata == stratum))
                shuffled = rng.permutation(indices)
                for donor, chunk in zip(
                    query_donors, np.array_split(shuffled, len(query_donors)), strict=True
                ):
                    donor_masks[donor][chunk] = True
            for split_index, donor in enumerate(query_donors, start=1):
                masks[donor] = donor_masks[donor]
                descriptions[donor] = (
                    f"{';'.join(control_names)}|disjoint_cell_split_{split_index}"
                )
    return masks, descriptions


def _posthoc_strata_annotations(
    graph_path: Path, strata_column: str, *, seed: int
) -> pd.DataFrame:
    graph = load_graph(str(graph_path))
    obs = graph.obs.sort_values("graph_index").reset_index(drop=True)
    mouse = obs[obs.species.astype(str) == "Mus_musculus"].copy()
    mouse_nodes = np.flatnonzero(obs.species.astype(str).to_numpy() == "Mus_musculus")
    features = graph.x[mouse_nodes].detach().cpu().numpy().astype(np.float64)
    mouse["_effect_stratum"] = _strata_labels(
        mouse, features, strata_column, seed=seed
    )
    rows = []
    for stratum, frame in mouse.groupby("_effect_stratum", observed=True):
        counts = frame.cell_type.astype(str).value_counts()
        rows.append(
            {
                "cell_type": str(stratum),
                "posthoc_majority_cell_type": str(counts.index[0]),
                "posthoc_annotation_purity": float(counts.iloc[0] / counts.sum()),
            }
        )
    return pd.DataFrame(rows)


def independent_control_effects(
    graph_path: Path,
    h5ad_path: Path,
    *,
    min_cells: int,
    strata_column: str,
    seed: int,
) -> pd.DataFrame:
    proteins, protein_names, donors, genotypes, experiments, cell_types = _load_raw_panel(
        graph_path, h5ad_path, strata_column, seed
    )
    control_masks, control_descriptions = _disjoint_control_masks(
        donors,
        genotypes,
        experiments,
        cell_types,
        seed=seed,
    )
    rows: list[dict[str, object]] = []
    for query_donor, control in control_masks.items():
        query = donors == query_donor
        genotype = str(genotypes[query][0])
        experiment = str(experiments[query][0])
        common_types = sorted(set(cell_types[query].tolist()) & set(cell_types[control].tolist()))
        for cell_type in common_types:
            query_type = query & (cell_types == cell_type)
            control_type = control & (cell_types == cell_type)
            if int(query_type.sum()) < min_cells or int(control_type.sum()) < min_cells:
                continue
            effect = proteins[query_type].mean(axis=0) - proteins[control_type].mean(axis=0)
            for index, protein in enumerate(protein_names):
                rows.append(
                    {
                        "held_out_donor": query_donor,
                        "genotype": genotype,
                        "experiment": experiment,
                        "control_donors": control_descriptions[query_donor],
                        "cell_type": cell_type,
                        "protein": protein,
                        "query_n": int(query_type.sum()),
                        "control_n": int(control_type.sum()),
                        "independent_true_effect": float(effect[index]),
                    }
                )
    return pd.DataFrame(rows)


def _replicate_table(independent: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for genotype, frame in independent.groupby("genotype"):
        donors = sorted(frame.held_out_donor.unique().tolist())
        if len(donors) != 2:
            continue
        pivot = frame.pivot_table(
            index=["cell_type", "protein"],
            columns="held_out_donor",
            values="independent_true_effect",
        ).dropna()
        if pivot.empty:
            continue
        first = pivot[donors[0]].to_numpy(dtype=float)
        second = pivot[donors[1]].to_numpy(dtype=float)
        rows.append(
            {
                "genotype": genotype,
                "donor_1": donors[0],
                "donor_2": donors[1],
                "n_shared_effects": int(len(pivot)),
                "replicate_spearman": _finite_spearman(first, second),
                "replicate_sign_agreement": float(np.mean(np.sign(first) == np.sign(second))),
            }
        )
    return pd.DataFrame(rows)


def _rank_method(
    frame: pd.DataFrame,
    *,
    top_k: int,
    min_abs_effect: float,
) -> tuple[dict[str, float | int | str], pd.DataFrame]:
    genotype = str(frame.genotype.iloc[0])
    donors = sorted(frame.held_out_donor.unique().tolist())
    rows = []
    for (cell_type, protein), group in frame.groupby(["cell_type", "protein"]):
        if group.held_out_donor.nunique() != 2:
            continue
        group = group.sort_values("held_out_donor")
        truth = group.independent_true_effect.to_numpy(dtype=float)
        prediction = group.predicted_effect.to_numpy(dtype=float)
        true_same_sign = bool(np.sign(truth[0]) == np.sign(truth[1]))
        predicted_same_sign = bool(np.sign(prediction[0]) == np.sign(prediction[1]))
        rows.append(
            {
                "genotype": genotype,
                "cell_type": cell_type,
                "protein": protein,
                "donor_1": donors[0],
                "donor_2": donors[1],
                "true_effect_1": float(truth[0]),
                "true_effect_2": float(truth[1]),
                "predicted_effect_1": float(prediction[0]),
                "predicted_effect_2": float(prediction[1]),
                "true_mean_effect": float(truth.mean()),
                "predicted_mean_effect": float(prediction.mean()),
                "min_abs_true_effect": float(np.min(np.abs(truth))),
                "true_replicate_same_sign": true_same_sign,
                "predicted_replicate_same_sign": predicted_same_sign,
            }
        )
    ranked = pd.DataFrame(rows)
    if ranked.empty:
        return {
            "genotype": genotype,
            "n_shared_effects": 0,
            "effect_spearman": float("nan"),
            "top_k_replicated_strong_precision": float("nan"),
            "top_k_sign_precision": float("nan"),
            "top_k_true_overlap": float("nan"),
        }, ranked
    ranked["true_replicated_strong"] = (
        ranked.true_replicate_same_sign & (ranked.min_abs_true_effect >= min_abs_effect)
    )
    ranked["sign_validated"] = (
        np.sign(ranked.true_mean_effect) == np.sign(ranked.predicted_mean_effect)
    )
    ranked["validated_strong"] = ranked.true_replicated_strong & ranked.sign_validated
    ranked["abs_predicted_mean_effect"] = ranked.predicted_mean_effect.abs()
    ranked = ranked.sort_values(
        ["abs_predicted_mean_effect", "protein"], ascending=[False, True]
    ).reset_index(drop=True)
    ranked["predicted_rank"] = np.arange(1, len(ranked) + 1)
    actual_k = min(top_k, len(ranked))
    predicted_top = ranked.head(actual_k)
    true_top_indices = set(
        ranked.sort_values("true_mean_effect", key=lambda values: values.abs(), ascending=False)
        .head(actual_k)
        .index.tolist()
    )
    predicted_top_indices = set(predicted_top.index.tolist())
    metrics: dict[str, float | int | str] = {
        "genotype": genotype,
        "n_shared_effects": int(len(ranked)),
        "n_true_replicated_strong": int(ranked.true_replicated_strong.sum()),
        "effect_spearman": _finite_spearman(
            ranked.true_mean_effect.to_numpy(), ranked.predicted_mean_effect.to_numpy()
        ),
        "top_k_replicated_strong_precision": float(predicted_top.validated_strong.mean()),
        "top_k_sign_precision": float(predicted_top.sign_validated.mean()),
        "top_k_true_overlap": float(len(predicted_top_indices & true_top_indices) / actual_k),
    }
    return metrics, ranked


def _candidate_sensitivity(rankings: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, genotype), frame in rankings.groupby(["method", "genotype"]):
        frame = frame.sort_values("predicted_rank")
        for top_k in (10, 20, 30):
            top = frame.head(min(top_k, len(frame)))
            for threshold in (0.25, 0.5, 0.75):
                validated = (
                    top.true_replicate_same_sign
                    & (top.min_abs_true_effect >= threshold)
                    & top.sign_validated
                )
                rows.append(
                    {
                        "method": method,
                        "genotype": genotype,
                        "top_k": top_k,
                        "min_abs_effect": threshold,
                        "validated_precision": float(validated.mean()),
                        "validated_count": int(validated.sum()),
                    }
                )
    return pd.DataFrame(rows)


def evaluate(
    args: argparse.Namespace,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, object],
]:
    effects = pd.read_csv(
        args.effects,
        dtype={
            "held_out_donor": str,
            "genotype": str,
            "experiment": str,
            "cell_type": str,
            "protein": str,
        },
    )
    independent = independent_control_effects(
        args.graph,
        args.mouse_h5ad,
        min_cells=args.min_cells,
        strata_column=args.strata_column,
        seed=args.seed,
    )
    replicate = _replicate_table(independent)
    merged = effects.merge(
        independent,
        on=["held_out_donor", "genotype", "experiment", "cell_type", "protein"],
        how="inner",
        validate="many_to_one",
    )
    # Re-reference model effects to the exact disjoint B6 control used for validation.
    # The query-protein term cancels in this baseline-only adjustment.
    merged["predicted_effect_pooled_b6"] = merged.predicted_effect
    merged["predicted_effect"] = (
        merged.predicted_effect + merged.independent_true_effect - merged.true_effect
    )

    method_rows = []
    ranking_frames = []
    for (method, genotype), frame in merged.groupby(["method", "genotype"]):
        metrics, ranking = _rank_method(
            frame, top_k=args.top_k, min_abs_effect=args.min_abs_effect
        )
        metrics["method"] = method
        method_rows.append(metrics)
        if not ranking.empty:
            ranking["method"] = method
            ranking_frames.append(ranking)
    method_metrics = pd.DataFrame(method_rows)
    rankings = pd.concat(ranking_frames, ignore_index=True)
    annotations = _posthoc_strata_annotations(
        args.graph, args.strata_column, seed=args.seed
    )
    rankings = rankings.merge(annotations, on="cell_type", how="left", validate="many_to_one")
    selected_rankings = rankings[rankings.method == args.method].copy()
    selected = selected_rankings[
        (selected_rankings.predicted_rank <= args.top_k) & selected_rankings.validated_strong
    ].copy()
    sensitivity = _candidate_sensitivity(rankings)

    summary: dict[str, object] = {
        "protocol": {
            "prediction_split": "leave one complete genotype out",
            "validation_endpoint": "raw CITE-seq protein_expression",
            "validation_controls": (
                "experiment-matched B6; disjoint RNA-stratified B6 cell splits across "
                "same-experiment query replicates"
            ),
            "effect_stratification": args.strata_column,
            "posthoc_cell_type_annotation_used_for_testing": False,
            "min_cells_per_query_and_control_group": args.min_cells,
            "replicated_strong_threshold_abs_clr": args.min_abs_effect,
            "candidate_rule": (
                f"top {args.top_k} absolute predicted effects per genotype, same true direction in "
                "two donors, minimum absolute effect above threshold, predicted direction correct"
            ),
            "candidate_method": args.method,
        },
        "replicate_reproducibility": {},
        "method_metrics": {},
        "paired_deltas_vs_pca_ridge": {},
        "validated_candidate_count": int(len(selected)),
    }
    for metric in ("replicate_spearman", "replicate_sign_agreement"):
        summary["replicate_reproducibility"][metric] = bootstrap_mean_ci(
            replicate[metric].to_numpy(dtype=float),
            replicates=args.bootstrap_replicates,
            seed=args.seed,
        )
    discovery_metrics = (
        "effect_spearman",
        "top_k_replicated_strong_precision",
        "top_k_sign_precision",
        "top_k_true_overlap",
    )
    for method, frame in method_metrics.groupby("method"):
        summary["method_metrics"][method] = {}
        for metric in discovery_metrics:
            summary["method_metrics"][method][metric] = bootstrap_mean_ci(
                frame[metric].to_numpy(dtype=float),
                replicates=args.bootstrap_replicates,
                seed=args.seed,
            )
    baseline = method_metrics[method_metrics.method == "pca_ridge"].set_index("genotype")
    for method in sorted(set(method_metrics.method) - {"pca_ridge"}):
        frame = method_metrics[method_metrics.method == method].set_index("genotype")
        common = baseline.index.intersection(frame.index)
        for metric in discovery_metrics:
            delta = (
                frame.loc[common, metric].to_numpy(dtype=float)
                - baseline.loc[common, metric].to_numpy(dtype=float)
            )
            summary["paired_deltas_vs_pca_ridge"][f"{method}|{metric}"] = bootstrap_mean_ci(
                delta,
                replicates=args.bootstrap_replicates,
                seed=args.seed,
            )
    return independent, replicate, method_metrics, rankings, selected, sensitivity, summary


def write_outputs(
    independent: pd.DataFrame,
    replicate: pd.DataFrame,
    method_metrics: pd.DataFrame,
    rankings: pd.DataFrame,
    selected: pd.DataFrame,
    sensitivity: pd.DataFrame,
    summary: dict[str, object],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    independent.to_csv(output_dir / "independent_control_effects.csv", index=False)
    replicate.to_csv(output_dir / "replicate_reproducibility.csv", index=False)
    method_metrics.to_csv(output_dir / "per_genotype_method_metrics.csv", index=False)
    rankings.to_csv(output_dir / "all_candidate_rankings.csv", index=False)
    selected.to_csv(output_dir / "validated_candidates.csv", index=False)
    sensitivity.to_csv(output_dir / "candidate_sensitivity.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# Held-genotype protein-effect discovery",
        "",
        "Protein measurements from the query genotype are absent from model training. Candidate",
        "effects must reproduce in two biological donors against experiment-matched B6 controls.",
        "",
        "| Method | Effect rho | Top-k replicated strong precision | Top-k sign precision |",
        "|---|---:|---:|---:|",
    ]
    for method, metrics in summary["method_metrics"].items():
        lines.append(
            f"| {method} | {metrics['effect_spearman']['mean']:.3f} | "
            f"{metrics['top_k_replicated_strong_precision']['mean']:.3f} | "
            f"{metrics['top_k_sign_precision']['mean']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"## Validated top-{summary['protocol']['candidate_rule'].split(' ')[1]} candidates",
            "",
            "| Genotype | Rank | Stratum | Protein | Predicted effect | True effects (two donors) |",
            "|---|---:|---|---|---:|---:|",
        ]
    )
    for row in selected.sort_values(["genotype", "predicted_rank"]).itertuples(index=False):
        lines.append(
            f"| {row.genotype} | {int(row.predicted_rank)} | {row.cell_type} "
            f"({row.posthoc_majority_cell_type}) | {row.protein} | "
            f"{row.predicted_mean_effect:.3f} | {row.true_effect_1:.3f}; {row.true_effect_2:.3f} |"
        )
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    outputs = evaluate(args)
    write_outputs(*outputs, args.output_dir)
    print((args.output_dir / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
