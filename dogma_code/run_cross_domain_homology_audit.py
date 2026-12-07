from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from dogma.freeze.artifact import FrozenTransportGraph


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit frozen cross-domain DOGMA edges against hidden cell-state labels "
            "and destination-domain label-permutation nulls."
        )
    )
    parser.add_argument("artifacts", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _visibility_flag(value: object) -> bool:
    if isinstance(value, dict):
        return bool(value.get("ontology_reference_label", False))
    if not isinstance(value, str) or not value:
        return False
    try:
        return bool(json.loads(value).get("ontology_reference_label", False))
    except (json.JSONDecodeError, AttributeError):
        return False


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    denominator = float(np.sum(weights))
    if denominator <= 0:
        return float("nan")
    return float(np.dot(values.astype(np.float64), weights) / denominator)


def _bootstrap_mean(
    values: np.ndarray, replicates: int, seed: int
) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(replicates, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def _attach_metadata(
    nodes: pd.DataFrame, edges: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    metadata = nodes.set_index("node_index")
    result = edges.copy()
    for prefix, endpoint in (("src", "src"), ("dst", "dst")):
        for column in ("domain", "tissue", "cell_type", "donor"):
            result[f"{prefix}_{column}"] = result[endpoint].map(metadata[column])
        result[f"{prefix}_visible"] = result[endpoint].map(
            metadata["ontology_visible"]
        )
    result["exact_state_match"] = (
        result["src_cell_type"].astype(str) == result["dst_cell_type"].astype(str)
    ).astype(float)
    result["same_tissue"] = (
        result["src_tissue"].astype(str) == result["dst_tissue"].astype(str)
    )
    pools = {
        str(domain): frame.copy()
        for domain, frame in nodes.groupby("domain", observed=True)
    }
    return result, pools


def _destination_null(
    frame: pd.DataFrame,
    destination_pool: pd.DataFrame,
    *,
    hidden_only: bool,
    permutations: int,
    seed: int,
) -> tuple[float, float, float, float, float]:
    pool = destination_pool
    if hidden_only:
        pool = pool[~pool["ontology_visible"]]
    pool = pool.drop_duplicates("node_index").reset_index(drop=True)
    if pool.empty or frame.empty:
        return (float("nan"),) * 5

    labels = sorted(
        set(frame["src_cell_type"].astype(str))
        | set(pool["cell_type"].astype(str))
    )
    label_index = {label: index for index, label in enumerate(labels)}
    destination_index = pd.Series(
        np.arange(len(pool), dtype=np.int64), index=pool["node_index"].astype(int)
    )
    rows = frame["dst"].map(destination_index).to_numpy(dtype=np.int64)
    source_labels = frame["src_cell_type"].astype(str).map(label_index).to_numpy(int)
    weights = frame["transition_prob_mean"].to_numpy(dtype=np.float64)
    matrix = np.zeros((len(pool), len(labels)), dtype=np.float64)
    np.add.at(matrix, (rows, source_labels), weights)
    destination_labels = (
        pool["cell_type"].astype(str).map(label_index).to_numpy(dtype=np.int64)
    )
    total_weight = float(weights.sum())
    rng = np.random.default_rng(seed)
    null = np.empty(permutations, dtype=np.float64)
    positions = np.arange(len(pool), dtype=np.int64)
    for index in range(permutations):
        shuffled = rng.permutation(destination_labels)
        null[index] = float(matrix[positions, shuffled].sum() / total_weight)

    counts = np.bincount(destination_labels, minlength=len(labels)).astype(float)
    frequencies = counts / max(counts.sum(), 1.0)
    random_expectation = _weighted_mean(frequencies[source_labels], weights)
    observed = _weighted_mean(
        frame["exact_state_match"].to_numpy(dtype=float), weights
    )
    tolerance = 1e-12 * max(1.0, abs(observed))
    p_value = float(
        (1 + np.sum(null >= observed - tolerance)) / (permutations + 1)
    )
    return (
        random_expectation,
        float(np.mean(null)),
        float(np.quantile(null, 0.025)),
        float(np.quantile(null, 0.975)),
        p_value,
    )


def _pair_metrics(
    benchmark: str,
    frame: pd.DataFrame,
    pools: dict[str, pd.DataFrame],
    *,
    scope: str,
    relation_group: str,
    permutations: int,
    bootstrap_replicates: int,
    seed: int,
) -> list[dict[str, object]]:
    hidden_only = scope == "both_ontology_hidden"
    scoped = frame
    if hidden_only:
        scoped = scoped[~scoped["src_visible"] & ~scoped["dst_visible"]]
    if relation_group != "all":
        scoped = scoped[scoped["relation_group"] == relation_group]
    rows: list[dict[str, object]] = []
    for pair_index, ((src_domain, dst_domain), pair) in enumerate(
        scoped.groupby(["src_domain", "dst_domain"], observed=True)
    ):
        weights = pair["transition_prob_mean"].to_numpy(dtype=np.float64)
        observed = _weighted_mean(
            pair["exact_state_match"].to_numpy(dtype=float), weights
        )
        random_expected, null_mean, null_low, null_high, p_value = _destination_null(
            pair,
            pools[str(dst_domain)],
            hidden_only=hidden_only,
            permutations=permutations,
            seed=seed + pair_index * 7919 + sum(map(ord, benchmark + scope + relation_group)),
        )
        donor_deltas: list[float] = []
        destination_pool = pools[str(dst_domain)]
        if hidden_only:
            destination_pool = destination_pool[~destination_pool["ontology_visible"]]
        destination_frequency = destination_pool["cell_type"].astype(str).value_counts(
            normalize=True
        )
        for _, donor_frame in pair.groupby("src_donor", observed=True):
            donor_weights = donor_frame["transition_prob_mean"].to_numpy(dtype=float)
            donor_observed = _weighted_mean(
                donor_frame["exact_state_match"].to_numpy(dtype=float), donor_weights
            )
            donor_random = _weighted_mean(
                donor_frame["src_cell_type"]
                .astype(str)
                .map(destination_frequency)
                .fillna(0.0)
                .to_numpy(dtype=float),
                donor_weights,
            )
            donor_deltas.append(donor_observed - donor_random)
        ci_low, ci_high = _bootstrap_mean(
            np.asarray(donor_deltas),
            bootstrap_replicates,
            seed + pair_index * 104729 + sum(map(ord, benchmark + scope)),
        )
        rows.append(
            {
                "benchmark": benchmark,
                "scope": scope,
                "relation_group": relation_group,
                "src_domain": str(src_domain),
                "dst_domain": str(dst_domain),
                "same_modal_tissue": bool(
                    pools[str(src_domain)]["tissue"].mode().iat[0]
                    == pools[str(dst_domain)]["tissue"].mode().iat[0]
                ),
                "edge_same_tissue_mass": _weighted_mean(
                    pair["same_tissue"].to_numpy(dtype=float), weights
                ),
                "n_edges": int(len(pair)),
                "n_src_donors": int(pair["src_donor"].nunique()),
                "transition_mass": float(weights.sum()),
                "exact_state_agreement": observed,
                "domain_random_expectation": random_expected,
                "agreement_lift": observed - random_expected,
                "donor_macro_agreement_lift": float(np.mean(donor_deltas)),
                "donor_macro_lift_ci95_low": ci_low,
                "donor_macro_lift_ci95_high": ci_high,
                "destination_permutation_mean": null_mean,
                "destination_permutation_ci95_low": null_low,
                "destination_permutation_ci95_high": null_high,
                "destination_permutation_p": p_value,
            }
        )
    return rows


def _score_auc(frame: pd.DataFrame) -> pd.DataFrame:
    score_specs = {
        "transition_prob_mean": 1.0,
        "transition_prob_q05": 1.0,
        "negative_interval_width": -1.0,
        "existence_prob": 1.0,
        "support_logit": 1.0,
        "negative_conflict": -1.0,
    }
    scored = frame.copy()
    scored["negative_interval_width"] = (
        scored["transition_prob_q95"] - scored["transition_prob_q05"]
    )
    scored["negative_conflict"] = scored["conflict_score"]
    rows: list[dict[str, object]] = []
    for scope, scoped in (
        ("all", scored),
        (
            "both_ontology_hidden",
            scored[~scored["src_visible"] & ~scored["dst_visible"]],
        ),
    ):
        for (benchmark, src_domain, dst_domain), pair in scoped.groupby(
            ["benchmark", "src_domain", "dst_domain"], observed=True
        ):
            truth = pair["exact_state_match"].to_numpy(dtype=int)
            weights = pair["transition_prob_mean"].to_numpy(dtype=float)
            if np.unique(truth).size < 2:
                continue
            for score, direction in score_specs.items():
                values = direction * pair[score].to_numpy(dtype=float)
                mask = np.isfinite(values) & np.isfinite(weights)
                if mask.sum() < 10 or np.unique(values[mask]).size < 2:
                    auc = float("nan")
                else:
                    auc = float(
                        roc_auc_score(
                            truth[mask], values[mask], sample_weight=weights[mask]
                        )
                    )
                rows.append(
                    {
                        "benchmark": str(benchmark),
                        "scope": scope,
                        "src_domain": str(src_domain),
                        "dst_domain": str(dst_domain),
                        "score": score,
                        "weighted_auroc": auc,
                        "n_edges": int(len(pair)),
                    }
                )
    return pd.DataFrame(rows)


def _context_summary(pair_metrics: pd.DataFrame) -> pd.DataFrame:
    primary = pair_metrics[pair_metrics["relation_group"] == "all"]
    return (
        primary.groupby(["scope", "same_modal_tissue"], observed=True)
        .agg(
            n_directed_pairs=("src_domain", "size"),
            mean_exact_agreement=("exact_state_agreement", "mean"),
            mean_random_expectation=("domain_random_expectation", "mean"),
            mean_agreement_lift=("agreement_lift", "mean"),
            median_agreement_lift=("agreement_lift", "median"),
        )
        .reset_index()
    )


def _write_report(
    output_dir: Path,
    pair_metrics: pd.DataFrame,
    context: pd.DataFrame,
    score_auc: pd.DataFrame,
) -> None:
    primary = pair_metrics[
        (pair_metrics.scope == "both_ontology_hidden")
        & (pair_metrics.relation_group == "all")
    ].sort_values("agreement_lift", ascending=False)
    lines = [
        "# Cross-domain homology audit",
        "",
        "Exact cell-state agreement is evaluated against destination-domain label",
        "permutations. The primary sensitivity scope requires both edge endpoints to",
        "have hidden ontology-reference labels.",
        "",
        "## Both-hidden directed domain pairs",
        "",
        "| Benchmark | Source | Destination | Same tissue | Agreement | Random | Edge lift | Donor-macro lift [95% CI] | Permutation p |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in primary.itertuples(index=False):
        lines.append(
            f"| {row.benchmark} | {Path(row.src_domain).name} | "
            f"{Path(row.dst_domain).name} | {int(row.same_modal_tissue)} | "
            f"{row.exact_state_agreement:.4f} | {row.domain_random_expectation:.4f} | "
            f"{row.agreement_lift:.4f} | {row.donor_macro_agreement_lift:.4f} "
            f"[{row.donor_macro_lift_ci95_low:.4f}, "
            f"{row.donor_macro_lift_ci95_high:.4f}] | "
            f"{row.destination_permutation_p:.4g} |"
        )
    lines.extend(
        [
            "",
            "## Context summary",
            "",
            "| Scope | Same modal tissue | Pairs | Mean agreement | Mean random | Mean lift |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in context.itertuples(index=False):
        lines.append(
            f"| {row.scope} | {int(row.same_modal_tissue)} | "
            f"{row.n_directed_pairs} | {row.mean_exact_agreement:.4f} | "
            f"{row.mean_random_expectation:.4f} | {row.mean_agreement_lift:.4f} |"
        )
    hidden_auc = score_auc[score_auc.scope == "both_ontology_hidden"]
    auc_summary = hidden_auc.groupby("score", observed=True)["weighted_auroc"].mean()
    lines.extend(
        [
            "",
            "## Score ranking on both-hidden edges",
            "",
            "Pair-macro AUROC for exact cell-state agreement is exploratory because",
            "ontology evidence is propagated from visible reference nodes.",
            "",
            "| Score | Mean weighted AUROC |",
            "|---|---:|",
        ]
    )
    for score, value in auc_summary.items():
        lines.append(f"| {score} | {value:.4f} |")
    lines.extend(
        [
            "",
            "## Claim boundary",
            "",
            "This audit describes context-specific cross-domain state homology and",
            "motivates abstention. It is not an independent ontology benchmark, because visible",
            "reference labels seeded the soft ontology evidence. It does not establish",
            "physical-time transport, lineage, perturbation causality, or growth/death.",
            "Pairwise permutation p-values are unadjusted and directed pairs share",
            "cells. A matched shared-expression/ortholog baseline is still required",
            "before attributing homology recovery specifically to DOGMA.",
            "",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, object]:
    if args.permutations < 100:
        raise ValueError("permutations must be at least 100")
    if args.bootstrap_replicates < 100:
        raise ValueError("bootstrap_replicates must be at least 100")
    all_edges: list[pd.DataFrame] = []
    pair_rows: list[dict[str, object]] = []
    for artifact_path in args.artifacts:
        artifact = FrozenTransportGraph.load(artifact_path, verify_hashes=False)
        nodes = artifact.nodes.copy()
        nodes["ontology_visible"] = nodes["visibility_flags"].map(_visibility_flag)
        edges = artifact.edges[artifact.edges["is_message_passing_edge"].astype(bool)].copy()
        edges, pools = _attach_metadata(nodes, edges)
        edges = edges[edges["src_domain"] != edges["dst_domain"]].copy()
        edges["benchmark"] = str(artifact.manifest["benchmark"])
        edges["relation_group"] = np.where(
            edges["relation_type"].astype(str).str.endswith("_core"),
            "core",
            np.where(
                edges["relation_type"].astype(str).str.endswith("_bridge"),
                "bridge",
                "homology",
            ),
        )
        all_edges.append(edges)
        for scope in ("all", "both_ontology_hidden"):
            for relation_group in ("all", "core", "bridge", "homology"):
                if relation_group != "all" and not (
                    edges["relation_group"] == relation_group
                ).any():
                    continue
                pair_rows.extend(
                    _pair_metrics(
                        str(artifact.manifest["benchmark"]),
                        edges,
                        pools,
                        scope=scope,
                        relation_group=relation_group,
                        permutations=args.permutations,
                        bootstrap_replicates=args.bootstrap_replicates,
                        seed=args.seed,
                    )
                )

    pair_metrics = pd.DataFrame(pair_rows)
    combined_edges = pd.concat(all_edges, ignore_index=True)
    score_auc = _score_auc(combined_edges)
    context = _context_summary(pair_metrics)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pair_metrics.to_csv(args.output_dir / "domain_pair_metrics.csv", index=False)
    score_auc.to_csv(args.output_dir / "score_auroc.csv", index=False)
    context.to_csv(args.output_dir / "context_summary.csv", index=False)
    summary = {
        "protocol": {
            "endpoint": "exact cell-state agreement",
            "null": "destination-domain label permutation",
            "primary_scope": "both ontology-reference labels hidden",
            "permutations": args.permutations,
            "permutation_comparison_tolerance": 1e-12,
            "bootstrap_replicates": args.bootstrap_replicates,
            "seed": args.seed,
        },
        "n_cross_domain_edges": int(len(combined_edges)),
        "n_directed_pairs": int(
            pair_metrics[
                (pair_metrics.scope == "both_ontology_hidden")
                & (pair_metrics.relation_group == "all")
            ].shape[0]
        ),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    _write_report(args.output_dir, pair_metrics, context, score_auc)
    return summary


def main() -> None:
    print(json.dumps(run(parse_args()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
