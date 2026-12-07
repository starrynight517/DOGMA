from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from dogma.freeze.artifact import FrozenTransportGraph


MACAQUE_DOMAIN = "graph3/Macaque.h5ad"
MARMOSET_DOMAIN = "graph3/Marmoset.h5ad"
SCORE_SPECS = {
    "dogma_posterior": ("transition_prob_mean", False),
    "dogma_lower_bound": ("transition_prob_q05", False),
    "dogma_expression": ("expression_score", False),
    "dogma_low_conflict": ("conflict_score", True),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare frozen DOGMA macaque-marmoset edges with an exact-budget "
            "shared-gene expression kNN semantic baseline."
        )
    )
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--macaque-expression", type=Path, required=True)
    parser.add_argument("--marmoset-expression", type=Path, required=True)
    parser.add_argument("--paper-bio-src", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--edges-per-source", type=int, default=10)
    parser.add_argument("--permutations", type=int, default=5000)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument(
        "--candidate-selection-mode",
        choices=("canonical_ontology_weighted", "ontology_free"),
        required=True,
        help="How the frozen candidate support was selected.",
    )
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


def _load_shared_expression(
    paper_bio_src: Path,
    macaque_path: Path,
    marmoset_path: Path,
) -> tuple[dict[str, object], dict[str, object], np.ndarray, np.ndarray, dict[str, int]]:
    source = str(paper_bio_src.resolve())
    if source not in sys.path:
        sys.path.insert(0, source)
    expression = importlib.import_module("dogma_bio_bench.expression")
    macaque = expression.load_expression(macaque_path)
    marmoset = expression.load_expression(marmoset_path)
    macaque_features, marmoset_features, diagnostics = (
        expression.bridge_expression_features(macaque, marmoset)
    )
    return macaque, marmoset, macaque_features, marmoset_features, diagnostics


def _feature_lookup(
    payload: dict[str, object], features: np.ndarray
) -> dict[str, np.ndarray]:
    metadata = payload["cell_metadata"]
    if not isinstance(metadata, pd.DataFrame):
        raise TypeError("Expression cell_metadata is not a DataFrame")
    ids = metadata["dogma_sampled_obs_name"].astype(str).to_numpy()
    if len(ids) != len(features) or len(np.unique(ids)) != len(ids):
        raise ValueError("Expression feature rows do not map uniquely to sampled cells")
    return {cell_id: features[index] for index, cell_id in enumerate(ids)}


def _load_candidates(
    artifact: FrozenTransportGraph,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    nodes = artifact.nodes.copy()
    nodes["ontology_visible"] = nodes["visibility_flags"].map(_visibility_flag)
    metadata = nodes.set_index("node_index")
    edges = artifact.edges[artifact.edges["is_message_passing_edge"].astype(bool)].copy()
    src_domain = edges["src"].map(metadata["domain"])
    dst_domain = edges["dst"].map(metadata["domain"])
    pair = (
        (src_domain.eq(MACAQUE_DOMAIN) & dst_domain.eq(MARMOSET_DOMAIN))
        | (src_domain.eq(MARMOSET_DOMAIN) & dst_domain.eq(MACAQUE_DOMAIN))
    )
    edges = edges[pair].copy()
    evidence = artifact.evidence
    expression = evidence[evidence["evidence_type"] == "cross_species_expression"].copy()
    expression["expression_score"] = (
        expression["normalized_score"].to_numpy(dtype=float)
        * expression["reliability_mean"].to_numpy(dtype=float)
    )
    expression = expression[["edge_id", "expression_score"]].drop_duplicates("edge_id")
    edges = edges.merge(expression, on="edge_id", how="left", validate="one_to_one")
    if edges["expression_score"].isna().any():
        raise ValueError("A cross-domain candidate lacks expression evidence")
    for prefix, endpoint in (("src", "src"), ("dst", "dst")):
        for column in (
            "domain",
            "donor",
            "cell_type_ontology_term_id",
            "ontology_visible",
            "source_cell_id",
        ):
            edges[f"{prefix}_{column}"] = edges[endpoint].map(metadata[column])
    return nodes, edges


def _common_sources(
    candidates: pd.DataFrame, scope: str, edges_per_source: int
) -> tuple[pd.DataFrame, pd.Series]:
    scoped = candidates
    if scope == "both_ontology_hidden":
        scoped = scoped[
            ~scoped["src_ontology_visible"].astype(bool)
            & ~scoped["dst_ontology_visible"].astype(bool)
        ]
    counts = scoped.groupby("src", observed=True).size()
    quota = counts.clip(upper=edges_per_source).astype(int)
    return scoped[scoped["src"].isin(quota.index)].copy(), quota


def _select_dogma(
    candidates: pd.DataFrame,
    quota: pd.Series,
    *,
    method: str,
    edges_per_source: int,
) -> pd.DataFrame:
    score, ascending = SCORE_SPECS[method]
    selected = candidates[candidates["src"].isin(quota.index)].sort_values(
        ["src", score, "dst"],
        ascending=[True, ascending, True],
        kind="mergesort",
    )
    selected["rank"] = selected.groupby("src", observed=True).cumcount()
    selected["quota"] = selected["src"].map(quota)
    selected = selected[selected["rank"] < selected["quota"]].copy()
    selected["method"] = method
    return selected


def _select_shared_gene_knn(
    nodes: pd.DataFrame,
    quota: pd.Series,
    *,
    scope: str,
    edges_per_source: int,
    feature_by_cell: dict[str, np.ndarray],
) -> pd.DataFrame:
    metadata = nodes.set_index("node_index")
    rows: list[pd.DataFrame] = []
    for source_domain, target_domain in (
        (MACAQUE_DOMAIN, MARMOSET_DOMAIN),
        (MARMOSET_DOMAIN, MACAQUE_DOMAIN),
    ):
        direction_sources = np.asarray(
            [node for node in quota.index if metadata.at[node, "domain"] == source_domain],
            dtype=np.int64,
        )
        target = nodes[nodes["domain"] == target_domain]
        if scope == "both_ontology_hidden":
            target = target[~target["ontology_visible"]]
        target_nodes = target["node_index"].to_numpy(dtype=np.int64)
        source_features = np.vstack(
            [feature_by_cell[str(metadata.at[node, "source_cell_id"])] for node in direction_sources]
        )
        target_features = np.vstack(
            [feature_by_cell[str(metadata.at[node, "source_cell_id"])] for node in target_nodes]
        )
        max_neighbors = int(quota.loc[direction_sources].max())
        model = NearestNeighbors(n_neighbors=max_neighbors, metric="cosine").fit(
            target_features
        )
        distance, neighbor = model.kneighbors(source_features)
        direction_rows: list[dict[str, object]] = []
        for row_index, source_node in enumerate(direction_sources):
            source_quota = int(quota.at[source_node])
            for rank in range(source_quota):
                direction_rows.append(
                    {
                        "src": int(source_node),
                        "dst": int(target_nodes[neighbor[row_index, rank]]),
                        "selection_score": float(1.0 - distance[row_index, rank]),
                        "rank": rank,
                        "quota": source_quota,
                        "method": "shared_gene_knn",
                    }
                )
        frame = pd.DataFrame(direction_rows)
        rows.append(frame)
    selected = pd.concat(rows, ignore_index=True)
    for prefix, endpoint in (("src", "src"), ("dst", "dst")):
        for column in (
            "domain",
            "donor",
            "cell_type_ontology_term_id",
            "ontology_visible",
            "source_cell_id",
        ):
            selected[f"{prefix}_{column}"] = selected[endpoint].map(metadata[column])
    return selected


def _add_outcome(frame: pd.DataFrame, scope: str) -> pd.DataFrame:
    result = frame.copy()
    result["scope"] = scope
    result["exact_match"] = (
        result["src_cell_type_ontology_term_id"].astype(str)
        == result["dst_cell_type_ontology_term_id"].astype(str)
    ).astype(float)
    return result


def _donor_blocks(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby(
            ["scope", "method", "src_domain", "src_donor", "dst_donor"],
            observed=True,
        )
        .agg(matches=("exact_match", "sum"), edges=("exact_match", "size"))
        .reset_index()
    )


def _bootstrap_draws(
    nodes: pd.DataFrame, replicates: int, seed: int
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    macaque = sorted(
        nodes.loc[nodes["domain"] == MACAQUE_DOMAIN, "donor"].astype(str).unique()
    )
    marmoset = sorted(
        nodes.loc[nodes["domain"] == MARMOSET_DOMAIN, "donor"].astype(str).unique()
    )
    rng = np.random.default_rng(seed)
    macaque_draw = rng.integers(0, len(macaque), size=(replicates, len(macaque)))
    marmoset_draw = rng.integers(0, len(marmoset), size=(replicates, len(marmoset)))
    macaque_weights = np.stack(
        [(macaque_draw == index).sum(axis=1) for index in range(len(macaque))], axis=1
    )
    marmoset_weights = np.stack(
        [(marmoset_draw == index).sum(axis=1) for index in range(len(marmoset))], axis=1
    )
    return macaque, marmoset, macaque_weights, marmoset_weights


def _bootstrap_method(
    blocks: pd.DataFrame,
    method: str,
    scope: str,
    macaque: list[str],
    marmoset: list[str],
    macaque_weights: np.ndarray,
    marmoset_weights: np.ndarray,
) -> np.ndarray:
    scoped = blocks[(blocks["method"] == method) & (blocks["scope"] == scope)]
    total_matches = np.zeros((len(macaque), len(marmoset)), dtype=float)
    total_edges = np.zeros_like(total_matches)
    for row in scoped.itertuples(index=False):
        if row.src_domain == MACAQUE_DOMAIN:
            left, right = macaque.index(str(row.src_donor)), marmoset.index(str(row.dst_donor))
        else:
            left, right = macaque.index(str(row.dst_donor)), marmoset.index(str(row.src_donor))
        total_matches[left, right] += float(row.matches)
        total_edges[left, right] += float(row.edges)
    numerator = np.einsum(
        "ri,ij,rj->r", macaque_weights, total_matches, marmoset_weights
    )
    denominator = np.einsum(
        "ri,ij,rj->r", macaque_weights, total_edges, marmoset_weights
    )
    return np.divide(
        numerator,
        denominator,
        out=np.full(len(numerator), np.nan),
        where=denominator > 0,
    )


def _summaries(
    selected: pd.DataFrame,
    blocks: pd.DataFrame,
    nodes: pd.DataFrame,
    bootstrap_replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str], np.ndarray]]:
    macaque, marmoset, macaque_weights, marmoset_weights = _bootstrap_draws(
        nodes, bootstrap_replicates, seed
    )
    bootstrap: dict[tuple[str, str], np.ndarray] = {}
    rows: list[dict[str, object]] = []
    for (scope, method), frame in selected.groupby(["scope", "method"], observed=True):
        values = _bootstrap_method(
            blocks,
            str(method),
            str(scope),
            macaque,
            marmoset,
            macaque_weights,
            marmoset_weights,
        )
        bootstrap[(str(scope), str(method))] = values
        rows.append(
            {
                "scope": str(scope),
                "method": str(method),
                "exact_precision": float(frame["exact_match"].mean()),
                "ci95_low": float(np.nanquantile(values, 0.025)),
                "ci95_high": float(np.nanquantile(values, 0.975)),
                "n_edges": int(len(frame)),
                "n_sources": int(frame["src"].nunique()),
            }
        )
    comparisons = [
        ("dogma_posterior", "shared_gene_knn"),
        ("dogma_expression", "shared_gene_knn"),
        ("dogma_posterior", "dogma_expression"),
        ("dogma_lower_bound", "shared_gene_knn"),
        ("dogma_low_conflict", "shared_gene_knn"),
    ]
    delta_rows: list[dict[str, object]] = []
    for scope in sorted(selected["scope"].unique()):
        for left, right in comparisons:
            delta = bootstrap[(scope, left)] - bootstrap[(scope, right)]
            observed_left = selected[
                (selected.scope == scope) & (selected.method == left)
            ].exact_match.mean()
            observed_right = selected[
                (selected.scope == scope) & (selected.method == right)
            ].exact_match.mean()
            delta_rows.append(
                {
                    "scope": scope,
                    "left": left,
                    "right": right,
                    "precision_delta": float(observed_left - observed_right),
                    "ci95_low": float(np.nanquantile(delta, 0.025)),
                    "ci95_high": float(np.nanquantile(delta, 0.975)),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(delta_rows), bootstrap


def _permutation_controls(
    selected: pd.DataFrame,
    nodes: pd.DataFrame,
    permutations: int,
    seed: int,
) -> pd.DataFrame:
    metadata = nodes.set_index("node_index")
    labels = metadata["cell_type_ontology_term_id"].astype(str).copy()
    groups = [
        frame["node_index"].to_numpy(dtype=np.int64)
        for _, frame in nodes.groupby(["domain", "donor"], observed=True)
        if frame["domain"].iat[0] in {MACAQUE_DOMAIN, MARMOSET_DOMAIN}
    ]
    rng = np.random.default_rng(seed)
    methods = ("dogma_posterior", "shared_gene_knn")
    rows: list[dict[str, object]] = []
    for scope in sorted(selected["scope"].unique()):
        frames = {
            method: selected[(selected.scope == scope) & (selected.method == method)]
            for method in methods
        }
        null = {method: np.empty(permutations, dtype=float) for method in methods}
        for replicate in range(permutations):
            permuted = labels.copy()
            for indices in groups:
                permuted.loc[indices] = rng.permutation(permuted.loc[indices].to_numpy())
            for method, frame in frames.items():
                null[method][replicate] = float(
                    np.mean(
                        permuted.loc[frame.src.to_numpy(dtype=int)].to_numpy()
                        == permuted.loc[frame.dst.to_numpy(dtype=int)].to_numpy()
                    )
                )
        for method, frame in frames.items():
            observed = float(frame.exact_match.mean())
            tolerance = 1e-12 * max(1.0, abs(observed))
            rows.append(
                {
                    "scope": scope,
                    "method": method,
                    "observed": observed,
                    "null_mean": float(null[method].mean()),
                    "null_ci95_low": float(np.quantile(null[method], 0.025)),
                    "null_ci95_high": float(np.quantile(null[method], 0.975)),
                    "p_greater_equal": float(
                        (1 + np.sum(null[method] >= observed - tolerance))
                        / (permutations + 1)
                    ),
                }
            )
    return pd.DataFrame(rows)


def _write_report(
    output_dir: Path,
    metrics: pd.DataFrame,
    deltas: pd.DataFrame,
    controls: pd.DataFrame,
    diagnostics: dict[str, int],
    candidate_selection_mode: str,
) -> None:
    if candidate_selection_mode == "ontology_free":
        circularity_boundary = [
            "The confirmatory artifact excluded ontology from candidate selection and",
            "edge evidence, so the Cell Ontology endpoint did not construct its support.",
            "The endpoint still represents static cell identity encoded by expression.",
        ]
    else:
        circularity_boundary = [
            "This canonical artifact used soft ontology during candidate selection, so",
            "the Cell Ontology result is exploratory; the ontology-free artifact is the",
            "confirmatory comparison.",
        ]
    lines = [
        "# DOGMA matched cross-edge semantic audit",
        "",
        "Every method preserves the same per-source endpoint budget, capped at ten.",
        "The expression baseline uses 4,000 variance-selected shared genes and cosine kNN.",
        "",
        f"Shared genes: {diagnostics['shared_genes']}; genes used: {diagnostics['genes_used']}",
        "",
        "## Method precision",
        "",
        "| Scope | Method | Precision | 95% crossed-donor CI | Edges | Sources |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in metrics.itertuples(index=False):
        lines.append(
            f"| {row.scope} | {row.method} | {row.exact_precision:.4f} | "
            f"[{row.ci95_low:.4f}, {row.ci95_high:.4f}] | {row.n_edges} | "
            f"{row.n_sources} |"
        )
    lines.extend(
        [
            "",
            "## Paired crossed-donor deltas",
            "",
            "| Scope | Left | Right | Delta | 95% CI |",
            "|---|---|---|---:|---:|",
        ]
    )
    for row in deltas.itertuples(index=False):
        lines.append(
            f"| {row.scope} | {row.left} | {row.right} | "
            f"{row.precision_delta:.4f} | [{row.ci95_low:.4f}, {row.ci95_high:.4f}] |"
        )
    lines.extend(
        [
            "",
            "## Donor-stratified label permutations",
            "",
            "| Scope | Method | Observed | Null mean | Null 95% | p |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in controls.itertuples(index=False):
        lines.append(
            f"| {row.scope} | {row.method} | {row.observed:.4f} | "
            f"{row.null_mean:.4f} | [{row.null_ci95_low:.4f}, "
            f"{row.null_ci95_high:.4f}] | {row.p_greater_equal:.4g} |"
        )
    lines.extend(
        [
            "",
            "## Claim boundary",
            "",
            "This matched audit isolates edge ranking from endpoint budget and shared",
            "expression geometry.",
            *circularity_boundary,
            "Results support only static same-tissue semantic transfer, not time, lineage,",
            "perturbation causality, or growth/death.",
            "",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, object]:
    if args.edges_per_source < 1:
        raise ValueError("edges-per-source must be positive")
    if args.permutations < 100 or args.bootstrap_replicates < 100:
        raise ValueError("Use at least 100 permutations and bootstrap replicates")
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    nodes, candidates = _load_candidates(artifact)
    macaque, marmoset, macaque_features, marmoset_features, diagnostics = (
        _load_shared_expression(
            args.paper_bio_src,
            args.macaque_expression,
            args.marmoset_expression,
        )
    )
    feature_by_cell = {
        **_feature_lookup(macaque, macaque_features),
        **_feature_lookup(marmoset, marmoset_features),
    }
    frames: list[pd.DataFrame] = []
    scope_counts: dict[str, int] = {}
    for scope in ("all", "both_ontology_hidden"):
        scoped, quota = _common_sources(candidates, scope, args.edges_per_source)
        scope_counts[scope] = int(len(quota))
        for method in SCORE_SPECS:
            frames.append(
                _add_outcome(
                    _select_dogma(
                        scoped,
                        quota,
                        method=method,
                        edges_per_source=args.edges_per_source,
                    ),
                    scope,
                )
            )
        frames.append(
            _add_outcome(
                _select_shared_gene_knn(
                    nodes,
                    quota,
                    scope=scope,
                    edges_per_source=args.edges_per_source,
                    feature_by_cell=feature_by_cell,
                ),
                scope,
            )
        )
    selected = pd.concat(frames, ignore_index=True, sort=False)
    blocks = _donor_blocks(selected)
    metrics, deltas, _ = _summaries(
        selected, blocks, nodes, args.bootstrap_replicates, args.seed
    )
    controls = _permutation_controls(
        selected, nodes, args.permutations, args.seed
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected.to_csv(args.output_dir / "selected_edges.csv.gz", index=False)
    blocks.to_csv(args.output_dir / "donor_pair_blocks.csv", index=False)
    metrics.to_csv(args.output_dir / "method_metrics.csv", index=False)
    deltas.to_csv(args.output_dir / "paired_deltas.csv", index=False)
    controls.to_csv(args.output_dir / "permutation_controls.csv", index=False)
    summary = {
        "protocol": {
            "species_pair": ["Macaca_mulatta", "Callithrix_jacchus"],
            "edge_budget": (
                f"exact frozen-candidate quota per source, capped at {args.edges_per_source}"
            ),
            "primary_scope": "both ontology-reference labels hidden",
            "confidence_interval": "paired crossed bootstrap over donors of both species",
            "null": "labels permuted within domain and donor",
            "permutations": args.permutations,
            "bootstrap_replicates": args.bootstrap_replicates,
            "seed": args.seed,
            "candidate_selection_mode": args.candidate_selection_mode,
            "artifact": str(args.artifact.resolve()),
            "artifact_hash": artifact.manifest.get("artifact_hash"),
        },
        "shared_expression": diagnostics,
        "sources_by_scope": scope_counts,
        "method_metrics": metrics.to_dict(orient="records"),
        "paired_deltas": deltas.to_dict(orient="records"),
        "permutation_controls": controls.to_dict(orient="records"),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    _write_report(
        args.output_dir,
        metrics,
        deltas,
        controls,
        diagnostics,
        args.candidate_selection_mode,
    )
    return summary


def main() -> None:
    print(json.dumps(run(parse_args()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
