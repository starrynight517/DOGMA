from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


MACAQUE_DOMAIN = "graph3/Macaque.h5ad"
MARMOSET_DOMAIN = "graph3/Marmoset.h5ad"
ENDPOINTS = ("CrossSpeciesCluster", "Subclass", "Cluster")
COMPARISONS = (
    ("dogma_posterior", "shared_gene_knn"),
    ("dogma_expression", "shared_gene_knn"),
    ("dogma_posterior", "dogma_expression"),
    ("dogma_lower_bound", "shared_gene_knn"),
    ("dogma_low_conflict", "shared_gene_knn"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate matched DOGMA/shared-gene edges against source-author "
            "cross-species cluster annotations hidden from graph fitting."
        )
    )
    parser.add_argument("--selected-edges", type=Path, required=True)
    parser.add_argument("--macaque-h5ad", type=Path, required=True)
    parser.add_argument("--marmoset-h5ad", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument(
        "--candidate-selection-mode",
        choices=("canonical_ontology_weighted", "ontology_free"),
        required=True,
        help="How the upstream frozen candidate support was constructed.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _load_nodes(macaque_path: Path, marmoset_path: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path, domain in (
        (macaque_path, MACAQUE_DOMAIN),
        (marmoset_path, MARMOSET_DOMAIN),
    ):
        adata = ad.read_h5ad(path, backed="r")
        missing = set(ENDPOINTS) - set(adata.obs.columns)
        if missing:
            raise ValueError(f"{path} lacks author endpoints: {sorted(missing)}")
        frame = adata.obs.loc[:, ["donor_id", *ENDPOINTS]].copy()
        frame["source_cell_id"] = adata.obs_names.astype(str)
        frame["domain"] = domain
        adata.file.close()
        frames.append(frame.reset_index(drop=True))
    nodes = pd.concat(frames, ignore_index=True)
    if nodes["source_cell_id"].duplicated().any():
        raise ValueError("Author endpoint cell identifiers are not unique")
    nodes["local_index"] = np.arange(len(nodes), dtype=np.int64)
    for endpoint in ENDPOINTS:
        nodes[endpoint] = nodes[endpoint].astype(str)
        if nodes[endpoint].isin({"", "nan", "None"}).any():
            raise ValueError(f"Endpoint {endpoint} contains missing labels")
    return nodes


def _attach_endpoints(edges: pd.DataFrame, nodes: pd.DataFrame) -> pd.DataFrame:
    metadata = nodes.set_index("source_cell_id")
    result = edges.copy()
    result["src_local"] = result["src_source_cell_id"].astype(str).map(
        metadata["local_index"]
    )
    result["dst_local"] = result["dst_source_cell_id"].astype(str).map(
        metadata["local_index"]
    )
    if result[["src_local", "dst_local"]].isna().any().any():
        raise ValueError("Selected edges do not align with author h5ad cells")
    frames: list[pd.DataFrame] = []
    for endpoint in ENDPOINTS:
        frame = result.copy()
        frame["endpoint"] = endpoint
        src_label = frame["src_source_cell_id"].astype(str).map(metadata[endpoint])
        dst_label = frame["dst_source_cell_id"].astype(str).map(metadata[endpoint])
        frame["exact_match"] = (src_label == dst_label).astype(float)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True, sort=False)


def _bootstrap_draws(
    nodes: pd.DataFrame, replicates: int, seed: int
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    macaque = sorted(
        nodes.loc[nodes.domain == MACAQUE_DOMAIN, "donor_id"].astype(str).unique()
    )
    marmoset = sorted(
        nodes.loc[nodes.domain == MARMOSET_DOMAIN, "donor_id"].astype(str).unique()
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


def _block_table(outcomes: pd.DataFrame) -> pd.DataFrame:
    return (
        outcomes.groupby(
            [
                "scope",
                "endpoint",
                "method",
                "src_domain",
                "src_donor",
                "dst_donor",
            ],
            observed=True,
        )
        .agg(matches=("exact_match", "sum"), edges=("exact_match", "size"))
        .reset_index()
    )


def _bootstrap_method(
    blocks: pd.DataFrame,
    *,
    scope: str,
    endpoint: str,
    method: str,
    macaque: list[str],
    marmoset: list[str],
    macaque_weights: np.ndarray,
    marmoset_weights: np.ndarray,
) -> np.ndarray:
    frame = blocks[
        (blocks.scope == scope)
        & (blocks.endpoint == endpoint)
        & (blocks.method == method)
    ]
    matches = np.zeros((len(macaque), len(marmoset)), dtype=float)
    edge_counts = np.zeros_like(matches)
    for row in frame.itertuples(index=False):
        if row.src_domain == MACAQUE_DOMAIN:
            left = macaque.index(str(row.src_donor))
            right = marmoset.index(str(row.dst_donor))
        else:
            left = macaque.index(str(row.dst_donor))
            right = marmoset.index(str(row.src_donor))
        matches[left, right] += float(row.matches)
        edge_counts[left, right] += float(row.edges)
    numerator = np.einsum("ri,ij,rj->r", macaque_weights, matches, marmoset_weights)
    denominator = np.einsum(
        "ri,ij,rj->r", macaque_weights, edge_counts, marmoset_weights
    )
    return np.divide(
        numerator,
        denominator,
        out=np.full(len(numerator), np.nan),
        where=denominator > 0,
    )


def _summarize(
    outcomes: pd.DataFrame,
    blocks: pd.DataFrame,
    nodes: pd.DataFrame,
    replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    macaque, marmoset, macaque_weights, marmoset_weights = _bootstrap_draws(
        nodes, replicates, seed
    )
    bootstraps: dict[tuple[str, str, str], np.ndarray] = {}
    rows: list[dict[str, object]] = []
    for (scope, endpoint, method), frame in outcomes.groupby(
        ["scope", "endpoint", "method"], observed=True
    ):
        values = _bootstrap_method(
            blocks,
            scope=str(scope),
            endpoint=str(endpoint),
            method=str(method),
            macaque=macaque,
            marmoset=marmoset,
            macaque_weights=macaque_weights,
            marmoset_weights=marmoset_weights,
        )
        bootstraps[(str(scope), str(endpoint), str(method))] = values
        rows.append(
            {
                "scope": str(scope),
                "endpoint": str(endpoint),
                "method": str(method),
                "exact_precision": float(frame.exact_match.mean()),
                "ci95_low": float(np.nanquantile(values, 0.025)),
                "ci95_high": float(np.nanquantile(values, 0.975)),
                "n_edges": int(len(frame)),
                "n_sources": int(frame.src.nunique()),
            }
        )
    delta_rows: list[dict[str, object]] = []
    for scope in sorted(outcomes.scope.unique()):
        for endpoint in ENDPOINTS:
            for left, right in COMPARISONS:
                left_values = bootstraps[(scope, endpoint, left)]
                right_values = bootstraps[(scope, endpoint, right)]
                delta = left_values - right_values
                observed_left = outcomes[
                    (outcomes.scope == scope)
                    & (outcomes.endpoint == endpoint)
                    & (outcomes.method == left)
                ].exact_match.mean()
                observed_right = outcomes[
                    (outcomes.scope == scope)
                    & (outcomes.endpoint == endpoint)
                    & (outcomes.method == right)
                ].exact_match.mean()
                delta_rows.append(
                    {
                        "scope": scope,
                        "endpoint": endpoint,
                        "left": left,
                        "right": right,
                        "precision_delta": float(observed_left - observed_right),
                        "ci95_low": float(np.nanquantile(delta, 0.025)),
                        "ci95_high": float(np.nanquantile(delta, 0.975)),
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(delta_rows)


def _permutation_controls(
    outcomes: pd.DataFrame,
    nodes: pd.DataFrame,
    permutations: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = [
        frame.local_index.to_numpy(dtype=np.int64)
        for _, frame in nodes.groupby(["domain", "donor_id"], observed=True)
    ]
    methods = ("dogma_posterior", "dogma_expression", "shared_gene_knn")
    rows: list[dict[str, object]] = []
    for endpoint in ("CrossSpeciesCluster", "Subclass"):
        labels = nodes[endpoint].astype(str).to_numpy()
        for scope in sorted(outcomes.scope.unique()):
            frames = {
                method: outcomes[
                    (outcomes.endpoint == endpoint)
                    & (outcomes.scope == scope)
                    & (outcomes.method == method)
                ]
                for method in methods
            }
            null = {method: np.empty(permutations, dtype=float) for method in methods}
            for replicate in range(permutations):
                permuted = labels.copy()
                for indices in groups:
                    permuted[indices] = rng.permutation(permuted[indices])
                for method, frame in frames.items():
                    null[method][replicate] = float(
                        np.mean(
                            permuted[frame.src_local.to_numpy(dtype=np.int64)]
                            == permuted[frame.dst_local.to_numpy(dtype=np.int64)]
                        )
                    )
            for method, frame in frames.items():
                observed = float(frame.exact_match.mean())
                tolerance = 1e-12 * max(1.0, abs(observed))
                rows.append(
                    {
                        "scope": scope,
                        "endpoint": endpoint,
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
    candidate_selection_mode: str,
) -> None:
    primary_metrics = metrics[
        (metrics.scope == "both_ontology_hidden")
        & metrics.endpoint.isin({"CrossSpeciesCluster", "Subclass"})
    ]
    primary_deltas = deltas[
        (deltas.scope == "both_ontology_hidden")
        & deltas.endpoint.isin({"CrossSpeciesCluster", "Subclass"})
    ]
    lines = [
        "# Source-author cross-species endpoint audit",
        "",
        "The source study's CrossSpeciesCluster/Subclass labels were not loaded by",
        "the DOGMA graph builder. The primary scope also hides Cell Ontology reference",
        "labels at both edge endpoints.",
        "",
        "## Primary precision",
        "",
        "| Endpoint | Method | Precision | 95% crossed-donor CI | Edges |",
        "|---|---|---:|---:|---:|",
    ]
    for row in primary_metrics.itertuples(index=False):
        lines.append(
            f"| {row.endpoint} | {row.method} | {row.exact_precision:.4f} | "
            f"[{row.ci95_low:.4f}, {row.ci95_high:.4f}] | {row.n_edges} |"
        )
    if candidate_selection_mode == "ontology_free":
        candidate_boundary = [
            "The confirmatory artifact excluded ontology from candidate selection and",
            "from edge evidence. This removes the main circularity with standardized",
            "Cell Ontology, although source-author annotations can still be correlated",
            "with cell identity encoded by expression.",
        ]
    else:
        candidate_boundary = [
            "Candidate selection in this canonical artifact used a soft-ontology weight;",
            "the result is exploratory and requires the ontology-free artifact for the",
            "confirmatory expression/evolution-support claim.",
        ]
    lines.extend(
        [
            "",
            "## Primary paired deltas",
            "",
            "| Endpoint | Left | Right | Delta | 95% CI |",
            "|---|---|---|---:|---:|",
        ]
    )
    for row in primary_deltas.itertuples(index=False):
        lines.append(
            f"| {row.endpoint} | {row.left} | {row.right} | "
            f"{row.precision_delta:.4f} | [{row.ci95_low:.4f}, {row.ci95_high:.4f}] |"
        )
    lines.extend(
        [
            "",
            "## Permutation controls",
            "",
            "| Scope | Endpoint | Method | Observed | Null | p |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for row in controls.itertuples(index=False):
        lines.append(
            f"| {row.scope} | {row.endpoint} | {row.method} | {row.observed:.4f} | "
            f"{row.null_mean:.4f} | {row.p_greater_equal:.4g} |"
        )
    lines.extend(
        [
            "",
            "## Claim boundary",
            "",
            "Author labels are an independent semantic endpoint relative to DOGMA's",
            "standardized Cell Ontology field, but they remain annotations from the",
            "same source study.",
            *candidate_boundary,
            "Donor counts are only three per species. No time, lineage, perturbation,",
            "or causal claim follows.",
            "",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, object]:
    if args.bootstrap_replicates < 100 or args.permutations < 100:
        raise ValueError("Use at least 100 bootstrap/permutation replicates")
    nodes = _load_nodes(args.macaque_h5ad, args.marmoset_h5ad)
    selected = pd.read_csv(args.selected_edges, low_memory=False)
    outcomes = _attach_endpoints(selected, nodes)
    blocks = _block_table(outcomes)
    metrics, deltas = _summarize(
        outcomes, blocks, nodes, args.bootstrap_replicates, args.seed
    )
    controls = _permutation_controls(outcomes, nodes, args.permutations, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output_dir / "author_endpoint_metrics.csv", index=False)
    deltas.to_csv(args.output_dir / "author_endpoint_deltas.csv", index=False)
    controls.to_csv(args.output_dir / "permutation_controls.csv", index=False)
    blocks.to_csv(args.output_dir / "donor_pair_blocks.csv", index=False)
    summary = {
        "protocol": {
            "author_endpoints": list(ENDPOINTS),
            "primary_scope": "both ontology-reference labels hidden",
            "statistical_unit": "crossed donor bootstrap, three donors per species",
            "permutations": args.permutations,
            "bootstrap_replicates": args.bootstrap_replicates,
            "seed": args.seed,
            "candidate_selection_mode": args.candidate_selection_mode,
            "selected_edges": str(args.selected_edges.resolve()),
        },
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
        args.candidate_selection_mode,
    )
    return summary


def main() -> None:
    print(json.dumps(run(parse_args()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
