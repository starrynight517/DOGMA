from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from dogma.freeze.artifact import FrozenTransportGraph


HUMAN_BLOOD_DOMAIN = "graph3/Human_blood.h5ad"
DOGMA_SCORES = {
    "dogma_posterior": "transition_prob_mean",
    "dogma_lower_bound": "transition_prob_q05",
    "dogma_expression": "expression_score",
}
COMPARISONS = (
    ("dogma_posterior", "pca100_knn"),
    ("dogma_posterior", "scvi_knn"),
    ("dogma_posterior", "dogma_expression"),
    ("dogma_expression", "pca100_knn"),
    ("dogma_expression", "scvi_knn"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit ontology-free DOGMA blood-state preservation across 10x/Smart-seq2 "
            "protocols against exact-budget PCA100 and scVI nearest-neighbor baselines."
        )
    )
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--human-blood-h5ad", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--edges-per-source-assay", type=int, default=5)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _load_metadata_and_features(
    path: Path,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray]]:
    adata = ad.read_h5ad(path, backed="r")
    required = {"assay", "donor_id", "sample_id", "cell_type"}
    missing = required - set(adata.obs.columns)
    if missing:
        raise ValueError(f"Human blood metadata lacks {sorted(missing)}")
    for key in ("X_scRNA_pca100", "X_scvi"):
        if key not in adata.obsm:
            raise ValueError(f"Human blood h5ad lacks obsm[{key!r}]")
    metadata = adata.obs.loc[:, sorted(required)].copy()
    metadata["source_cell_id"] = adata.obs_names.astype(str)
    pca = np.asarray(adata.obsm["X_scRNA_pca100"], dtype=np.float32)
    scvi = np.asarray(adata.obsm["X_scvi"], dtype=np.float32)
    adata.file.close()
    if metadata.source_cell_id.duplicated().any():
        raise ValueError("Human blood cell identifiers are not unique")
    ids = metadata.source_cell_id.astype(str).to_numpy()
    return (
        metadata.reset_index(drop=True),
        {cell_id: pca[index] for index, cell_id in enumerate(ids)},
        {cell_id: scvi[index] for index, cell_id in enumerate(ids)},
    )


def _load_candidates(
    artifact: FrozenTransportGraph,
    metadata: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    nodes = artifact.nodes.copy()
    human = nodes[nodes.domain.astype(str).eq(HUMAN_BLOOD_DOMAIN)].copy()
    cell_metadata = metadata.set_index("source_cell_id")
    for column in ("assay", "donor_id", "sample_id", "cell_type"):
        human[column] = human.source_cell_id.astype(str).map(cell_metadata[column])
    if human[["assay", "donor_id", "sample_id", "cell_type"]].isna().any().any():
        raise ValueError("Frozen human blood nodes do not align with h5ad metadata")
    human = human.rename(columns={"donor_id": "author_donor"})
    node_metadata = human.set_index("node_index")

    edges = artifact.edges.copy()
    edges = edges[
        edges.is_message_passing_edge.astype(bool)
        & edges.condition.astype(str).eq("observed")
        & edges.relation_type.astype(str).eq("static_similarity")
        & edges.src.isin(node_metadata.index)
        & edges.dst.isin(node_metadata.index)
    ].copy()
    expression = artifact.evidence[
        artifact.evidence.evidence_type.astype(str).eq("expression_mnn")
    ].copy()
    expression["expression_score"] = (
        expression.normalized_score.to_numpy(dtype=float)
        * expression.reliability_mean.to_numpy(dtype=float)
    )
    expression = expression[["edge_id", "expression_score"]].drop_duplicates("edge_id")
    edges = edges.merge(expression, on="edge_id", how="inner", validate="one_to_one")
    for prefix, endpoint in (("src", "src"), ("dst", "dst")):
        for column in ("assay", "author_donor", "sample_id", "cell_type", "source_cell_id"):
            edges[f"{prefix}_{column}"] = edges[endpoint].map(node_metadata[column])
    edges = edges[edges.src_assay.astype(str).ne(edges.dst_assay.astype(str))].copy()
    if edges.empty:
        raise ValueError("No ontology-free static cross-protocol candidates were found")
    return human, edges


def _tasks(
    candidates: pd.DataFrame,
    *,
    scope: str,
    cap: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scoped = candidates
    if scope == "cross_donor":
        scoped = scoped[
            scoped.src_author_donor.astype(str).ne(scoped.dst_author_donor.astype(str))
        ]
    counts = (
        scoped.groupby(["src", "dst_assay"], observed=True)
        .size()
        .rename("candidate_count")
        .reset_index()
    )
    counts["quota"] = counts.candidate_count.clip(upper=cap).astype(int)
    counts = counts[counts.quota.gt(0)].copy()
    scoped = scoped.merge(
        counts[["src", "dst_assay", "quota"]],
        on=["src", "dst_assay"],
        how="inner",
        validate="many_to_one",
    )
    return scoped, counts


def _select_dogma(
    candidates: pd.DataFrame,
    *,
    method: str,
    scope: str,
) -> pd.DataFrame:
    score = DOGMA_SCORES[method]
    selected = candidates.sort_values(
        ["src", "dst_assay", score, "dst"],
        ascending=[True, True, False, True],
        kind="mergesort",
    ).copy()
    selected["rank"] = selected.groupby(
        ["src", "dst_assay"], observed=True
    ).cumcount()
    selected = selected[selected["rank"] < selected["quota"]].copy()
    selected["method"] = method
    selected["scope"] = scope
    return selected


def _feature_matrix(
    nodes: pd.DataFrame,
    feature_by_cell: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict[int, int]]:
    matrix = np.vstack(
        [feature_by_cell[str(cell_id)] for cell_id in nodes.source_cell_id.astype(str)]
    ).astype(np.float32, copy=False)
    matrix = normalize(matrix, norm="l2")
    row_by_node = {
        int(node): row for row, node in enumerate(nodes.node_index.to_numpy(dtype=np.int64))
    }
    return matrix, row_by_node


def _select_knn(
    nodes: pd.DataFrame,
    tasks: pd.DataFrame,
    feature_by_cell: dict[str, np.ndarray],
    *,
    method: str,
    scope: str,
) -> pd.DataFrame:
    matrix, row_by_node = _feature_matrix(nodes, feature_by_cell)
    metadata = nodes.set_index("node_index")
    assay_pools = {
        str(assay): frame.node_index.to_numpy(dtype=np.int64)
        for assay, frame in nodes.groupby("assay", observed=True)
    }
    rows: list[dict[str, object]] = []
    for task in tasks.itertuples(index=False):
        source = int(task.src)
        target_assay = str(task.dst_assay)
        pool = assay_pools[target_assay]
        if scope == "cross_donor":
            source_donor = str(metadata.at[source, "author_donor"])
            pool = np.asarray(
                [
                    node
                    for node in pool
                    if str(metadata.at[int(node), "author_donor"]) != source_donor
                ],
                dtype=np.int64,
            )
        quota = min(int(task.quota), len(pool))
        if quota < int(task.quota):
            raise ValueError(f"Target pool cannot satisfy frozen quota for source {source}")
        source_vector = matrix[row_by_node[source]]
        pool_rows = np.asarray([row_by_node[int(node)] for node in pool], dtype=np.int64)
        similarity = matrix[pool_rows] @ source_vector
        order = np.lexsort((pool, -similarity))[:quota]
        for rank, position in enumerate(order):
            target = int(pool[position])
            rows.append(
                {
                    "src": source,
                    "dst": target,
                    "dst_assay": target_assay,
                    "quota": int(task.quota),
                    "rank": rank,
                    "selection_score": float(similarity[position]),
                    "method": method,
                    "scope": scope,
                }
            )
    selected = pd.DataFrame(rows)
    for prefix, endpoint in (("src", "src"), ("dst", "dst")):
        for column in ("assay", "author_donor", "sample_id", "cell_type", "source_cell_id"):
            selected[f"{prefix}_{column}"] = selected[endpoint].map(metadata[column])
    return selected


def _add_outcomes(selected: pd.DataFrame) -> pd.DataFrame:
    result = selected.copy()
    result["exact_match"] = (
        result.src_cell_type.astype(str).eq(result.dst_cell_type.astype(str))
    ).astype(float)
    result["protocol_pair"] = (
        result.src_assay.astype(str) + " -> " + result.dst_assay.astype(str)
    )
    return result


def _summaries(
    selected: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    donor_values = (
        selected.groupby(["scope", "method", "src_author_donor"], observed=True)
        .agg(matches=("exact_match", "sum"), edges=("exact_match", "size"))
        .reset_index()
    )
    donor_values["precision"] = donor_values.matches / donor_values.edges
    rng = np.random.default_rng(seed)
    summary_rows: list[dict[str, object]] = []
    bootstrap: dict[tuple[str, str], np.ndarray] = {}
    observed: dict[tuple[str, str], float] = {}
    for scope in sorted(donor_values.scope.unique()):
        scoped = donor_values[donor_values.scope == scope]
        donors = sorted(scoped.src_author_donor.astype(str).unique())
        draw_indices = rng.integers(0, len(donors), size=(replicates, len(donors)))
        for method in sorted(scoped.method.unique()):
            frame = scoped[scoped.method == method].set_index("src_author_donor")
            values = frame.precision.reindex(donors).to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"Method {method} lacks a source donor in scope {scope}")
            draws = values[draw_indices].mean(axis=1)
            key = (str(scope), str(method))
            bootstrap[key] = draws
            observed[key] = float(values.mean())
            edge_frame = selected[(selected.scope == scope) & (selected.method == method)]
            summary_rows.append(
                {
                    "scope": str(scope),
                    "method": str(method),
                    "donor_macro_precision": float(values.mean()),
                    "edge_precision": float(edge_frame.exact_match.mean()),
                    "ci95_low": float(np.quantile(draws, 0.025)),
                    "ci95_high": float(np.quantile(draws, 0.975)),
                    "n_source_donors": int(len(values)),
                    "n_edges": int(len(edge_frame)),
                    "n_source_assay_tasks": int(
                        edge_frame[["src", "dst_assay"]].drop_duplicates().shape[0]
                    ),
                }
            )
    delta_rows: list[dict[str, object]] = []
    for scope in sorted(selected.scope.unique()):
        for left, right in COMPARISONS:
            delta = bootstrap[(scope, left)] - bootstrap[(scope, right)]
            delta_rows.append(
                {
                    "scope": scope,
                    "left": left,
                    "right": right,
                    "donor_macro_precision_delta": observed[(scope, left)]
                    - observed[(scope, right)],
                    "ci95_low": float(np.quantile(delta, 0.025)),
                    "ci95_high": float(np.quantile(delta, 0.975)),
                }
            )
    protocol = (
        selected.groupby(["scope", "method", "protocol_pair"], observed=True)
        .agg(
            exact_precision=("exact_match", "mean"),
            n_edges=("exact_match", "size"),
            n_sources=("src", "nunique"),
        )
        .reset_index()
    )
    return pd.DataFrame(summary_rows), pd.DataFrame(delta_rows), protocol


def _permutation_controls(
    selected: pd.DataFrame,
    nodes: pd.DataFrame,
    *,
    permutations: int,
    seed: int,
) -> pd.DataFrame:
    node_order = nodes.node_index.to_numpy(dtype=np.int64)
    max_node = int(node_order.max())
    labels = np.full(max_node + 1, "", dtype=object)
    labels[node_order] = nodes.cell_type.astype(str).to_numpy()
    groups = [
        frame.node_index.to_numpy(dtype=np.int64)
        for _, frame in nodes.groupby(["assay", "author_donor"], observed=True)
    ]
    methods = ("dogma_posterior", "pca100_knn", "scvi_knn")
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for scope in sorted(selected.scope.unique()):
        frames = {
            method: selected[(selected.scope == scope) & (selected.method == method)]
            for method in methods
        }
        null = {method: np.empty(permutations, dtype=float) for method in methods}
        for replicate in range(permutations):
            permuted = labels.copy()
            for indices in groups:
                permuted[indices] = rng.permutation(permuted[indices])
            for method, frame in frames.items():
                source = frame.src.to_numpy(dtype=np.int64)
                target = frame.dst.to_numpy(dtype=np.int64)
                null[method][replicate] = float(np.mean(permuted[source] == permuted[target]))
        for method, frame in frames.items():
            observed = float(frame.exact_match.mean())
            rows.append(
                {
                    "scope": scope,
                    "method": method,
                    "observed_edge_precision": observed,
                    "null_mean": float(null[method].mean()),
                    "null_ci95_low": float(np.quantile(null[method], 0.025)),
                    "null_ci95_high": float(np.quantile(null[method], 0.975)),
                    "p_greater_equal": float(
                        (1 + np.sum(null[method] >= observed - 1e-12))
                        / (permutations + 1)
                    ),
                }
            )
    return pd.DataFrame(rows)


def _write_report(
    output_dir: Path,
    metrics: pd.DataFrame,
    deltas: pd.DataFrame,
    protocol: pd.DataFrame,
    controls: pd.DataFrame,
    dataset: dict[str, object],
    decision: dict[str, object],
) -> None:
    primary_metrics = metrics[metrics.scope.eq("cross_donor")]
    primary_deltas = deltas[deltas.scope.eq("cross_donor")]
    lines = [
        "# Human-blood cross-protocol state audit",
        "",
        "The ontology-free Graph3 artifact is restricted to expression-MNN",
        "static-similarity candidates. Every method uses the exact same frozen",
        "source-by-target-assay quota. PCA100 and scVI kNN search the complete",
        "eligible target-assay pool and are therefore strong expression baselines.",
        "",
        f"Cells: {dataset['n_cells']}; donors: {dataset['n_donors']}; "
        f"protocols: {dataset['protocol_counts']}",
        "",
        "## Cross-donor primary result",
        "",
        "| Method | Donor-macro precision | 95% CI | Edge precision | Edges | Tasks |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in primary_metrics.itertuples(index=False):
        lines.append(
            f"| {row.method} | {row.donor_macro_precision:.4f} | "
            f"[{row.ci95_low:.4f}, {row.ci95_high:.4f}] | "
            f"{row.edge_precision:.4f} | {row.n_edges} | {row.n_source_assay_tasks} |"
        )
    lines.extend(
        [
            "",
            "## Paired donor deltas",
            "",
            "| Left | Right | Delta | 95% CI |",
            "|---|---|---:|---:|",
        ]
    )
    for row in primary_deltas.itertuples(index=False):
        lines.append(
            f"| {row.left} | {row.right} | {row.donor_macro_precision_delta:.4f} | "
            f"[{row.ci95_low:.4f}, {row.ci95_high:.4f}] |"
        )
    lines.extend(
        [
            "",
            "## Gates",
            "",
            f"- DOGMA posterior beats PCA100 kNN: {decision['beats_pca100_knn']}.",
            f"- DOGMA posterior beats scVI kNN: {decision['beats_scvi_knn']}.",
            f"- Overall cross-protocol DOGMA application: "
            f"{decision['application_passed']}.",
            "",
            "",
            "## Protocol-pair sensitivity",
            "",
            "| Scope | Method | Pair | Precision | Edges | Sources |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for row in protocol.itertuples(index=False):
        if row.scope == "cross_donor":
            lines.append(
                f"| {row.scope} | {row.method} | {row.protocol_pair} | "
                f"{row.exact_precision:.4f} | {row.n_edges} | {row.n_sources} |"
            )
    lines.extend(
        [
            "",
            "## Donor-and-assay-stratified permutations",
            "",
            "| Scope | Method | Observed | Null | p |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in controls.itertuples(index=False):
        lines.append(
            f"| {row.scope} | {row.method} | {row.observed_edge_precision:.4f} | "
            f"{row.null_mean:.4f} | {row.p_greater_equal:.4g} |"
        )
    lines.extend(
        [
            "",
            "## Claim boundary",
            "",
            "This evaluates static atlas harmonization across assay protocols, not",
            "cell motion, lineage, perturbation, or causality. The author cell-type",
            "endpoint was excluded from the ontology-free support, but PCA100 and scVI",
            "were computed from the same sampled study. Smart-seq2 has only 95 cells;",
            "protocol-pair results involving it are sensitivity analyses. Target cells are",
            "reused across source donors, so source-donor bootstrap does not capture all",
            "target-side dependence. A method claim",
            "requires DOGMA to beat both PCA100 and scVI, not only a permutation null.",
            "",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, object]:
    if args.edges_per_source_assay < 1:
        raise ValueError("edges-per-source-assay must be positive")
    if args.bootstrap_replicates < 100 or args.permutations < 100:
        raise ValueError("Use at least 100 bootstrap and permutation replicates")
    artifact = FrozenTransportGraph.load(args.artifact, verify_hashes=False)
    metadata, pca_by_cell, scvi_by_cell = _load_metadata_and_features(
        args.human_blood_h5ad
    )
    nodes, candidates = _load_candidates(artifact, metadata)
    frames: list[pd.DataFrame] = []
    task_counts: dict[str, int] = {}
    for scope in ("all_cross_protocol", "cross_donor"):
        scoped, tasks = _tasks(
            candidates,
            scope=scope,
            cap=args.edges_per_source_assay,
        )
        task_counts[scope] = int(len(tasks))
        for method in DOGMA_SCORES:
            frames.append(_select_dogma(scoped, method=method, scope=scope))
        frames.append(
            _select_knn(
                nodes,
                tasks,
                pca_by_cell,
                method="pca100_knn",
                scope=scope,
            )
        )
        frames.append(
            _select_knn(
                nodes,
                tasks,
                scvi_by_cell,
                method="scvi_knn",
                scope=scope,
            )
        )
    selected = _add_outcomes(pd.concat(frames, ignore_index=True, sort=False))
    metrics, deltas, protocol = _summaries(
        selected,
        replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    controls = _permutation_controls(
        selected,
        nodes,
        permutations=args.permutations,
        seed=args.seed,
    )
    primary_deltas = deltas[deltas.scope.eq("cross_donor")]

    def _delta(left: str, right: str) -> pd.Series:
        match = primary_deltas[
            primary_deltas.left.eq(left) & primary_deltas.right.eq(right)
        ]
        if len(match) != 1:
            raise ValueError(f"Missing primary delta for {left} versus {right}")
        return match.iloc[0]

    pca_delta = _delta("dogma_posterior", "pca100_knn")
    scvi_delta = _delta("dogma_posterior", "scvi_knn")
    decision = {
        "gate": (
            "DOGMA posterior donor-macro exact-state precision must beat both PCA100 "
            "and scVI kNN with paired donor-bootstrap CI lower bounds above zero"
        ),
        "beats_pca100_knn": bool(pca_delta.ci95_low > 0.0),
        "beats_scvi_knn": bool(scvi_delta.ci95_low > 0.0),
    }
    decision["application_passed"] = bool(
        decision["beats_pca100_knn"] and decision["beats_scvi_knn"]
    )
    dataset = {
        "n_cells": int(len(nodes)),
        "n_donors": int(nodes.author_donor.nunique()),
        "protocol_counts": {
            str(key): int(value) for key, value in nodes.assay.value_counts().items()
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected.to_csv(args.output_dir / "selected_edges.csv.gz", index=False)
    metrics.to_csv(args.output_dir / "method_metrics.csv", index=False)
    deltas.to_csv(args.output_dir / "paired_deltas.csv", index=False)
    protocol.to_csv(args.output_dir / "protocol_pair_metrics.csv", index=False)
    controls.to_csv(args.output_dir / "permutation_controls.csv", index=False)
    summary = {
        "protocol": {
            "artifact": str(args.artifact.resolve()),
            "artifact_hash": artifact.manifest.get("artifact_hash"),
            "candidate_relation": "observed static_similarity with expression_mnn evidence",
            "edge_budget": (
                "exact frozen source-by-target-assay quota capped at "
                f"{args.edges_per_source_assay}"
            ),
            "primary_scope": "cross protocol and cross donor",
            "statistical_unit": "source-donor macro and donor bootstrap",
            "permutation": "cell type shuffled within assay and donor",
            "bootstrap_replicates": args.bootstrap_replicates,
            "permutations": args.permutations,
            "seed": args.seed,
        },
        "dataset": dataset,
        "tasks_by_scope": task_counts,
        "decision": decision,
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
        protocol,
        controls,
        dataset,
        decision,
    )
    return summary


def main() -> None:
    print(json.dumps(run(parse_args()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
