from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler


DOMAIN_FILES = {
    "graph2/Lung.h5ad": "Lung.h5ad",
    "graph2/Small Intestine.h5ad": "Small Intestine.h5ad",
    "graph2/Tongue.h5ad": "Tongue.h5ad",
}
ENDPOINTS = ("broad_cell_class", "free_annotation", "cell_type")
DOGMA_METHODS = (
    "dogma_posterior",
    "dogma_expression",
    "dogma_decont_rerank",
    "dogma_posterior_decont_equal",
)
DENSE_METHODS = (
    "raw_pca100_knn",
    "raw_view_svd_knn",
    "decontx_svd_knn",
    "raw_decont_equal_knn",
    "random_exact_budget",
)
PRIMARY_SCOPES = ("both_ontology_hidden", "cross_donor_both_hidden")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit Graph2 cross-organ DOGMA transport against raw and decontX "
            "exact-budget neighbors using author annotations as endpoints."
        )
    )
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--sampled-data-root", type=Path, required=True)
    parser.add_argument("--biopag-artifact", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cross-k", type=int, default=8)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _ontology_visible(value: object) -> bool:
    if isinstance(value, dict):
        return bool(value.get("ontology_reference_label", False))
    if not isinstance(value, str):
        return False
    try:
        return bool(json.loads(value).get("ontology_reference_label", False))
    except (json.JSONDecodeError, AttributeError):
        return False


def _unit_rows(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.maximum(norms, 1e-8)).astype(np.float32, copy=False)


def _log_normalize(counts: sparse.csr_matrix) -> sparse.csr_matrix:
    matrix = counts.astype(np.float64).tocsr(copy=True)
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    scale = np.divide(
        1e4,
        totals,
        out=np.zeros_like(totals, dtype=np.float64),
        where=totals > 0,
    )
    matrix = sparse.diags(scale) @ matrix
    matrix.data = np.log1p(matrix.data)
    return matrix.astype(np.float32)


def _svd_embedding(
    counts: sparse.csr_matrix, components: int, seed: int
) -> np.ndarray:
    matrix = _log_normalize(counts)
    resolved = min(int(components), matrix.shape[0] - 1, matrix.shape[1] - 1)
    embedding = TruncatedSVD(
        n_components=resolved, random_state=seed
    ).fit_transform(matrix)
    embedding = StandardScaler().fit_transform(embedding)
    return _unit_rows(embedding)


def _load_author_metadata(
    data_root: Path, nodes: pd.DataFrame
) -> tuple[pd.DataFrame, np.ndarray]:
    frames: list[pd.DataFrame] = []
    pca_by_key: dict[tuple[str, str], np.ndarray] = {}
    for domain, file_name in DOMAIN_FILES.items():
        path = data_root / file_name
        adata = ad.read_h5ad(path, backed="r")
        required = {
            "broad_cell_class",
            "free_annotation",
            "cell_type",
            "donor_id",
            "method",
            "assay",
        }
        missing = sorted(required - set(adata.obs.columns))
        if missing:
            raise ValueError(f"{path} lacks author metadata: {missing}")
        frame = adata.obs.loc[:, sorted(required)].copy()
        frame["source_cell_id"] = adata.obs_names.astype(str)
        frame["domain"] = domain
        frame["author_row"] = np.arange(len(frame), dtype=np.int64)
        frames.append(frame.reset_index(drop=True))
        pca = np.asarray(adata.obsm["X_scRNA_pca100"], dtype=np.float32)
        for row, cell_id in enumerate(adata.obs_names.astype(str)):
            pca_by_key[(domain, cell_id)] = pca[row]
        adata.file.close()

    author = pd.concat(frames, ignore_index=True)
    if author.duplicated(["domain", "source_cell_id"]).any():
        raise ValueError("Author metadata keys are not unique")
    merged = nodes.merge(
        author,
        on=["domain", "source_cell_id"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_author"),
    ).sort_values("node_index")
    if merged["broad_cell_class"].isna().any():
        raise ValueError("Not every frozen node maps to sampled author metadata")
    expected = np.arange(len(merged), dtype=np.int64)
    if not np.array_equal(merged["node_index"].to_numpy(dtype=np.int64), expected):
        raise ValueError("Frozen node_index must be contiguous")

    pca = np.vstack(
        [
            pca_by_key[(str(row.domain), str(row.source_cell_id))]
            for row in merged.itertuples(index=False)
        ]
    ).astype(np.float32)
    domains = merged["domain"].astype(str).to_numpy()
    for domain in sorted(set(domains)):
        mask = domains == domain
        block = pca[mask].astype(np.float64)
        std = block.std(axis=0, keepdims=True)
        std[std < 1e-6] = 1.0
        pca[mask] = ((block - block.mean(axis=0, keepdims=True)) / std).astype(
            np.float32
        )
    merged["protocol"] = (
        merged["method"].astype(str).str.lower().map(
            lambda value: "smartseq" if "smart" in value else "10x"
        )
    )
    merged["ontology_visible"] = merged["visibility_flags"].map(_ontology_visible)
    for endpoint in ENDPOINTS:
        merged[endpoint] = merged[endpoint].fillna("unknown").astype(str)
    return merged, _unit_rows(pca)


def _load_decont_views(
    biopag_dir: Path,
    nodes: pd.DataFrame,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    manifest = json.loads((biopag_dir / "manifest.json").read_text(encoding="utf-8"))
    role = manifest["gene_views"]["roles"]["reliability_evidence"]
    genes = [str(value) for value in role["gene_symbols"]]
    latent_dim = int(manifest["config"]["latent_dim"])
    adata = ad.read_h5ad(biopag_dir / "biopag.h5ad")
    if "decontXcounts" not in adata.layers:
        raise ValueError("BioPAG artifact lacks decontXcounts")
    gene_index = pd.Index(adata.var_names.astype(str))
    selected = gene_index.get_indexer(genes)
    if np.any(selected < 0):
        raise ValueError("Frozen BioPAG reliability-evidence genes are incomplete")
    lookup = {
        (str(row.source_file), str(row.source_obs_name)): index
        for index, row in enumerate(adata.obs.itertuples(index=False))
    }
    order = np.asarray(
        [
            lookup[(str(row.domain), str(row.source_cell_id))]
            for row in nodes.itertuples(index=False)
        ],
        dtype=np.int64,
    )
    counts = adata.layers["counts"] if "counts" in adata.layers else adata.X
    raw = sparse.csr_matrix(counts)[order][:, selected].tocsr()
    decont = sparse.csr_matrix(adata.layers["decontXcounts"])[order][:, selected].tocsr()
    raw_embedding = _svd_embedding(raw, latent_dim, seed + 607)
    decont_embedding = _svd_embedding(decont, latent_dim, seed + 607)
    audit = {
        "biopag_artifact_id": manifest.get("artifact_id"),
        "biopag_edition": manifest.get("edition"),
        "gene_view": "reliability_evidence",
        "gene_view_indices_hash": role.get("indices_hash"),
        "genes": len(genes),
        "latent_dim": latent_dim,
        "decontx_status": [
            record.get("decontx_status") for record in manifest.get("input_records", [])
        ],
        "role_note": (
            "The gene view and SVD dimension were frozen by the earlier BioPAG "
            "artifact. Author labels are used only after neighbor selection."
        ),
    }
    return raw_embedding, decont_embedding, audit


def _load_candidates(
    artifact: Path, nodes: pd.DataFrame, raw_view: np.ndarray, decont_view: np.ndarray
) -> tuple[pd.DataFrame, dict[str, object]]:
    edges = pd.read_parquet(
        artifact / "edges.parquet",
        columns=[
            "edge_id",
            "src",
            "dst",
            "transition_prob_mean",
            "transition_prob_q05",
            "conflict_score",
            "is_message_passing_edge",
        ],
    )
    evidence = pd.read_parquet(
        artifact / "evidence.parquet",
        columns=[
            "edge_id",
            "evidence_type",
            "raw_score",
            "normalized_score",
            "reliability_mean",
        ],
    )
    expression = evidence[evidence["evidence_type"].eq("cross_tissue_expression")].copy()
    expression["expression_score"] = (
        expression["normalized_score"].to_numpy(dtype=float)
        * expression["reliability_mean"].to_numpy(dtype=float)
    )
    expression = expression.sort_values(
        ["edge_id", "expression_score"], ascending=[True, False]
    ).drop_duplicates("edge_id")
    expression = expression[["edge_id", "raw_score", "expression_score"]]
    edges = edges[edges["is_message_passing_edge"].astype(bool)].copy()
    domains = nodes["domain"].astype(str).to_numpy()
    cross = domains[edges["src"].to_numpy(dtype=np.int64)] != domains[
        edges["dst"].to_numpy(dtype=np.int64)
    ]
    edges = edges[cross].merge(expression, on="edge_id", how="left", validate="one_to_one")
    if edges["expression_score"].isna().any():
        raise ValueError("A Graph2 cross-organ candidate lacks expression support")
    src = edges["src"].to_numpy(dtype=np.int64)
    dst = edges["dst"].to_numpy(dtype=np.int64)
    edges["raw_view_similarity"] = np.einsum(
        "ij,ij->i", raw_view[src], raw_view[dst]
    )
    edges["decont_similarity"] = np.einsum(
        "ij,ij->i", decont_view[src], decont_view[dst]
    )
    edges["src_domain"] = domains[src]
    edges["dst_domain"] = domains[dst]
    edges["task_id"] = (
        edges["src"].astype(str) + "|" + edges["dst_domain"].astype(str)
    )
    for column in ("donor_id", "protocol", "ontology_visible"):
        values = nodes[column].to_numpy()
        edges[f"src_{column}"] = values[src]
        edges[f"dst_{column}"] = values[dst]
    degree = edges.groupby(["src", "dst_domain"], observed=True).size()
    audit = {
        "cross_edges": int(len(edges)),
        "source_target_organ_tasks": int(len(degree)),
        "all_sources": int(edges["src"].nunique()),
        "degree_min": int(degree.min()),
        "degree_median": float(degree.median()),
        "degree_mean": float(degree.mean()),
        "degree_max": int(degree.max()),
        "all_cross_edges_expression_supported": True,
    }
    return edges, audit


def _scope_candidates(candidates: pd.DataFrame, scope: str) -> pd.DataFrame:
    result = candidates
    if scope in {
        "both_ontology_hidden",
        "cross_donor_both_hidden",
        "ss2_to_10x_both_hidden",
    }:
        result = result[
            ~result["src_ontology_visible"].astype(bool)
            & ~result["dst_ontology_visible"].astype(bool)
        ]
    if scope == "cross_donor_both_hidden":
        result = result[result["src_donor_id"].astype(str) != result["dst_donor_id"].astype(str)]
    if scope == "ss2_to_10x_both_hidden":
        result = result[
            result["src_protocol"].eq("smartseq")
            & result["dst_protocol"].eq("10x")
        ]
    if scope not in {
        "all_cross_organ",
        "both_ontology_hidden",
        "cross_donor_both_hidden",
        "ss2_to_10x_both_hidden",
    }:
        raise ValueError(f"Unknown scope: {scope}")
    return result.copy()


def _make_tasks(
    candidates: pd.DataFrame, scope: str, budget_regime: str, cross_k: int
) -> pd.DataFrame:
    scoped = _scope_candidates(candidates, scope)
    tasks = (
        scoped.groupby(
            ["task_id", "src", "src_domain", "dst_domain", "src_donor_id"],
            observed=True,
        )
        .size()
        .rename("candidate_degree")
        .reset_index()
    )
    if budget_regime == "cross_k_capped":
        tasks["quota"] = tasks["candidate_degree"].clip(upper=int(cross_k)).astype(int)
    elif budget_regime == "canonical_original_degree":
        tasks["quota"] = tasks["candidate_degree"].astype(int)
    else:
        raise ValueError(f"Unknown budget regime: {budget_regime}")
    tasks["scope"] = scope
    tasks["budget_regime"] = budget_regime
    return tasks


def _candidate_method_scores(frame: pd.DataFrame, method: str) -> pd.Series:
    if method == "dogma_posterior":
        return frame["transition_prob_mean"].astype(float)
    if method == "dogma_expression":
        return frame["expression_score"].astype(float)
    if method == "dogma_decont_rerank":
        return frame["decont_similarity"].astype(float)
    if method == "dogma_posterior_decont_equal":
        posterior_rank = frame.groupby("task_id", observed=True)[
            "transition_prob_mean"
        ].rank(method="average", pct=True)
        decont_rank = frame.groupby("task_id", observed=True)[
            "decont_similarity"
        ].rank(method="average", pct=True)
        return 0.5 * posterior_rank + 0.5 * decont_rank
    raise ValueError(method)


def _select_dogma(
    candidates: pd.DataFrame, tasks: pd.DataFrame, method: str
) -> pd.DataFrame:
    scoped = _scope_candidates(candidates, str(tasks["scope"].iloc[0]))
    quota = tasks.set_index("task_id")["quota"]
    scoped = scoped[scoped["task_id"].isin(quota.index)].copy()
    scoped["selection_score"] = _candidate_method_scores(scoped, method)
    scoped = scoped.sort_values(
        ["task_id", "selection_score", "dst"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    scoped["selection_rank"] = scoped.groupby("task_id", observed=True).cumcount()
    scoped["quota"] = scoped["task_id"].map(quota).astype(int)
    selected = scoped[scoped["selection_rank"] < scoped["quota"]].copy()
    selected["method"] = method
    return selected[["task_id", "src", "dst", "method", "quota"]]


def _top_positions(scores: np.ndarray, eligible: np.ndarray, quota: int) -> np.ndarray:
    choices = np.flatnonzero(eligible)
    if quota <= 0 or len(choices) < quota:
        raise ValueError("Dense baseline target pool cannot meet the frozen quota")
    if quota == len(choices):
        return choices
    values = np.asarray(scores[choices], dtype=float)
    kept = np.argpartition(-values, quota - 1)[:quota]
    kept = kept[np.lexsort((choices[kept], -values[kept]))]
    return choices[kept]


def _stable_random_scores(
    seed: int, scope: str, budget_regime: str, src: int, dst_domain: str, size: int
) -> np.ndarray:
    payload = f"{seed}|{scope}|{budget_regime}|{src}|{dst_domain}".encode("utf-8")
    derived = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
    return np.random.default_rng(derived).random(size)


def _target_eligibility(
    nodes: pd.DataFrame,
    target_nodes: np.ndarray,
    source: int,
    scope: str,
) -> np.ndarray:
    eligible = np.ones(len(target_nodes), dtype=bool)
    if scope in {
        "both_ontology_hidden",
        "cross_donor_both_hidden",
        "ss2_to_10x_both_hidden",
    }:
        eligible &= ~nodes.loc[target_nodes, "ontology_visible"].to_numpy(dtype=bool)
    if scope == "cross_donor_both_hidden":
        donor = str(nodes.at[source, "donor_id"])
        eligible &= nodes.loc[target_nodes, "donor_id"].astype(str).to_numpy() != donor
    if scope == "ss2_to_10x_both_hidden":
        eligible &= nodes.loc[target_nodes, "protocol"].astype(str).to_numpy() == "10x"
    return eligible


def _dense_selections_for_direction(
    nodes: pd.DataFrame,
    tasks: pd.DataFrame,
    target_nodes: np.ndarray,
    score_matrices: dict[str, np.ndarray],
    source_position: dict[int, int],
    seed: int,
) -> Iterable[pd.DataFrame]:
    scope = str(tasks["scope"].iloc[0])
    regime = str(tasks["budget_regime"].iloc[0])
    records: dict[str, list[tuple[str, int, int, str, int]]] = {
        method: [] for method in DENSE_METHODS
    }
    for row in tasks.itertuples(index=False):
        source = int(row.src)
        quota = int(row.quota)
        eligible = _target_eligibility(nodes, target_nodes, source, scope)
        row_index = source_position[source]
        random_scores = _stable_random_scores(
            seed, scope, regime, source, str(row.dst_domain), len(target_nodes)
        )
        method_scores = {
            "raw_pca100_knn": score_matrices["raw_pca100"][row_index],
            "raw_view_svd_knn": score_matrices["raw_view"][row_index],
            "decontx_svd_knn": score_matrices["decont_view"][row_index],
            "raw_decont_equal_knn": 0.5
            * (
                score_matrices["raw_view"][row_index]
                + score_matrices["decont_view"][row_index]
            ),
            "random_exact_budget": random_scores,
        }
        for method, scores in method_scores.items():
            positions = _top_positions(scores, eligible, quota)
            records[method].extend(
                (
                    str(row.task_id),
                    source,
                    int(target_nodes[position]),
                    method,
                    quota,
                )
                for position in positions
            )
    for method, values in records.items():
        yield pd.DataFrame(
            values, columns=["task_id", "src", "dst", "method", "quota"]
        )


def _summarize_selection(
    selected: pd.DataFrame,
    nodes: pd.DataFrame,
    scope: str,
    budget_regime: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    src = selected["src"].to_numpy(dtype=np.int64)
    dst = selected["dst"].to_numpy(dtype=np.int64)
    frame = selected.copy()
    for endpoint in ENDPOINTS:
        labels = nodes[endpoint].astype(str).to_numpy()
        frame[endpoint] = (labels[src] == labels[dst]).astype(float)
    for prefix, index in (("src", src), ("dst", dst)):
        for column in ("domain", "donor_id", "protocol"):
            frame[f"{prefix}_{column}"] = nodes[column].to_numpy()[index]
    frame["protocol_stratum"] = np.where(
        frame["src_protocol"].astype(str) == frame["dst_protocol"].astype(str),
        "same_protocol",
        "cross_protocol",
    )
    frame["scope"] = scope
    frame["budget_regime"] = budget_regime

    task_parts: list[pd.DataFrame] = []
    protocol_parts: list[pd.DataFrame] = []
    donor_parts: list[pd.DataFrame] = []
    for endpoint in ENDPOINTS:
        task = (
            frame.groupby(
                [
                    "scope",
                    "budget_regime",
                    "method",
                    "task_id",
                    "src",
                    "src_domain",
                    "dst_domain",
                    "src_donor_id",
                ],
                observed=True,
            )[endpoint]
            .agg([("precision", "mean"), ("edges", "size")])
            .reset_index()
        )
        task["endpoint"] = endpoint
        task_parts.append(task)

        with_all = pd.concat(
            [frame, frame.assign(protocol_stratum="all")], ignore_index=True
        )
        protocol = (
            with_all.groupby(
                [
                    "scope",
                    "budget_regime",
                    "method",
                    "protocol_stratum",
                    "src_protocol",
                    "dst_protocol",
                ],
                observed=True,
            )[endpoint]
            .agg([("matches", "sum"), ("edges", "size")])
            .reset_index()
        )
        protocol["precision"] = protocol["matches"] / protocol["edges"]
        protocol["endpoint"] = endpoint
        protocol_parts.append(protocol)

        donor = (
            frame.groupby(
                [
                    "scope",
                    "budget_regime",
                    "method",
                    "src_domain",
                    "src_donor_id",
                    "dst_domain",
                    "dst_donor_id",
                ],
                observed=True,
            )[endpoint]
            .agg([("matches", "sum"), ("edges", "size")])
            .reset_index()
        )
        donor["precision"] = donor["matches"] / donor["edges"]
        donor["endpoint"] = endpoint
        donor_parts.append(donor)

    audit = {
        "scope": scope,
        "budget_regime": budget_regime,
        "method": str(frame["method"].iloc[0]),
        "tasks": int(frame["task_id"].nunique()),
        "sources": int(frame["src"].nunique()),
        "edges": int(len(frame)),
        "cross_protocol_edges": int(frame["protocol_stratum"].eq("cross_protocol").sum()),
        "different_donor_edges": int(
            (frame["src_donor_id"].astype(str) != frame["dst_donor_id"].astype(str)).sum()
        ),
        "wrong_bridge_rate": float(1.0 - frame["broad_cell_class"].mean()),
    }
    return (
        pd.concat(task_parts, ignore_index=True),
        pd.concat(protocol_parts, ignore_index=True),
        pd.concat(donor_parts, ignore_index=True),
        audit,
    )


def _aggregate_metrics(task_metrics: pd.DataFrame) -> pd.DataFrame:
    return (
        task_metrics.groupby(
            ["scope", "budget_regime", "method", "endpoint"], observed=True
        )
        .agg(
            task_macro_precision=("precision", "mean"),
            task_median_precision=("precision", "median"),
            tasks=("task_id", "nunique"),
            sources=("src", "nunique"),
            edges=("edges", "sum"),
        )
        .reset_index()
    )


def _bootstrap_delta(
    paired: pd.DataFrame, replicates: int, seed: int
) -> tuple[float, float, float]:
    if paired.empty:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    values = paired["delta"].to_numpy(dtype=float)
    strata = paired["direction"].astype(str).to_numpy()
    unique = sorted(set(strata))
    draws = np.zeros(replicates, dtype=float)
    total = float(len(values))
    for stratum in unique:
        block = values[strata == stratum]
        sampled = rng.choice(block, size=(replicates, len(block)), replace=True)
        draws += sampled.mean(axis=1) * (len(block) / total)
    return float(values.mean()), float(np.quantile(draws, 0.025)), float(
        np.quantile(draws, 0.975)
    )


def _paired_deltas(
    task_metrics: pd.DataFrame, replicates: int, seed: int
) -> pd.DataFrame:
    comparisons = [
        ("dogma_posterior", method)
        for method in (
            "dogma_expression",
            "raw_pca100_knn",
            "raw_view_svd_knn",
            "decontx_svd_knn",
            "raw_decont_equal_knn",
        )
    ] + [
        ("dogma_posterior_decont_equal", "dogma_posterior"),
        ("raw_decont_equal_knn", "raw_view_svd_knn"),
        ("decontx_svd_knn", "raw_view_svd_knn"),
    ]
    rows: list[dict[str, object]] = []
    grouped = task_metrics.groupby(
        ["scope", "budget_regime", "endpoint"], observed=True
    )
    for (scope, regime, endpoint), frame in grouped:
        if regime != "cross_k_capped":
            continue
        metadata = frame.drop_duplicates("task_id").set_index("task_id")
        pivot = frame.pivot(index="task_id", columns="method", values="precision")
        for left, right in comparisons:
            if left not in pivot or right not in pivot:
                continue
            pair = pivot[[left, right]].dropna().copy()
            pair["delta"] = pair[left] - pair[right]
            pair["direction"] = [
                f"{metadata.at[index, 'src_domain']}->{metadata.at[index, 'dst_domain']}"
                for index in pair.index
            ]
            mean, low, high = _bootstrap_delta(
                pair,
                replicates,
                seed
                + int.from_bytes(
                    hashlib.sha256(
                        f"{scope}|{endpoint}|{left}|{right}".encode("utf-8")
                    ).digest()[:4],
                    "little",
                ),
            )
            rows.append(
                {
                    "scope": scope,
                    "budget_regime": regime,
                    "endpoint": endpoint,
                    "left_method": left,
                    "right_method": right,
                    "paired_tasks": int(len(pair)),
                    "mean_delta": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "bootstrap_unit": "source_task_stratified_by_ordered_organ_pair",
                }
            )
    return pd.DataFrame(rows)


def _records(frame: pd.DataFrame) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for record in frame.to_dict(orient="records"):
        output.append(
            {
                key: (
                    None
                    if pd.isna(value)
                    else value.item()
                    if isinstance(value, np.generic)
                    else value
                )
                for key, value in record.items()
            }
        )
    return output


def _gate(
    metrics: pd.DataFrame,
    deltas: pd.DataFrame,
    selection_audit: pd.DataFrame,
    task_metrics: pd.DataFrame,
) -> dict[str, object]:
    primary = deltas[
        deltas["scope"].isin(PRIMARY_SCOPES)
        & deltas["endpoint"].isin(["broad_cell_class", "free_annotation"])
        & deltas["left_method"].eq("dogma_posterior")
        & deltas["right_method"].isin(
            [
                "dogma_expression",
                "raw_pca100_knn",
                "decontx_svd_knn",
                "raw_decont_equal_knn",
            ]
        )
    ]
    graph_pass = bool(len(primary) == 16 and (primary["ci95_low"] > 0).all())
    decont = deltas[
        deltas["scope"].isin(PRIMARY_SCOPES)
        & deltas["endpoint"].isin(["broad_cell_class", "free_annotation"])
        & deltas["left_method"].eq("raw_decont_equal_knn")
        & deltas["right_method"].eq("raw_view_svd_knn")
    ]
    decont_pass = bool(len(decont) == 4 and (decont["ci95_low"] > 0).all())
    protocol = task_metrics[
        task_metrics["scope"].eq("ss2_to_10x_both_hidden")
        & task_metrics["budget_regime"].eq("cross_k_capped")
        & task_metrics["endpoint"].eq("broad_cell_class")
    ]
    protocol_sources = int(protocol["src"].nunique()) if not protocol.empty else 0
    protocol_claim_capable = protocol_sources >= 200
    return {
        "preregistered_graph_specific_gate": graph_pass,
        "graph_gate_rule": (
            "DOGMA posterior must have a positive 95% task-bootstrap lower bound "
            "against DOGMA expression, raw PCA100, decontX SVD, and equal raw+decont "
            "for broad_cell_class and free_annotation in both hidden and cross-donor scopes."
        ),
        "preregistered_decont_value_gate": decont_pass,
        "decont_gate_rule": (
            "Equal raw+decont must have a positive 95% task-bootstrap lower bound "
            "over the matched raw-view SVD for both author endpoints in both primary scopes."
        ),
        "cross_protocol_claim_capable": protocol_claim_capable,
        "cross_protocol_sources": protocol_sources,
        "cross_protocol_minimum_sources": 200,
        "selection_audit_rows": int(len(selection_audit)),
    }


def _report(summary: dict[str, object], metrics: pd.DataFrame, deltas: pd.DataFrame) -> str:
    gate = summary["gates"]
    lines = [
        "# Graph2 decontX cross-organ transport audit",
        "",
        "## Outcome",
        "",
        f"- Graph-specific gate: **{gate['preregistered_graph_specific_gate']}**",
        f"- decontX value gate: **{gate['preregistered_decont_value_gate']}**",
        f"- Cross-protocol claim-capable: **{gate['cross_protocol_claim_capable']}** "
        f"({gate['cross_protocol_sources']} Smart-seq2 source cells/tasks represented; "
        f"minimum {gate['cross_protocol_minimum_sources']}).",
        "",
        "The primary endpoints are author `broad_cell_class` and `free_annotation`,",
        "which were not loaded by DOGMA. Primary scopes also remove every edge with an",
        "ontology-visible endpoint. However, the canonical artifact was built and globally",
        "calibrated in the presence of other ontology-visible reference cells. The hidden-edge",
        "analysis can inherit reference information and is exploratory, not a confirmatory",
        "graph claim. Standardized `cell_type` is retained only as a secondary endpoint.",
        "",
        "## Cross-k=8 task-macro precision",
        "",
        "| Scope | Method | Endpoint | Precision | Tasks | Edges |",
        "|---|---|---|---:|---:|---:|",
    ]
    shown = metrics[
        metrics["budget_regime"].eq("cross_k_capped")
        & metrics["scope"].isin(
            [
                "both_ontology_hidden",
                "cross_donor_both_hidden",
                "ss2_to_10x_both_hidden",
            ]
        )
        & metrics["endpoint"].isin(["broad_cell_class", "free_annotation"])
        & metrics["method"].isin(
            [
                "dogma_posterior",
                "dogma_expression",
                "raw_pca100_knn",
                "raw_view_svd_knn",
                "decontx_svd_knn",
                "raw_decont_equal_knn",
            ]
        )
    ]
    for row in shown.sort_values(["scope", "endpoint", "method"]).itertuples(index=False):
        lines.append(
            f"| {row.scope} | {row.method} | {row.endpoint} | "
            f"{row.task_macro_precision:.4f} | {row.tasks} | {row.edges} |"
        )
    lines.extend(
        [
            "",
            "## Paired deltas involving DOGMA posterior",
            "",
            "Positive values favor DOGMA. Intervals are exploratory source-task bootstraps",
            "stratified by ordered organ pair; cells are not independent biological replicates.",
            "",
            "| Scope | Endpoint | Comparator | Delta | 95% CI |",
            "|---|---|---|---:|---:|",
        ]
    )
    shown_delta = deltas[
        deltas["scope"].isin(PRIMARY_SCOPES)
        & deltas["endpoint"].isin(["broad_cell_class", "free_annotation"])
        & deltas["left_method"].eq("dogma_posterior")
    ]
    for row in shown_delta.sort_values(["scope", "endpoint", "right_method"]).itertuples(
        index=False
    ):
        lines.append(
            f"| {row.scope} | {row.endpoint} | {row.right_method} | "
            f"{row.mean_delta:+.4f} | [{row.ci95_low:+.4f}, {row.ci95_high:+.4f}] |"
        )
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            "- This is a sampled 7,500-cell Tabula Sapiens audit from one study, not an independent cohort.",
            "- The three organ files contain only 91 Smart-seq2 cells. Cross-protocol results are a pipeline smoke unless the preregistered minimum is met.",
            "- `decontXcounts` is a transformed view of the same RNA assay, not an orthogonal assay.",
            "- DOGMA posterior is effectively tied with expression-only DOGMA support, so this audit does not show an incremental benefit from posterior calibration or uncertainty fusion.",
            "- The positive DOGMA-versus-dense-neighbor pattern is attributable to the pairwise bridge-expression candidate topology and remains exploratory because the canonical artifact was globally constructed with ontology-visible references.",
            "- Cross-organ edges indicate expression-state correspondence, not migration, lineage, or physical cell transport.",
            "- Canonical original-degree sensitivity includes symmetric-kNN incoming edges and therefore degrees up to the recorded maximum; it is not the primary comparison.",
            "",
        ]
    )
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict[str, object]:
    if args.cross_k < 1:
        raise ValueError("cross-k must be positive")
    manifest = json.loads((args.artifact / "manifest.json").read_text(encoding="utf-8"))
    manifest_cross_k = int(manifest["config"]["cross_k"])
    if args.cross_k != manifest_cross_k:
        raise ValueError(
            f"cross-k={args.cross_k} differs from frozen manifest cross_k={manifest_cross_k}"
        )
    nodes_raw = pd.read_parquet(args.artifact / "nodes.parquet")
    nodes, raw_pca = _load_author_metadata(args.sampled_data_root, nodes_raw)
    raw_view, decont_view, decont_audit = _load_decont_views(
        args.biopag_artifact, nodes, args.seed
    )
    candidates, candidate_audit = _load_candidates(
        args.artifact, nodes, raw_view, decont_view
    )

    task_specs: list[pd.DataFrame] = []
    for scope in (
        "all_cross_organ",
        "both_ontology_hidden",
        "cross_donor_both_hidden",
        "ss2_to_10x_both_hidden",
    ):
        task_specs.append(_make_tasks(candidates, scope, "cross_k_capped", args.cross_k))
    for scope in ("all_cross_organ", "both_ontology_hidden"):
        task_specs.append(
            _make_tasks(candidates, scope, "canonical_original_degree", args.cross_k)
        )
    tasks_all = pd.concat(task_specs, ignore_index=True)

    task_outputs: list[pd.DataFrame] = []
    protocol_outputs: list[pd.DataFrame] = []
    donor_outputs: list[pd.DataFrame] = []
    selection_audits: list[dict[str, object]] = []

    for tasks in task_specs:
        scope = str(tasks["scope"].iloc[0])
        regime = str(tasks["budget_regime"].iloc[0])
        for method in DOGMA_METHODS:
            selected = _select_dogma(candidates, tasks, method)
            task, protocol, donor, audit = _summarize_selection(
                selected, nodes, scope, regime
            )
            task_outputs.append(task)
            protocol_outputs.append(protocol)
            donor_outputs.append(donor)
            selection_audits.append(audit)

    features = {
        "raw_pca100": raw_pca,
        "raw_view": raw_view,
        "decont_view": decont_view,
    }
    domains = nodes["domain"].astype(str).to_numpy()
    for src_domain in sorted(set(domains)):
        src_nodes = np.flatnonzero(domains == src_domain).astype(np.int64)
        source_position = {int(node): index for index, node in enumerate(src_nodes)}
        for dst_domain in sorted(set(domains) - {src_domain}):
            dst_nodes = np.flatnonzero(domains == dst_domain).astype(np.int64)
            score_matrices = {
                name: feature[src_nodes] @ feature[dst_nodes].T
                for name, feature in features.items()
            }
            for tasks in task_specs:
                direction = tasks[
                    tasks["src_domain"].eq(src_domain)
                    & tasks["dst_domain"].eq(dst_domain)
                ]
                if direction.empty:
                    continue
                scope = str(direction["scope"].iloc[0])
                regime = str(direction["budget_regime"].iloc[0])
                for selected in _dense_selections_for_direction(
                    nodes,
                    direction,
                    dst_nodes,
                    score_matrices,
                    source_position,
                    args.seed,
                ):
                    task, protocol, donor, audit = _summarize_selection(
                        selected, nodes, scope, regime
                    )
                    task_outputs.append(task)
                    protocol_outputs.append(protocol)
                    donor_outputs.append(donor)
                    selection_audits.append(audit)

    task_metrics = pd.concat(task_outputs, ignore_index=True)
    protocol_blocks = pd.concat(protocol_outputs, ignore_index=True)
    donor_blocks = pd.concat(donor_outputs, ignore_index=True)
    selection_audit = pd.DataFrame(selection_audits)
    metrics = _aggregate_metrics(task_metrics)
    direction_metrics = (
        task_metrics.groupby(
            [
                "scope",
                "budget_regime",
                "method",
                "endpoint",
                "src_domain",
                "dst_domain",
            ],
            observed=True,
        )
        .agg(
            task_macro_precision=("precision", "mean"),
            tasks=("task_id", "nunique"),
            sources=("src", "nunique"),
            edges=("edges", "sum"),
        )
        .reset_index()
    )
    deltas = _paired_deltas(
        task_metrics, args.bootstrap_replicates, args.seed + 9001
    )
    gates = _gate(metrics, deltas, selection_audit, task_metrics)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks_all.to_csv(args.output_dir / "task_budgets.csv.gz", index=False)
    task_metrics.to_csv(args.output_dir / "per_task_metrics.csv.gz", index=False)
    protocol_blocks.to_csv(args.output_dir / "protocol_blocks.csv", index=False)
    donor_blocks.to_csv(args.output_dir / "donor_blocks.csv.gz", index=False)
    selection_audit.to_csv(args.output_dir / "selection_audit.csv", index=False)
    metrics.to_csv(args.output_dir / "metrics.csv", index=False)
    direction_metrics.to_csv(args.output_dir / "direction_metrics.csv", index=False)
    deltas.to_csv(args.output_dir / "paired_deltas.csv", index=False)

    smartseq = nodes[nodes["protocol"].eq("smartseq")]
    summary: dict[str, object] = {
        "protocol": {
            "artifact": str(args.artifact.resolve()),
            "artifact_hash": manifest.get("artifact_hash"),
            "sampled_data_root": str(args.sampled_data_root.resolve()),
            "biopag_artifact": str(args.biopag_artifact.resolve()),
            "seed": int(args.seed),
            "bootstrap_replicates": int(args.bootstrap_replicates),
            "primary_budget": (
                "For each source cell and target organ, q=min(frozen candidate "
                "availability, manifest cross_k=8); every method selects exactly q targets."
            ),
            "sensitivity_budget": "Uncapped frozen candidate degree, matched exactly by dense baselines.",
            "primary_endpoints": ["broad_cell_class", "free_annotation"],
            "secondary_endpoint": "cell_type",
            "primary_scopes": list(PRIMARY_SCOPES),
            "stopping_rules_frozen_before_outcome_readout": True,
            "confirmatory_status": (
                "exploratory_sampled_smoke; canonical construction used other "
                "ontology-visible reference cells"
            ),
        },
        "dataset_audit": {
            "nodes": int(len(nodes)),
            "domains": nodes["domain"].value_counts().sort_index().to_dict(),
            "donors": int(nodes["donor_id"].astype(str).nunique()),
            "smartseq_cells": int(len(smartseq)),
            "smartseq_donors": int(smartseq["donor_id"].astype(str).nunique()),
            "smartseq_by_domain": smartseq["domain"].value_counts().sort_index().to_dict(),
            "author_broad_classes": int(nodes["broad_cell_class"].nunique()),
            "author_free_annotations": int(nodes["free_annotation"].nunique()),
            "ontology_visible_nodes": int(nodes["ontology_visible"].sum()),
        },
        "candidate_audit": candidate_audit,
        "decont_view_audit": decont_audit,
        "gates": gates,
        "metrics": _records(metrics),
        "paired_deltas": _records(deltas),
        "claims": {
            "cross_organ_state_correspondence_only": True,
            "physical_transport": False,
            "lineage": False,
            "migration": False,
            "independent_cohort": False,
            "orthogonal_assay": False,
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    (args.output_dir / "REPORT.md").write_text(
        _report(summary, metrics, deltas), encoding="utf-8"
    )
    return summary


def main() -> None:
    summary = run(parse_args())
    print(json.dumps(summary["gates"], allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
