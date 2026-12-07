from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


MOUSE_DOMAIN_TOKEN = "Mouse_thymus"
SCORE_COLUMNS = {
    "dogma_posterior": ("transition_prob_mean", False),
    "dogma_lower_bound": ("transition_prob_q05", False),
    "dogma_low_conflict": ("conflict_score", True),
    "dogma_expression": ("expression_score", False),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Test whether frozen DOGMA edge scores select biologically coherent "
            "mouse-thymus pairs using raw CITE-seq proteins hidden from graph fitting."
        )
    )
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--mouse-h5ad", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--random-replicates", type=int, default=25)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _visibility_flag(value: object, key: str) -> bool:
    if isinstance(value, dict):
        return bool(value.get(key, False))
    if not isinstance(value, str) or not value:
        return False
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return False
    return bool(parsed.get(key, False))


def _normalize_proteins(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    log_values = np.log1p(np.asarray(raw, dtype=np.float64))
    clr = log_values - log_values.mean(axis=1, keepdims=True)

    def robust_unit(values: np.ndarray) -> np.ndarray:
        median = np.median(values, axis=0, keepdims=True)
        mad = np.median(np.abs(values - median), axis=0, keepdims=True)
        scale = np.maximum(1.4826 * mad, 1e-3)
        standardized = np.clip((values - median) / scale, -8.0, 8.0)
        norm = np.linalg.norm(standardized, axis=1, keepdims=True)
        return standardized / np.maximum(norm, 1e-12)

    return robust_unit(clr), robust_unit(log_values)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frame_sha256(frame: pd.DataFrame, columns: list[str]) -> str:
    payload = frame.loc[:, columns].to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_mouse_structure(
    artifact: Path, mouse_h5ad: Path
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    nodes = pd.read_parquet(artifact / "nodes.parquet")
    mouse = nodes[
        nodes["domain"].astype(str).str.contains(MOUSE_DOMAIN_TOKEN, na=False)
    ].copy()
    if mouse.empty:
        raise ValueError("Artifact contains no Mouse_thymus nodes")
    if mouse["node_index"].duplicated().any():
        raise ValueError("Artifact node_index is not unique")

    adata = ad.read_h5ad(mouse_h5ad, backed="r")
    obs_lookup = pd.Series(
        np.arange(adata.n_obs, dtype=np.int64), index=adata.obs_names.astype(str)
    )
    rows = mouse["source_cell_id"].astype(str).map(obs_lookup)
    if rows.isna().any():
        missing = mouse.loc[rows.isna(), "source_cell_id"].head().tolist()
        raise ValueError(f"Mouse nodes are absent from h5ad: {missing}")
    rows_array = rows.to_numpy(dtype=np.int64)

    if "X_scRNA_pca100" not in adata.obsm:
        adata.file.close()
        raise KeyError("mouse h5ad is missing RNA-only X_scRNA_pca100")
    pca = np.asarray(adata.obsm["X_scRNA_pca100"], dtype=np.float64)[rows_array]
    adata.file.close()
    pca = (pca - pca.mean(axis=0, keepdims=True)) / np.maximum(
        pca.std(axis=0, keepdims=True), 1e-8
    )
    mouse["local_index"] = np.arange(len(mouse), dtype=np.int64)
    mouse["ontology_visible"] = mouse["visibility_flags"].map(
        lambda value: _visibility_flag(value, "ontology_reference_label")
    )
    return mouse, pca, rows_array


def _load_protein_outcomes(
    mouse_h5ad: Path, rows_array: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Load raw ADT only after every support pair has been frozen and hashed."""
    adata = ad.read_h5ad(mouse_h5ad, backed="r")
    if "protein_expression" not in adata.obsm:
        adata.file.close()
        raise KeyError("mouse h5ad is missing raw protein_expression")
    raw = np.asarray(adata.obsm["protein_expression"], dtype=np.float64)[rows_array]
    protein_names = np.asarray(adata.uns.get("protein_names", []), dtype=object)
    adata.file.close()
    if raw.ndim != 2 or raw.shape[0] != len(rows_array):
        raise ValueError("raw ADT matrix does not match the frozen mouse nodes")
    if protein_names.size and protein_names.size != raw.shape[1]:
        raise ValueError("raw ADT names do not match the ADT matrix columns")
    if not np.isfinite(raw).all() or np.any(raw < 0):
        raise ValueError("raw ADT must contain finite non-negative counts")
    if not np.allclose(raw, np.rint(raw), rtol=0.0, atol=1e-6):
        raise ValueError("protein_expression is not an integer-count raw ADT matrix")
    protein_clr, protein_log = _normalize_proteins(raw)
    return protein_clr, protein_log, {
        "raw_adt_features": int(raw.shape[1]),
        "raw_adt_min": float(raw.min()),
        "raw_adt_max": float(raw.max()),
        "raw_adt_integer_counts": True,
    }


def _attach_metadata(edges: pd.DataFrame, mouse: pd.DataFrame) -> pd.DataFrame:
    metadata = mouse.set_index("node_index")
    result = edges.copy()
    for prefix, column in (
        ("src", "condition"),
        ("dst", "condition"),
        ("src", "donor"),
        ("dst", "donor"),
        ("src", "cell_type"),
        ("dst", "cell_type"),
    ):
        result[f"{prefix}_{column}"] = result[prefix].map(metadata[column])
    result["src_local"] = result["src"].map(metadata["local_index"])
    result["dst_local"] = result["dst"].map(metadata["local_index"])
    result["src_ontology_visible"] = result["src"].map(
        metadata["ontology_visible"]
    )
    result["dst_ontology_visible"] = result["dst"].map(
        metadata["ontology_visible"]
    )
    return result


def _eligible_edges(edges: pd.DataFrame, mouse: pd.DataFrame) -> pd.DataFrame:
    ids = set(mouse["node_index"].astype(int).tolist())
    result = edges[edges["src"].isin(ids) & edges["dst"].isin(ids)].copy()
    result = _attach_metadata(result, mouse)
    result = result[
        (result["src_condition"] == result["dst_condition"])
        & (result["src_donor"] != result["dst_donor"])
    ].copy()
    return result.reset_index(drop=True)


def _expression_edge_scores(artifact: Path) -> pd.DataFrame:
    evidence = pd.read_parquet(
        artifact / "evidence.parquet",
        columns=[
            "edge_id",
            "evidence_type",
            "normalized_score",
            "reliability_mean",
        ],
    )
    evidence = evidence[evidence["evidence_type"] == "expression_mnn"].copy()
    evidence["expression_score"] = (
        evidence["normalized_score"] * evidence["reliability_mean"]
    )
    return evidence[["edge_id", "expression_score"]].drop_duplicates("edge_id")


def _quota_table(mnn: pd.DataFrame) -> pd.DataFrame:
    quota = (
        mnn.groupby(["src", "dst_donor"], observed=True)
        .size()
        .rename("quota")
        .reset_index()
    )
    return quota


def _sources_with_complete_dogma_coverage(
    dogma: pd.DataFrame, quota: pd.DataFrame
) -> np.ndarray:
    available = (
        dogma.groupby(["src", "dst_donor"], observed=True)
        .size()
        .rename("available")
        .reset_index()
    )
    merged = quota.merge(available, on=["src", "dst_donor"], how="left")
    merged["available"] = merged["available"].fillna(0)
    complete = (merged["available"] >= merged["quota"]).groupby(merged["src"]).all()
    return complete[complete].index.to_numpy(dtype=np.int64)


def _select_by_quota(
    candidates: pd.DataFrame,
    quota: pd.DataFrame,
    score: str,
    ascending: bool,
    method: str,
) -> pd.DataFrame:
    merged = candidates.merge(quota, on=["src", "dst_donor"], how="inner")
    merged = merged.sort_values(
        ["src", "dst_donor", score, "dst"],
        ascending=[True, True, ascending, True],
        kind="mergesort",
    )
    merged["rank"] = merged.groupby(["src", "dst_donor"], observed=True).cumcount()
    selected = merged[merged["rank"] < merged["quota"]].copy()
    selected["method"] = method
    return selected


def _select_pca_by_quota(
    mouse: pd.DataFrame,
    pca: np.ndarray,
    quota: pd.DataFrame,
) -> pd.DataFrame:
    metadata = mouse.set_index("node_index")
    node_by_condition_donor: dict[tuple[str, str], np.ndarray] = {}
    for key, frame in mouse.groupby(["condition", "donor"], observed=True):
        node_by_condition_donor[(str(key[0]), str(key[1]))] = frame[
            "node_index"
        ].to_numpy(dtype=np.int64)
    rows: list[dict[str, object]] = []
    for record in quota.itertuples(index=False):
        src = int(record.src)
        dst_donor = str(record.dst_donor)
        condition = str(metadata.at[src, "condition"])
        candidates = node_by_condition_donor.get((condition, dst_donor))
        if candidates is None or len(candidates) < int(record.quota):
            raise ValueError("PCA candidate pool cannot satisfy a matched quota")
        src_local = int(metadata.at[src, "local_index"])
        dst_local = metadata.loc[candidates, "local_index"].to_numpy(dtype=np.int64)
        distance = np.sum((pca[dst_local] - pca[src_local]) ** 2, axis=1)
        order = np.argsort(distance, kind="mergesort")[: int(record.quota)]
        for index in order:
            rows.append(
                {
                    "src": src,
                    "dst": int(candidates[index]),
                    "dst_donor": dst_donor,
                    "selection_score": float(-distance[index]),
                    "method": "pca_knn",
                }
            )
    return _attach_metadata(pd.DataFrame(rows), mouse)


def _select_random_by_quota(
    mouse: pd.DataFrame,
    quota: pd.DataFrame,
    seed: int,
    replicate: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed + replicate * 104729)
    metadata = mouse.set_index("node_index")
    pools: dict[tuple[str, str], np.ndarray] = {}
    for key, frame in mouse.groupby(["condition", "donor"], observed=True):
        pools[(str(key[0]), str(key[1]))] = frame["node_index"].to_numpy(dtype=np.int64)
    rows: list[dict[str, object]] = []
    for record in quota.itertuples(index=False):
        src = int(record.src)
        condition = str(metadata.at[src, "condition"])
        dst_donor = str(record.dst_donor)
        candidates = pools[(condition, dst_donor)]
        chosen = rng.choice(candidates, size=int(record.quota), replace=False)
        for dst in chosen:
            rows.append(
                {
                    "src": src,
                    "dst": int(dst),
                    "dst_donor": dst_donor,
                    "selection_score": np.nan,
                    "method": f"random_{replicate:02d}",
                }
            )
    return _attach_metadata(pd.DataFrame(rows), mouse)


def _add_outcomes(
    pairs: pd.DataFrame,
    protein_clr: np.ndarray,
    protein_log: np.ndarray,
) -> pd.DataFrame:
    result = pairs.copy()
    src = result["src_local"].to_numpy(dtype=np.int64)
    dst = result["dst_local"].to_numpy(dtype=np.int64)
    result["protein_cosine_clr"] = np.einsum(
        "ij,ij->i", protein_clr[src], protein_clr[dst]
    )
    result["protein_cosine_log"] = np.einsum(
        "ij,ij->i", protein_log[src], protein_log[dst]
    )
    result["same_cell_type"] = (
        result["src_cell_type"].astype(str) == result["dst_cell_type"].astype(str)
    ).astype(float)
    result["both_ontology_hidden"] = ~(
        result["src_ontology_visible"].astype(bool)
        | result["dst_ontology_visible"].astype(bool)
    )
    return result


def _source_metrics(pairs: pd.DataFrame) -> pd.DataFrame:
    return (
        pairs.groupby(["method", "src"], observed=True)
        .agg(
            protein_cosine_clr=("protein_cosine_clr", "mean"),
            protein_cosine_log=("protein_cosine_log", "mean"),
            same_cell_type=("same_cell_type", "mean"),
            both_ontology_hidden=("both_ontology_hidden", "all"),
            src_donor=("src_donor", "first"),
            src_condition=("src_condition", "first"),
            n_edges=("dst", "size"),
        )
        .reset_index()
    )


def _bootstrap_mean(values: np.ndarray, replicates: int, seed: int) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(replicates, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def _summarize_methods(
    source: pd.DataFrame,
    bootstrap_replicates: int,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for scope_name, scoped in (
        ("all", source),
        ("both_ontology_hidden", source[source["both_ontology_hidden"]]),
    ):
        donor = (
            scoped.groupby(["method", "src_donor"], observed=True)[
                ["protein_cosine_clr", "protein_cosine_log", "same_cell_type"]
            ]
            .mean()
            .reset_index()
        )
        for method, frame in donor.groupby("method", observed=True):
            for metric in (
                "protein_cosine_clr",
                "protein_cosine_log",
                "same_cell_type",
            ):
                values = frame[metric].to_numpy(dtype=np.float64)
                low, high = _bootstrap_mean(
                    values,
                    bootstrap_replicates,
                    seed + sum(ord(char) for char in f"{scope_name}:{method}:{metric}"),
                )
                rows.append(
                    {
                        "scope": scope_name,
                        "method": str(method),
                        "metric": metric,
                        "donor_macro_mean": float(np.mean(values)),
                        "ci95_low": low,
                        "ci95_high": high,
                        "n_donors": int(len(values)),
                        "n_sources": int(scoped.loc[scoped.method == method, "src"].nunique()),
                    }
                )
    return pd.DataFrame(rows)


def _pairwise_source_differences(
    source: pd.DataFrame,
    left: str,
    right: str,
    metric: str,
) -> pd.DataFrame:
    columns = ["src", "src_donor", "src_condition", metric]
    left_frame = source[source.method == left][columns].copy()
    right_frame = source[source.method == right][columns].copy()
    merged = left_frame.merge(
        right_frame,
        on="src",
        how="inner",
        suffixes=("_left", "_right"),
        validate="one_to_one",
    )
    if merged.empty:
        return pd.DataFrame(columns=["src", "src_donor", "src_condition", "difference"])
    for metadata in ("src_donor", "src_condition"):
        if not merged[f"{metadata}_left"].equals(merged[f"{metadata}_right"]):
            raise ValueError(f"paired source {metadata} differs between methods")
    return pd.DataFrame(
        {
            "src": merged["src"].to_numpy(),
            "src_donor": merged["src_donor_left"].to_numpy(),
            "src_condition": merged["src_condition_left"].to_numpy(),
            "difference": (
                merged[f"{metric}_left"].to_numpy(dtype=np.float64)
                - merged[f"{metric}_right"].to_numpy(dtype=np.float64)
            ),
        }
    )


def _paired_comparisons(
    source: pd.DataFrame,
    bootstrap_replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    comparisons = [
        ("dogma_posterior", "mnn"),
        ("dogma_posterior", "pca_knn"),
        ("dogma_posterior", "dogma_expression"),
        ("dogma_low_conflict", "dogma_expression"),
        ("mnn", "pca_knn"),
        ("dogma_expression", "pca_knn"),
        ("mnn", "random_matched"),
        ("pca_knn", "random_matched"),
    ]
    donor_rows: list[dict[str, object]] = []
    condition_rows: list[dict[str, object]] = []
    available_methods = set(source["method"].astype(str))
    for scope_name, scoped in (
        ("all", source),
        ("both_ontology_hidden", source[source["both_ontology_hidden"]]),
    ):
        for left, right in comparisons:
            if left not in available_methods or right not in available_methods:
                continue
            for metric in (
                "protein_cosine_clr",
                "protein_cosine_log",
                "same_cell_type",
            ):
                paired = _pairwise_source_differences(scoped, left, right, metric)
                donor_difference = paired.groupby(
                    "src_donor", observed=True
                )["difference"].mean()
                donor_low, donor_high = _bootstrap_mean(
                    donor_difference.to_numpy(dtype=np.float64),
                    bootstrap_replicates,
                    seed
                    + sum(
                        ord(char)
                        for char in f"donor:{scope_name}:{left}:{right}:{metric}"
                    ),
                )
                donor_rows.append(
                    {
                        "scope": scope_name,
                        "left": left,
                        "right": right,
                        "metric": metric,
                        "paired_delta": float(donor_difference.mean()),
                        "ci95_low": donor_low,
                        "ci95_high": donor_high,
                        "n_donors": int(len(donor_difference)),
                        "n_common_sources": int(len(paired)),
                        "donor_wins": int(np.sum(donor_difference > 0)),
                    }
                )
                condition_difference = paired.groupby(
                    "src_condition", observed=True
                )["difference"].mean()
                condition_low, condition_high = _bootstrap_mean(
                    condition_difference.to_numpy(dtype=np.float64),
                    bootstrap_replicates,
                    seed
                    + sum(
                        ord(char)
                        for char in f"condition:{scope_name}:{left}:{right}:{metric}"
                    ),
                )
                condition_rows.append(
                    {
                        "scope": scope_name,
                        "left": left,
                        "right": right,
                        "metric": metric,
                        "paired_delta": float(condition_difference.mean()),
                        "ci95_low": condition_low,
                        "ci95_high": condition_high,
                        "n_conditions": int(len(condition_difference)),
                        "n_common_sources": int(len(paired)),
                        "condition_wins": int(np.sum(condition_difference > 0)),
                    }
                )
    return pd.DataFrame(donor_rows), pd.DataFrame(condition_rows)


def _finite_spearman(left: np.ndarray, right: np.ndarray) -> float:
    mask = np.isfinite(left) & np.isfinite(right)
    if mask.sum() < 3 or np.unique(left[mask]).size < 2 or np.unique(right[mask]).size < 2:
        return float("nan")
    return float(spearmanr(left[mask], right[mask]).statistic)


def _confidence_diagnostics(
    dogma: pd.DataFrame,
    protein_clr: np.ndarray,
    protein_log: np.ndarray,
    bootstrap_replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scored = _add_outcomes(dogma, protein_clr, protein_log)
    score_specs = {
        "transition_prob_mean": 1.0,
        "transition_prob_q05": 1.0,
        "negative_interval_width": -1.0,
        "existence_prob": 1.0,
        "support_logit": 1.0,
        "negative_conflict": -1.0,
        "expression_score": 1.0,
    }
    scored["negative_interval_width"] = (
        scored["transition_prob_q95"] - scored["transition_prob_q05"]
    )
    scored["negative_conflict"] = scored["conflict_score"]
    correlation_rows: list[dict[str, object]] = []
    bin_rows: list[dict[str, object]] = []
    blocks = ["src_donor", "src_condition"]
    for score_name, direction in score_specs.items():
        confidence = direction * scored[score_name].to_numpy(dtype=np.float64)
        scored[f"confidence__{score_name}"] = confidence
        for block_name in blocks:
            values: list[float] = []
            for _, frame in scored.groupby(block_name, observed=True):
                values.append(
                    _finite_spearman(
                        frame[f"confidence__{score_name}"].to_numpy(dtype=np.float64),
                        frame["protein_cosine_clr"].to_numpy(dtype=np.float64),
                    )
                )
            array = np.asarray(values, dtype=np.float64)
            array = array[np.isfinite(array)]
            low, high = _bootstrap_mean(
                array,
                bootstrap_replicates,
                seed + sum(ord(char) for char in f"{score_name}:{block_name}"),
            )
            correlation_rows.append(
                {
                    "score": score_name,
                    "block": block_name,
                    "macro_spearman": float(np.mean(array)) if len(array) else np.nan,
                    "ci95_low": low,
                    "ci95_high": high,
                    "n_blocks": int(len(array)),
                }
            )

        percentile = scored.groupby("src", observed=True)[
            f"confidence__{score_name}"
        ].rank(method="average", pct=True)
        bins = pd.cut(
            percentile,
            bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0000001],
            labels=[1, 2, 3, 4, 5],
            include_lowest=True,
        )
        temporary = scored.assign(confidence_bin=bins)
        for confidence_bin, frame in temporary.groupby("confidence_bin", observed=True):
            bin_rows.append(
                {
                    "score": score_name,
                    "confidence_bin": int(confidence_bin),
                    "protein_cosine_clr": float(frame["protein_cosine_clr"].mean()),
                    "protein_cosine_log": float(frame["protein_cosine_log"].mean()),
                    "same_cell_type": float(frame["same_cell_type"].mean()),
                    "n_edges": int(len(frame)),
                }
            )
    return pd.DataFrame(correlation_rows), pd.DataFrame(bin_rows)


def _write_report(
    output: Path,
    summary: dict[str, object],
    method_metrics: pd.DataFrame,
    comparisons: pd.DataFrame,
    condition_comparisons: pd.DataFrame,
    confidence: pd.DataFrame,
) -> None:
    primary = comparisons[
        (comparisons.scope == "all")
        & (comparisons.metric == "protein_cosine_clr")
    ]
    lines = [
        "# DOGMA mouse-thymus biological edge calibration",
        "",
        "## Protocol",
        "",
        "Raw CITE-seq proteins were not loaded by the graph builder or support "
        "selector. The selector froze and hashed every method/src/dst pair before "
        "loading `protein_expression`. Pairs are restricted to the same genotype "
        "and different biological donors. Every method receives the exact "
        "per-source and destination-donor edge budget of the frozen MNN baseline.",
        "",
        f"- Common source cells: {summary['n_sources']}",
        f"- Matched directed pairs per method: {summary['n_pairs_per_method']}",
        f"- Biological donors: {summary['n_donors']}",
        f"- Experimental genotypes/conditions: {summary['n_conditions']}",
        f"- Frozen support SHA256: `{summary['support_selection_sha256']}`",
        "",
        "## Donor-macro protein-coherence comparisons",
        "",
        "Every delta is formed at the same source cell first. The donor bootstrap "
        "is retained as the primary descriptive analysis, but reciprocal donor "
        "directions share nearly all dyads; the genotype-block table below is the "
        "required dependence sensitivity.",
        "",
        "| Left | Right | Delta | 95% CI | common sources | donor wins |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in primary.itertuples(index=False):
        lines.append(
            f"| {row.left} | {row.right} | {row.paired_delta:.4f} | "
            f"[{row.ci95_low:.4f}, {row.ci95_high:.4f}] | "
            f"{row.n_common_sources} | "
            f"{row.donor_wins}/{row.n_donors} |"
        )
    condition_primary = condition_comparisons[
        (condition_comparisons.scope == "all")
        & (condition_comparisons.metric == "protein_cosine_clr")
    ]
    lines.extend(
        [
            "",
            "## Genotype-block dependence sensitivity",
            "",
            "Seven genotype/condition means are resampled as blocks. This is a "
            "small-n sensitivity, not seven additional biological replicates.",
            "",
            "| Left | Right | Delta | 95% CI | common sources | condition wins |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in condition_primary.itertuples(index=False):
        lines.append(
            f"| {row.left} | {row.right} | {row.paired_delta:.4f} | "
            f"[{row.ci95_low:.4f}, {row.ci95_high:.4f}] | "
            f"{row.n_common_sources} | "
            f"{row.condition_wins}/{row.n_conditions} |"
        )
    lines.extend(
        [
            "",
            "## Donor-macro method estimates",
            "",
            "| Method | Metric | Mean | 95% CI |",
            "|---|---|---:|---:|",
        ]
    )
    for row in method_metrics[method_metrics.scope == "all"].itertuples(index=False):
        lines.append(
            f"| {row.method} | {row.metric} | {row.donor_macro_mean:.4f} | "
            f"[{row.ci95_low:.4f}, {row.ci95_high:.4f}] |"
        )
    lines.extend(
        [
            "",
            "## Confidence diagnostics",
            "",
            "Positive macro-Spearman means that a score supports selective "
            "retention of protein-coherent edges.",
            "",
            "| Score | Block | Macro rho | 95% CI |",
            "|---|---|---:|---:|",
        ]
    )
    for row in confidence.itertuples(index=False):
        lines.append(
            f"| {row.score} | {row.block} | {row.macro_spearman:.4f} | "
            f"[{row.ci95_low:.4f}, {row.ci95_high:.4f}] |"
        )
    lines.extend(
        [
            "",
            "## Claim boundary",
            "",
            "This is an orthogonal-assay consistency test of a D0 graph, not "
            "evidence for physical time, true lineage, causal transport, or "
            "growth/death. The source study derived cell annotations and pseudotime "
            "from joint RNA/protein analyses. Therefore DOGMA posterior edges can "
            "inherit indirect protein information through ontology or pseudotime, "
            "even though raw ADT counts were not loaded. The RNA-only MNN and "
            "expression-support comparisons carry the clean cross-modal claim; "
            "posterior comparisons establish no additional calibrated benefit. "
            "Both-hidden comparisons are pairwise common-source sensitivities, not "
            "a fully protein-independent graph reconstruction.",
            "",
        ]
    )
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, object]:
    if args.random_replicates < 1:
        raise ValueError("random_replicates must be positive")
    if args.bootstrap_replicates < 100:
        raise ValueError("bootstrap_replicates must be at least 100")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    artifact_manifest_path = args.artifact / "manifest.json"
    artifact_manifest = json.loads(artifact_manifest_path.read_text(encoding="utf-8"))
    input_provenance = {
        "artifact_manifest": str(artifact_manifest_path.resolve()),
        "artifact_manifest_sha256": _file_sha256(artifact_manifest_path),
        "artifact_hash": str(artifact_manifest.get("artifact_hash", "")),
        "mouse_h5ad": str(args.mouse_h5ad.resolve()),
        "mouse_h5ad_sha256": _file_sha256(args.mouse_h5ad),
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": _file_sha256(Path(__file__).resolve()),
    }

    mouse, pca, rows_array = _load_mouse_structure(
        args.artifact, args.mouse_h5ad
    )
    dogma = pd.read_parquet(args.artifact / "edges.parquet")
    dogma = dogma[dogma["is_message_passing_edge"].astype(bool)].copy()
    dogma = dogma.merge(_expression_edge_scores(args.artifact), on="edge_id", how="left")
    dogma["expression_score"] = dogma["expression_score"].fillna(-np.inf)
    dogma = _eligible_edges(dogma, mouse)

    mnn = pd.read_parquet(args.artifact / "baselines" / "mnn_edges.parquet")
    mnn = _eligible_edges(mnn, mouse)
    quota = _quota_table(mnn)
    complete_sources = _sources_with_complete_dogma_coverage(dogma, quota)
    quota = quota[quota["src"].isin(complete_sources)].copy()
    dogma = dogma[dogma["src"].isin(complete_sources)].copy()
    mnn = mnn[mnn["src"].isin(complete_sources)].copy()

    selected_frames: list[pd.DataFrame] = []
    for method, (score, ascending) in SCORE_COLUMNS.items():
        selected_frames.append(
            _select_by_quota(dogma, quota, score, ascending, method)
        )
    mnn_selected = mnn.merge(quota, on=["src", "dst_donor"], how="inner").copy()
    mnn_selected["method"] = "mnn"
    selected_frames.append(mnn_selected)
    selected_frames.append(_select_pca_by_quota(mouse, pca, quota))
    for replicate in range(args.random_replicates):
        selected_frames.append(
            _select_random_by_quota(mouse, quota, args.seed, replicate)
        )

    selected = pd.concat(selected_frames, ignore_index=True, sort=False)
    support_columns = ["method", "src", "dst"]
    support_hash = _frame_sha256(selected, support_columns)
    selected.loc[:, support_columns].to_csv(
        args.output_dir / "support_selection.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )

    # The raw ADT endpoint is first read only after the support is frozen above.
    protein_clr, protein_log, raw_adt_audit = _load_protein_outcomes(
        args.mouse_h5ad, rows_array
    )
    selected = _add_outcomes(selected, protein_clr, protein_log)
    source = _source_metrics(selected)

    random_mask = source["method"].astype(str).str.startswith("random_")
    random_source = (
        source[random_mask]
        .groupby("src", observed=True)
        .agg(
            protein_cosine_clr=("protein_cosine_clr", "mean"),
            protein_cosine_log=("protein_cosine_log", "mean"),
            same_cell_type=("same_cell_type", "mean"),
            both_ontology_hidden=("both_ontology_hidden", "all"),
            src_donor=("src_donor", "first"),
            src_condition=("src_condition", "first"),
            n_edges=("n_edges", "first"),
        )
        .reset_index()
    )
    random_source["method"] = "random_matched"
    source_for_summary = pd.concat(
        [source[~random_mask], random_source], ignore_index=True, sort=False
    )

    method_metrics = _summarize_methods(
        source_for_summary, args.bootstrap_replicates, args.seed
    )
    comparisons, condition_comparisons = _paired_comparisons(
        source_for_summary, args.bootstrap_replicates, args.seed
    )
    confidence, confidence_bins = _confidence_diagnostics(
        dogma,
        protein_clr,
        protein_log,
        args.bootstrap_replicates,
        args.seed,
    )

    selected.to_csv(
        args.output_dir / "selected_pairs.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    source_for_summary.to_csv(args.output_dir / "source_metrics.csv", index=False)
    method_metrics.to_csv(args.output_dir / "method_metrics.csv", index=False)
    comparisons.to_csv(args.output_dir / "paired_comparisons.csv", index=False)
    condition_comparisons.to_csv(
        args.output_dir / "condition_paired_comparisons.csv", index=False
    )
    confidence.to_csv(args.output_dir / "confidence_correlations.csv", index=False)
    confidence_bins.to_csv(args.output_dir / "confidence_bins.csv", index=False)

    summary: dict[str, object] = {
        "protocol": {
            "scope": "same genotype, cross donor",
            "edge_budget": "exact MNN quota per source and destination donor",
            "protein_endpoint": "raw CITE-seq protein_expression; log1p CLR robust-z cosine",
            "statistics": (
                "source-paired donor-macro bootstrap with seven-genotype block sensitivity"
            ),
            "outcome_loading": "raw ADT loaded only after method/src/dst support freeze",
            "bootstrap_replicates": args.bootstrap_replicates,
            "random_replicates": args.random_replicates,
            "seed": args.seed,
        },
        "input_provenance": input_provenance,
        "raw_adt_audit": raw_adt_audit,
        "support_selection_sha256": support_hash,
        "n_mouse_cells": int(len(mouse)),
        "n_sources": int(len(complete_sources)),
        "n_pairs_per_method": int(len(mnn_selected)),
        "n_donors": int(mouse["donor"].nunique()),
        "n_conditions": int(mouse["condition"].nunique()),
        "n_dogma_eligible_edges": int(len(dogma)),
        "method_metrics": method_metrics.to_dict(orient="records"),
        "paired_comparisons": comparisons.to_dict(orient="records"),
        "condition_paired_comparisons": condition_comparisons.to_dict(
            orient="records"
        ),
        "confidence_correlations": confidence.to_dict(orient="records"),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    _write_report(
        args.output_dir,
        summary,
        method_metrics,
        comparisons,
        condition_comparisons,
        confidence,
    )
    output_files = {}
    for path in sorted(args.output_dir.iterdir()):
        if path.is_file() and path.name != "RUN_MANIFEST.json":
            output_files[path.name] = {
                "bytes": int(path.stat().st_size),
                "sha256": _file_sha256(path),
            }
    run_manifest = {
        "input_provenance": input_provenance,
        "support_selection_sha256": support_hash,
        "outputs": output_files,
    }
    (args.output_dir / "RUN_MANIFEST.json").write_text(
        json.dumps(run_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    args = parse_args()
    summary = run(args)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
