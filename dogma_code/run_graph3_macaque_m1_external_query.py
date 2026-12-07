from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from run_graph3_m1_region_holdout import (
    COMPARISONS,
    FORBIDDEN_SUPPORT_COLUMNS,
    METHODS,
    ExpressionData,
    FrozenParameters,
    _edge_overlap_audit,
    _load_expression_only,
    _method_rows,
    _read_column,
    _read_index,
    _sha256,
    _shared_expression,
)


PROTOCOL_ID = "graph3-macaque-m1-independent-region-v1"
QUERY_SPECIES = "Macaca_mulatta"
PRIMARY_SCOPE = "macaque_m1_to_marmoset_mtg"
SECONDARY_SCOPE = "macaque_m1_to_macaque_mtg"
ENDPOINT = "exact_author_subclass"
QUERY_ENDPOINT_COLUMN = "BICCN_subclass_label"
TARGET_ENDPOINT_COLUMN = "Subclass"
CHECKED_PERMUTATION_METHODS = (
    "graph3_expression",
    "joint_pca_knn",
    "shared_gene_knn_4000",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the pre-frozen independent macaque M1 external-query Graph3 "
            "experiment with exact author-subclass endpoints."
        )
    )
    parser.add_argument("--query-m1", type=Path, required=True)
    parser.add_argument("--marmoset-mtg", type=Path, required=True)
    parser.add_argument("--macaque-mtg", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _params_from_protocol(protocol: dict[str, object]) -> FrozenParameters:
    frozen = dict(protocol["frozen_parameters"])
    mapped = {
        "max_bridge_genes": int(frozen["max_bridge_genes"]),
        "baseline_genes": int(frozen["baseline_genes"]),
        "bridge_components": int(frozen["bridge_components"]),
        "cross_k": int(frozen["cross_k"]),
        "edge_quota": int(frozen["edge_quota_per_source_target_donor"]),
        "mutual_reliability": float(frozen["mutual_reliability"]),
        "nonmutual_reliability": float(frozen["nonmutual_reliability"]),
        "reliability_concentration": float(frozen["reliability_concentration"]),
        "posterior_samples": int(frozen["posterior_samples"]),
        "posterior_temperature": float(frozen["posterior_temperature"]),
        "outlier_prior": float(frozen["outlier_prior"]),
        "divergence_tau_mya": float(frozen["divergence_tau_mya"]),
        "seed": int(frozen["seed"]),
    }
    return FrozenParameters(**mapped)


def _validate_protocol(
    protocol: dict[str, object], args: argparse.Namespace
) -> FrozenParameters:
    if protocol.get("protocol_id") != PROTOCOL_ID:
        raise ValueError(f"Expected protocol {PROTOCOL_ID}")
    if tuple(protocol.get("methods", ())) != METHODS:
        raise ValueError("Protocol method inventory differs from the frozen runner")
    inference = dict(protocol["inference"])
    if int(inference["bootstrap_replicates"]) != args.bootstrap_replicates:
        raise ValueError("Bootstrap replicate count differs from the frozen protocol")
    if int(inference["permutations"]) != args.permutations:
        raise ValueError("Permutation count differs from the frozen protocol")
    params = _params_from_protocol(protocol)
    if params.seed != args.seed:
        raise ValueError("Seed differs from the frozen protocol")
    if params.cross_k != params.edge_quota:
        raise ValueError("This frozen attribution audit requires cross_k == edge quota")
    return params


def _validate_asset_hashes(
    protocol: dict[str, object],
    query_path: Path,
    marmoset_path: Path,
    macaque_path: Path,
) -> dict[str, str]:
    targets = dict(protocol["targets"])
    expected = {
        "query_macaque_m1": str(dict(protocol["query"])["sha256"]),
        "target_marmoset_mtg": str(dict(targets["primary"])["sha256"]),
        "target_macaque_mtg": str(dict(targets["secondary"])["sha256"]),
    }
    observed = {
        "query_macaque_m1": _sha256(query_path),
        "target_marmoset_mtg": _sha256(marmoset_path),
        "target_macaque_mtg": _sha256(macaque_path),
    }
    if observed != expected:
        raise ValueError(
            "Input asset hashes differ from PREDECLARED_PROTOCOL.json: "
            f"expected={expected}, observed={observed}"
        )
    return observed


def _validate_expression_inventory(
    protocol: dict[str, object],
    query: ExpressionData,
    marmoset: ExpressionData,
    macaque: ExpressionData,
) -> None:
    query_spec = dict(protocol["query"])
    targets = dict(protocol["targets"])
    expected = (
        (query, int(query_spec["cells"]), set(query_spec["donors"])),
        (marmoset, len(marmoset.cell_ids), set(dict(targets["primary"])["donors"])),
        (macaque, len(macaque.cell_ids), set(dict(targets["secondary"])["donors"])),
    )
    for asset, expected_cells, expected_donors in expected:
        if len(asset.cell_ids) != expected_cells:
            raise ValueError(
                f"Unexpected cell count for {asset.name}: "
                f"{len(asset.cell_ids)} != {expected_cells}"
            )
        observed_donors = set(np.unique(asset.donors).tolist())
        if observed_donors != expected_donors:
            raise ValueError(
                f"Unexpected donor inventory for {asset.name}: "
                f"{observed_donors} != {expected_donors}"
            )


def _construct_support(
    query: ExpressionData,
    targets: tuple[tuple[str, ExpressionData], ...],
    params: FrozenParameters,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    frames: list[pd.DataFrame] = []
    diagnostics: list[dict[str, object]] = []
    query_indices = np.arange(len(query.cell_ids), dtype=np.int64)
    for scope_index, (scope, target) in enumerate(targets):
        query_expression, target_expression, shared = _shared_expression(query, target)
        for donor_index, donor in enumerate(sorted(np.unique(target.donors))):
            target_indices = np.flatnonzero(target.donors == donor)
            if len(target_indices) < params.edge_quota:
                raise ValueError(f"Target donor {donor} has fewer cells than the quota")
            rng = np.random.default_rng(
                np.random.SeedSequence([params.seed, scope_index, donor_index])
            )
            frame, audit = _method_rows(
                scope=scope,
                query=query,
                target=target,
                query_indices=query_indices,
                target_indices=target_indices,
                query_expression=query_expression,
                target_expression=target_expression,
                shared_genes=shared,
                params=params,
                rng=rng,
            )
            audit["target_donor_block"] = str(donor)
            frames.append(frame)
            diagnostics.append(audit)
    support = pd.concat(frames, ignore_index=True, sort=False).sort_values(
        ["scope", "method", "src_index", "dst_donor", "rank"],
        kind="mergesort",
    )
    _validate_support(support, params.edge_quota)
    return support.reset_index(drop=True), diagnostics


def _validate_support(support: pd.DataFrame, quota: int) -> None:
    leaked = FORBIDDEN_SUPPORT_COLUMNS.intersection(support.columns)
    if leaked:
        raise AssertionError(f"Outcome metadata leaked into support: {sorted(leaked)}")
    required = {
        "scope",
        "method",
        "src_index",
        "dst_index",
        "src_cell_id",
        "dst_cell_id",
        "src_donor",
        "dst_donor",
    }
    if missing := required.difference(support.columns):
        raise ValueError(f"Support is missing columns: {sorted(missing)}")
    counts = support.groupby(
        ["scope", "method", "src_index", "dst_donor"], observed=True
    ).size()
    if counts.empty or not (counts == quota).all():
        raise AssertionError(
            "Every method must select exactly the frozen quota for every "
            "source cell x target donor block"
        )
    method_counts = support.groupby("scope", observed=True)["method"].nunique()
    if not (method_counts == len(METHODS)).all():
        raise AssertionError("Every scope must contain every frozen method")


def _load_subclass_only(path: Path, column: str) -> tuple[np.ndarray, np.ndarray]:
    """Read the hidden exact-subclass endpoint in a separate post-freeze pass."""

    with h5py.File(path, "r") as handle:
        cell_ids = _read_index(handle, "obs")
        subclasses = _read_column(handle, "obs", column)
    return cell_ids, subclasses


def _attach_exact_outcomes(
    support: pd.DataFrame,
    query_subclasses: np.ndarray,
    target_subclasses: dict[str, np.ndarray],
) -> pd.DataFrame:
    result = support.copy()
    result["src_subclass"] = query_subclasses[
        result["src_index"].to_numpy(dtype=int)
    ]
    result["dst_subclass"] = ""
    for dataset, subclasses in target_subclasses.items():
        mask = result["target_dataset"].eq(dataset)
        result.loc[mask, "dst_subclass"] = subclasses[
            result.loc[mask, "dst_index"].to_numpy(dtype=int)
        ]
    if result["dst_subclass"].eq("").any():
        raise ValueError("Some target outcomes were not attached")
    result[ENDPOINT] = (
        result["src_subclass"].astype(str)
        == result["dst_subclass"].astype(str)
    ).astype(float)
    return result


def _source_and_block_metrics(
    outcomes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    source = (
        outcomes.groupby(
            [
                "scope",
                "method",
                "src_donor",
                "dst_donor",
                "src_index",
                "src_cell_id",
            ],
            observed=True,
        )[ENDPOINT]
        .mean()
        .rename("precision")
        .reset_index()
    )
    blocks = (
        source.groupby(
            ["scope", "method", "src_donor", "dst_donor"], observed=True
        )
        .agg(precision=("precision", "mean"), n_sources=("src_index", "size"))
        .reset_index()
    )
    return source, blocks


def _paired_two_way_bootstrap(
    source_metrics: pd.DataFrame,
    replicates: int,
    seed: int,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[tuple[str, str], np.ndarray],
]:
    """Bootstrap both donor axes, then cells, with method pairing preserved."""

    if replicates < 1:
        raise ValueError("replicates must be positive")
    rng = np.random.default_rng(seed)
    metric_rows: list[dict[str, object]] = []
    delta_rows: list[dict[str, object]] = []
    all_draws: dict[tuple[str, str], np.ndarray] = {}
    for scope in sorted(source_metrics["scope"].unique()):
        scoped = source_metrics[source_metrics["scope"] == scope]
        pivot = scoped.pivot_table(
            index=["src_donor", "dst_donor", "src_index"],
            columns="method",
            values="precision",
            aggfunc="first",
        ).reindex(columns=list(METHODS))
        if pivot.isna().any().any():
            raise ValueError("Methods do not share all donor-block source cells")
        source_donors = sorted(pivot.index.get_level_values("src_donor").unique())
        target_donors = sorted(pivot.index.get_level_values("dst_donor").unique())
        cubes: list[np.ndarray] = []
        source_indices: list[np.ndarray] = []
        for source_donor in source_donors:
            donor_matrices: list[np.ndarray] = []
            donor_index: np.ndarray | None = None
            for target_donor in target_donors:
                block = pivot.xs(
                    (source_donor, target_donor),
                    level=("src_donor", "dst_donor"),
                ).sort_index()
                block_index = block.index.to_numpy(dtype=int)
                if donor_index is None:
                    donor_index = block_index
                elif not np.array_equal(donor_index, block_index):
                    raise ValueError("Source cells differ across target-donor blocks")
                donor_matrices.append(block.to_numpy(dtype=np.float64))
            assert donor_index is not None
            source_indices.append(donor_index)
            cubes.append(np.stack(donor_matrices, axis=1))

        point = np.mean(
            [cube.mean(axis=0) for cube in cubes], axis=(0, 1)
        )
        n_source_donors = len(source_donors)
        n_target_donors = len(target_donors)
        n_methods = len(METHODS)
        source_draw = rng.integers(
            0,
            n_source_donors,
            size=(replicates, n_source_donors),
        )
        target_draw = rng.integers(
            0,
            n_target_donors,
            size=(replicates, n_target_donors),
        )
        cell_means = np.empty(
            (replicates, n_source_donors, n_target_donors, n_methods),
            dtype=np.float64,
        )
        batch_size = 32
        for source_slot in range(n_source_donors):
            for source_index, cube in enumerate(cubes):
                selected_replicates = np.flatnonzero(
                    source_draw[:, source_slot] == source_index
                )
                n_cells = cube.shape[0]
                for start in range(0, len(selected_replicates), batch_size):
                    replicate_batch = selected_replicates[start : start + batch_size]
                    sampled_cells = rng.integers(
                        0, n_cells, size=(len(replicate_batch), n_cells)
                    )
                    cell_means[replicate_batch, source_slot] = cube[
                        sampled_cells
                    ].mean(axis=1)

        values = np.zeros((replicates, n_methods), dtype=np.float64)
        replicate_index = np.arange(replicates)
        for source_slot in range(n_source_donors):
            for target_slot in range(n_target_donors):
                values += cell_means[
                    replicate_index,
                    source_slot,
                    target_draw[:, target_slot],
                    :,
                ]
        values /= float(n_source_donors * n_target_donors)

        for method_index, method in enumerate(METHODS):
            draws = values[:, method_index]
            all_draws[(scope, method)] = draws
            metric_rows.append(
                {
                    "scope": scope,
                    "endpoint": ENDPOINT,
                    "method": method,
                    "donor_pair_macro_precision": float(point[method_index]),
                    "ci95_low": float(np.quantile(draws, 0.025)),
                    "ci95_high": float(np.quantile(draws, 0.975)),
                    "n_source_donors": n_source_donors,
                    "n_target_donors": n_target_donors,
                    "n_source_cells": int(sum(len(index) for index in source_indices)),
                }
            )
        for left, right in COMPARISONS:
            left_index = METHODS.index(left)
            right_index = METHODS.index(right)
            delta_draws = values[:, left_index] - values[:, right_index]
            delta_rows.append(
                {
                    "scope": scope,
                    "endpoint": ENDPOINT,
                    "left": left,
                    "right": right,
                    "precision_delta": float(point[left_index] - point[right_index]),
                    "ci95_low": float(np.quantile(delta_draws, 0.025)),
                    "ci95_high": float(np.quantile(delta_draws, 0.975)),
                }
            )
    return pd.DataFrame(metric_rows), pd.DataFrame(delta_rows), all_draws


def _encode_exact_labels(
    query_labels: np.ndarray, target_labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    inventory = sorted(set(query_labels.tolist()).union(target_labels.tolist()))
    codes = {label: index for index, label in enumerate(inventory)}
    return (
        np.asarray([codes[label] for label in query_labels], dtype=np.int16),
        np.asarray([codes[label] for label in target_labels], dtype=np.int16),
    )


def _destination_matrix(
    scoped_support: pd.DataFrame,
    method: str,
    target_donor: str,
    n_query_cells: int,
    quota: int,
) -> np.ndarray:
    block = scoped_support[
        scoped_support["method"].eq(method)
        & scoped_support["dst_donor"].eq(target_donor)
    ].sort_values(["src_index", "rank"], kind="mergesort")
    expected_sources = np.repeat(np.arange(n_query_cells, dtype=int), quota)
    observed_sources = block["src_index"].to_numpy(dtype=int)
    if not np.array_equal(observed_sources, expected_sources):
        raise ValueError("Permutation edge matrix lacks an exact per-source quota")
    return block["dst_index"].to_numpy(dtype=int).reshape(n_query_cells, quota)


def _donor_stratified_permutations(
    support: pd.DataFrame,
    source_blocks: pd.DataFrame,
    query: ExpressionData,
    targets: dict[str, ExpressionData],
    query_subclasses: np.ndarray,
    target_subclasses: dict[str, np.ndarray],
    permutations: int,
    quota: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    query_donors = sorted(np.unique(query.donors))
    query_groups = [np.flatnonzero(query.donors == donor) for donor in query_donors]
    for scope in sorted(support["scope"].unique()):
        scoped = support[support["scope"] == scope]
        target_name = str(scoped["target_dataset"].iat[0])
        target = targets[target_name]
        target_labels = target_subclasses[target_name]
        query_codes, target_codes = _encode_exact_labels(
            query_subclasses, target_labels
        )
        target_donors = sorted(np.unique(target.donors))
        target_groups = [
            np.flatnonzero(target.donors == donor) for donor in target_donors
        ]
        matrices = {
            (method, donor): _destination_matrix(
                scoped, method, donor, len(query.cell_ids), quota
            )
            for method in CHECKED_PERMUTATION_METHODS
            for donor in target_donors
        }
        matrix_keys = {
            pair: hashlib.sha256(matrix.tobytes()).hexdigest()
            for pair, matrix in matrices.items()
        }
        null = {
            method: np.empty(permutations, dtype=np.float64)
            for method in CHECKED_PERMUTATION_METHODS
        }
        for replicate in range(permutations):
            permuted_query = query_codes.copy()
            permuted_target = target_codes.copy()
            for indices in query_groups:
                permuted_query[indices] = rng.permutation(permuted_query[indices])
            for indices in target_groups:
                permuted_target[indices] = rng.permutation(permuted_target[indices])
            cached_block_values: dict[tuple[str, str], float] = {}
            for target_donor in target_donors:
                for method in CHECKED_PERMUTATION_METHODS:
                    key = (target_donor, matrix_keys[(method, target_donor)])
                    if key not in cached_block_values:
                        destination = matrices[(method, target_donor)]
                        source_precision = (
                            permuted_query[:, None]
                            == permuted_target[destination]
                        ).mean(axis=1)
                        cached_block_values[key] = float(
                            np.mean(
                                [
                                    source_precision[indices].mean()
                                    for indices in query_groups
                                ]
                            )
                        )
            for method in CHECKED_PERMUTATION_METHODS:
                null[method][replicate] = float(
                    np.mean(
                        [
                            cached_block_values[
                                (target_donor, matrix_keys[(method, target_donor)])
                            ]
                            for target_donor in target_donors
                        ]
                    )
                )
        for method in CHECKED_PERMUTATION_METHODS:
            observed = float(
                source_blocks[
                    source_blocks["scope"].eq(scope)
                    & source_blocks["method"].eq(method)
                ]["precision"].mean()
            )
            method_null = null[method]
            rows.append(
                {
                    "scope": scope,
                    "endpoint": ENDPOINT,
                    "method": method,
                    "observed_donor_pair_macro_precision": observed,
                    "null_mean": float(method_null.mean()),
                    "null_ci95_low": float(np.quantile(method_null, 0.025)),
                    "null_ci95_high": float(np.quantile(method_null, 0.975)),
                    "p_greater_equal": float(
                        (1 + np.sum(method_null >= observed - 1e-12))
                        / (permutations + 1)
                    ),
                }
            )
    return pd.DataFrame(rows)


def _decision(
    deltas: pd.DataFrame,
    controls: pd.DataFrame,
    query: ExpressionData,
    primary_target: ExpressionData,
) -> dict[str, object]:
    primary_deltas = deltas[deltas["scope"].eq(PRIMARY_SCOPE)].set_index(
        ["left", "right"]
    )
    semantic_row = controls[
        controls["scope"].eq(PRIMARY_SCOPE)
        & controls["method"].eq("graph3_expression")
    ].iloc[0]
    topology_pairs = (
        ("graph3_expression", "graph3_cosine_union"),
        ("graph3_expression", "joint_pca_knn"),
        ("graph3_expression", "shared_gene_knn_4000"),
    )
    semantic_pass = bool(float(semantic_row["p_greater_equal"]) <= 0.01)
    topology_pass = all(
        float(primary_deltas.loc[pair, "ci95_low"]) > 0.0
        for pair in topology_pairs
    )
    posterior_pass = bool(
        float(
            primary_deltas.loc[
                ("graph3_posterior_mean", "graph3_expression"), "ci95_low"
            ]
        )
        > 0.0
    )
    replication_pass = bool(
        len(np.unique(query.donors)) >= 3
        and len(np.unique(primary_target.donors)) >= 3
    )
    return {
        "semantic_signal_passed": semantic_pass,
        "candidate_topology_value_passed": topology_pass,
        "posterior_value_passed": posterior_pass,
        "biological_replication_passed": replication_pass,
        "full_application_passed": bool(
            semantic_pass and topology_pass and posterior_pass and replication_pass
        ),
        "external_query_cohort": True,
        "external_target_atlas": False,
        "claim_class": "external_query_cohort_static_state_confirmation",
        "primary_query_donors": int(len(np.unique(query.donors))),
        "primary_target_donors": int(len(np.unique(primary_target.donors))),
    }


def _asset_inventory(
    query: ExpressionData,
    marmoset: ExpressionData,
    macaque: ExpressionData,
    hashes: dict[str, str],
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "asset": "Independent macaque M1 query",
                "path": str(query.path.resolve()),
                "species": query.species,
                "region": "primary motor cortex",
                "cells": len(query.cell_ids),
                "donors": ",".join(sorted(np.unique(query.donors))),
                "collection": "CELLxGENE 367d95c0-0eb0-4dae-8276-9407239421ee",
                "used_in_prior_graph3": False,
                "sha256": hashes["query_macaque_m1"],
            },
            {
                "asset": "Graph3 marmoset MTG target",
                "path": str(marmoset.path.resolve()),
                "species": marmoset.species,
                "region": "middle temporal gyrus",
                "cells": len(marmoset.cell_ids),
                "donors": ",".join(sorted(np.unique(marmoset.donors))),
                "collection": "CELLxGENE 4dca242c-d302-4dba-a68f-4c61e7bad553",
                "used_in_prior_graph3": True,
                "sha256": hashes["target_marmoset_mtg"],
            },
            {
                "asset": "Graph3 macaque MTG target",
                "path": str(macaque.path.resolve()),
                "species": macaque.species,
                "region": "middle temporal gyrus",
                "cells": len(macaque.cell_ids),
                "donors": ",".join(sorted(np.unique(macaque.donors))),
                "collection": "CELLxGENE 4dca242c-d302-4dba-a68f-4c61e7bad553",
                "used_in_prior_graph3": True,
                "sha256": hashes["target_macaque_mtg"],
            },
        ]
    )


def _outcome_inventory(
    query_labels: np.ndarray,
    target_labels: dict[str, np.ndarray],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for dataset, labels in (("query_macaque_m1", query_labels), *target_labels.items()):
        values, counts = np.unique(labels, return_counts=True)
        rows.extend(
            {
                "dataset": dataset,
                "subclass": str(value),
                "cells": int(count),
            }
            for value, count in zip(values, counts)
        )
    return pd.DataFrame(rows)


def _write_report(
    output_dir: Path,
    metrics: pd.DataFrame,
    deltas: pd.DataFrame,
    controls: pd.DataFrame,
    overlap: pd.DataFrame,
    decision: dict[str, object],
    diagnostics: list[dict[str, object]],
    support_hash: str,
) -> None:
    primary_metrics = metrics[metrics["scope"].eq(PRIMARY_SCOPE)]
    secondary_metrics = metrics[metrics["scope"].eq(SECONDARY_SCOPE)]
    primary_deltas = deltas[deltas["scope"].eq(PRIMARY_SCOPE)]
    primary_controls = controls[controls["scope"].eq(PRIMARY_SCOPE)]
    primary_overlap = overlap[overlap["scope"].eq(PRIMARY_SCOPE)]
    bridge_methods_identical = bool(
        primary_overlap[
            primary_overlap["method"].isin(
                ["graph3_expression", "graph3_cosine_union", "joint_pca_knn"]
            )
        ]["exactly_identical"].all()
    )
    lines = [
        "# Pre-frozen independent macaque M1 external-query experiment",
        "",
        "## Outcome",
        "",
        "This is a genuine **external query-cohort** stress test: 4,837 excitatory",
        "macaque M1 neurons from three donors and a separate CELLxGENE collection",
        "were not used in prior Graph3 development. The targets remain the original",
        "sampled Graph3 MTG atlas, so this is not an external-target-atlas confirmation.",
        "",
        "The primary direction simultaneously changes collection, cortical region and",
        "species (macaque M1 -> marmoset MTG). The secondary direction changes collection",
        "and region while holding species fixed (macaque M1 -> macaque MTG). All query",
        "and target cells were retained. Matching used expression, gene symbols, donor",
        "and cell identifiers only. Author subclass labels were loaded only after the",
        "pre-outcome support file was written and SHA-256 hashed.",
        "The shared-expression bridge PCA is nevertheless refit transductively on the",
        "unlabeled external query together with each target-donor block. This is therefore",
        "a frozen-protocol external-query atlas mapping test, not confirmation of a fixed",
        "pretrained representation or a model that never sees query expression.",
        "",
        f"Pre-outcome support SHA-256: `{support_hash}`.",
        "",
        "## Primary exact-subclass precision",
        "",
        "Point estimates equally average the nine source-donor x target-donor blocks.",
        "Intervals use the predeclared paired two-way donor bootstrap followed by source",
        "cell resampling within each sampled source donor.",
        "",
        "| Method | Precision | 95% CI | Source donors | Target donors |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in primary_metrics.itertuples(index=False):
        lines.append(
            f"| {row.method} | {row.donor_pair_macro_precision:.4f} | "
            f"[{row.ci95_low:.4f}, {row.ci95_high:.4f}] | "
            f"{row.n_source_donors} | {row.n_target_donors} |"
        )
    lines.extend(
        [
            "",
            "## Primary paired deltas",
            "",
            "| Left | Right | Delta | 95% CI |",
            "|---|---|---:|---:|",
        ]
    )
    for row in primary_deltas.itertuples(index=False):
        lines.append(
            f"| {row.left} | {row.right} | {row.precision_delta:.4f} | "
            f"[{row.ci95_low:.4f}, {row.ci95_high:.4f}] |"
        )
    lines.extend(
        [
            "",
            "## Primary donor-stratified label permutations",
            "",
            "Both query and target subclasses are independently permuted within donor.",
            "",
            "| Method | Observed | Null mean | Null 95% | p |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in primary_controls.itertuples(index=False):
        lines.append(
            f"| {row.method} | {row.observed_donor_pair_macro_precision:.4f} | "
            f"{row.null_mean:.4f} | [{row.null_ci95_low:.4f}, "
            f"{row.null_ci95_high:.4f}] | {row.p_greater_equal:.4g} |"
        )
    lines.extend(
        [
            "",
            "## Edge-level attribution audit",
            "",
            "| Method | Jaccard vs joint-PCA kNN | Exactly identical |",
            "|---|---:|---:|",
        ]
    )
    for row in primary_overlap.itertuples(index=False):
        lines.append(
            f"| {row.method} | {row.jaccard:.4f} | {row.exactly_identical} |"
        )
    if bridge_methods_identical:
        lines.extend(
            [
                "",
                "Because `cross_k = edge_quota = 8`, Graph3 expression, cosine-union",
                "and joint-PCA kNN select exactly the same primary edges. Any advantage",
                "over the 4,000-gene kNN baseline is therefore evidence for the 1,200-gene",
                "shared-expression bridge representation, not candidate topology or",
                "mutual-neighbor reliability.",
            ]
        )
    lines.extend(
        [
            "",
            "## Frozen gates",
            "",
            f"- Semantic signal (primary permutation p <= 0.01): **{decision['semantic_signal_passed']}**.",
            f"- Candidate-topology value over all three frozen baselines: **{decision['candidate_topology_value_passed']}**.",
            f"- Posterior value over Graph3 expression: **{decision['posterior_value_passed']}**.",
            f"- Biological replication (at least 3 x 3 donors): **{decision['biological_replication_passed']}**.",
            f"- Full application gate: **{decision['full_application_passed']}**.",
            "",
            "## Secondary same-species region shift",
            "",
            "| Method | Precision | 95% CI |",
            "|---|---:|---:|",
        ]
    )
    for row in secondary_metrics.itertuples(index=False):
        lines.append(
            f"| {row.method} | {row.donor_pair_macro_precision:.4f} | "
            f"[{row.ci95_low:.4f}, {row.ci95_high:.4f}] |"
        )
    lines.extend(
        [
            "",
            "## Claim boundary",
            "",
            "The evidence concerns static excitatory-neuron subclass correspondence",
            "under collection, cortical-region and (for the primary scope) species shift.",
            "It does not establish lineage, migration, causal regulation or temporal",
            "transport. Three query and three target donors support biological replication,",
            "but cell bootstrap samples do not create additional animals. The independent",
            "cohort is on the query side only; the target atlas was used in prior Graph3 work.",
            "The query labels are hidden, but its expression participates in the transductive",
            "PCA/support fit; that distinction limits any out-of-sample model claim.",
            "",
            "## Reproducibility",
            "",
            "`PREDECLARED_PROTOCOL.json` was frozen before any method result and is left",
            "unchanged. `support_edges_pre_outcome.csv.gz` is the label-free frozen support;",
            "structured method, donor-pair, paired-delta, permutation and overlap outputs",
            "are provided beside this report.",
            "",
            "Scope diagnostics:",
            "",
            "```json",
            json.dumps(diagnostics, indent=2, sort_keys=True),
            "```",
            "",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, object]:
    protocol_bytes = args.protocol.read_bytes()
    protocol_sha256 = hashlib.sha256(protocol_bytes).hexdigest()
    protocol = json.loads(protocol_bytes)
    params = _validate_protocol(protocol, args)
    hashes = _validate_asset_hashes(
        protocol, args.query_m1, args.marmoset_mtg, args.macaque_mtg
    )

    # This phase deliberately uses the expression-only loader. It cannot access labels.
    query = _load_expression_only(
        args.query_m1, "external_macaque_m1_query", QUERY_SPECIES
    )
    marmoset = _load_expression_only(
        args.marmoset_mtg, "graph3_marmoset_mtg", "Callithrix_jacchus"
    )
    macaque = _load_expression_only(
        args.macaque_mtg, "graph3_macaque_mtg", QUERY_SPECIES
    )
    _validate_expression_inventory(protocol, query, marmoset, macaque)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    support, diagnostics = _construct_support(
        query,
        ((PRIMARY_SCOPE, marmoset), (SECONDARY_SCOPE, macaque)),
        params,
    )
    overlap = _edge_overlap_audit(support)
    support_path = args.output_dir / "support_edges_pre_outcome.csv.gz"
    support.to_csv(support_path, index=False)
    support_hash = _sha256(support_path)

    # Hidden endpoint access begins only after support is persisted and hashed above.
    query_ids, query_subclasses = _load_subclass_only(
        query.path, QUERY_ENDPOINT_COLUMN
    )
    marmoset_ids, marmoset_subclasses = _load_subclass_only(
        marmoset.path, TARGET_ENDPOINT_COLUMN
    )
    macaque_ids, macaque_subclasses = _load_subclass_only(
        macaque.path, TARGET_ENDPOINT_COLUMN
    )
    if not (
        np.array_equal(query_ids, query.cell_ids)
        and np.array_equal(marmoset_ids, marmoset.cell_ids)
        and np.array_equal(macaque_ids, macaque.cell_ids)
    ):
        raise ValueError("Hidden outcome rows do not align with expression-only rows")
    target_subclasses = {
        marmoset.name: marmoset_subclasses,
        macaque.name: macaque_subclasses,
    }
    outcomes = _attach_exact_outcomes(
        support, query_subclasses, target_subclasses
    )
    source_metrics, block_metrics = _source_and_block_metrics(outcomes)
    metrics, deltas, _ = _paired_two_way_bootstrap(
        source_metrics, args.bootstrap_replicates, args.seed
    )
    targets = {marmoset.name: marmoset, macaque.name: macaque}
    controls = _donor_stratified_permutations(
        support,
        block_metrics,
        query,
        targets,
        query_subclasses,
        target_subclasses,
        args.permutations,
        params.edge_quota,
        args.seed + 1000,
    )
    decision = _decision(deltas, controls, query, marmoset)
    assets = _asset_inventory(query, marmoset, macaque, hashes)
    outcome_inventory = _outcome_inventory(query_subclasses, target_subclasses)

    outcomes.to_csv(
        args.output_dir / "selected_edges_with_hidden_outcomes.csv.gz", index=False
    )
    source_metrics.to_csv(args.output_dir / "source_metrics.csv.gz", index=False)
    block_metrics.to_csv(args.output_dir / "donor_pair_metrics.csv", index=False)
    metrics.to_csv(args.output_dir / "method_metrics.csv", index=False)
    deltas.to_csv(args.output_dir / "paired_deltas.csv", index=False)
    controls.to_csv(args.output_dir / "permutation_controls.csv", index=False)
    overlap.to_csv(args.output_dir / "edge_overlap_audit.csv", index=False)
    assets.to_csv(args.output_dir / "asset_inventory.csv", index=False)
    outcome_inventory.to_csv(args.output_dir / "outcome_inventory.csv", index=False)
    command = (
        "python dogma_code/run_graph3_macaque_m1_external_query.py "
        f"--query-m1 {args.query_m1} --marmoset-mtg {args.marmoset_mtg} "
        f"--macaque-mtg {args.macaque_mtg} --protocol {args.protocol} "
        f"--output-dir {args.output_dir} "
        f"--bootstrap-replicates {args.bootstrap_replicates} "
        f"--permutations {args.permutations} --seed {args.seed}"
    )
    (args.output_dir / "RUN_COMMAND.txt").write_text(command + "\n", encoding="utf-8")
    summary = {
        "protocol_id": PROTOCOL_ID,
        "protocol_sha256": protocol_sha256,
        "protocol_frozen_at_utc": protocol["frozen_at_utc"],
        "protocol_preserved_unchanged": bool(args.protocol.read_bytes() == protocol_bytes),
        "support_edges_pre_outcome_sha256": support_hash,
        "support_columns": list(support.columns),
        "outcome_access_after_support_freeze": True,
        "frozen_parameters": asdict(params),
        "asset_hashes": hashes,
        "scope_diagnostics": diagnostics,
        "decision": decision,
        "method_metrics": metrics.to_dict(orient="records"),
        "paired_deltas": deltas.to_dict(orient="records"),
        "permutation_controls": controls.to_dict(orient="records"),
        "edge_overlap_audit": overlap.to_dict(orient="records"),
        "outcome_inventory": outcome_inventory.to_dict(orient="records"),
    }
    if not summary["protocol_preserved_unchanged"]:
        raise AssertionError("PREDECLARED_PROTOCOL.json changed during the run")
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    _write_report(
        args.output_dir,
        metrics,
        deltas,
        controls,
        overlap,
        decision,
        diagnostics,
        support_hash,
    )
    return summary


def main() -> None:
    summary = run(parse_args())
    print(json.dumps({"decision": summary["decision"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
