from __future__ import annotations

import argparse
import gc
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import gammaln
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


TOPOLOGIES = ("true", "wrong_chimp_mouse", "wrong_marmoset_mouse")
DOGMA_METHODS = {
    "true": "dogma_true_tree",
    "wrong_chimp_mouse": "dogma_wrong_chimp_mouse",
    "wrong_marmoset_mouse": "dogma_wrong_marmoset_mouse",
}
CACHED_PTA_METHODS = {
    "true": "cached_pta_true",
    "wrong_chimp_mouse": "cached_pta_wrong_chimp_mouse",
    "wrong_marmoset_mouse": "cached_pta_wrong_marmoset_mouse",
}


@dataclass(frozen=True)
class QueryBenchmark:
    benchmark: str
    nodes: pd.DataFrame

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)


@dataclass(frozen=True)
class FixedSupport:
    train_genes: np.ndarray
    evaluation_genes: np.ndarray
    reference_species: tuple[str, ...]
    reference_cell_species: np.ndarray
    candidate_indices: np.ndarray
    expression_cosine: np.ndarray
    expression_score: np.ndarray
    expression_mutual: np.ndarray
    query_train_library: np.ndarray
    query_evaluation: np.ndarray
    reference_probability: np.ndarray
    candidate_hash: str
    svd_components: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Leakage-audited DOGMA true-tree/wrong-tree transport on cached strict "
            "PTA held-out-gene folds"
        )
    )
    parser.add_argument("--pta-root", type=Path, required=True)
    parser.add_argument("--pta-run-root", type=Path, required=True)
    parser.add_argument("--flat-baseline-metrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--svd-components", type=int, default=30)
    parser.add_argument("--posterior-samples", type=int, default=96)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _import_dependencies(pta_root: Path):
    pta_source = str((pta_root / "src").resolve())
    if pta_source not in sys.path:
        sys.path.insert(0, pta_source)
    from dogma_pta.export import load_fit_state

    from dogma.config import PipelineConfig
    from dogma.evidence.base import CandidateEdge, EvidenceRecord
    from dogma.transport.posterior import infer_transport_posterior

    return (
        load_fit_state,
        PipelineConfig,
        CandidateEdge,
        EvidenceRecord,
        infer_transport_posterior,
    )


def _log_normalize(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    library = np.asarray(matrix.sum(axis=1)).ravel()
    output = (sparse.diags(1e4 / np.maximum(library, 1.0)) @ matrix).tocsr()
    output.data = np.log1p(output.data)
    return output


def _candidate_digest(
    candidate_indices: np.ndarray,
    train_genes: np.ndarray,
    reference_species: tuple[str, ...],
) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(candidate_indices, dtype="<i8").tobytes())
    digest.update(np.asarray(train_genes, dtype="<i8").tobytes())
    digest.update("\0".join(reference_species).encode("utf-8"))
    return digest.hexdigest()


def _score_from_cosine(cosine: np.ndarray) -> np.ndarray:
    return np.clip((np.asarray(cosine, dtype=np.float64) + 1.0) / 2.0, 0.01, 0.999)


def build_fixed_support(
    fit,
    held_out: str,
    train_genes: np.ndarray,
    evaluation_genes: np.ndarray,
    *,
    candidate_k: int,
    svd_components: int,
    seed: int,
) -> FixedSupport:
    if np.intersect1d(train_genes, evaluation_genes).size:
        raise ValueError("Training and evaluation genes overlap")
    references = tuple(species for species in fit.data.leaves if species != held_out)
    reference_cell_species = np.concatenate(
        [
            np.repeat(species, fit.data.leaves[species].counts.shape[0])
            for species in references
        ]
    )
    reference_counts = sparse.vstack(
        [fit.data.leaves[species].counts for species in references], format="csr"
    )
    query_counts = fit.data.leaves[held_out].counts.tocsr()
    reference_log = _log_normalize(reference_counts[:, train_genes])
    query_log = _log_normalize(query_counts[:, train_genes])
    combined = sparse.vstack((reference_log, query_log), format="csr")
    components = min(int(svd_components), combined.shape[1] - 1, combined.shape[0] - 1)
    if components < 2:
        raise ValueError("Too few training genes for candidate SVD")
    embedding = TruncatedSVD(n_components=components, random_state=seed).fit_transform(combined)
    embedding = normalize(embedding, norm="l2")
    reference_embedding = embedding[: reference_counts.shape[0]]
    query_embedding = embedding[reference_counts.shape[0] :]

    k = min(int(candidate_k), len(reference_embedding))
    forward = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute")
    distance, candidate_indices = forward.fit(reference_embedding).kneighbors(query_embedding)
    reverse_k = min(int(candidate_k), len(query_embedding))
    reverse = NearestNeighbors(n_neighbors=reverse_k, metric="cosine", algorithm="brute")
    reverse_indices = reverse.fit(query_embedding).kneighbors(
        reference_embedding, return_distance=False
    )
    reverse_sets = [set(row.tolist()) for row in reverse_indices]
    mutual = np.zeros_like(candidate_indices, dtype=bool)
    for query_index, row in enumerate(candidate_indices):
        mutual[query_index] = [query_index in reverse_sets[int(ref)] for ref in row]

    reference_probability = reference_counts.toarray().astype(np.float32)
    reference_probability /= np.maximum(reference_probability.sum(axis=1, keepdims=True), 1.0)
    query_train_library = np.asarray(query_counts[:, train_genes].sum(axis=1)).ravel().astype(
        np.float32
    )
    query_evaluation = query_counts[:, evaluation_genes].toarray().astype(np.float32)
    cosine = 1.0 - distance
    return FixedSupport(
        train_genes=np.asarray(train_genes, dtype=np.int64),
        evaluation_genes=np.asarray(evaluation_genes, dtype=np.int64),
        reference_species=references,
        reference_cell_species=reference_cell_species,
        candidate_indices=np.asarray(candidate_indices, dtype=np.int64),
        expression_cosine=np.asarray(cosine, dtype=np.float32),
        expression_score=_score_from_cosine(cosine).astype(np.float32),
        expression_mutual=mutual,
        query_train_library=query_train_library,
        query_evaluation=query_evaluation,
        reference_probability=reference_probability,
        candidate_hash=_candidate_digest(candidate_indices, train_genes, references),
        svd_components=components,
    )


def _validate_topology_fit(fit, true_fit, projection, true_projection, held_out: str) -> None:
    for key in ("train_genes", "evaluation_genes", "orthogroup_ids"):
        if not np.array_equal(projection[key], true_projection[key]):
            raise ValueError(f"Topology changed cached {key} for {held_out}")
    if not np.array_equal(fit.data.orthogroup_ids, true_fit.data.orthogroup_ids):
        raise ValueError(f"Topology changed orthogroup ordering for {held_out}")
    for species in true_fit.data.leaves:
        left = fit.data.leaves[species]
        right = true_fit.data.leaves[species]
        if not np.array_equal(left.cell_ids, right.cell_ids):
            raise ValueError(f"Topology changed cell ordering for {held_out}/{species}")
        difference = (left.counts != right.counts).nnz
        if difference:
            raise ValueError(f"Topology changed counts for {held_out}/{species}")


def _patristic_distance(tree, first: str, second: str) -> float:
    ancestor = tree.lca(first, second)
    return float(
        sum(branch.length for branch in tree.path_from_ancestor(ancestor, first))
        + sum(branch.length for branch in tree.path_from_ancestor(ancestor, second))
    )


def _evolutionary_candidate_scores(
    fit,
    held_out: str,
    support: FixedSupport,
    *,
    divergence_tau: float = 45.0,
) -> tuple[np.ndarray, np.ndarray]:
    distance_by_species = {
        species: _patristic_distance(fit.tree, held_out, species)
        for species in support.reference_species
    }
    candidate_species = support.reference_cell_species[support.candidate_indices]
    distance = np.vectorize(distance_by_species.__getitem__, otypes=[np.float64])(
        candidate_species
    )
    score = np.maximum(0.02, np.exp(-distance / float(divergence_tau)))
    return distance.astype(np.float32), score.astype(np.float32)


def _posterior_config(PipelineConfig, args: argparse.Namespace, posterior_seed: int):
    return PipelineConfig(
        data_root=Path("."),
        ontology_path=Path("unused.owl"),
        output_root=args.output_dir,
        seed=int(posterior_seed),
        posterior_samples=int(args.posterior_samples),
        posterior_mass_keep=1.0,
        min_edges_per_source=1,
        posterior_fusion_mode="signed_logit",
        posterior_evidence_family_mode="independent",
        posterior_temperature=0.7,
        outlier_prior=0.08,
    )


def _make_candidates(
    support: FixedSupport,
    *,
    evolutionary_distance: np.ndarray | None,
    evolutionary_score: np.ndarray | None,
    topology: str,
    CandidateEdge,
    EvidenceRecord,
) -> dict[tuple[int, int, str], Any]:
    candidates: dict[tuple[int, int, str], Any] = {}
    for src in range(support.candidate_indices.shape[0]):
        for slot, dst in enumerate(support.candidate_indices[src]):
            edge = CandidateEdge(
                src=int(src),
                dst=int(dst),
                relation_type="cross_species_homology",
                condition="observed",
            )
            mutual = bool(support.expression_mutual[src, slot])
            reliability = 0.74 if mutual else 0.45
            edge.add(
                EvidenceRecord(
                    evidence_type="cross_species_expression",
                    raw_score=float(support.expression_cosine[src, slot]),
                    normalized_score=float(support.expression_score[src, slot]),
                    reliability_alpha=reliability * 18.0,
                    reliability_beta=(1.0 - reliability) * 18.0,
                    outlier_prior=0.08,
                    time_scale="static",
                    source_asset="strict_train_gene_svd_fixed_support",
                    visibility_reason="70_percent_training_orthogroups_only",
                    was_used_for_training=True,
                    metadata={"mutual": mutual, "candidate_slot": int(slot)},
                )
            )
            if evolutionary_score is not None:
                if evolutionary_distance is None:
                    raise AssertionError("Missing raw evolutionary distance")
                edge.add(
                    EvidenceRecord(
                        evidence_type="evolutionary_distance",
                        raw_score=float(evolutionary_distance[src, slot]),
                        normalized_score=float(evolutionary_score[src, slot]),
                        reliability_alpha=10.0,
                        reliability_beta=10.0,
                        outlier_prior=0.08,
                        time_scale="evolutionary",
                        source_asset=f"cached_strict_pta_species_tree:{topology}",
                        visibility_reason="external_tree_topology_and_branch_lengths_only",
                        was_used_for_training=False,
                        metadata={
                            "topology": topology,
                            "evaluation_genes_used_for_evolutionary_evidence": False,
                        },
                    )
                )
            key = (int(src), int(dst), "observed")
            candidates[key] = edge
    return candidates


def _run_posterior(
    support: FixedSupport,
    args: argparse.Namespace,
    *,
    topology: str,
    evolutionary_distance: np.ndarray | None,
    evolutionary_score: np.ndarray | None,
    posterior_seed: int,
    dependencies,
):
    (
        _load_fit_state,
        PipelineConfig,
        CandidateEdge,
        EvidenceRecord,
        infer_transport_posterior,
    ) = dependencies
    candidates = _make_candidates(
        support,
        evolutionary_distance=evolutionary_distance,
        evolutionary_score=evolutionary_score,
        topology=topology,
        CandidateEdge=CandidateEdge,
        EvidenceRecord=EvidenceRecord,
    )
    benchmark = QueryBenchmark(
        benchmark=f"strict_pta_{topology}",
        nodes=pd.DataFrame({"condition": ["observed"] * support.candidate_indices.shape[0]}),
    )
    result = infer_transport_posterior(
        benchmark,
        candidates,
        _posterior_config(PipelineConfig, args, posterior_seed),
    )
    expected_edges = int(np.prod(support.candidate_indices.shape))
    if len(result.edges) != expected_edges:
        raise ValueError("posterior_mass_keep=1 did not retain the fixed candidate support")
    return result


def _predict_nll(
    edges: pd.DataFrame,
    support: FixedSupport,
    *,
    dispersion: float,
) -> np.ndarray:
    ordered = edges.sort_values(["src", "dst"], kind="stable")
    grouped = ordered.groupby("src", sort=True)
    predicted_probability = np.empty(
        (support.candidate_indices.shape[0], support.reference_probability.shape[1]),
        dtype=np.float32,
    )
    for src, frame in grouped:
        weights = frame["transition_prob_mean"].to_numpy(dtype=np.float64)
        destinations = frame["dst"].to_numpy(dtype=np.int64)
        predicted_probability[int(src)] = weights @ support.reference_probability[destinations]
    train_mass = predicted_probability[:, support.train_genes].sum(axis=1)
    total_library = support.query_train_library / np.maximum(train_mass, 1e-8)
    predicted_mean = np.maximum(
        predicted_probability[:, support.evaluation_genes] * total_library[:, None],
        1e-7,
    )
    return negative_binomial_nll(
        support.query_evaluation,
        predicted_mean,
        dispersion=dispersion,
    ).mean(axis=1)


def negative_binomial_nll(
    counts: np.ndarray,
    mean: np.ndarray,
    *,
    dispersion: float,
) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64)
    mean = np.maximum(np.asarray(mean, dtype=np.float64), 1e-8)
    r = float(dispersion)
    log_probability = (
        gammaln(counts + r)
        - gammaln(counts + 1.0)
        - gammaln(r)
        + r * (np.log(r) - np.log(r + mean))
        + counts * (np.log(mean) - np.log(r + mean))
    )
    return -log_probability


def _donor_values(fit, held_out: str) -> np.ndarray:
    return (
        fit.data.leaves[held_out]
        .obs_covariates[fit.config.data.donor_key]
        .astype(object)
        .fillna("unknown")
        .astype(str)
        .to_numpy()
    )


def _append_donor_metrics(
    rows: list[dict[str, Any]],
    *,
    values: np.ndarray,
    donors: np.ndarray,
    seed: int,
    species: str,
    method: str,
) -> None:
    if len(values) != len(donors):
        raise ValueError(f"Metric/donor length mismatch for {species}/{method}")
    for donor in np.unique(donors):
        mask = donors == donor
        rows.append(
            {
                "seed": int(seed),
                "species": species,
                "donor": donor,
                "method": method,
                "nb_nll": float(np.mean(values[mask])),
                "cells": int(mask.sum()),
            }
        )


def _paired_hierarchical_bootstrap(
    frame: pd.DataFrame,
    candidate: str,
    baseline: str,
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    pivot = frame.pivot_table(
        index=["seed", "species", "donor"], columns="method", values="nb_nll"
    )
    if candidate not in pivot or baseline not in pivot:
        return {"available": False}
    paired = (pivot[baseline] - pivot[candidate]).dropna().rename("delta").reset_index()
    if paired.empty:
        return {"available": False}
    seeds = sorted(paired["seed"].unique().tolist())
    species = sorted(paired["species"].unique().tolist())
    lookup = {
        (int(seed_value), species_value): group["delta"].to_numpy(dtype=np.float64)
        for (seed_value, species_value), group in paired.groupby(["seed", "species"])
    }
    missing = [(s, p) for s in seeds for p in species if (int(s), p) not in lookup]
    if missing:
        raise ValueError(f"Incomplete seed/species donor table for comparison: {missing}")
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    for draw in range(replicates):
        sampled_seed = rng.choice(seeds, size=len(seeds), replace=True)
        seed_means = []
        for current_seed in sampled_seed:
            sampled_species = rng.choice(species, size=len(species), replace=True)
            species_means = []
            for current_species in sampled_species:
                values = lookup[(int(current_seed), str(current_species))]
                species_means.append(float(rng.choice(values, size=len(values), replace=True).mean()))
            seed_means.append(float(np.mean(species_means)))
        draws[draw] = float(np.mean(seed_means))
    species_equal = paired.groupby(["seed", "species"], as_index=False)["delta"].mean()
    estimate = float(species_equal.groupby("seed")["delta"].mean().mean())
    return {
        "available": True,
        "candidate": candidate,
        "baseline": baseline,
        "interpretation": "positive means candidate has lower NB-NLL",
        "baseline_minus_candidate_nb_nll": estimate,
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
        "n_seeds": len(seeds),
        "n_species": len(species),
        "n_donors": int(paired[["species", "donor"]].drop_duplicates().shape[0]),
    }


def _add_exhaustive_wrong_means(metrics: pd.DataFrame) -> pd.DataFrame:
    additions = []
    for methods, output_method in (
        (
            ("dogma_wrong_chimp_mouse", "dogma_wrong_marmoset_mouse"),
            "dogma_exhaustive_wrong_mean",
        ),
        (
            ("cached_pta_wrong_chimp_mouse", "cached_pta_wrong_marmoset_mouse"),
            "cached_pta_exhaustive_wrong_mean",
        ),
    ):
        wrong = metrics[metrics.method.isin(methods)]
        if wrong.empty:
            continue
        additions.append(
            wrong.groupby(["seed", "species", "donor"], as_index=False)
            .agg(nb_nll=("nb_nll", "mean"), cells=("cells", "first"))
            .assign(method=output_method)
        )
    return pd.concat((metrics, *additions), ignore_index=True)


def _sister_pair(tree) -> tuple[str, str]:
    leaves = set(tree.leaves)
    pairs = [
        tuple(sorted(tree.children[node]))
        for node in tree.internal_nodes
        if node != tree.root
        and len(tree.children.get(node, ())) == 2
        and set(tree.children[node]).issubset(leaves)
    ]
    if len(pairs) != 1:
        raise ValueError(f"Expected one sister pair in rooted three-leaf tree, found {pairs}")
    return pairs[0]


def evaluate(
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    dependencies = _import_dependencies(args.pta_root)
    load_fit_state = dependencies[0]
    flat = pd.read_csv(args.flat_baseline_metrics)
    flat = flat[(flat.metric == "nb_nll") & (flat.method == "flat_nb_factor")]
    metric_rows: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    for seed in args.seeds:
        seed_dir = args.pta_run_root / f"seed_{seed}"
        if not seed_dir.exists():
            raise FileNotFoundError(seed_dir)
        true_dir = seed_dir / "true"
        species_names = sorted(
            path.name
            for path in true_dir.iterdir()
            if path.is_dir() and (path / "fit_state.pkl").exists()
        )
        for species_index, held_out in enumerate(species_names):
            print(f"start seed={seed} held_out={held_out}", flush=True)
            true_fit = load_fit_state(true_dir / held_out / "fit_state.pkl")
            true_projection = np.load(true_dir / held_out / "query_projection.npz")
            support = build_fixed_support(
                true_fit,
                held_out,
                true_projection["train_genes"],
                true_projection["evaluation_genes"],
                candidate_k=args.candidate_k,
                svd_components=args.svd_components,
                seed=int(seed + 1009 * species_index),
            )
            donors = _donor_values(true_fit, held_out)
            posterior_seed = int(args.seed + 100_000 * int(seed) + species_index)

            expression = _run_posterior(
                support,
                args,
                topology="expression_only",
                # A score of exactly 0.5 has zero signed-logit contribution.
                # Keeping the record makes the per-edge Beta draw sequence
                # identical to every tree arm.
                evolutionary_distance=np.zeros_like(support.expression_score),
                evolutionary_score=np.full_like(support.expression_score, 0.5),
                posterior_seed=posterior_seed,
                dependencies=dependencies,
            )
            expression_nll = _predict_nll(
                expression.edges,
                support,
                dispersion=true_fit.config.model.nb_dispersion,
            )
            _append_donor_metrics(
                metric_rows,
                values=expression_nll,
                donors=donors,
                seed=seed,
                species=held_out,
                method="dogma_expression_only",
            )

            destination_arrays: dict[str, np.ndarray] = {
                "expression_only": expression.edges.sort_values(["src", "dst"])[
                    ["src", "dst"]
                ].to_numpy(dtype=np.int64)
            }
            sister_pairs: dict[str, tuple[str, str]] = {}
            for topology in TOPOLOGIES:
                topology_dir = seed_dir / topology / held_out
                fit = true_fit if topology == "true" else load_fit_state(topology_dir / "fit_state.pkl")
                projection = (
                    true_projection
                    if topology == "true"
                    else np.load(topology_dir / "query_projection.npz")
                )
                _validate_topology_fit(fit, true_fit, projection, true_projection, held_out)
                sister_pairs[topology] = _sister_pair(fit.tree)
                evolution_distance, evolution_score = _evolutionary_candidate_scores(
                    fit,
                    held_out,
                    support,
                )
                posterior = _run_posterior(
                    support,
                    args,
                    topology=topology,
                    evolutionary_distance=evolution_distance,
                    evolutionary_score=evolution_score,
                    posterior_seed=posterior_seed,
                    dependencies=dependencies,
                )
                destinations = posterior.edges.sort_values(["src", "dst"])[["src", "dst"]].to_numpy(
                    dtype=np.int64
                )
                destination_arrays[topology] = destinations
                if not np.array_equal(destinations, destination_arrays["expression_only"]):
                    raise ValueError("Topology changed the retained candidate support")
                nll = _predict_nll(
                    posterior.edges,
                    support,
                    dispersion=true_fit.config.model.nb_dispersion,
                )
                _append_donor_metrics(
                    metric_rows,
                    values=nll,
                    donors=donors,
                    seed=seed,
                    species=held_out,
                    method=DOGMA_METHODS[topology],
                )
                _append_donor_metrics(
                    metric_rows,
                    values=projection["pta_nb_nll"],
                    donors=donors,
                    seed=seed,
                    species=held_out,
                    method=CACHED_PTA_METHODS[topology],
                )
                evidence_rows.append(
                    {
                        "seed": int(seed),
                        "species": held_out,
                        "topology": topology,
                        "candidate_hash": support.candidate_hash,
                        "candidate_edges": int(np.prod(support.candidate_indices.shape)),
                        "expression_score_mean": float(support.expression_score.mean()),
                        "expression_mutual_fraction": float(support.expression_mutual.mean()),
                        "evolutionary_distance_mean": float(evolution_distance.mean()),
                        "evolutionary_distance_sd": float(evolution_distance.std()),
                        "evolutionary_score_mean": float(evolution_score.mean()),
                        "posterior_conflict_mean": float(posterior.edges.conflict_score.mean()),
                        "posterior_pruned_mass_mean": float(
                            posterior.diagnostics["mean_pruned_mass_before_renormalization"]
                        ),
                    }
                )
                if topology != "true":
                    projection.close()
                    del fit
                    gc.collect()

            selected_groups = set(true_projection["orthogroup_ids"][support.train_genes])
            evaluation_groups = set(true_projection["orthogroup_ids"][support.evaluation_genes])
            expected_pairs = {
                tuple(sorted(pair))
                for pair in (
                    ("Pan_troglodytes", "Callithrix_jacchus"),
                    ("Pan_troglodytes", "Mus_musculus"),
                    ("Callithrix_jacchus", "Mus_musculus"),
                )
            }
            exhaustive_topologies = set(sister_pairs.values()) == expected_pairs
            audit_rows.append(
                {
                    "seed": int(seed),
                    "species": held_out,
                    "candidate_hash": support.candidate_hash,
                    "train_genes": len(support.train_genes),
                    "evaluation_genes": len(support.evaluation_genes),
                    "train_evaluation_overlap": len(selected_groups & evaluation_groups),
                    "candidate_svd_components": support.svd_components,
                    "candidate_k": int(args.candidate_k),
                    "evaluation_genes_used_for_candidate_or_svd": 0,
                    "evaluation_genes_used_for_reliability": 0,
                    "heldout_evaluation_genes_used_for_query_usage_inference": 0,
                    "reference_evaluation_genes_use": "prediction targets only",
                    "reliability_policy": (
                        "fixed core constants: expression 0.74 mutual/0.45 non-mutual; "
                        "evolution neutral Beta(10,10)"
                    ),
                    "common_posterior_seed": posterior_seed,
                    "all_topologies_same_candidate_support": all(
                        np.array_equal(value, destination_arrays["true"])
                        for value in destination_arrays.values()
                    ),
                    "wrong_topologies_exhaustive_for_three_leaves": exhaustive_topologies,
                    "topology_sister_pairs": json.dumps(sister_pairs, sort_keys=True),
                    "topology_specific_input": "species-tree patristic compatibility only",
                }
            )
            true_projection.close()
            del true_fit, support, expression
            gc.collect()
            print(f"completed seed={seed} held_out={held_out}", flush=True)

    metrics = pd.DataFrame(metric_rows)
    flat_selected = flat[flat.seed.isin(args.seeds)].copy()
    flat_selected = flat_selected.rename(columns={"value": "nb_nll"})
    flat_selected["method"] = "cached_flat_nb_factor"
    metrics = pd.concat(
        (
            metrics,
            flat_selected[["seed", "species", "donor", "method", "nb_nll", "cells"]],
        ),
        ignore_index=True,
    )
    metrics = _add_exhaustive_wrong_means(metrics)
    evidence = pd.DataFrame(evidence_rows)
    audits = pd.DataFrame(audit_rows)

    comparisons = {
        "true_vs_exhaustive_wrong": _paired_hierarchical_bootstrap(
            metrics,
            "dogma_true_tree",
            "dogma_exhaustive_wrong_mean",
            replicates=args.bootstrap_replicates,
            seed=args.seed,
        ),
        "true_vs_wrong_chimp_mouse": _paired_hierarchical_bootstrap(
            metrics,
            "dogma_true_tree",
            "dogma_wrong_chimp_mouse",
            replicates=args.bootstrap_replicates,
            seed=args.seed + 1,
        ),
        "true_vs_wrong_marmoset_mouse": _paired_hierarchical_bootstrap(
            metrics,
            "dogma_true_tree",
            "dogma_wrong_marmoset_mouse",
            replicates=args.bootstrap_replicates,
            seed=args.seed + 2,
        ),
        "true_vs_expression_only": _paired_hierarchical_bootstrap(
            metrics,
            "dogma_true_tree",
            "dogma_expression_only",
            replicates=args.bootstrap_replicates,
            seed=args.seed + 3,
        ),
        "true_vs_flat_nb": _paired_hierarchical_bootstrap(
            metrics,
            "dogma_true_tree",
            "cached_flat_nb_factor",
            replicates=args.bootstrap_replicates,
            seed=args.seed + 4,
        ),
        "true_vs_cached_pta": _paired_hierarchical_bootstrap(
            metrics,
            "dogma_true_tree",
            "cached_pta_true",
            replicates=args.bootstrap_replicates,
            seed=args.seed + 5,
        ),
        "cached_pta_true_vs_exhaustive_wrong": _paired_hierarchical_bootstrap(
            metrics,
            "cached_pta_true",
            "cached_pta_exhaustive_wrong_mean",
            replicates=args.bootstrap_replicates,
            seed=args.seed + 6,
        ),
    }
    sensitivity: dict[str, dict[str, Any]] = {}
    sensitivity_scopes = {
        species: metrics[metrics.species == species]
        for species in sorted(metrics.species.unique())
    }
    sensitivity_scopes["primate_only"] = metrics[metrics.species != "Mus_musculus"]
    for scope_index, (scope, scope_metrics) in enumerate(sensitivity_scopes.items()):
        sensitivity[scope] = {
            "true_vs_exhaustive_wrong": _paired_hierarchical_bootstrap(
                scope_metrics,
                "dogma_true_tree",
                "dogma_exhaustive_wrong_mean",
                replicates=args.bootstrap_replicates,
                seed=args.seed + 100 + scope_index * 10,
            ),
            "true_vs_expression_only": _paired_hierarchical_bootstrap(
                scope_metrics,
                "dogma_true_tree",
                "dogma_expression_only",
                replicates=args.bootstrap_replicates,
                seed=args.seed + 101 + scope_index * 10,
            ),
        }
    topology = comparisons["true_vs_exhaustive_wrong"]
    expression = comparisons["true_vs_expression_only"]
    flat_nb = comparisons["true_vs_flat_nb"]
    gates = {
        "leakage_audit_pass": bool(
            (audits.train_evaluation_overlap == 0).all()
            and (audits.evaluation_genes_used_for_candidate_or_svd == 0).all()
            and (audits.evaluation_genes_used_for_reliability == 0).all()
            and (audits.heldout_evaluation_genes_used_for_query_usage_inference == 0).all()
            and audits.reference_evaluation_genes_use.eq("prediction targets only").all()
            and audits.all_topologies_same_candidate_support.all()
            and audits.wrong_topologies_exhaustive_for_three_leaves.all()
        ),
        "true_tree_beats_exhaustive_wrong_ci": bool(
            topology.get("available") and topology.get("ci95_low", -np.inf) > 0
        ),
        "evolution_adds_over_expression_only_ci": bool(
            expression.get("available") and expression.get("ci95_low", -np.inf) > 0
        ),
        "true_tree_dogma_beats_flat_nb_ci": bool(
            flat_nb.get("available") and flat_nb.get("ci95_low", -np.inf) > 0
        ),
    }
    gates["overall_continue_gate"] = bool(all(gates.values()))
    summary = {
        "protocol": {
            "seeds": [int(seed) for seed in args.seeds],
            "candidate_k": int(args.candidate_k),
            "svd_components_requested": int(args.svd_components),
            "posterior_samples": int(args.posterior_samples),
            "posterior_mass_keep": 1.0,
            "evolutionary_patristic_tau": 45.0,
            "candidate_support": "joint reference/query SVD and KNN using training genes only",
            "prediction": "DOGMA-weighted reference count probabilities on held-out genes",
            "topology_intervention": (
                "replace only edge-wise species-tree evolutionary evidence among the true tree "
                "and the two exhaustive wrong rooted trees"
            ),
            "common_random_draws": True,
            "expression_only_common_draw_control": (
                "neutral evolutionary score 0.5 retained solely to preserve identical RNG order"
            ),
            "evaluation_genes_in_reference_prediction_profiles": True,
            "evaluation_genes_in_candidate_svd_or_reliability": False,
            "exploratory_smoke_if_single_seed": len(args.seeds) == 1,
        },
        "comparisons": comparisons,
        "species_sensitivity": sensitivity,
        "gates": gates,
        "audit": {
            "folds": len(audits),
            "all_candidate_hashes_present": bool(audits.candidate_hash.notna().all()),
            "all_topologies_same_candidate_support": bool(
                audits.all_topologies_same_candidate_support.all()
            ),
            "all_train_evaluation_disjoint": bool((audits.train_evaluation_overlap == 0).all()),
        },
    }
    return metrics, evidence, audits, summary


def _format_comparison(values: dict[str, Any]) -> str:
    if not values.get("available"):
        return "NA"
    return (
        f"{values['baseline_minus_candidate_nb_nll']:+.4f} "
        f"[{values['ci95_low']:+.4f}, {values['ci95_high']:+.4f}]"
    )


def write_outputs(
    metrics: pd.DataFrame,
    evidence: pd.DataFrame,
    audits: pd.DataFrame,
    summary: dict[str, Any],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "donor_metrics.csv", index=False)
    evidence.to_csv(output_dir / "evidence_diagnostics.csv", index=False)
    audits.to_csv(output_dir / "leakage_audit.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    comparisons = summary["comparisons"]
    gates = summary["gates"]
    seed_count = len(summary["protocol"]["seeds"])
    scope_sentence = (
        "This one-seed run is a smoke result and cannot establish the final biological claim."
        if summary["protocol"]["exploratory_smoke_if_single_seed"]
        else (
            f"This {seed_count}-seed cached-artifact result supports only the stated topology "
            "component; "
            "the overall application claim still follows the preregistered stop gates."
        )
    )
    lines = [
        "# DOGMA held-out-gene evolutionary transport",
        "",
        "This is an exploratory cached-PTA experiment. Positive deltas below mean the named "
        "candidate has lower donor-level NB-NLL than its baseline. Intervals use a paired "
        "seed/species/donor hierarchical bootstrap.",
        "",
        "## Primary controls",
        "",
        "| Comparison | Baseline minus candidate NB-NLL [95% CI] |",
        "|---|---:|",
        f"| DOGMA true tree vs exhaustive wrong-tree mean | {_format_comparison(comparisons['true_vs_exhaustive_wrong'])} |",
        f"| DOGMA true tree vs wrong chimp-mouse | {_format_comparison(comparisons['true_vs_wrong_chimp_mouse'])} |",
        f"| DOGMA true tree vs wrong marmoset-mouse | {_format_comparison(comparisons['true_vs_wrong_marmoset_mouse'])} |",
        f"| DOGMA true tree vs expression only | {_format_comparison(comparisons['true_vs_expression_only'])} |",
        f"| DOGMA true tree vs flat NB factor | {_format_comparison(comparisons['true_vs_flat_nb'])} |",
        f"| DOGMA true tree vs cached PTA true tree | {_format_comparison(comparisons['true_vs_cached_pta'])} |",
    ]
    sensitivity = summary.get("species_sensitivity", {})
    if sensitivity:
        lines.extend(
            [
                "",
                "## Species sensitivity",
                "",
                "| Scope | True vs wrong-tree mean | True vs expression only |",
                "|---|---:|---:|",
            ]
        )
        for scope, values in sensitivity.items():
            lines.append(
                f"| {scope} | {_format_comparison(values['true_vs_exhaustive_wrong'])} | "
                f"{_format_comparison(values['true_vs_expression_only'])} |"
            )
        lines.extend(
            [
                "",
                "The pooled topology gate does not establish a uniform effect across species; "
                "these rows show whether it is driven by the mouse outgroup.",
            ]
        )
    lines.extend(
        [
        "",
        "## Stop gates",
        "",
        f"- Leakage audit: **{'PASS' if gates['leakage_audit_pass'] else 'FAIL'}**",
        f"- True tree beats the fixed mean of the two exhaustive wrong-tree arms: **{'PASS' if gates['true_tree_beats_exhaustive_wrong_ci'] else 'FAIL'}**",
        f"- Evolutionary evidence adds beyond expression-only DOGMA: **{'PASS' if gates['evolution_adds_over_expression_only_ci'] else 'FAIL'}**",
        f"- True-tree DOGMA beats the cached flat-NB factor: **{'PASS' if gates['true_tree_dogma_beats_flat_nb_ci'] else 'FAIL'}**",
        f"- Overall continue gate: **{'PASS' if gates['overall_continue_gate'] else 'FAIL'}**",
        "",
        "## Leakage and intervention boundary",
        "",
        "Candidate search and joint SVD consume only the cached 70% training orthogroups. "
        "Reliability is not estimated from outcomes: expression uses the frozen core constants "
        "(0.74 mutual, 0.45 non-mutual) and evolutionary evidence uses Beta(10,10). The three "
        "tree arms and the zero-contribution expression control use identical candidate indices, "
        "expression scores, reliability parameters, "
        "posterior seed, and posterior draw count. Only species-tree evolutionary compatibility "
        "is replaced. The 30% evaluation orthogroups enter reference prediction profiles and final "
        "NB-NLL, but not bridge/SVD/candidate search/reliability.",
        "",
        "The DOGMA arms do not consume cached PTA fitted programs; those models appear only as "
        "separate baselines. Tree distance is an input intervention, while held-out-gene NB-NLL "
        "is the validation outcome, so the result does not count divergence itself as validation. "
        + scope_sentence,
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    metrics, evidence, audits, summary = evaluate(args)
    write_outputs(metrics, evidence, audits, summary, args.output_dir)
    print((args.output_dir / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
