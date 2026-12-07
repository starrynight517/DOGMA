from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .expression import bridge_expression_features, load_expression
from .graph import edge_type_names, load_graph


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="External semantic audit of unsupervised cross-species edges")
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--species", nargs=2, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--permutations", type=int, default=5000)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _shared_gene_edge_precision(
    graph,
    obs: pd.DataFrame,
    labels: np.ndarray,
    first_species: str,
    second_species: str,
    data_root: Path,
    *,
    ks: tuple[int, ...],
) -> tuple[dict[int, float], dict[str, int]]:
    first_path = data_root / graph.raw_expression_pkl_by_domain[first_species]["file"]
    second_path = data_root / graph.raw_expression_pkl_by_domain[second_species]["file"]
    first_features, second_features, diagnostics = bridge_expression_features(
        load_expression(first_path),
        load_expression(second_path),
    )
    first_labels = labels[obs.species.astype(str).eq(first_species).to_numpy()]
    second_labels = labels[obs.species.astype(str).eq(second_species).to_numpy()]
    max_k = max(ks)
    first_to_second = NearestNeighbors(n_neighbors=max_k, metric="cosine").fit(second_features)
    second_neighbors = first_to_second.kneighbors(first_features, return_distance=False)
    second_to_first = NearestNeighbors(n_neighbors=max_k, metric="cosine").fit(first_features)
    first_neighbors = second_to_first.kneighbors(second_features, return_distance=False)
    precision = {}
    for k in ks:
        exact = np.concatenate(
            [
                (first_labels[:, None] == second_labels[second_neighbors[:, :k]]).reshape(-1),
                (second_labels[:, None] == first_labels[first_neighbors[:, :k]]).reshape(-1),
            ]
        )
        precision[k] = float(exact.mean())
    return precision, {**diagnostics, "max_k": max_k}


def _crossed_donor_bootstrap(
    blocks: pd.DataFrame,
    first_donors: list[str],
    second_donors: list[str],
    *,
    replicates: int,
    rng: np.random.Generator,
) -> np.ndarray:
    matches = blocks.pivot(index="first_donor", columns="second_donor", values="matches").loc[
        first_donors, second_donors
    ].to_numpy(dtype=np.float64)
    edges = blocks.pivot(index="first_donor", columns="second_donor", values="edges").loc[
        first_donors, second_donors
    ].to_numpy(dtype=np.float64)
    first_draw = rng.integers(0, len(first_donors), size=(replicates, len(first_donors)))
    second_draw = rng.integers(0, len(second_donors), size=(replicates, len(second_donors)))
    first_weights = np.stack(
        [(first_draw == index).sum(axis=1) for index in range(len(first_donors))], axis=1
    )
    second_weights = np.stack(
        [(second_draw == index).sum(axis=1) for index in range(len(second_donors))], axis=1
    )
    sampled_matches = np.einsum("ri,ij,rj->r", first_weights, matches, second_weights)
    sampled_edges = np.einsum("ri,ij,rj->r", first_weights, edges, second_weights)
    return np.divide(
        sampled_matches,
        sampled_edges,
        out=np.full(replicates, np.nan, dtype=np.float64),
        where=sampled_edges > 0,
    )


def evaluate(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, object]]:
    graph = load_graph(str(args.graph))
    obs = graph.obs.sort_values("graph_index").reset_index(drop=True)
    edge_index = graph.edge_index.detach().cpu().numpy()
    edge_names = edge_type_names(graph)
    mask = edge_names == "cross_species_expression"
    edges = edge_index[:, mask].T
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)
    first_species, second_species = args.species
    species = obs.species.astype(str).to_numpy()
    pair_mask = (
        ((species[edges[:, 0]] == first_species) & (species[edges[:, 1]] == second_species))
        | ((species[edges[:, 0]] == second_species) & (species[edges[:, 1]] == first_species))
    )
    edges = edges[pair_mask]
    swap = species[edges[:, 0]] == second_species
    edges[swap] = edges[swap][:, ::-1]
    if edges.size == 0:
        raise ValueError(f"No cross edges for {first_species}/{second_species}")

    labels = obs.cell_type_ontology_term_id.astype(str).to_numpy(dtype=object)
    donors = obs.donor_id.astype(object).fillna("unknown").astype(str).to_numpy()
    exact = labels[edges[:, 0]] == labels[edges[:, 1]]
    blocks = pd.DataFrame(
        {
            "first_donor": donors[edges[:, 0]],
            "second_donor": donors[edges[:, 1]],
            "exact": exact.astype(np.int64),
        }
    ).groupby(["first_donor", "second_donor"], as_index=False).agg(
        matches=("exact", "sum"),
        edges=("exact", "size"),
    )
    first_donors = sorted(obs.loc[obs.species.astype(str) == first_species, "donor_id"].astype(str).unique())
    second_donors = sorted(obs.loc[obs.species.astype(str) == second_species, "donor_id"].astype(str).unique())
    complete = pd.MultiIndex.from_product(
        [first_donors, second_donors], names=["first_donor", "second_donor"]
    ).to_frame(index=False)
    blocks = complete.merge(blocks, how="left").fillna({"matches": 0, "edges": 0})

    rng = np.random.default_rng(args.seed)
    bootstrap = _crossed_donor_bootstrap(
        blocks,
        first_donors,
        second_donors,
        replicates=args.bootstrap_replicates,
        rng=rng,
    )
    observed = float(exact.mean())
    shared_gene_precision, shared_gene_diagnostics = _shared_gene_edge_precision(
        graph,
        obs,
        labels,
        first_species,
        second_species,
        args.data_root,
        ks=(10, 20),
    )
    null = np.empty(args.permutations, dtype=np.float64)
    groups = [
        indices.to_numpy(dtype=np.int64)
        for _, indices in obs.groupby([obs.species.astype(str), obs.donor_id.astype(str)]).groups.items()
    ]
    for replicate in range(args.permutations):
        permuted = labels.copy()
        for indices in groups:
            permuted[indices] = rng.permutation(permuted[indices])
        null[replicate] = np.mean(permuted[edges[:, 0]] == permuted[edges[:, 1]])

    summary = {
        "protocol": {
            "edge_type": "cross_species_expression",
            "edge_builder_uses_cell_type_labels": False,
            "null": "cell-type labels permuted within species and donor",
            "confidence_interval": "crossed bootstrap of donors from both species",
        },
        "species_pair": [first_species, second_species],
        "undirected_edges": int(len(edges)),
        "first_species_donors": len(first_donors),
        "second_species_donors": len(second_donors),
        "exact_ontology_term_precision": observed,
        "ci95_low": float(np.nanquantile(bootstrap, 0.025)),
        "ci95_high": float(np.nanquantile(bootstrap, 0.975)),
        "permutation_null_mean": float(null.mean()),
        "permutation_null_ci95": [float(np.quantile(null, 0.025)), float(np.quantile(null, 0.975))],
        "fold_enrichment_over_null": observed / float(null.mean()),
        "permutation_p_greater_equal": float((1 + np.sum(null >= observed)) / (args.permutations + 1)),
        "shared_gene_knn_edge_precision": {
            "k10_matched_endpoint_budget": shared_gene_precision[10],
            "k20_classifier_setting": shared_gene_precision[20],
            "diagnostics": shared_gene_diagnostics,
        },
    }
    return blocks, summary


def write_outputs(blocks: pd.DataFrame, summary: dict[str, object], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    blocks.to_csv(output_dir / "donor_pair_blocks.csv", index=False)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "REPORT.md").write_text(
        "# External cross-edge semantic audit\n\n"
        f"- Undirected cross edges: {summary['undirected_edges']}\n"
        f"- Exact ontology-term precision: {summary['exact_ontology_term_precision']:.4f} "
        f"[{summary['ci95_low']:.4f}, {summary['ci95_high']:.4f}]\n"
        f"- Donor-stratified permutation null: {summary['permutation_null_mean']:.4f}\n"
        f"- Fold enrichment: {summary['fold_enrichment_over_null']:.2f}\n"
        f"- Shared-gene kNN edge precision (k=10, matched endpoint budget): "
        f"{summary['shared_gene_knn_edge_precision']['k10_matched_endpoint_budget']:.4f}\n"
        f"- Permutation p-value: {summary['permutation_p_greater_equal']:.6g}\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    blocks, summary = evaluate(args)
    write_outputs(blocks, summary, args.output_dir)
    print((args.output_dir / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
