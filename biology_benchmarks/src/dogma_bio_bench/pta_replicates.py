from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import anndata as ad
import numpy as np
import pandas as pd


TOPOLOGY_FILES = {
    "true": "graph1_species_tree.nwk",
    "wrong_chimp_mouse": "graph1_wrong_chimp_mouse.nwk",
    "wrong_marmoset_mouse": "graph1_wrong_marmoset_mouse.nwk",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replicated PTA LOSO and donor-clustered aggregation")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--pta-root", type=Path, required=True)
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--output-root", type=Path, required=True)
    run.add_argument("--seeds", type=int, nargs="+", required=True)
    run.add_argument("--topologies", nargs="+", choices=sorted(TOPOLOGY_FILES), default=sorted(TOPOLOGY_FILES))
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--uniform-branch-gene-support", action="store_true")
    run.add_argument("--overwrite", action="store_true")

    aggregate = subparsers.add_parser("aggregate")
    aggregate.add_argument("--pta-root", type=Path, required=True)
    aggregate.add_argument("--config", type=Path, required=True)
    aggregate.add_argument("--run-root", type=Path, required=True)
    aggregate.add_argument("--output-dir", type=Path, required=True)
    aggregate.add_argument("--bootstrap-replicates", type=int, default=10000)
    aggregate.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _import_pta(pta_root: Path):
    source = str((pta_root / "src").resolve())
    if source not in sys.path:
        sys.path.insert(0, source)
    from dogma_pta.config import load_config
    from dogma_pta.loso import run_loso

    return load_config, run_loso


def run_replicates(args: argparse.Namespace) -> None:
    load_config, run_loso = _import_pta(args.pta_root)
    base = load_config(args.config)
    tree_dir = args.pta_root / "configs" / "assets"
    args.output_root.mkdir(parents=True, exist_ok=True)
    timing_rows = []
    for seed in args.seeds:
        for topology in args.topologies:
            output_dir = args.output_root / f"seed_{seed}" / topology
            expected = output_dir / "loso_metrics.csv"
            if expected.exists() and not args.overwrite:
                print(f"skip existing {expected}", flush=True)
                continue
            config = replace(
                base,
                run=replace(base.run, seed=int(seed)),
                tree=replace(base.tree, newick_path=(tree_dir / TOPOLOGY_FILES[topology]).resolve()),
                model=replace(base.model, device=args.device),
                assets=(
                    replace(
                        base.assets,
                        asset_tier="ensembl_compara_uniform_branch_control",
                        gene_tree_priors_path=None,
                    )
                    if args.uniform_branch_gene_support
                    else base.assets
                ),
            )
            config.validate()
            started = time.monotonic()
            run_loso(config, output_dir)
            elapsed = time.monotonic() - started
            timing_rows.append({"seed": seed, "topology": topology, "elapsed_seconds": elapsed})
            print(f"completed seed={seed} topology={topology} in {elapsed:.1f}s", flush=True)
    if timing_rows:
        timing_path = args.output_root / "timings.csv"
        current = pd.read_csv(timing_path) if timing_path.exists() else pd.DataFrame()
        pd.concat([current, pd.DataFrame(timing_rows)], ignore_index=True).to_csv(timing_path, index=False)


def _donors_by_species(config) -> dict[str, np.ndarray]:
    result = {}
    for species, path in config.data.leaves.items():
        adata = ad.read_h5ad(path, backed="r")
        try:
            # AnnData commonly stores observation columns as Categoricals.  Cast
            # before filling so a missing donor does not require mutating the
            # on-disk category vocabulary.
            values = (
                adata.obs[config.data.donor_key]
                .astype(object)
                .fillna("unknown")
                .astype(str)
                .to_numpy()
            )
        finally:
            adata.file.close()
        result[species] = values
    return result


def _hierarchical_bootstrap(
    table: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> dict[str, float | int]:
    rng = np.random.default_rng(seed)
    seeds = sorted(table.seed.unique())
    species = sorted(table.species.unique())
    donor_means = table.groupby(["seed", "species", "donor"], as_index=False).value.mean()
    values_by_pair = {}
    for seed_value in seeds:
        for species_value in species:
            values = donor_means[
                (donor_means.seed == seed_value) & (donor_means.species == species_value)
            ].value.to_numpy(dtype=np.float64)
            if values.size == 0:
                raise ValueError(f"Missing seed/species combination: {seed_value}/{species_value}")
            values_by_pair[(seed_value, species_value)] = values

    # Vectorize over replicates while retaining independent donor resampling for
    # every sampled seed/species occurrence.
    seed_indices = rng.integers(0, len(seeds), size=(replicates, len(seeds)))
    seed_slot_values = np.empty((replicates, len(seeds)), dtype=np.float64)
    for seed_slot in range(len(seeds)):
        species_indices = rng.integers(0, len(species), size=(replicates, len(species)))
        species_slot_values = np.empty((replicates, len(species)), dtype=np.float64)
        chosen_seed = seed_indices[:, seed_slot]
        for species_slot in range(len(species)):
            chosen_species = species_indices[:, species_slot]
            values = np.empty(replicates, dtype=np.float64)
            for seed_index, seed_value in enumerate(seeds):
                for species_index, species_value in enumerate(species):
                    mask = (chosen_seed == seed_index) & (chosen_species == species_index)
                    count = int(mask.sum())
                    if count == 0:
                        continue
                    donor_values = values_by_pair[(seed_value, species_value)]
                    donor_indices = rng.integers(
                        0,
                        len(donor_values),
                        size=(count, len(donor_values)),
                    )
                    values[mask] = donor_values[donor_indices].mean(axis=1)
            species_slot_values[:, species_slot] = values
        seed_slot_values[:, seed_slot] = species_slot_values.mean(axis=1)
    draws = seed_slot_values.mean(axis=1)
    species_means = donor_means.groupby(["seed", "species"], as_index=False).value.mean()
    return {
        "n_seeds": len(seeds),
        "n_species": len(species),
        "n_unique_donors": int(table[["species", "donor"]].drop_duplicates().shape[0]),
        "mean": float(species_means.value.mean()),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
    }


def aggregate(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, object]]:
    load_config, _ = _import_pta(args.pta_root)
    config = load_config(args.config)
    donors = _donors_by_species(config)
    rows = []
    feature_selection_checks: list[bool] = []
    gene_split_checks: list[bool] = []
    seed_dirs = sorted(path for path in args.run_root.glob("seed_*") if path.is_dir())
    for seed_dir in seed_dirs:
        seed = int(seed_dir.name.split("_", 1)[1])
        true_dir = seed_dir / "true"
        if not (true_dir / "loso_metrics.csv").exists():
            continue
        for species, donor_values in donors.items():
            true = np.load(true_dir / species / "query_projection.npz")
            audit_path = true_dir / species / "feature_selection_audit.json"
            if audit_path.exists():
                audit = json.loads(audit_path.read_text(encoding="utf-8"))
                feature_selection_checks.append(
                    bool(audit.get("held_out_excluded_from_feature_selection"))
                    and species not in set(audit.get("feature_selection_species", []))
                )
            else:
                feature_selection_checks.append(False)
            gene_split_checks.append(
                len(np.intersect1d(true["train_genes"], true["evaluation_genes"])) == 0
                and "orthogroup_ids" in true.files
            )
            if len(donor_values) != len(true["pta_nb_nll"]):
                raise ValueError(f"Donor/NLL length mismatch for {species}, seed {seed}")
            practical_delta = true["mnn_nb_nll"] - true["pta_nb_nll"]
            for donor in np.unique(donor_values):
                mask = donor_values == donor
                rows.append(
                    {
                        "metric": "mnn_minus_pta_nb_nll",
                        "topology": "true",
                        "seed": seed,
                        "species": species,
                        "donor": donor,
                        "value": float(practical_delta[mask].mean()),
                        "cells": int(mask.sum()),
                    }
                )
                rows.extend(
                    [
                        {
                            "metric": "pta_nb_nll",
                            "topology": "true",
                            "seed": seed,
                            "species": species,
                            "donor": donor,
                            "value": float(true["pta_nb_nll"][mask].mean()),
                            "cells": int(mask.sum()),
                        },
                        {
                            "metric": "mnn_nb_nll",
                            "topology": "true",
                            "seed": seed,
                            "species": species,
                            "donor": donor,
                            "value": float(true["mnn_nb_nll"][mask].mean()),
                            "cells": int(mask.sum()),
                        },
                    ]
                )
            for topology in ("wrong_chimp_mouse", "wrong_marmoset_mouse"):
                wrong_path = seed_dir / topology / species / "query_projection.npz"
                if not wrong_path.exists():
                    continue
                wrong = np.load(wrong_path)
                tree_delta = wrong["pta_nb_nll"] - true["pta_nb_nll"]
                for donor in np.unique(donor_values):
                    mask = donor_values == donor
                    rows.append(
                        {
                            "metric": "wrong_minus_true_nb_nll",
                            "topology": topology,
                            "seed": seed,
                            "species": species,
                            "donor": donor,
                            "value": float(tree_delta[mask].mean()),
                            "cells": int(mask.sum()),
                        }
                    )
    metrics = pd.DataFrame(rows)
    if metrics.empty:
        raise ValueError(f"No complete seed runs found under {args.run_root}")
    summary: dict[str, object] = {
        "metrics": {},
        "per_species": {},
        "primate_only_sensitivity": {},
        "protocol": {},
    }
    for (metric, topology), frame in metrics.groupby(["metric", "topology"]):
        summary["metrics"][f"{metric}|{topology}"] = _hierarchical_bootstrap(
            frame,
            replicates=args.bootstrap_replicates,
            seed=args.seed,
        )
        summary["per_species"][f"{metric}|{topology}"] = {
            species: _hierarchical_bootstrap(
                species_frame,
                replicates=args.bootstrap_replicates,
                seed=args.seed,
            )
            for species, species_frame in frame.groupby("species")
        }
        primate_frame = frame[frame.species != "Mus_musculus"]
        if not primate_frame.empty:
            summary["primate_only_sensitivity"][f"{metric}|{topology}"] = _hierarchical_bootstrap(
                primate_frame,
                replicates=args.bootstrap_replicates,
                seed=args.seed,
            )
    tree_frame = metrics[metrics.metric == "wrong_minus_true_nb_nll"]
    if not tree_frame.empty:
        # The two rooted alternatives exhaust the incorrect topologies for
        # three leaves, so average them as fixed controls rather than treating
        # topology as another sampled replicate.
        exhaustive_wrong_mean = (
            tree_frame.groupby(["seed", "species", "donor"], as_index=False)
            .agg(value=("value", "mean"), cells=("cells", "first"))
        )
        summary["metrics"]["wrong_minus_true_nb_nll|exhaustive_wrong_mean"] = _hierarchical_bootstrap(
            exhaustive_wrong_mean,
            replicates=args.bootstrap_replicates,
            seed=args.seed,
        )
        summary["per_species"]["wrong_minus_true_nb_nll|exhaustive_wrong_mean"] = {
            species: _hierarchical_bootstrap(
                species_frame,
                replicates=args.bootstrap_replicates,
                seed=args.seed,
            )
            for species, species_frame in exhaustive_wrong_mean.groupby("species")
        }
        summary["primate_only_sensitivity"][
            "wrong_minus_true_nb_nll|exhaustive_wrong_mean"
        ] = _hierarchical_bootstrap(
            exhaustive_wrong_mean[exhaustive_wrong_mean.species != "Mus_musculus"],
            replicates=args.bootstrap_replicates,
            seed=args.seed,
        )
    summary["protocol"] = {
        "seed_replicates": int(metrics.seed.nunique()),
        "species": sorted(metrics.species.unique().tolist()),
        "donor_clustered_bootstrap": True,
        "wrong_topologies_exhaustive_for_three_leaves": (
            set(tree_frame.topology.unique())
            == {"wrong_chimp_mouse", "wrong_marmoset_mouse"}
        ),
        "held_out_species_excluded_from_fit": True,
        "held_out_query_gene_fraction": 0.3,
        "orthogroup_feature_selection_excludes_held_out": bool(feature_selection_checks)
        and all(feature_selection_checks),
        "train_evaluation_genes_disjoint_and_auditable": bool(gene_split_checks)
        and all(gene_split_checks),
        "feature_selection_audits": len(feature_selection_checks),
        "all_tree_donor_seed_means_positive": (
            bool((tree_frame.value > 0).all()) if not tree_frame.empty else None
        ),
        "tree_donor_seed_positive_fraction": (
            float((tree_frame.value > 0).mean()) if not tree_frame.empty else None
        ),
    }
    return metrics, summary


def write_aggregate(metrics: pd.DataFrame, summary: dict[str, object], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "per_donor_seed_metrics.csv", index=False)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        "# Replicated PTA LOSO",
        "",
        "Intervals use a hierarchical seed/species/donor bootstrap.",
        "",
        "| Metric | Mean | 95% CI | Seeds | Species | Donors |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for metric, values in summary["metrics"].items():
        lines.append(
            f"| {metric} | {values['mean']:.4f} | [{values['ci95_low']:.4f}, {values['ci95_high']:.4f}] | "
            f"{values['n_seeds']} | {values['n_species']} | {values['n_unique_donors']} |"
        )
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.command == "run":
        run_replicates(args)
    else:
        metrics, summary = aggregate(args)
        write_aggregate(metrics, summary, args.output_dir)
        print((args.output_dir / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
