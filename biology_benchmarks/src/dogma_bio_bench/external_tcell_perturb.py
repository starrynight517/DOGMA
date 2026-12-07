from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import gzip
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from .protein_transfer import _finite_spearman, _safe_nanmean
from .statistics import bootstrap_mean_ci


CONTROL_TARGET = "Non-Targeting"
BIOLOGICAL_ADT_EXCLUDED_PREFIXES = ("Isotype_", "Resting_", "Stimulated_")
TECHNICAL_RNA_PREFIXES = (
    "MT-",
    "RPL",
    "RPS",
    "TRAV",
    "TRAJ",
    "TRBV",
    "TRBJ",
    "TRGV",
    "TRGJ",
    "TRDV",
    "TRDJ",
)


@dataclass
class EffectCache:
    samples: pd.DataFrame
    rna_effects: np.ndarray
    gene_mean_log_cpm: np.ndarray
    protein_effects: np.ndarray
    protein_effects_clr: np.ndarray
    gene_ids: np.ndarray
    gene_symbols: np.ndarray
    protein_names: np.ndarray
    guide_effects: pd.DataFrame
    causal_consensus: pd.DataFrame
    build_summary: dict[str, object]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate donor-and-target-held-out RNA prioritization of surface "
            "protein effects in GSE278572 Perturb-CITE-seq"
        )
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--protein-gene-map", type=Path, required=True)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--n-variable-genes", type=int, default=2000)
    parser.add_argument("--n-components", type=int, default=15)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--pls-components", type=int, default=4)
    parser.add_argument("--knn-neighbors", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--bootstrap-replicates", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _input_paths(data_dir: Path) -> dict[str, Path]:
    probe = data_dir / "metadata_probe"
    return {
        "matrix": data_dir / "GSE278572_matrix.mtx.gz",
        "features": probe / "GSE278572_features.tsv.gz",
        "barcodes": probe / "GSE278572_barcodes.tsv.gz",
        "guide_calls": probe / "GSE278572_protospacer_calls_per_cell.csv.gz",
        "metadata": probe / "data_tables" / "S14_metadata_Treg_Teff_perturbseq.xlsx",
    }


def _read_features(path: Path) -> pd.DataFrame:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle, delimiter="\t"))
    frame = pd.DataFrame(rows, columns=["feature_id", "feature_name", "feature_type"])
    if frame.feature_id.duplicated().any():
        raise ValueError("GSE278572 feature IDs are not unique")
    return frame


def _read_barcodes(path: Path) -> np.ndarray:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        barcodes = np.asarray([line.strip() for line in handle if line.strip()], dtype=object)
    if len(np.unique(barcodes)) != len(barcodes):
        raise ValueError("GSE278572 matrix barcodes are not unique")
    return barcodes


def _load_metadata(path: Path) -> pd.DataFrame:
    columns = [
        "cell",
        "sgrna",
        "sg_target",
        "donor",
        "hash.ID",
        "HTO_classification.global",
        "has_sgrna",
        "nCount_RNA",
        "nFeature_RNA",
        "nCount_ADT",
        "nFeature_ADT",
    ]
    metadata = pd.read_excel(path, usecols=columns, engine="openpyxl")
    metadata = metadata.rename(
        columns={"cell": "cell_id", "sg_target": "target", "hash.ID": "state"}
    )
    for column in ("cell_id", "sgrna", "target", "donor", "state"):
        metadata[column] = metadata[column].astype(str)
    if metadata.cell_id.duplicated().any():
        raise ValueError("Final GSE278572 metadata contains duplicate cell IDs")
    if set(metadata.donor) != {"A", "B"}:
        raise ValueError(f"Unexpected donors: {sorted(metadata.donor.unique())}")
    if metadata.state.nunique() != 4:
        raise ValueError(f"Expected four HTO states, found {metadata.state.unique().tolist()}")
    if not metadata["HTO_classification.global"].astype(str).eq("Singlet").all():
        raise ValueError("Final metadata unexpectedly contains non-singlet HTO calls")
    if not pd.to_numeric(metadata.has_sgrna, errors="raise").eq(1).all():
        raise ValueError("Final metadata unexpectedly contains cells without an sgRNA")
    return metadata.reset_index(drop=True)


def _factorized_groups(
    frame: pd.DataFrame,
    columns: list[str],
) -> tuple[np.ndarray, pd.DataFrame]:
    labels = frame[columns].astype(str).agg("\t".join, axis=1)
    codes, unique = pd.factorize(labels, sort=True)
    records: list[dict[str, object]] = []
    for group_index, label in enumerate(unique):
        values = str(label).split("\t")
        record: dict[str, object] = {
            name: value for name, value in zip(columns, values, strict=True)
        }
        record["group_index"] = group_index
        record["n_cells"] = int(np.sum(codes == group_index))
        records.append(record)
    return np.asarray(codes, dtype=np.int64), pd.DataFrame(records)


def _group_indicator(codes: np.ndarray, n_groups: int) -> sparse.csr_matrix:
    return sparse.csr_matrix(
        (
            np.ones(len(codes), dtype=np.float32),
            (codes, np.arange(len(codes), dtype=np.int64)),
        ),
        shape=(n_groups, len(codes)),
    )


def _effect_matrices(
    groups: pd.DataFrame,
    rna_group_log_cpm: np.ndarray,
    protein_group_means: np.ndarray,
    protein_group_means_clr: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    lookup = {
        (str(row.donor), str(row.state), str(row.target)): int(row.group_index)
        for row in groups.itertuples(index=False)
    }
    sample_rows: list[dict[str, object]] = []
    rna_effects: list[np.ndarray] = []
    protein_effects: list[np.ndarray] = []
    protein_effects_clr: list[np.ndarray] = []
    for row in groups.itertuples(index=False):
        if str(row.target) == CONTROL_TARGET:
            continue
        control_index = lookup[(str(row.donor), str(row.state), CONTROL_TARGET)]
        sample_rows.append(
            {
                "sample_index": len(sample_rows),
                "donor": str(row.donor),
                "state": str(row.state),
                "target": str(row.target),
                "n_target_cells": int(row.n_cells),
                "n_control_cells": int(
                    groups.loc[groups.group_index == control_index, "n_cells"].iloc[0]
                ),
            }
        )
        rna_effects.append(
            rna_group_log_cpm[int(row.group_index)] - rna_group_log_cpm[control_index]
        )
        protein_effects.append(
            protein_group_means[int(row.group_index)] - protein_group_means[control_index]
        )
        protein_effects_clr.append(
            protein_group_means_clr[int(row.group_index)]
            - protein_group_means_clr[control_index]
        )
    return (
        pd.DataFrame(sample_rows),
        np.asarray(rna_effects, dtype=np.float32),
        np.asarray(protein_effects, dtype=np.float32),
        np.asarray(protein_effects_clr, dtype=np.float32),
    )


def _guide_effect_table(
    metadata: pd.DataFrame,
    protein_log_counts: np.ndarray,
    protein_names: np.ndarray,
    target_group_codes: np.ndarray,
    target_groups: pd.DataFrame,
    target_group_protein_means: np.ndarray,
) -> pd.DataFrame:
    guide_codes, guide_groups = _factorized_groups(
        metadata, ["donor", "state", "sgrna"]
    )
    indicator = _group_indicator(guide_codes, len(guide_groups))
    guide_sums = np.asarray(indicator @ protein_log_counts, dtype=np.float64)
    guide_sizes = guide_groups.n_cells.to_numpy(dtype=np.float64)
    guide_means = guide_sums / guide_sizes[:, None]

    sgrna_target = metadata[["sgrna", "target"]].drop_duplicates()
    if sgrna_target.sgrna.duplicated().any():
        raise ValueError("An sgRNA maps to more than one target")
    target_by_sgrna = dict(
        sgrna_target[["sgrna", "target"]].itertuples(index=False, name=None)
    )
    target_lookup = {
        (str(row.donor), str(row.state), str(row.target)): int(row.group_index)
        for row in target_groups.itertuples(index=False)
    }
    target_sizes = target_groups.set_index("group_index").n_cells.to_dict()

    rows: list[dict[str, object]] = []
    for row in guide_groups.itertuples(index=False):
        group_index = int(row.group_index)
        target = str(target_by_sgrna[str(row.sgrna)])
        nt_index = target_lookup[(str(row.donor), str(row.state), CONTROL_TARGET)]
        if target == CONTROL_TARGET:
            nt_total = target_group_protein_means[nt_index] * float(target_sizes[nt_index])
            remaining = float(target_sizes[nt_index]) - float(row.n_cells)
            if remaining <= 0:
                raise ValueError("Cannot form leave-one-NT-guide-out control")
            control_mean = (nt_total - guide_sums[group_index]) / remaining
        else:
            control_mean = target_group_protein_means[nt_index]
        effect = guide_means[group_index] - control_mean
        for protein, value in zip(protein_names, effect, strict=True):
            rows.append(
                {
                    "donor": str(row.donor),
                    "state": str(row.state),
                    "target": target,
                    "sgrna": str(row.sgrna),
                    "protein": str(protein),
                    "n_guide_cells": int(row.n_cells),
                    "log1p_count_effect": float(value),
                }
            )
    return pd.DataFrame(rows)


def _causal_consensus(
    samples: pd.DataFrame,
    protein_effects: np.ndarray,
    protein_effects_clr: np.ndarray,
    protein_names: np.ndarray,
    guide_effects: pd.DataFrame,
) -> pd.DataFrame:
    effect_rows: list[dict[str, object]] = []
    for sample_index, row in samples.iterrows():
        for protein_index, protein in enumerate(protein_names):
            effect_rows.append(
                {
                    "donor": str(row.donor),
                    "state": str(row.state),
                    "target": str(row.target),
                    "protein": str(protein),
                    "effect": float(protein_effects[sample_index, protein_index]),
                    "clr_effect": float(protein_effects_clr[sample_index, protein_index]),
                }
            )
    effects = pd.DataFrame(effect_rows)
    null_threshold = (
        guide_effects[guide_effects.target == CONTROL_TARGET]
        .groupby(["state", "protein"])
        .log1p_count_effect
        .apply(lambda values: float(np.quantile(np.abs(values), 0.95)))
        .to_dict()
    )
    target_guides = guide_effects[guide_effects.target != CONTROL_TARGET]
    guide_lookup = {
        tuple(str(value) for value in key): frame
        for key, frame in target_guides.groupby(
            ["target", "state", "protein"], sort=False
        )
    }
    nt_lookup = {
        tuple(str(value) for value in key): frame
        for key, frame in guide_effects[
            guide_effects.target == CONTROL_TARGET
        ].groupby(["state", "protein"], sort=False)
    }
    null_mean_cache: dict[tuple[str, str, tuple[tuple[str, int], ...]], np.ndarray] = {}

    def guide_empirical_p_value(
        target: str,
        state: str,
        protein: str,
        target_frame: pd.DataFrame,
    ) -> float:
        donor_counts = tuple(
            (str(donor), int(len(frame)))
            for donor, frame in target_frame.groupby("donor", sort=True)
        )
        cache_key = (state, protein, donor_counts)
        if cache_key not in null_mean_cache:
            nt_frame = nt_lookup[(state, protein)]
            donor_null_means: list[np.ndarray] = []
            for donor, count in donor_counts:
                values = nt_frame.loc[
                    nt_frame.donor.astype(str) == donor, "log1p_count_effect"
                ].to_numpy(dtype=float)
                if len(values) < count:
                    return float("nan")
                donor_null_means.append(
                    np.asarray(
                        [np.mean(group) for group in combinations(values, count)],
                        dtype=np.float64,
                    )
                )
            null_sums = donor_null_means[0]
            for donor_means in donor_null_means[1:]:
                null_sums = (
                    null_sums[:, None] + donor_means[None, :]
                ).reshape(-1)
            null_mean_cache[cache_key] = null_sums / len(donor_null_means)
        null_means = null_mean_cache[cache_key]
        observed = abs(target_frame.log1p_count_effect.to_numpy(dtype=float).mean())
        return float(
            (1 + np.sum(np.abs(null_means) >= observed)) / (1 + len(null_means))
        )

    records: list[dict[str, object]] = []
    for (target, state, protein), frame in effects.groupby(
        ["target", "state", "protein"], sort=True
    ):
        values = frame.effect.to_numpy(dtype=float)
        clr_values = frame.clr_effect.to_numpy(dtype=float)
        mean_effect = float(values.mean())
        target_guide_frame = guide_lookup[(str(target), str(state), str(protein))]
        guide_values = target_guide_frame.log1p_count_effect.to_numpy(dtype=float)
        donor_direction = float(np.mean(np.sign(values) == np.sign(mean_effect)))
        guide_direction = float(
            np.mean(np.sign(guide_values) == np.sign(mean_effect))
        )
        threshold = float(null_threshold[(str(state), str(protein))])
        raw_clr_agreement = bool(
            np.sign(mean_effect) == np.sign(float(clr_values.mean()))
        )
        nominally_validated = bool(
            len(values) == 2
            and len(guide_values) >= 4
            and donor_direction == 1.0
            and guide_direction >= 0.75
            and abs(mean_effect) >= threshold
        )
        records.append(
            {
                "target": str(target),
                "state": str(state),
                "protein": str(protein),
                "mean_effect": mean_effect,
                "mean_clr_effect": float(clr_values.mean()),
                "min_donor_effect": float(values.min()),
                "max_donor_effect": float(values.max()),
                "n_donors": int(len(values)),
                "donor_direction_fraction": donor_direction,
                "guide_direction_fraction": guide_direction,
                "n_donor_guide_effects": int(len(guide_values)),
                "nt_guide_abs_effect_q95": threshold,
                "raw_clr_direction_agreement": raw_clr_agreement,
                "guide_empirical_p_value": guide_empirical_p_value(
                    str(target), str(state), str(protein), target_guide_frame
                ),
                "nominally_validated_causal_effect": nominally_validated,
            }
        )
    consensus = pd.DataFrame(records)

    def bh_adjust(values: pd.Series) -> np.ndarray:
        p_values = values.to_numpy(dtype=np.float64)
        order = np.argsort(p_values, kind="stable")
        ranked = p_values[order] * len(p_values) / np.arange(1, len(p_values) + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        adjusted = np.empty_like(ranked)
        adjusted[order] = np.minimum(ranked, 1.0)
        return adjusted

    consensus["guide_empirical_fdr"] = consensus.groupby(
        ["state", "protein"], sort=False
    ).guide_empirical_p_value.transform(bh_adjust)
    consensus["validated_causal_effect"] = (
        consensus.nominally_validated_causal_effect
        & (consensus.guide_empirical_fdr <= 0.05)
    )
    consensus["validated_causal_effect_clr_robust"] = (
        consensus.validated_causal_effect
        & consensus.raw_clr_direction_agreement
    )
    consensus["strict_replicated_effect_sensitivity"] = (
        consensus.validated_causal_effect_clr_robust
        & (consensus.guide_direction_fraction == 1.0)
        & (
            np.minimum(
                np.abs(consensus.min_donor_effect),
                np.abs(consensus.max_donor_effect),
            )
            >= consensus.nt_guide_abs_effect_q95
        )
    )
    consensus["strict_large_effect_sensitivity"] = (
        consensus.strict_replicated_effect_sensitivity
        & (np.abs(consensus.mean_effect) >= 0.2)
    )
    return consensus.sort_values(
        "mean_effect", key=lambda values: np.abs(values), ascending=False
    )


def build_effect_cache(data_dir: Path, cache_dir: Path) -> EffectCache:
    paths = _input_paths(data_dir)
    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(path)
    started = time.time()
    metadata = _load_metadata(paths["metadata"])
    guide_call_cells = pd.read_csv(
        paths["guide_calls"], usecols=["cell_barcode"]
    ).cell_barcode.astype(str)
    missing_guide_calls = set(metadata.cell_id) - set(guide_call_cells)
    if missing_guide_calls:
        raise ValueError(
            f"Final metadata has {len(missing_guide_calls)} cells without guide calls"
        )
    features = _read_features(paths["features"])
    barcodes = _read_barcodes(paths["barcodes"])
    barcode_index = pd.Index(barcodes.astype(str))
    selected_columns = barcode_index.get_indexer(metadata.cell_id)
    if np.any(selected_columns < 0):
        missing = metadata.loc[selected_columns < 0, "cell_id"].head().tolist()
        raise ValueError(f"Final metadata barcodes missing from matrix: {missing}")

    print(f"reading MatrixMarket file: {paths['matrix']}", flush=True)
    matrix = mmread(str(paths["matrix"]))
    if not sparse.issparse(matrix):
        raise TypeError("Expected sparse MatrixMarket input")
    matrix = matrix.tocoo(copy=False)
    if matrix.shape != (len(features), len(barcodes)):
        raise ValueError(
            f"Matrix shape {matrix.shape} does not match "
            f"features/barcodes {(len(features), len(barcodes))}"
        )
    print(f"loaded matrix shape={matrix.shape} nnz={matrix.nnz:,}", flush=True)

    selected_map = np.full(len(barcodes), -1, dtype=np.int64)
    selected_map[selected_columns] = np.arange(len(metadata), dtype=np.int64)
    selected_entries = selected_map[matrix.col] >= 0
    feature_types = features.feature_type.to_numpy(dtype=object)
    gene_rows = np.flatnonzero(feature_types == "Gene Expression")
    antibody_rows = np.flatnonzero(feature_types == "Antibody Capture")
    gene_map = np.full(len(features), -1, dtype=np.int64)
    antibody_map = np.full(len(features), -1, dtype=np.int64)
    gene_map[gene_rows] = np.arange(len(gene_rows), dtype=np.int64)
    antibody_map[antibody_rows] = np.arange(len(antibody_rows), dtype=np.int64)

    rows = matrix.row[selected_entries]
    columns = selected_map[matrix.col[selected_entries]]
    values = matrix.data[selected_entries].astype(np.float32, copy=False)
    gene_entries = gene_map[rows] >= 0
    rna_counts = sparse.coo_matrix(
        (
            values[gene_entries],
            (columns[gene_entries], gene_map[rows[gene_entries]]),
        ),
        shape=(len(metadata), len(gene_rows)),
    ).tocsr()
    antibody_entries = antibody_map[rows] >= 0
    antibody_counts = sparse.coo_matrix(
        (
            values[antibody_entries],
            (columns[antibody_entries], antibody_map[rows[antibody_entries]]),
        ),
        shape=(len(metadata), len(antibody_rows)),
    ).toarray()
    del matrix, rows, columns, values, selected_entries, gene_entries, antibody_entries

    antibody_names = features.iloc[antibody_rows].feature_name.to_numpy(dtype=object)
    biological_mask = np.asarray(
        [
            not str(name).startswith(BIOLOGICAL_ADT_EXCLUDED_PREFIXES)
            for name in antibody_names
        ],
        dtype=bool,
    )
    protein_names = antibody_names[biological_mask]
    if len(protein_names) != 130:
        raise ValueError(f"Expected 130 biological ADTs, found {len(protein_names)}")
    protein_log_counts = np.log1p(
        antibody_counts[:, biological_mask].astype(np.float64, copy=False)
    )
    protein_clr_counts = protein_log_counts - protein_log_counts.mean(
        axis=1, keepdims=True
    )

    target_codes, target_groups = _factorized_groups(
        metadata, ["donor", "state", "target"]
    )
    if len(target_groups) != 232 or int(target_groups.n_cells.min()) < 1:
        raise ValueError(
            f"Expected 232 nonempty donor-state-target groups, found {len(target_groups)}"
        )
    indicator = _group_indicator(target_codes, len(target_groups))
    rna_group_counts = (indicator @ rna_counts).toarray().astype(np.float64)
    rna_totals = rna_group_counts.sum(axis=1)
    rna_group_log_cpm = np.log1p(
        rna_group_counts * (1.0e6 / np.maximum(rna_totals, 1.0))[:, None]
    )
    gene_mean_log_cpm = rna_group_log_cpm.mean(axis=0).astype(np.float32)
    group_sizes = target_groups.n_cells.to_numpy(dtype=np.float64)
    protein_group_means = np.asarray(
        indicator @ protein_log_counts, dtype=np.float64
    ) / group_sizes[:, None]
    protein_group_means_clr = np.asarray(
        indicator @ protein_clr_counts, dtype=np.float64
    ) / group_sizes[:, None]
    samples, rna_effects, protein_effects, protein_effects_clr = _effect_matrices(
        target_groups,
        rna_group_log_cpm,
        protein_group_means,
        protein_group_means_clr,
    )
    guide_effects = _guide_effect_table(
        metadata,
        protein_log_counts,
        protein_names,
        target_codes,
        target_groups,
        protein_group_means,
    )
    consensus = _causal_consensus(
        samples,
        protein_effects,
        protein_effects_clr,
        protein_names,
        guide_effects,
    )

    gene_features = features.iloc[gene_rows]
    gene_ids = gene_features.feature_id.to_numpy(dtype=object)
    gene_symbols = gene_features.feature_name.to_numpy(dtype=object)
    build_summary: dict[str, object] = {
        "dataset": "GSE278572",
        "n_raw_barcodes": int(len(barcodes)),
        "n_qc_cells": int(len(metadata)),
        "n_genes": int(len(gene_rows)),
        "n_antibody_features": int(len(antibody_rows)),
        "n_biological_adts": int(len(protein_names)),
        "n_effect_samples": int(len(samples)),
        "n_target_genes": int(samples.target.nunique()),
        "n_donors": int(samples.donor.nunique()),
        "n_states": int(samples.state.nunique()),
        "n_guide_effect_rows": int(len(guide_effects)),
        "n_nominally_validated_causal_effects": int(
            consensus.nominally_validated_causal_effect.sum()
        ),
        "n_validated_causal_effects": int(consensus.validated_causal_effect.sum()),
        "n_validated_causal_effects_clr_robust": int(
            consensus.validated_causal_effect_clr_robust.sum()
        ),
        "n_strict_replicated_effects_sensitivity": int(
            consensus.strict_replicated_effect_sensitivity.sum()
        ),
        "n_strict_large_effects_sensitivity": int(
            consensus.strict_large_effect_sensitivity.sum()
        ),
        "raw_clr_consensus_spearman": _finite_spearman(
            consensus.mean_effect.to_numpy(), consensus.mean_clr_effect.to_numpy()
        ),
        "validated_raw_clr_direction_agreement": float(
            consensus.loc[
                consensus.validated_causal_effect, "raw_clr_direction_agreement"
            ].mean()
        ),
        "qc_rna_nnz": int(rna_counts.nnz),
        "runtime_seconds": float(time.time() - started),
        "endpoint": "mean cell-level log1p raw biological ADT count versus matched NT",
    }

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_dir / "pseudobulk_effects.npz",
        rna_effects=rna_effects,
        gene_mean_log_cpm=gene_mean_log_cpm,
        protein_effects=protein_effects,
        protein_effects_clr=protein_effects_clr,
        gene_ids=gene_ids,
        gene_symbols=gene_symbols,
        protein_names=protein_names,
    )
    samples.to_csv(cache_dir / "effect_samples.csv", index=False)
    guide_effects.to_csv(cache_dir / "guide_effects.csv", index=False)
    consensus.to_csv(cache_dir / "causal_consensus.csv", index=False)
    (cache_dir / "build_summary.json").write_text(
        json.dumps(build_summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return EffectCache(
        samples=samples,
        rna_effects=rna_effects,
        gene_mean_log_cpm=gene_mean_log_cpm,
        protein_effects=protein_effects,
        protein_effects_clr=protein_effects_clr,
        gene_ids=gene_ids,
        gene_symbols=gene_symbols,
        protein_names=protein_names,
        guide_effects=guide_effects,
        causal_consensus=consensus,
        build_summary=build_summary,
    )


def load_effect_cache(cache_dir: Path) -> EffectCache:
    required = [
        cache_dir / "pseudobulk_effects.npz",
        cache_dir / "effect_samples.csv",
        cache_dir / "guide_effects.csv",
        cache_dir / "causal_consensus.csv",
        cache_dir / "build_summary.json",
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)
    arrays = np.load(required[0], allow_pickle=True)
    return EffectCache(
        samples=pd.read_csv(required[1]),
        rna_effects=arrays["rna_effects"],
        gene_mean_log_cpm=arrays["gene_mean_log_cpm"],
        protein_effects=arrays["protein_effects"],
        protein_effects_clr=arrays["protein_effects_clr"],
        gene_ids=arrays["gene_ids"],
        gene_symbols=arrays["gene_symbols"],
        protein_names=arrays["protein_names"],
        guide_effects=pd.read_csv(required[2]),
        causal_consensus=pd.read_csv(required[3]),
        build_summary=json.loads(required[4].read_text(encoding="utf-8")),
    )


def _strict_fold_masks(
    samples: pd.DataFrame,
    donor: str,
    target: str,
) -> tuple[np.ndarray, np.ndarray]:
    donors = samples.donor.astype(str).to_numpy()
    targets = samples.target.astype(str).to_numpy()
    query = (donors == donor) & (targets == target)
    train = (donors != donor) & (targets != target)
    if int(query.sum()) != samples.state.nunique():
        raise ValueError(f"Fold {donor}/{target} does not contain all states")
    if np.any(train & query):
        raise AssertionError("Train/query overlap")
    return train, query


def _program_candidate_features(
    gene_symbols: np.ndarray,
    targets: set[str],
    *,
    cognate_genes: set[str] | None = None,
    mean_log_cpm: np.ndarray | None = None,
) -> np.ndarray:
    names = np.asarray([str(value).upper() for value in gene_symbols], dtype=str)
    upper_targets = {target.upper() for target in targets}
    excluded_names = upper_targets | {
        gene.upper() for gene in (cognate_genes or set())
    }
    excluded = np.asarray([name in excluded_names for name in names])
    for prefix in TECHNICAL_RNA_PREFIXES:
        excluded |= np.char.startswith(names, prefix)
    if mean_log_cpm is not None:
        mean_log_cpm = np.asarray(mean_log_cpm, dtype=np.float64)
        if mean_log_cpm.shape != names.shape:
            raise ValueError("mean_log_cpm does not align with gene symbols")
        excluded |= ~np.isfinite(mean_log_cpm) | (mean_log_cpm < np.log1p(1.0))
    return np.flatnonzero(~excluded)


def _cognate_indices(
    gene_symbols: np.ndarray,
    protein_names: np.ndarray,
    mapping_path: Path,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    mapping = pd.read_csv(mapping_path, sep="\t", dtype=str)
    if set(mapping.columns) != {"protein", "gene"}:
        raise ValueError("Protein-gene map must have protein and gene columns")
    if mapping.protein.duplicated().any():
        raise ValueError("Protein-gene map contains duplicate proteins")
    protein_lookup = {str(value): index for index, value in enumerate(protein_names)}
    gene_lookup: dict[str, int] = {}
    for index, value in enumerate(gene_symbols):
        gene_lookup.setdefault(str(value).upper(), index)
    records = []
    for row in mapping.itertuples(index=False):
        protein = str(row.protein)
        gene = str(row.gene).upper()
        if protein not in protein_lookup or gene not in gene_lookup:
            continue
        records.append(
            {
                "protein": protein,
                "gene": gene,
                "protein_index": protein_lookup[protein],
                "gene_index": gene_lookup[gene],
            }
        )
    resolved = pd.DataFrame(records)
    if len(resolved) < 20:
        raise ValueError(f"Only {len(resolved)} ADT-gene pairs resolve")
    return (
        resolved.protein_index.to_numpy(dtype=int),
        resolved.gene_index.to_numpy(dtype=int),
        resolved,
    )


def _cognate_predictions(
    rna_effects: np.ndarray,
    protein_effects: np.ndarray,
    train: np.ndarray,
    query: np.ndarray,
    protein_indices: np.ndarray,
    gene_indices: np.ndarray,
    *,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    train_x = rna_effects[train][:, gene_indices]
    query_x = rna_effects[query][:, gene_indices]
    train_y = protein_effects[train][:, protein_indices]
    univariate = np.empty((int(query.sum()), len(protein_indices)), dtype=np.float64)
    for index in range(len(protein_indices)):
        scaler = StandardScaler().fit(train_x[:, [index]])
        univariate[:, index] = Ridge(alpha=alpha).fit(
            scaler.transform(train_x[:, [index]]), train_y[:, index]
        ).predict(scaler.transform(query_x[:, [index]]))
    panel_gene_indices = np.unique(gene_indices)
    panel_train_x = rna_effects[train][:, panel_gene_indices]
    panel_query_x = rna_effects[query][:, panel_gene_indices]
    panel_scaler = StandardScaler().fit(panel_train_x)
    panel = Ridge(alpha=alpha).fit(
        panel_scaler.transform(panel_train_x), train_y
    ).predict(panel_scaler.transform(panel_query_x))
    return univariate, panel


def _state_mean_prediction(
    train_targets: np.ndarray,
    train_states: np.ndarray,
    query_states: np.ndarray,
) -> np.ndarray:
    fallback = train_targets.mean(axis=0)
    means = {
        state: train_targets[train_states == state].mean(axis=0)
        for state in np.unique(train_states)
    }
    return np.vstack([means.get(state, fallback) for state in query_states])


def run_strict_baselines(
    cache: EffectCache,
    mapping_path: Path,
    *,
    n_variable_genes: int,
    n_components: int,
    ridge_alpha: float,
    pls_components: int,
    knn_neighbors: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    samples = cache.samples.reset_index(drop=True)
    rna_effects = np.asarray(cache.rna_effects, dtype=np.float64)
    protein_effects = np.asarray(cache.protein_effects, dtype=np.float64)
    protein_indices, gene_indices, resolved_map = _cognate_indices(
        cache.gene_symbols, cache.protein_names, mapping_path
    )
    candidate = _program_candidate_features(
        cache.gene_symbols,
        set(samples.target.astype(str)),
        cognate_genes=set(resolved_map.gene.astype(str)),
        mean_log_cpm=cache.gene_mean_log_cpm,
    )
    prediction_rows: list[dict[str, object]] = []
    diagnostics: list[dict[str, object]] = []
    mapped_set = set(protein_indices.tolist())

    for donor in sorted(samples.donor.astype(str).unique()):
        for target in sorted(samples.target.astype(str).unique()):
            train, query = _strict_fold_masks(samples, donor, target)
            variance = np.var(rna_effects[train][:, candidate], axis=0)
            finite = np.isfinite(variance) & (variance > 1.0e-10)
            ranked = np.argsort(variance[finite], kind="stable")[::-1]
            eligible = candidate[finite]
            selected = eligible[ranked[: min(n_variable_genes, len(eligible))]]
            scaler = StandardScaler().fit(rna_effects[train][:, selected])
            train_x = scaler.transform(rna_effects[train][:, selected])
            query_x = scaler.transform(rna_effects[query][:, selected])
            components = min(n_components, int(train.sum()) - 1, len(selected))
            pca = PCA(n_components=components, random_state=seed).fit(train_x)
            train_embedding = pca.transform(train_x)
            query_embedding = pca.transform(query_x)
            query_states = samples.loc[query, "state"].astype(str).to_numpy()
            train_states = samples.loc[train, "state"].astype(str).to_numpy()
            predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {
                "rna_direct_ridge": (
                    Ridge(alpha=ridge_alpha).fit(train_x, protein_effects[train]).predict(query_x),
                    np.arange(len(cache.protein_names)),
                ),
                "rna_pca_ridge": (
                    Ridge(alpha=ridge_alpha)
                    .fit(train_embedding, protein_effects[train])
                    .predict(query_embedding),
                    np.arange(len(cache.protein_names)),
                ),
                "rna_pls": (
                    PLSRegression(
                        n_components=min(pls_components, int(train.sum()) - 1),
                        scale=False,
                        max_iter=1000,
                    )
                    .fit(train_x, protein_effects[train])
                    .predict(query_x),
                    np.arange(len(cache.protein_names)),
                ),
                "rna_pca_knn": (
                    KNeighborsRegressor(
                        n_neighbors=min(knn_neighbors, int(train.sum())),
                        weights="distance",
                    )
                    .fit(train_embedding, protein_effects[train])
                    .predict(query_embedding),
                    np.arange(len(cache.protein_names)),
                ),
                "state_mean": (
                    _state_mean_prediction(
                        protein_effects[train], train_states, query_states
                    ),
                    np.arange(len(cache.protein_names)),
                ),
                "global_mean": (
                    np.broadcast_to(
                        protein_effects[train].mean(axis=0),
                        (int(query.sum()), protein_effects.shape[1]),
                    ).copy(),
                    np.arange(len(cache.protein_names)),
                ),
            }
            cognate, cognate_panel = _cognate_predictions(
                rna_effects,
                protein_effects,
                train,
                query,
                protein_indices,
                gene_indices,
                alpha=ridge_alpha,
            )
            predictions["cognate_mrna"] = (cognate, protein_indices)
            predictions["cognate_panel_ridge"] = (cognate_panel, protein_indices)

            query_indices = np.flatnonzero(query)
            for method, (prediction, endpoint_indices) in predictions.items():
                for local_index, sample_index in enumerate(query_indices):
                    sample = samples.iloc[sample_index]
                    for output_index, protein_index in enumerate(endpoint_indices):
                        prediction_rows.append(
                            {
                                "donor": str(sample.donor),
                                "state": str(sample.state),
                                "target": str(sample.target),
                                "protein": str(cache.protein_names[protein_index]),
                                "protein_index": int(protein_index),
                                "has_cognate_gene": bool(protein_index in mapped_set),
                                "method": method,
                                "true_effect": float(
                                    protein_effects[sample_index, protein_index]
                                ),
                                "predicted_effect": float(
                                    prediction[local_index, output_index]
                                ),
                            }
                        )
            diagnostics.append(
                {
                    "query_donor": donor,
                    "query_target": target,
                    "n_query_states": int(query.sum()),
                    "n_train_samples": int(train.sum()),
                    "n_selected_genes": int(len(selected)),
                    "n_components": int(components),
                    "pca_explained_variance_ratio_sum": float(
                        pca.explained_variance_ratio_.sum()
                    ),
                }
            )
        print(f"completed strict folds for donor={donor}", flush=True)
    return pd.DataFrame(prediction_rows), pd.DataFrame(diagnostics), resolved_map


def _ndcg_at_k(truth: np.ndarray, prediction: np.ndarray, k: int) -> float:
    truth = np.abs(np.asarray(truth, dtype=np.float64))
    prediction = np.abs(np.asarray(prediction, dtype=np.float64))
    actual_k = min(int(k), len(truth))
    if actual_k == 0 or float(truth.max(initial=0.0)) <= 0.0:
        return float("nan")
    discount = 1.0 / np.log2(np.arange(actual_k, dtype=np.float64) + 2.0)
    predicted_order = np.argsort(prediction, kind="stable")[::-1][:actual_k]
    ideal_order = np.argsort(truth, kind="stable")[::-1][:actual_k]
    dcg = float(np.sum(truth[predicted_order] * discount))
    ideal = float(np.sum(truth[ideal_order] * discount))
    return dcg / ideal if ideal > 0.0 else float("nan")


def _sample_metrics(predictions: pd.DataFrame, *, top_k: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (method, donor, state, target), frame in predictions.groupby(
        ["method", "donor", "state", "target"], sort=True
    ):
        truth = frame.true_effect.to_numpy(dtype=float)
        predicted = frame.predicted_effect.to_numpy(dtype=float)
        actual_k = min(top_k, len(frame))
        predicted_top = np.argsort(np.abs(predicted), kind="stable")[::-1][:actual_k]
        true_top = set(
            np.argsort(np.abs(truth), kind="stable")[::-1][:actual_k].tolist()
        )
        rows.append(
            {
                "method": str(method),
                "donor": str(donor),
                "state": str(state),
                "target": str(target),
                "n_proteins": int(len(frame)),
                "spearman": _finite_spearman(truth, predicted),
                "ndcg_at_k": _ndcg_at_k(truth, predicted, actual_k),
                "top_k_overlap_precision": float(
                    np.mean([index in true_top for index in predicted_top])
                ),
                "predicted_top_k_sign_accuracy": float(
                    np.mean(np.sign(truth[predicted_top]) == np.sign(predicted[predicted_top]))
                ),
                "mae": float(np.mean(np.abs(truth - predicted))),
            }
        )
    return pd.DataFrame(rows)


def _method_summary(
    predictions: pd.DataFrame,
    sample_metrics: pd.DataFrame,
    *,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, object]:
    result: dict[str, object] = {}
    for method, frame in predictions.groupby("method"):
        metrics = sample_metrics[sample_metrics.method == method]
        target_metrics = metrics.groupby("target", as_index=False)[
            [
                "spearman",
                "ndcg_at_k",
                "top_k_overlap_precision",
                "predicted_top_k_sign_accuracy",
                "mae",
            ]
        ].mean()
        protein_rho = [
            _finite_spearman(group.true_effect, group.predicted_effect)
            for _, group in frame.groupby("protein")
        ]
        consensus = frame.groupby(["target", "state", "protein"], as_index=False)[
            ["true_effect", "predicted_effect"]
        ].mean()
        result[str(method)] = {
            "n_prediction_rows": int(len(frame)),
            "pooled_effect_spearman": _finite_spearman(
                frame.true_effect, frame.predicted_effect
            ),
            "protein_macro_spearman": _safe_nanmean(protein_rho),
            "crossfit_donor_consensus_spearman": _finite_spearman(
                consensus.true_effect, consensus.predicted_effect
            ),
            "target_macro": {
                metric: bootstrap_mean_ci(
                    target_metrics[metric].to_numpy(),
                    replicates=bootstrap_replicates,
                    seed=seed,
                )
                for metric in (
                    "spearman",
                    "ndcg_at_k",
                    "top_k_overlap_precision",
                    "predicted_top_k_sign_accuracy",
                    "mae",
                )
            },
            "donor_state": metrics.groupby(["donor", "state"], as_index=False)[
                ["spearman", "ndcg_at_k", "top_k_overlap_precision"]
            ].mean().to_dict(orient="records"),
        }
    return result


def _paired_metric_delta(
    metrics: pd.DataFrame,
    primary: str,
    comparator: str,
    metric: str,
    *,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, object]:
    left = metrics[metrics.method == primary].set_index(["donor", "state", "target"])
    right = metrics[metrics.method == comparator].set_index(["donor", "state", "target"])
    common = left.index.intersection(right.index)
    paired = pd.DataFrame(
        {
            "target": [index[2] for index in common],
            "donor": [index[0] for index in common],
            "state": [index[1] for index in common],
            "delta": left.loc[common, metric].to_numpy()
            - right.loc[common, metric].to_numpy(),
        }
    )
    target_delta = paired.groupby("target").delta.mean().to_numpy()
    interval = bootstrap_mean_ci(
        target_delta, replicates=bootstrap_replicates, seed=seed
    )
    donor_state = paired.groupby(["donor", "state"], as_index=False).delta.mean()
    return {
        **interval,
        "primary": primary,
        "comparator": comparator,
        "metric": metric,
        "n_common_samples": int(len(common)),
        "positive_donor_state_strata": int((donor_state.delta > 0).sum()),
        "n_donor_state_strata": int(len(donor_state)),
        "donor_state_deltas": donor_state.to_dict(orient="records"),
    }


def _validated_candidate_recovery(
    cache: EffectCache,
    predictions: pd.DataFrame,
) -> dict[str, object]:
    truth = cache.causal_consensus[
        [
            "target",
            "state",
            "protein",
            "mean_effect",
            "validated_causal_effect",
            "validated_causal_effect_clr_robust",
            "guide_direction_fraction",
            "raw_clr_direction_agreement",
        ]
    ].copy()
    truth["validated_causal_effect"] = truth.validated_causal_effect.astype(bool)
    result: dict[str, object] = {}
    for method, frame in predictions.groupby("method", sort=True):
        consensus = frame.groupby(
            ["target", "state", "protein"], as_index=False
        ).predicted_effect.mean()
        evaluation = consensus.merge(
            truth,
            on=["target", "state", "protein"],
            how="left",
            validate="one_to_one",
        )
        if evaluation.validated_causal_effect.isna().any():
            raise ValueError("Predicted endpoint is missing causal-consensus truth")
        evaluation = evaluation.sort_values(
            "predicted_effect", key=lambda values: np.abs(values), ascending=False
        )
        validated = evaluation.validated_causal_effect.to_numpy(dtype=bool)
        direction_correct = (
            np.sign(evaluation.predicted_effect.to_numpy(dtype=float))
            == np.sign(evaluation.mean_effect.to_numpy(dtype=float))
        )
        top_summary: dict[str, object] = {}
        for requested_k in (20, 50):
            actual_k = min(requested_k, len(evaluation))
            selected = np.arange(actual_k)
            hits = validated[selected]
            top_summary[f"top_{requested_k}"] = {
                "actual_k": int(actual_k),
                "validated_hits": int(hits.sum()),
                "precision": float(hits.mean()) if actual_k else float("nan"),
                "recall": (
                    float(hits.sum() / validated.sum())
                    if int(validated.sum()) > 0
                    else float("nan")
                ),
                "validated_hit_sign_accuracy": (
                    float(direction_correct[selected][hits].mean())
                    if int(hits.sum()) > 0
                    else float("nan")
                ),
            }
        result[str(method)] = {
            "n_ranked_target_state_protein_combinations": int(len(evaluation)),
            "n_validated_effects_in_scope": int(validated.sum()),
            "validated_effect_direction_accuracy": (
                float(direction_correct[validated].mean())
                if int(validated.sum()) > 0
                else float("nan")
            ),
            "validated_effect_median_absolute_rank": (
                float(np.median(np.flatnonzero(validated) + 1))
                if int(validated.sum()) > 0
                else float("nan")
            ),
            **top_summary,
        }
    return result


def summarize_predictions(
    cache: EffectCache,
    predictions: pd.DataFrame,
    *,
    top_k: int,
    bootstrap_replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    scopes = {
        "all_biological_adts": predictions[
            ~predictions.method.isin(["cognate_mrna", "cognate_panel_ridge"])
        ].copy(),
        "mapped_cognate_adts": predictions[
            predictions.has_cognate_gene
        ].copy(),
    }
    scope_summaries: dict[str, object] = {}
    all_metrics: list[pd.DataFrame] = []
    for scope, frame in scopes.items():
        metrics = _sample_metrics(frame, top_k=top_k)
        metrics["scope"] = scope
        all_metrics.append(metrics)
        methods = _method_summary(
            frame,
            metrics,
            bootstrap_replicates=bootstrap_replicates,
            seed=seed,
        )
        comparisons: dict[str, object] = {}
        comparator_names = (
            ["rna_pca_ridge", "state_mean"]
            if scope == "all_biological_adts"
            else ["cognate_mrna", "cognate_panel_ridge", "rna_pca_ridge"]
        )
        for comparator in comparator_names:
            comparisons[f"rna_direct_ridge_minus_{comparator}_ndcg_at_k"] = (
                _paired_metric_delta(
                    metrics,
                    "rna_direct_ridge",
                    comparator,
                    "ndcg_at_k",
                    bootstrap_replicates=bootstrap_replicates,
                    seed=seed,
                )
            )
            comparisons[
                f"rna_direct_ridge_minus_{comparator}_top_k_overlap_precision"
            ] = _paired_metric_delta(
                metrics,
                "rna_direct_ridge",
                comparator,
                "top_k_overlap_precision",
                bootstrap_replicates=bootstrap_replicates,
                seed=seed,
            )
        scope_summaries[scope] = {
            "n_proteins": int(frame.protein.nunique()),
            "methods": methods,
            "paired_comparisons": comparisons,
        }

    metric_frame = pd.concat(all_metrics, ignore_index=True)
    gate = scope_summaries["mapped_cognate_adts"]["paired_comparisons"][
        "rna_direct_ridge_minus_cognate_mrna_ndcg_at_k"
    ]
    gate_a = bool(
        gate["mean"] >= 0.05
        and gate["ci95_low"] > 0.0
        and gate["positive_donor_state_strata"] >= 6
    )
    primary = predictions[predictions.method == "rna_direct_ridge"].copy()
    candidates = primary.groupby(
        ["target", "state", "protein"], as_index=False
    )[["true_effect", "predicted_effect"]].mean()
    candidates = candidates.merge(
        cache.causal_consensus[
            [
                "target",
                "state",
                "protein",
                "nominally_validated_causal_effect",
                "validated_causal_effect",
                "validated_causal_effect_clr_robust",
                "strict_replicated_effect_sensitivity",
                "strict_large_effect_sensitivity",
                "donor_direction_fraction",
                "guide_direction_fraction",
                "nt_guide_abs_effect_q95",
                "guide_empirical_p_value",
                "guide_empirical_fdr",
            ]
        ],
        on=["target", "state", "protein"],
        how="left",
        validate="one_to_one",
    )
    candidates["predicted_abs_rank_within_target_state"] = candidates.groupby(
        ["target", "state"]
    ).predicted_effect.transform(
        lambda values: np.abs(values).rank(ascending=False, method="first")
    )
    candidates["true_abs_rank_within_target_state"] = candidates.groupby(
        ["target", "state"]
    ).true_effect.transform(lambda values: np.abs(values).rank(ascending=False, method="first"))
    candidates = candidates.sort_values(
        ["target", "state", "predicted_abs_rank_within_target_state"]
    )
    summary: dict[str, object] = {
        "protocol": {
            "outer_split": (
                "for each query donor and target, train only on the other donor "
                "and all other targets; predict all four query states"
            ),
            "primary_method_frozen_from_gse153056": "rna_direct_ridge",
            "program_feature_exclusions": (
                "all screened target genes, mapped protein-cognate genes, "
                "mitochondrial, ribosomal, and TCR V/J genes; mean log-CPM "
                "must be at least log(2)"
            ),
            "n_variable_genes": 2000,
            "top_k": int(top_k),
            "gate_a": (
                "direct-ridge minus cognate-mRNA target-macro NDCG@K >= 0.05, "
                "95% CI above zero, and positive in at least 6/8 donor-state strata"
            ),
        },
        "dataset": cache.build_summary,
        "scopes": scope_summaries,
        "validated_candidate_recovery": _validated_candidate_recovery(
            cache, predictions
        ),
        "decision": {
            "gate_a_passed": gate_a,
            "proceed_to_dogma_adapter": gate_a,
        },
    }
    return metric_frame, candidates, summary


def write_outputs(
    predictions: pd.DataFrame,
    diagnostics: pd.DataFrame,
    resolved_map: pd.DataFrame,
    sample_metrics: pd.DataFrame,
    candidates: pd.DataFrame,
    summary: dict[str, object],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_dir / "crossfit_predictions.csv", index=False)
    diagnostics.to_csv(output_dir / "fold_diagnostics.csv", index=False)
    resolved_map.to_csv(output_dir / "resolved_cognate_map.csv", index=False)
    sample_metrics.to_csv(output_dir / "sample_metrics.csv", index=False)
    candidates.to_csv(output_dir / "crossfit_candidates.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    all_scope = summary["scopes"]["all_biological_adts"]["methods"]
    mapped_scope = summary["scopes"]["mapped_cognate_adts"]["methods"]
    gate = summary["scopes"]["mapped_cognate_adts"]["paired_comparisons"][
        "rna_direct_ridge_minus_cognate_mrna_ndcg_at_k"
    ]
    recovery = summary["validated_candidate_recovery"]["rna_direct_ridge"]
    lines = [
        "# GSE278572 strict donor-and-target held-out baseline",
        "",
        f"Gate A passed: **{summary['decision']['gate_a_passed']}**",
        "",
        f"Validated donor/guide-consistent causal effects: "
        f"**{summary['dataset']['n_validated_causal_effects']}** "
        f"(**{summary['dataset']['n_validated_causal_effects_clr_robust']}** CLR-robust; "
        f"{summary['dataset']['n_nominally_validated_causal_effects']} nominal "
        f"before empirical-FDR control)",
        f"Post-hoc strict replication sensitivity: "
        f"**{summary['dataset']['n_strict_replicated_effects_sensitivity']}** "
        f"(**{summary['dataset']['n_strict_large_effects_sensitivity']}** with "
        f"absolute log1p effect >= 0.2)",
        f"Direct-ridge all-ADT target-macro NDCG@K: "
        f"**{all_scope['rna_direct_ridge']['target_macro']['ndcg_at_k']['mean']:.4f}**",
        f"Direct-ridge mapped-ADT target-macro NDCG@K: "
        f"**{mapped_scope['rna_direct_ridge']['target_macro']['ndcg_at_k']['mean']:.4f}**",
        f"Cognate-mRNA mapped-ADT target-macro NDCG@K: "
        f"**{mapped_scope['cognate_mrna']['target_macro']['ndcg_at_k']['mean']:.4f}**",
        f"Paired direct-minus-cognate NDCG@K: **{gate['mean']:.4f} "
        f"[{gate['ci95_low']:.4f}, {gate['ci95_high']:.4f}]**",
        f"Direct-ridge validated effects in global top-20/top-50: "
        f"**{recovery['top_20']['validated_hits']}/20, "
        f"{recovery['top_50']['validated_hits']}/50**",
        "",
        "Every query excludes its complete donor and complete CRISPR target from fitting. "
        "See `summary.json` and CSV outputs for all methods and strata.",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    cache_dir = args.cache_dir or (args.data_dir / "derived_gse278572_v1")
    if args.rebuild_cache or not (cache_dir / "pseudobulk_effects.npz").exists():
        cache = build_effect_cache(args.data_dir, cache_dir)
    else:
        cache = load_effect_cache(cache_dir)
    predictions, diagnostics, resolved_map = run_strict_baselines(
        cache,
        args.protein_gene_map,
        n_variable_genes=args.n_variable_genes,
        n_components=args.n_components,
        ridge_alpha=args.ridge_alpha,
        pls_components=args.pls_components,
        knn_neighbors=args.knn_neighbors,
        seed=args.seed,
    )
    sample_metrics, candidates, summary = summarize_predictions(
        cache,
        predictions,
        top_k=args.top_k,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    summary["protocol"].update(
        {
            "n_variable_genes": int(args.n_variable_genes),
            "n_components": int(args.n_components),
            "ridge_alpha": float(args.ridge_alpha),
            "pls_components": int(args.pls_components),
            "knn_neighbors": int(args.knn_neighbors),
        }
    )
    write_outputs(
        predictions,
        diagnostics,
        resolved_map,
        sample_metrics,
        candidates,
        summary,
        args.output_dir,
    )
    print((args.output_dir / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
