"""Cross-species discovery of post-transcriptionally controlled surface proteins.

For every antibody in a CITE-seq panel this asks a single question: is the protein's
single-cell abundance explained by its own cognate mRNA, or does it require the cell's
broader transcriptional context?  Proteins in the second class are candidates for
translational, trafficking or ectodomain-shedding control, and they are exactly the
markers where annotating thymocyte development from RNA alone will mislead.

Discovery runs on a mouse thymus CITE-seq cohort with leave-one-genotype-out splits
across seven genotypes, four of which are genuine interventions on selection (MHC class
I and class II knockouts, TCR transgenics).  Replication runs on an independent human
paediatric thymus cohort with leave-one-donor-out splits.  The protocol is frozen in the
run directory's ``PREDECLARED_PROTOCOL.json``.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV

PROTOCOL_ID = "post_transcriptional_surface_program_v1"
SEED = 42
N_CONTEXT_GENES = 2000
N_CONTEXT_COMPONENTS = 50
RIDGE_ALPHAS = np.logspace(-2.0, 4.0, 13)
MIN_PROTEIN_DETECTION = 0.05
MIN_GENE_DETECTION = 0.01
N_BOOTSTRAP = 10000

POSITIVE_CONTROLS = ("CD62L", "CD71", "Notch1", "CD5")
NEGATIVE_CONTROLS = ("CD4", "CD8a", "CD24", "CD25")

HUMAN_CD3_POSITIVE_LIBRARIES = (
    "GSM8374236_TT-CITE-2",
    "GSM8374238_TT-CITE-4",
    "GSM8374240_TT-CITE-6",
    "GSM8374241_TT-CITE-8",
    "GSM8374243_TT-CITE-10",
    "GSM8374245_TT-CITE-12",
)


def _clr(counts: np.ndarray) -> np.ndarray:
    """Centred log ratio across the antibody panel, per cell."""
    logged = np.log1p(counts.astype(np.float64))
    return (logged - logged.mean(axis=1, keepdims=True)).astype(np.float32)


def _log1p_cp10k(counts: sparse.csr_matrix) -> tuple[sparse.csr_matrix, np.ndarray]:
    totals = np.asarray(counts.sum(axis=1)).ravel()
    safe = np.where(totals == 0.0, 1.0, totals)
    scaled = sparse.diags(1e4 / safe) @ counts
    scaled = scaled.tocsr()
    scaled.data = np.log1p(scaled.data)
    return scaled, totals


def _canonical_protein(name: str) -> str:
    """ADT_CD62L_A0112 -> CD62L ; CD117(c-Kit) -> CD117."""
    label = re.sub(r"^ADT_", "", str(name))
    label = re.sub(r"_A\d+$", "", label)
    label = re.sub(r"\([^)]*\)", "", label)
    return label.strip()


@dataclass
class Cohort:
    name: str
    rna: sparse.csr_matrix
    genes: np.ndarray
    adt: np.ndarray
    proteins: np.ndarray
    units: np.ndarray  # outer split unit (genotype for mouse, donor for human)
    donors: np.ndarray
    cognate_gene: dict[str, str]


# --------------------------------------------------------------------------------------
# cohorts
# --------------------------------------------------------------------------------------
def _load_mouse(root: Path) -> Cohort:
    import anndata as ad

    handle = ad.read_h5ad(root / "data/datasets/graph3/Mouse_thymus.h5ad")
    source = handle.raw.X if handle.raw is not None else handle.X
    rna = sparse.csr_matrix(source).astype(np.float32)
    if not np.allclose(rna.data[:2000], np.round(rna.data[:2000])):
        raise ValueError("mouse RNA matrix is not integer counts")
    var = handle.raw.var if handle.raw is not None else handle.var
    symbol_column = "feature_name" if "feature_name" in var.columns else "gene_name"
    genes = var[symbol_column].astype(str).to_numpy()

    adt = np.asarray(handle.obsm["protein_expression"], dtype=np.float64)
    proteins = np.asarray([_canonical_protein(p) for p in handle.uns["protein_names"]], dtype=object)

    mapping = pd.read_csv(
        root / "biology_benchmarks/resources/mouse_thymus_adt_gene_map.tsv", sep="\t"
    )
    cognate = {_canonical_protein(r.protein): str(r.gene) for r in mapping.itertuples()}

    return Cohort(
        name="mouse_thymus",
        rna=rna,
        genes=genes,
        adt=adt,
        proteins=proteins,
        units=handle.obs["genotype"].astype(str).to_numpy(),
        donors=handle.obs["donor_id"].astype(str).to_numpy(),
        cognate_gene=cognate,
    )


def _load_human(root: Path, mouse_cognate: dict[str, str]) -> Cohort:
    import scanpy as sc

    base = root / "biology_benchmarks/external_data/GSE271304"
    manifest = pd.read_csv(base / "filtered_fb_manifest.tsv", sep="\t")
    manifest["stem"] = manifest["filename"].str.replace("_filtered_feature_bc_matrix.h5", "", regex=False)
    selected = manifest[manifest["stem"].isin(HUMAN_CD3_POSITIVE_LIBRARIES)]
    if len(selected) != len(HUMAN_CD3_POSITIVE_LIBRARIES):
        raise ValueError("could not resolve every declared CD3-positive library")

    rna_blocks, adt_blocks, donors, genes_ref, proteins_ref = [], [], [], None, None
    for row in selected.itertuples():
        adata = sc.read_10x_h5(base / "filtered_fb_h5" / row.filename, gex_only=False)
        # Do NOT uniquify: an antibody whose CD designation equals a human gene symbol
        # (CD69, CD4, CD5, CD24, ...) would be renamed to "CD69-1" and would then fail the
        # declared CD-name pairing rule.  That exclusion is biased towards exactly the
        # control proteins this experiment depends on.  Every downstream access is
        # positional, so duplicate names are harmless here.
        original_names = adata.var_names.to_numpy().astype(str)
        is_adt = (adata.var["feature_types"] == "Antibody Capture").to_numpy()
        gene_names = original_names[~is_adt]
        protein_names = np.asarray([_canonical_protein(p) for p in original_names[is_adt]], dtype=object)
        if genes_ref is None:
            genes_ref, proteins_ref = gene_names, protein_names
        elif not (np.array_equal(genes_ref, gene_names) and np.array_equal(proteins_ref, protein_names)):
            raise ValueError("human libraries do not share a feature space")
        matrix = sparse.csr_matrix(adata.X)
        rna_blocks.append(matrix[:, ~is_adt])
        adt_blocks.append(np.asarray(matrix[:, is_adt].todense(), dtype=np.float64))
        donors.extend([str(row.donor)] * matrix.shape[0])
        print(f"[human] {row.stem} donor={row.donor} cells={matrix.shape[0]}", flush=True)

    donors_arr = np.asarray(donors)
    human_cognate = {
        protein: gene.upper()
        for protein, gene in mouse_cognate.items()
        if gene.upper() in set(genes_ref)
    }
    return Cohort(
        name="human_thymus",
        rna=sparse.vstack(rna_blocks).tocsr().astype(np.float32),
        genes=genes_ref,
        adt=np.vstack(adt_blocks),
        proteins=proteins_ref,
        units=donors_arr,
        donors=donors_arr,
        cognate_gene=human_cognate,
    )


# --------------------------------------------------------------------------------------
# per-protein cognate / context comparison
# --------------------------------------------------------------------------------------
def _eligible_proteins(cohort: Cohort) -> pd.DataFrame:
    gene_index: dict[str, int] = {}
    for position, gene in enumerate(cohort.genes):
        gene_index.setdefault(str(gene), position)
    detection_gene = np.asarray((cohort.rna > 0).mean(axis=0)).ravel()
    rows = []
    for position, protein in enumerate(cohort.proteins):
        gene = cohort.cognate_gene.get(str(protein))
        if gene is None or gene not in gene_index:
            continue
        gi = gene_index[gene]
        counts = cohort.adt[:, position]
        rows.append(
            {
                "protein": str(protein),
                "adt_column": position,
                "gene": gene,
                "gene_column": gi,
                "protein_detection": float((counts > 0).mean()),
                "gene_detection": float(detection_gene[gi]),
            }
        )
    frame = pd.DataFrame(rows)
    frame["passes_filter"] = (frame["protein_detection"] >= MIN_PROTEIN_DETECTION) & (
        frame["gene_detection"] >= MIN_GENE_DETECTION
    )
    return frame


def _fold_metrics(
    cohort: Cohort, eligible: pd.DataFrame, permute_map: bool = False, seed: int = SEED
) -> pd.DataFrame:
    targets = _clr(cohort.adt)
    normalized, totals = _log1p_cp10k(cohort.rna)
    depth = np.log10(np.maximum(totals, 1.0)).astype(np.float32)[:, None]
    cognate_columns = np.asarray(sorted(set(eligible["gene_column"].tolist())), dtype=np.int64)

    if permute_map:
        rng = np.random.default_rng(seed)
        permuted = rng.permutation(eligible["gene_column"].to_numpy())
        assignment = dict(zip(eligible["protein"], permuted))
    else:
        assignment = dict(zip(eligible["protein"], eligible["gene_column"]))

    rows = []
    for unit in sorted(np.unique(cohort.units)):
        train = np.flatnonzero(cohort.units != unit)
        test = np.flatnonzero(cohort.units == unit)
        if len(test) < 50:
            continue

        context_mask = np.ones(normalized.shape[1], dtype=bool)
        context_mask[cognate_columns] = False
        context_pool = np.flatnonzero(context_mask)
        train_block = normalized[train][:, context_pool]
        variances = np.asarray(train_block.power(2).mean(axis=0)).ravel() - np.asarray(
            train_block.mean(axis=0)
        ).ravel() ** 2
        chosen = context_pool[np.argsort(-variances)[:N_CONTEXT_GENES]]

        dense_train = normalized[train][:, chosen].toarray()
        dense_test = normalized[test][:, chosen].toarray()
        mean = dense_train.mean(axis=0)
        scale = dense_train.std(axis=0)
        scale[scale < 1e-8] = 1e-8
        pca = PCA(n_components=N_CONTEXT_COMPONENTS, svd_solver="randomized", random_state=SEED)
        context_train = pca.fit_transform((dense_train - mean) / scale)
        context_test = pca.transform((dense_test - mean) / scale)
        context_train = np.hstack([context_train, depth[train]])
        context_test = np.hstack([context_test, depth[test]])

        for row in eligible.itertuples():
            gene_column = int(assignment[row.protein])
            cognate_train = np.hstack(
                [normalized[train][:, [gene_column]].toarray(), depth[train]]
            )
            cognate_test = np.hstack([normalized[test][:, [gene_column]].toarray(), depth[test]])
            y_train, y_test = targets[train, row.adt_column], targets[test, row.adt_column]
            if np.std(y_test) < 1e-8:
                continue

            record = {"unit": unit, "protein": row.protein, "gene": row.gene, "n_test": len(test)}
            for label, xtr, xte in (
                ("cognate", cognate_train, cognate_test),
                ("context", context_train, context_test),
                ("both", np.hstack([cognate_train, context_train]), np.hstack([cognate_test, context_test])),
            ):
                model = RidgeCV(alphas=RIDGE_ALPHAS).fit(xtr, y_train)
                prediction = model.predict(xte)
                per_donor = []
                for donor in np.unique(cohort.donors[test]):
                    sel = cohort.donors[test] == donor
                    if sel.sum() < 30 or np.std(y_test[sel]) < 1e-8:
                        continue
                    value = spearmanr(prediction[sel], y_test[sel]).statistic
                    if np.isfinite(value):
                        per_donor.append(value)
                record[f"rho_{label}"] = float(np.mean(per_donor)) if per_donor else np.nan
            rows.append(record)
        print(f"[{cohort.name}] fold {unit} done ({len(test)} held-out cells)", flush=True)
    return pd.DataFrame(rows)


def _protein_table(fold_frame: pd.DataFrame) -> pd.DataFrame:
    table = (
        fold_frame.groupby("protein")[["rho_cognate", "rho_context", "rho_both"]]
        .mean()
        .reset_index()
    )
    table["discordance_D"] = table["rho_context"] - table["rho_cognate"]
    table["context_gain_over_both"] = table["rho_both"] - table["rho_cognate"]
    return table.sort_values("discordance_D", ascending=False).reset_index(drop=True)


def _block_bootstrap_contrast(fold_frame: pd.DataFrame, positives, negatives, seed=SEED):
    units = np.asarray(sorted(fold_frame["unit"].unique()))
    blocks = {u: fold_frame[fold_frame["unit"] == u] for u in units}

    def _contrast(frame: pd.DataFrame) -> float:
        table = _protein_table(frame)
        pos = table[table["protein"].isin(positives)]["discordance_D"]
        neg = table[table["protein"].isin(negatives)]["discordance_D"]
        if pos.empty or neg.empty:
            return np.nan
        return float(pos.mean() - neg.mean())

    point = _contrast(fold_frame)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(2000):
        picked = rng.choice(units, size=len(units), replace=True)
        draws.append(_contrast(pd.concat([blocks[u] for u in picked], ignore_index=True)))
    draws = np.asarray([d for d in draws if np.isfinite(d)])
    return point, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--out-dir",
        default=(
            "./runs/"
            "post_transcriptional_surface_program_prefrozen_20260726"
        ),
    )
    parser.add_argument("--stage", choices=["mouse", "human", "replicate"], required=True)
    args = parser.parse_args(argv)
    root, out_dir = Path(args.root), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage in {"mouse", "human"}:
        mouse_map = pd.read_csv(
            root / "biology_benchmarks/resources/mouse_thymus_adt_gene_map.tsv", sep="\t"
        )
        mouse_cognate = {_canonical_protein(r.protein): str(r.gene) for r in mouse_map.itertuples()}
        cohort = _load_mouse(root) if args.stage == "mouse" else _load_human(root, mouse_cognate)
        print(f"[{cohort.name}] cells={cohort.rna.shape[0]} units={sorted(set(cohort.units))}", flush=True)

        eligible = _eligible_proteins(cohort)
        eligible.to_csv(out_dir / f"{cohort.name}_PROTEIN_ELIGIBILITY.csv", index=False)
        kept = eligible[eligible["passes_filter"]].reset_index(drop=True)
        print(f"[{cohort.name}] mapped={len(eligible)} passing filters={len(kept)}", flush=True)

        folds = _fold_metrics(cohort, kept)
        folds.to_csv(out_dir / f"{cohort.name}_FOLD_METRICS.csv", index=False)
        table = _protein_table(folds)
        table.to_csv(out_dir / f"{cohort.name}_PROTEIN_TABLE.csv", index=False)

        permuted = _fold_metrics(cohort, kept, permute_map=True)
        permuted.to_csv(out_dir / f"{cohort.name}_PERMUTED_MAP_FOLD_METRICS.csv", index=False)

        print(table.head(20).to_string(index=False), flush=True)
        print("...", flush=True)
        print(table.tail(10).to_string(index=False), flush=True)
        return 0

    # ---- cross-species replication ----
    mouse = pd.read_csv(out_dir / "mouse_thymus_PROTEIN_TABLE.csv")
    human = pd.read_csv(out_dir / "human_thymus_PROTEIN_TABLE.csv")
    mouse_folds = pd.read_csv(out_dir / "mouse_thymus_FOLD_METRICS.csv")
    mouse_permuted = pd.read_csv(out_dir / "mouse_thymus_PERMUTED_MAP_FOLD_METRICS.csv")

    merged = mouse.merge(human, on="protein", suffixes=("_mouse", "_human"))
    merged.to_csv(out_dir / "CROSS_SPECIES_MATCHED_PROTEINS.csv", index=False)

    rng = np.random.default_rng(SEED)

    def _boot_spearman(x: np.ndarray, y: np.ndarray):
        point = spearmanr(x, y).statistic
        draws = []
        for _ in range(N_BOOTSTRAP):
            idx = rng.integers(0, len(x), len(x))
            if len(np.unique(x[idx])) < 3:
                continue
            draws.append(spearmanr(x[idx], y[idx]).statistic)
        draws = np.asarray([d for d in draws if np.isfinite(d)])
        return float(point), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))

    d_point, d_lo, d_hi = _boot_spearman(
        merged["discordance_D_mouse"].to_numpy(), merged["discordance_D_human"].to_numpy()
    )
    c_point, c_lo, c_hi = _boot_spearman(
        merged["rho_cognate_mouse"].to_numpy(), merged["rho_cognate_human"].to_numpy()
    )

    p1_point, p1_lo, p1_hi = _block_bootstrap_contrast(mouse_folds, POSITIVE_CONTROLS, NEGATIVE_CONTROLS)

    units = np.asarray(sorted(mouse_folds["unit"].unique()))
    def _cognate_gap(frame_true: pd.DataFrame, frame_perm: pd.DataFrame) -> float:
        return float(frame_true["rho_cognate"].mean() - frame_perm["rho_cognate"].mean())
    gap_point = _cognate_gap(mouse_folds, mouse_permuted)
    gap_draws = []
    for _ in range(2000):
        picked = rng.choice(units, size=len(units), replace=True)
        gap_draws.append(
            _cognate_gap(
                pd.concat([mouse_folds[mouse_folds["unit"] == u] for u in picked], ignore_index=True),
                pd.concat([mouse_permuted[mouse_permuted["unit"] == u] for u in picked], ignore_index=True),
            )
        )
    gap_draws = np.asarray([g for g in gap_draws if np.isfinite(g)])
    gap_lo, gap_hi = float(np.quantile(gap_draws, 0.025)), float(np.quantile(gap_draws, 0.975))

    gates = {
        "P1_a_priori_contrast": bool(p1_lo > 0.0),
        "P2_cross_species_replication": bool(d_lo > 0.0),
        "P3_mechanism_control": bool(gap_lo > 0.0),
    }
    gates["overall"] = bool(all(gates.values()))

    decision = {
        "protocol_id": PROTOCOL_ID,
        "n_matched_proteins": int(len(merged)),
        "cross_species_spearman_discordance": {"point": d_point, "ci95": [d_lo, d_hi]},
        "cross_species_spearman_rho_cognate": {"point": c_point, "ci95": [c_lo, c_hi]},
        "a_priori_contrast_positives_minus_negatives": {"point": p1_point, "ci95": [p1_lo, p1_hi]},
        "permuted_map_cognate_gap": {"point": gap_point, "ci95": [gap_lo, gap_hi]},
        "positive_controls": list(POSITIVE_CONTROLS),
        "negative_controls": list(NEGATIVE_CONTROLS),
        "gates": gates,
    }
    (out_dir / "DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
