from __future__ import annotations

import numpy as np
import pandas as pd

from dogma_bio_bench.external_tcell_perturb import (
    EffectCache,
    _causal_consensus,
    _factorized_groups,
    _ndcg_at_k,
    _program_candidate_features,
    _strict_fold_masks,
    run_strict_baselines,
    summarize_predictions,
)


def _effect_samples() -> pd.DataFrame:
    rows = []
    for donor in ("A", "B"):
        for target in ("G1", "G2"):
            for state in ("R_Teff", "S_Teff", "R_Treg", "S_Treg"):
                rows.append({"donor": donor, "target": target, "state": state})
    return pd.DataFrame(rows)


def test_strict_fold_excludes_complete_donor_and_target() -> None:
    samples = _effect_samples()
    train, query = _strict_fold_masks(samples, "A", "G1")
    assert int(query.sum()) == 4
    assert int(train.sum()) == 4
    assert set(samples.loc[query, "donor"]) == {"A"}
    assert set(samples.loc[query, "target"]) == {"G1"}
    assert set(samples.loc[train, "donor"]) == {"B"}
    assert set(samples.loc[train, "target"]) == {"G2"}


def test_factorized_groups_preserve_joint_counts() -> None:
    frame = pd.DataFrame(
        {
            "donor": ["A", "A", "A", "B"],
            "state": ["rest", "rest", "stim", "rest"],
            "target": ["G1", "G1", "G1", "G2"],
        }
    )
    codes, groups = _factorized_groups(frame, ["donor", "state", "target"])
    assert len(codes) == len(frame)
    assert groups.n_cells.sum() == len(frame)
    assert sorted(groups.n_cells.tolist()) == [1, 1, 2]


def test_ndcg_is_one_for_perfect_absolute_ranking() -> None:
    truth = np.asarray([4.0, -3.0, 2.0, 1.0])
    assert _ndcg_at_k(truth, truth, 4) == 1.0
    assert _ndcg_at_k(truth, truth[::-1], 4) < 1.0


def test_program_features_remove_targets_and_technical_families() -> None:
    genes = np.asarray(
        ["G1", "ISG15", "MT-CO1", "RPL3", "TRAV1-1", "MX1", "CD4", "LOW"],
        dtype=object,
    )
    mean_log_cpm = np.full(len(genes), np.log1p(2.0))
    mean_log_cpm[-1] = np.log1p(0.5)
    selected = _program_candidate_features(
        genes,
        {"G1", "G2"},
        cognate_genes={"CD4"},
        mean_log_cpm=mean_log_cpm,
    )
    assert genes[selected].tolist() == ["ISG15", "MX1"]


def test_causal_consensus_uses_nt_guide_empirical_fdr() -> None:
    samples = pd.DataFrame(
        {
            "donor": ["A", "B"],
            "state": ["stim", "stim"],
            "target": ["G1", "G1"],
        }
    )
    guide_rows = []
    for donor in ("A", "B"):
        for index, value in enumerate((-0.08, -0.04, 0.0, 0.04, 0.08)):
            guide_rows.append(
                {
                    "donor": donor,
                    "state": "stim",
                    "target": "Non-Targeting",
                    "sgrna": f"NT{index}",
                    "protein": "P1",
                    "log1p_count_effect": value,
                }
            )
        for index, value in enumerate((0.9, 1.1)):
            guide_rows.append(
                {
                    "donor": donor,
                    "state": "stim",
                    "target": "G1",
                    "sgrna": f"G1_{index}",
                    "protein": "P1",
                    "log1p_count_effect": value,
                }
            )
    consensus = _causal_consensus(
        samples,
        np.asarray([[1.0], [0.9]]),
        np.asarray([[0.8], [0.7]]),
        np.asarray(["P1"], dtype=object),
        pd.DataFrame(guide_rows),
    ).iloc[0]
    assert bool(consensus.nominally_validated_causal_effect)
    assert consensus.guide_empirical_fdr <= 0.05
    assert bool(consensus.validated_causal_effect)
    assert bool(consensus.validated_causal_effect_clr_robust)
    assert bool(consensus.strict_replicated_effect_sensitivity)
    assert bool(consensus.strict_large_effect_sensitivity)


def test_strict_baselines_return_all_query_states(tmp_path) -> None:
    rng = np.random.default_rng(42)
    rows = []
    for donor in ("A", "B"):
        for target in ("TARGET1", "TARGET2", "TARGET3"):
            for state in ("R_Teff", "S_Teff", "R_Treg", "S_Treg"):
                rows.append({"donor": donor, "target": target, "state": state})
    samples = pd.DataFrame(rows)
    n_samples = len(samples)
    gene_symbols = np.asarray([f"GENE{i}" for i in range(40)], dtype=object)
    protein_names = np.asarray([f"P{i}" for i in range(25)], dtype=object)
    rna = rng.normal(size=(n_samples, len(gene_symbols))).astype(np.float32)
    protein = (rna[:, :25] + 0.05 * rng.normal(size=(n_samples, 25))).astype(
        np.float32
    )
    mapping = pd.DataFrame(
        {"protein": protein_names, "gene": gene_symbols[: len(protein_names)]}
    )
    mapping_path = tmp_path / "map.tsv"
    mapping.to_csv(mapping_path, sep="\t", index=False)
    cache = EffectCache(
        samples=samples,
        rna_effects=rna,
        gene_mean_log_cpm=np.full(len(gene_symbols), np.log1p(2.0)),
        protein_effects=protein,
        protein_effects_clr=protein,
        gene_ids=gene_symbols.copy(),
        gene_symbols=gene_symbols,
        protein_names=protein_names,
        guide_effects=pd.DataFrame(),
        causal_consensus=pd.DataFrame(),
        build_summary={},
    )
    predictions, diagnostics, resolved = run_strict_baselines(
        cache,
        mapping_path,
        n_variable_genes=30,
        n_components=5,
        ridge_alpha=10.0,
        pls_components=2,
        knn_neighbors=3,
        seed=42,
    )
    assert len(diagnostics) == 6
    assert len(resolved) == 25
    assert set(predictions.method) == {
        "rna_direct_ridge",
        "rna_pca_ridge",
        "rna_pls",
        "rna_pca_knn",
        "state_mean",
        "global_mean",
        "cognate_mrna",
        "cognate_panel_ridge",
    }
    direct = predictions[predictions.method == "rna_direct_ridge"]
    assert len(direct) == 2 * 3 * 4 * 25
    consensus = direct.groupby(
        ["target", "state", "protein"], as_index=False
    ).true_effect.mean().rename(columns={"true_effect": "mean_effect"})
    consensus["nominally_validated_causal_effect"] = False
    consensus["validated_causal_effect"] = False
    consensus["validated_causal_effect_clr_robust"] = False
    consensus["strict_replicated_effect_sensitivity"] = False
    consensus["strict_large_effect_sensitivity"] = False
    consensus["donor_direction_fraction"] = 1.0
    consensus["guide_direction_fraction"] = 1.0
    consensus["nt_guide_abs_effect_q95"] = 0.1
    consensus["guide_empirical_p_value"] = 1.0
    consensus["guide_empirical_fdr"] = 1.0
    consensus["raw_clr_direction_agreement"] = True
    cache.causal_consensus = consensus
    metrics, candidates, summary = summarize_predictions(
        cache,
        predictions,
        top_k=10,
        bootstrap_replicates=100,
        seed=42,
    )
    assert len(metrics) > 0
    assert len(candidates) == 3 * 4 * 25
    assert "mapped_cognate_adts" in summary["scopes"]
