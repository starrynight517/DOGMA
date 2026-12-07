import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from run_graph3_macaque_m1_fixed_program import (
    COMPARATORS,
    EDGE_METHODS,
    PRIMARY_METHOD,
    _bootstrap_family_deltas,
    _metric_tables,
    _donor_weighted_mean_variance,
    _positive_similarity_weights,
    _program_inventory,
    _validate_gene_partition,
    _validate_support,
    _validate_support_freeze,
    _weighted_pca_embeddings,
)


def test_gene_partition_rejects_evaluation_leakage() -> None:
    common = {"A", "B", "C"}

    _validate_gene_partition(common, ("A", "B"), ("C",))
    with pytest.raises(AssertionError, match="leaked"):
        _validate_gene_partition(common, ("A", "C"), ("C",))


def test_program_inventory_skips_frozen_metadata_fields() -> None:
    protocol = {
        "evaluation_programs": {
            "family": {"program": ["G1", "G2"]},
            "total_unique_genes": 2,
            "interpretation": "metadata, not a program family",
        }
    }

    programs, genes = _program_inventory(protocol)

    assert programs == {"family": {"program": ("G1", "G2")}}
    assert genes == ("G1", "G2")


def test_donor_weighted_variance_does_not_weight_large_donor_more() -> None:
    matrix = np.asarray([[0.0], [2.0], [10.0], [10.0], [10.0], [10.0]])
    donors = np.asarray(["small", "small", "large", "large", "large", "large"])

    mean, variance = _donor_weighted_mean_variance(matrix, donors)

    assert mean[0] == pytest.approx(5.5)
    assert variance[0] == pytest.approx(20.75)


def test_target_only_pca_fit_is_invariant_to_query_values() -> None:
    rng = np.random.default_rng(42)
    target = rng.normal(size=(12, 5))
    target_donors = np.repeat(["t1", "t2", "t3"], 4)
    query_donors = np.repeat(["q1", "q2", "q3"], 3)
    query_a = rng.normal(size=(9, 5))
    query_b = query_a * 100.0 + 50.0

    _, target_a, audit_a = _weighted_pca_embeddings(
        query_a,
        target,
        query_donors,
        target_donors,
        components=3,
        seed=42,
        target_only=True,
    )
    _, target_b, audit_b = _weighted_pca_embeddings(
        query_b,
        target,
        query_donors,
        target_donors,
        components=3,
        seed=42,
        target_only=True,
    )

    assert audit_a["component_sha256"] == audit_b["component_sha256"]
    assert np.allclose(target_a, target_b)


def test_positive_similarity_weights_have_uniform_fallback() -> None:
    scores = np.asarray([[0.5, -0.2], [-0.1, 0.0]])

    weights = _positive_similarity_weights(scores)

    assert weights[0].tolist() == pytest.approx([1.0, 0.0])
    assert weights[1].tolist() == pytest.approx([0.5, 0.5])
    assert np.allclose(weights.sum(axis=1), 1.0)


def _support_frame(quota: int = 2) -> pd.DataFrame:
    rows = []
    for method in EDGE_METHODS:
        for source in range(2):
            for donor, destinations in (("t1", (0, 1)), ("t2", (2, 3))):
                for rank, destination in enumerate(destinations[:quota]):
                    rows.append(
                        {
                            "scope": "scope",
                            "method": method,
                            "src_index": source,
                            "dst_index": destination,
                            "src_donor": f"s{source}",
                            "dst_donor": donor,
                            "rank": rank,
                            "prediction_weight": 1.0 / quota,
                        }
                    )
    return pd.DataFrame(rows)


def test_support_enforces_quota_but_exempts_target_mean() -> None:
    support = _support_frame()

    _validate_support(support, quota=2)
    assert "target_donor_mean" not in support["method"].unique()
    with pytest.raises(AssertionError, match="quota"):
        _validate_support(support.drop(support.index[0]), quota=2)


def test_support_freeze_must_match_persisted_hashes(tmp_path) -> None:
    support = tmp_path / "support_edges_pre_outcome.csv.gz"
    manifest = tmp_path / "support_gene_manifest_pre_outcome.json"
    support.write_bytes(b"support")
    manifest.write_bytes(b"manifest")
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "SUPPORT_FREEZE.json").write_text(
        json.dumps(
            {
                "protocol_sha256": "protocol",
                "support_edges_sha256": sha(support),
                "support_gene_manifest_sha256": sha(manifest),
                "evaluation_values_accessed_before_freeze": False,
            }
        ),
        encoding="utf-8",
    )

    _validate_support_freeze(tmp_path, "protocol")
    support.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="mismatch"):
        _validate_support_freeze(tmp_path, "protocol")


def test_nested_bootstrap_is_paired_for_identical_methods() -> None:
    actual = np.asarray(
        [
            [-1.0, -0.5, -1.0, -0.5],
            [-0.2, 0.1, -0.2, 0.1],
            [0.2, -0.1, 0.2, -0.1],
            [1.0, 0.5, 1.0, 0.5],
            [-0.8, -0.4, -0.8, -0.4],
            [-0.1, 0.2, -0.1, 0.2],
            [0.1, -0.2, 0.1, -0.2],
            [0.8, 0.4, 0.8, 0.4],
        ]
    )
    predicted = np.stack((actual, actual), axis=0)
    predictions = {PRIMARY_METHOD: predicted}
    predictions.update({comparator: predicted.copy() for comparator in COMPARATORS})
    source_donors = np.asarray(["s1"] * 4 + ["s2"] * 4)
    programs = {
        "family_a": {"program_a": ("G1", "G2")},
        "family_b": {"program_b": ("G3", "G4")},
    }
    blocks = []
    for family in programs:
        for method in (PRIMARY_METHOD, *COMPARATORS):
            for src in ("s1", "s2"):
                for dst in ("t1", "t2"):
                    blocks.append(
                        {
                            "scope": "scope",
                            "family": family,
                            "method": method,
                            "src_donor": src,
                            "dst_donor": dst,
                            "family_macro_r2": 1.0,
                        }
                    )

    table, draws, _ = _bootstrap_family_deltas(
        "scope",
        actual,
        predictions,
        source_donors,
        ["t1", "t2"],
        ("G1", "G2", "G3", "G4"),
        programs,
        pd.DataFrame(blocks),
        replicates=40,
        seed=42,
        batch_size=10,
    )

    assert np.allclose(table[["r2_delta", "ci95_low", "ci95_high"]], 0.0)
    assert all(np.allclose(value, 0.0) for value in draws.values())


def test_constant_source_gene_is_neutral_for_every_method_and_bootstrap() -> None:
    actual = np.asarray(
        [[0.0, -1.0], [0.0, -0.2], [0.0, 0.2], [0.0, 1.0]] * 2
    )
    source_donors = np.asarray(["s1"] * 4 + ["s2"] * 4)
    predictions = {
        method: np.stack(
            (
                np.column_stack(
                    (
                        np.linspace(-3.0, 3.0, len(actual)),
                        actual[:, 1],
                    )
                ),
                np.column_stack(
                    (
                        np.linspace(4.0, -4.0, len(actual)),
                        actual[:, 1],
                    )
                ),
            )
        )
        for method in (
            PRIMARY_METHOD,
            *COMPARATORS,
            "transductive_joint_pca_knn_1200",
            "direct_cosine_knn_1200",
            "random_exact_budget",
        )
    }
    programs = {
        "constant_family": {"constant_program": ("G1",)},
        "variable_family": {"variable_program": ("G2",)},
    }
    genes, _, blocks, _ = _metric_tables(
        "scope",
        actual,
        predictions,
        source_donors,
        ["t1", "t2"],
        ("G1", "G2"),
        programs,
    )

    constant = genes[genes["gene"].eq("G1")]
    assert (constant["r2"] == 0.0).all()
    assert constant["spearman"].isna().all()
    table, draws, _ = _bootstrap_family_deltas(
        "scope",
        actual,
        predictions,
        source_donors,
        ["t1", "t2"],
        ("G1", "G2"),
        programs,
        blocks,
        replicates=40,
        seed=42,
        batch_size=10,
    )
    constant_table = table[table["family"].eq("constant_family")]
    assert np.allclose(
        constant_table[["r2_delta", "ci95_low", "ci95_high"]], 0.0
    )
    assert np.allclose(draws["constant_family"], 0.0)
