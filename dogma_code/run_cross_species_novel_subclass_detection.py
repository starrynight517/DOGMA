"""Path D: can unmatched mass detect a cell type that is absent from the reference?

The project's earlier open-set experiment failed on a 255 UMI/nucleus query where the
confidence score was a readout of library size (Spearman -0.9465), so the abstention
mechanism was never actually tested.  This experiment removes every confound that killed
it: reference and query come from the *same study and the same protocol* (Zemke2023
GSE229169 10x Multiome RNA), both are deep, and the ground truth is exact.

Biological application: discovering that a cell type present in one primate is missing
from the reference atlas of another.  Macaque M1 is the reference, marmoset M1 is the
query, and one author subclass at a time is deleted from the reference.  Query cells of
the deleted subclass then genuinely have no counterpart and must be refused; all other
query cells must still be accepted.

Both species carry the same 20 subclasses, so the holdout is exhaustive and the
"unmatched" label is not an annotation judgement - it is a set difference the experiment
itself creates.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "8")

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

from run_primate_brain_unmatched_state_detection import (
    ACCEPT_QUANTILE,
    DEPTH_VARIANTS,
    METHODS,
    SEED,
    Asset,
    _auroc,
    _fit_unmatched_model,
    _fit_variant_representation,
    _hash_sample,
    _method_scores,
    _shared_gene_columns,
    _subclass_evidence,
)

PROTOCOL_ID = "cross_species_novel_subclass_detection_v1"
PRIMARY = "dogma_unmatched_relative"
BASELINE = "max_cosine_baseline"
VARIANT = "v1_zscore_hvg1200_pca50"  # both cohorts are deep 10x; the depth ladder puts this first at 4000 UMI

REFERENCE_DONOR_MERGE = {"Dheni": "Dheni", "Dheni_neun": "Dheni", "Mac3": "Mac3", "R2": "R2"}
QUERY_DONOR_MERGE = {
    "Meadow": "Meadow",
    "Peregrine_rep1": "Peregrine",
    "Peregrine_rep2": "Peregrine",
    "Webster": "Webster",
}
MAX_CELLS_PER_DONOR_SUBCLASS = 120
MIN_QUERY_CELLS_FOR_HOLDOUT = 40

GATE_AUROC_MIN = 0.90
GATE_COVERAGE_MIN = 0.80
GATE_REJECTION_MIN = 0.80
N_BOOTSTRAP = 4000


def _load(base: Path, species: str, merge: dict[str, str]) -> Asset:
    barcodes = pd.read_csv(base / f"GSE229169_{species}_filtered_barcodes.tsv.gz", header=None, dtype=str)[0].to_numpy()
    features = pd.read_csv(base / f"GSE229169_{species}_filtered_features.tsv.gz", header=None, dtype=str)[0].to_numpy()
    meta = pd.read_csv(base / f"GSE229169_{species}_filtered_metadata.tsv.gz", sep="\t", dtype=str)
    if not np.array_equal(barcodes, meta["cell"].to_numpy()):
        raise ValueError(f"{species}: barcode order does not match metadata")
    donors = meta["orig.ident"].map(merge).to_numpy()
    subclasses = meta["subclass"].to_numpy()

    keep: list[int] = []
    for donor in sorted(set(donors.tolist())):
        for subclass in sorted(set(subclasses.tolist())):
            block = np.flatnonzero((donors == donor) & (subclasses == subclass))
            if block.size == 0:
                continue
            local = _hash_sample(f"{species}|{donor}|{subclass}", barcodes[block], MAX_CELLS_PER_DONOR_SUBCLASS)
            keep.extend(block[local].tolist())
    keep_arr = np.sort(np.asarray(keep, dtype=np.int64))

    matrix = mmread(base / f"GSE229169_{species}_filtered_matrix.mtx.gz")
    matrix = sparse.csc_matrix(matrix)[:, keep_arr].T.tocsr().astype(np.float32)
    return Asset(
        cell_ids=barcodes[keep_arr],
        donors=donors[keep_arr],
        genes=features,
        counts=matrix,
        labels=subclasses[keep_arr],
    )


def _run(root: Path, out_dir: Path) -> pd.DataFrame:
    base = root / "biology_benchmarks/external_data/GSE229169_M1_multiome"
    print("[novel] loading macaque reference ...", flush=True)
    reference = _load(base, "macaque", REFERENCE_DONOR_MERGE)
    print("[novel] loading marmoset query ...", flush=True)
    query = _load(base, "marmoset", QUERY_DONOR_MERGE)
    print(
        f"[novel] reference={reference.counts.shape[0]} cells / {len(set(reference.donors))} donors; "
        f"query={query.counts.shape[0]} cells / {len(set(query.donors))} donors",
        flush=True,
    )

    ref_cols, qry_cols = _shared_gene_columns(reference, query)
    print(f"[novel] shared genes={len(ref_cols)}", flush=True)
    variant = {v.name: v for v in DEPTH_VARIANTS}[VARIANT]
    all_subclasses = sorted(set(reference.labels.tolist()) & set(query.labels.tolist()))

    rows = []
    for held_out in all_subclasses:
        query_unmatched = np.flatnonzero(query.labels == held_out)
        if len(query_unmatched) < MIN_QUERY_CELLS_FOR_HOLDOUT:
            print(f"[novel] skip {held_out}: only {len(query_unmatched)} query cells", flush=True)
            continue
        retained = np.flatnonzero(reference.labels != held_out)
        subclasses = tuple(sorted(set(reference.labels[retained].tolist())))
        donors = tuple(sorted(set(reference.donors[retained].tolist())))

        representation = _fit_variant_representation(
            variant, reference.counts[retained], reference.donors[retained], ref_cols
        )
        emb_ref = representation.transform(reference.counts[retained], ref_cols)
        emb_query = representation.transform(query.counts, qry_cols)

        # reference-only leave-one-donor-out calibration, then a nested cross-fit for the
        # operating threshold so the calibrated methods gain no in-sample advantage
        cal_evidence, cal_knn, cal_labels, cal_donors = [], [], [], []
        for out_donor in donors:
            train = np.flatnonzero(reference.donors[retained] != out_donor)
            test = np.flatnonzero(reference.donors[retained] == out_donor)
            ev, knn = _subclass_evidence(
                emb_ref[test],
                emb_ref[train],
                reference.donors[retained][train],
                reference.labels[retained][train],
                subclasses,
                tuple(d for d in donors if d != out_donor),
            )
            cal_evidence.append(ev)
            cal_knn.append(knn)
            cal_labels.append(reference.labels[retained][test])
            cal_donors.append(reference.donors[retained][test])
        cal_evidence = np.concatenate(cal_evidence, axis=0)
        cal_knn = np.concatenate(cal_knn)
        cal_labels = np.concatenate(cal_labels)
        cal_donors = np.concatenate(cal_donors)

        absolute = _fit_unmatched_model(cal_evidence, cal_labels, subclasses, centred=False)
        relative = _fit_unmatched_model(cal_evidence, cal_labels, subclasses, centred=True)

        oof: dict[str, list[np.ndarray]] = {m: [] for m in METHODS}
        for out_donor in donors:
            fit = cal_donors != out_donor
            score = cal_donors == out_donor
            nested_abs = _fit_unmatched_model(cal_evidence[fit], cal_labels[fit], subclasses, centred=False)
            nested_rel = _fit_unmatched_model(cal_evidence[fit], cal_labels[fit], subclasses, centred=True)
            block = _method_scores(cal_evidence[score], cal_knn[score], nested_abs, nested_rel)
            for m in METHODS:
                oof[m].append(block[m])
        thresholds = {
            m: float(np.quantile(np.concatenate(parts), ACCEPT_QUANTILE)) for m, parts in oof.items()
        }

        evidence, knn = _subclass_evidence(
            emb_query,
            emb_ref,
            reference.donors[retained],
            reference.labels[retained],
            subclasses,
            donors,
        )
        scores = _method_scores(evidence, knn, absolute, relative)

        is_unmatched = query.labels == held_out
        for method in METHODS:
            value = scores[method]
            for donor in sorted(set(query.donors.tolist())):
                sel = query.donors == donor
                pos = value[sel & is_unmatched]
                neg = value[sel & ~is_unmatched]
                if len(pos) < 5 or len(neg) < 20:
                    continue
                rows.append(
                    {
                        "held_out_subclass": held_out,
                        "query_donor": donor,
                        "method": method,
                        "n_unmatched": int(len(pos)),
                        "n_matched": int(len(neg)),
                        "auroc": _auroc(pos, neg),
                        "coverage": float((neg <= thresholds[method]).mean()),
                        "rejection": float((pos > thresholds[method]).mean()),
                    }
                )
        print(
            f"[novel] held out {held_out:11s} ({len(query_unmatched)} query cells)  "
            + "  ".join(
                f"{m.split('_')[0]}:{np.mean([r['auroc'] for r in rows if r['held_out_subclass']==held_out and r['method']==m]):.3f}"
                for m in (PRIMARY, BASELINE)
            ),
            flush=True,
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "NOVEL_SUBCLASS_METRICS.csv", index=False)
    return frame


def _block_bootstrap(frame: pd.DataFrame, column: str, seed: int = SEED):
    units = np.asarray(sorted(frame["held_out_subclass"].unique()))
    blocks = {u: frame[frame["held_out_subclass"] == u] for u in units}

    def statistic(block: pd.DataFrame) -> float:
        return float(block.groupby("held_out_subclass")[column].mean().mean())

    point = statistic(frame)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(N_BOOTSTRAP):
        picked = rng.choice(units, size=len(units), replace=True)
        draws.append(statistic(pd.concat([blocks[u] for u in picked], ignore_index=True)))
    draws = np.asarray([d for d in draws if np.isfinite(d)])
    return point, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--out-dir",
        default=(
            "./runs/"
            "cross_species_novel_subclass_prefrozen_20260727"
        ),
    )
    args = parser.parse_args(argv)
    root, out_dir = Path(args.root), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    path = out_dir / "NOVEL_SUBCLASS_METRICS.csv"
    frame = pd.read_csv(path) if path.exists() else _run(root, out_dir)

    summary = (
        frame.groupby("method")[["auroc", "coverage", "rejection"]].mean().round(4).sort_values("auroc")
    )
    print(summary.to_string(), flush=True)

    primary = frame[frame["method"] == PRIMARY]
    baseline = frame[frame["method"] == BASELINE]
    auroc = _block_bootstrap(primary, "auroc")
    coverage = _block_bootstrap(primary, "coverage")
    rejection = _block_bootstrap(primary, "rejection")

    merged = primary.merge(
        baseline, on=["held_out_subclass", "query_donor"], suffixes=("_p", "_b")
    )
    merged["delta"] = merged["auroc_p"] - merged["auroc_b"]
    delta = _block_bootstrap(merged, "delta")

    gates = {
        "D1_semantic_auroc": bool(auroc[1] >= GATE_AUROC_MIN),
        "D2_deployment_operating_point": bool(
            coverage[1] >= GATE_COVERAGE_MIN and rejection[1] >= GATE_REJECTION_MIN
        ),
        "D3_beats_max_cosine": bool(delta[1] > 0.0),
    }
    gates["overall"] = bool(all(gates.values()))

    per_subclass = (
        frame[frame["method"] == PRIMARY]
        .groupby("held_out_subclass")[["auroc", "coverage", "rejection", "n_unmatched"]]
        .mean()
        .round(4)
    )
    decision = {
        "protocol_id": PROTOCOL_ID,
        "representation": VARIANT,
        "n_holdout_subclasses": int(frame["held_out_subclass"].nunique()),
        "method_summary": json.loads(summary.to_json(orient="index")),
        "primary_auroc": {"point": auroc[0], "ci95": [auroc[1], auroc[2]]},
        "primary_coverage": {"point": coverage[0], "ci95": [coverage[1], coverage[2]]},
        "primary_rejection": {"point": rejection[0], "ci95": [rejection[1], rejection[2]]},
        "auroc_delta_primary_minus_max_cosine": {"point": delta[0], "ci95": [delta[1], delta[2]]},
        "per_subclass_primary": json.loads(per_subclass.to_json(orient="index")),
        "gates": gates,
    }
    (out_dir / "DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps({k: decision[k] for k in ("primary_auroc", "primary_coverage", "primary_rejection", "auroc_delta_primary_minus_max_cosine", "gates")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
