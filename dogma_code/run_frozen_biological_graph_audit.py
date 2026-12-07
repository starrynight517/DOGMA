from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from dogma.downstream.evaluation import biological_graph_metrics
from dogma.freeze.artifact import FrozenTransportGraph


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Persist label-based biological graph audits for frozen DOGMA artifacts."
    )
    parser.add_argument("artifacts", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _json_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    return [
        {
            column: None if pd.isna(value) else value
            for column, value in record.items()
        }
        for record in frame.to_dict(orient="records")
    ]


def _report(deltas: pd.DataFrame) -> str:
    columns = [
        "cell_type_homophily_weighted",
        "donor_mixing_within_cell_type",
        "ontology_violation_mass",
        "weak_pseudotime_forward_mass",
        "rare_state_same_type_neighbor_coverage",
    ]
    lines = [
        "# Frozen biological graph audit",
        "",
        "This is a descriptive D0 graph audit. Cell-type and ontology labels are",
        "evaluation endpoints, not evidence for physical time, lineage, perturbation",
        "causality, or growth/death.",
        "",
        "## DOGMA minus MNN",
        "",
        "| Benchmark | " + " | ".join(columns) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for row in deltas.itertuples(index=False):
        values = [
            "NA" if pd.isna(getattr(row, column)) else f"{getattr(row, column):.4f}"
            for column in columns
        ]
        lines.append(f"| {row.benchmark} | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "Positive donor mixing and rare-state coverage can accompany lower",
            "homophily and higher ontology-violation mass; these are trade-offs, not",
            "a single scalar claim of biological superiority.",
            "",
        ]
    )
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    for path in args.artifacts:
        artifact = FrozenTransportGraph.load(path, verify_hashes=False)
        benchmark = str(artifact.manifest["benchmark"])
        for method in ("mnn", "dogma"):
            rows.append(
                {
                    "benchmark": benchmark,
                    "method": method,
                    **biological_graph_metrics(artifact, method),
                }
            )
    metrics = pd.DataFrame(rows).sort_values(["benchmark", "method"])
    numeric = [
        column
        for column in metrics.columns
        if column not in {"benchmark", "method"}
        and pd.api.types.is_numeric_dtype(metrics[column])
    ]
    wide = metrics.pivot(index="benchmark", columns="method", values=numeric)
    delta = (wide.xs("dogma", axis=1, level=1) - wide.xs("mnn", axis=1, level=1))
    delta = delta.reset_index()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output_dir / "biological_graph_metrics.csv", index=False)
    delta.to_csv(args.output_dir / "dogma_minus_mnn.csv", index=False)
    summary = {
        "protocol": "Frozen-artifact D0 label audit; DOGMA minus exact stored MNN baseline",
        "artifacts": [str(path.resolve()) for path in args.artifacts],
        "metrics": _json_records(metrics),
        "dogma_minus_mnn": _json_records(delta),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    (args.output_dir / "REPORT.md").write_text(
        _report(delta), encoding="utf-8"
    )
    return summary


def main() -> None:
    summary = run(parse_args())
    print(json.dumps(summary, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
