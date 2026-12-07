#!/usr/bin/env python3
"""Audit PCA100+GO200 robustness build completeness and protocol identity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from run_dogma_comprehensive_ablation_prior_robustness import experiment_matrix


TRACKS = {"baseline", "evidence_robustness", "prior_robustness"}
DEFAULT_MASKS = (2401, 3401, 4401, 5401, 6401, 7401)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--masks", nargs="+", type=int, default=list(DEFAULT_MASKS))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected = [row for row in experiment_matrix() if row["track"] in TRACKS]
    output: dict[str, object] = {"expected_per_mask": len(selected), "masks": {}}
    complete = True
    for mask in args.masks:
        mask_root = args.root / f"mask_{mask}"
        build = json.loads((mask_root / "build_protocol.json").read_text())
        protocol_hash = str(build["protocol_hash"])
        missing: list[dict[str, object]] = []
        for spec in selected:
            path = (
                mask_root
                / "derived_graphs"
                / str(spec["benchmark"])
                / str(spec["condition_id"])
                / "variant_manifest.json"
            )
            reason = "missing_manifest"
            if path.is_file():
                manifest = json.loads(path.read_text())
                checks = {
                    "complete": bool(manifest.get("complete")),
                    "protocol_hash": manifest.get("protocol_hash") == protocol_hash,
                }
                if all(checks.values()):
                    continue
                reason = ",".join(key for key, value in checks.items() if not value)
            missing.append(
                {
                    "benchmark": spec["benchmark"],
                    "target": spec["target"],
                    "condition_id": spec["condition_id"],
                    "reason": reason,
                }
            )
        mask_complete = not missing
        complete &= mask_complete
        output["masks"][str(mask)] = {
            "complete": mask_complete,
            "completed": len(selected) - len(missing),
            "missing_count": len(missing),
            "missing": missing,
        }
    output["complete"] = complete
    print(json.dumps(output, ensure_ascii=False, indent=2))
    raise SystemExit(0 if complete else 1)


if __name__ == "__main__":
    main()
