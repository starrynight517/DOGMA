from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Freeze the union of reference-only LOSO orthogroups")
    parser.add_argument("--pta-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = str((args.pta_root / "src").resolve())
    if source not in sys.path:
        sys.path.insert(0, source)
    from dogma_pta.config import load_config
    from dogma_pta.data import load_prepared_data

    config = load_config(args.config)
    output_dir = config.run.output_dir / "prepared"
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_rows = []
    group_counts: Counter[str] = Counter()
    fold_audit = {}
    for held_out in config.data.leaves:
        references = [species for species in config.data.leaves if species != held_out]
        data = load_prepared_data(config, feature_selection_species=references)
        groups = list(data.orthogroup_ids)
        group_counts.update(groups)
        fold_rows.extend(
            {"held_out_species": held_out, "orthogroup_id": group}
            for group in groups
        )
        fold_audit[held_out] = {
            "feature_selection_species": references,
            "held_out_excluded": held_out not in data.feature_selection_species,
            "selected_orthogroups": len(groups),
        }
    union = pd.DataFrame(
        {
            "orthogroup_id": sorted(group_counts),
            "selected_in_loso_folds": [group_counts[group] for group in sorted(group_counts)],
        }
    )
    union.to_csv(output_dir / "selected_orthogroups.tsv", sep="\t", index=False)
    pd.DataFrame(fold_rows).to_csv(
        output_dir / "strict_fold_selected_orthogroups.tsv",
        sep="\t",
        index=False,
    )
    audit = {
        "protocol": "union asset coverage; each fold still selects using reference species only",
        "folds": fold_audit,
        "union_orthogroups": len(union),
        "groups_selected_in_all_folds": int((union.selected_in_loso_folds == len(fold_audit)).sum()),
    }
    (output_dir / "strict_selection_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
