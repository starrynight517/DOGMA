from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


@dataclass(frozen=True)
class FixedOptunaProtocol:
    artifact_dir: Path
    benchmark: str
    train_indices: np.ndarray
    validation_indices: np.ndarray
    test_indices: np.ndarray
    ontology_reference_indices: np.ndarray
    zero_shot_seen_indices: np.ndarray
    zero_shot_unseen_indices: np.ndarray
    seen_class_names: tuple[str, ...]
    unseen_class_names: tuple[str, ...]
    audit: dict[str, Any]

    def indices_for_split(self, split: str) -> np.ndarray:
        if split == "train":
            return self.train_indices.astype(np.int64, copy=True)
        if split == "validation":
            return self.validation_indices.astype(np.int64, copy=True)
        if split == "test":
            return self.test_indices.astype(np.int64, copy=True)
        if split == "all":
            return np.arange(
                len(self.train_indices) + len(self.validation_indices) + len(self.test_indices),
                dtype=np.int64,
            )
        raise ValueError(f"Unknown fixed-protocol split: {split}")

    def make_zero_shot_split(
        self,
        ontology_labels: Sequence[Any],
        *,
        evaluation_split: str = "all",
    ) -> dict[str, Any]:
        labels = np.asarray([str(label) for label in ontology_labels], dtype=object)
        seen_indices = self.zero_shot_seen_indices.astype(np.int64, copy=True)
        allowed = self.indices_for_split(evaluation_split)
        unseen_indices = np.intersect1d(
            self.zero_shot_unseen_indices,
            allowed,
            assume_unique=True,
        ).astype(np.int64, copy=False)
        if unseen_indices.size == 0:
            raise ValueError(
                f"No zero-shot unseen cells are present in evaluation split {evaluation_split!r}"
            )

        seen_encoder = LabelEncoder()
        seen_labels = seen_encoder.fit_transform(labels[seen_indices])
        unseen_encoder = LabelEncoder()
        unseen_labels = unseen_encoder.fit_transform(labels[unseen_indices])
        return {
            "seen_indices": seen_indices.tolist(),
            "unseen_indices": unseen_indices.tolist(),
            "seen_labels": seen_labels,
            "unseen_labels": unseen_labels,
            "seen_label_encoder": seen_encoder,
            "unseen_label_encoder": unseen_encoder,
            "seen_classes": set(seen_encoder.classes_.tolist()),
            "unseen_classes": set(unseen_encoder.classes_.tolist()),
            "evaluation_split": evaluation_split,
        }


def _parse_visibility_flag(value: Any) -> bool:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise TypeError(f"visibility_flags must decode to a mapping, got {type(value).__name__}")
    return bool(value.get("ontology_reference_label", False))


def _cell_keys_from_graph_obs(obs: pd.DataFrame) -> list[tuple[str, str]]:
    file_column = "sampled_h5ad_file" if "sampled_h5ad_file" in obs.columns else "dogma_source_file"
    required = {file_column, "dogma_original_obs_name"}
    missing = required.difference(obs.columns)
    if missing:
        raise KeyError(f"Graph metadata is missing fixed-protocol key columns: {sorted(missing)}")
    return list(
        zip(
            obs[file_column].astype(str).tolist(),
            obs["dogma_original_obs_name"].astype(str).tolist(),
        )
    )


def _cell_keys_from_artifact(nodes: pd.DataFrame) -> list[tuple[str, str]]:
    required = {"domain", "source_cell_id"}
    missing = required.difference(nodes.columns)
    if missing:
        raise KeyError(f"Frozen artifact is missing fixed-protocol key columns: {sorted(missing)}")
    return list(zip(nodes["domain"].astype(str).tolist(), nodes["source_cell_id"].astype(str).tolist()))


def load_fixed_optuna_protocol(
    graph_obs: pd.DataFrame,
    artifact_dir: Path,
) -> FixedOptunaProtocol:
    artifact_dir = Path(artifact_dir).resolve()
    nodes_path = artifact_dir / "nodes.parquet"
    manifest_path = artifact_dir / "manifest.json"
    if not nodes_path.exists() or not manifest_path.exists():
        raise FileNotFoundError(
            f"Expected nodes.parquet and manifest.json in fixed artifact directory: {artifact_dir}"
        )

    nodes = pd.read_parquet(nodes_path)
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    graph_keys = _cell_keys_from_graph_obs(graph_obs)
    artifact_keys = _cell_keys_from_artifact(nodes)
    if len(set(graph_keys)) != len(graph_keys):
        raise ValueError("Graph metadata cell keys are not unique.")
    if len(set(artifact_keys)) != len(artifact_keys):
        raise ValueError("Frozen artifact cell keys are not unique.")
    if len(graph_keys) != len(artifact_keys):
        raise ValueError(
            f"Graph/artifact cell count mismatch: graph={len(graph_keys)}, artifact={len(artifact_keys)}"
        )

    artifact_index = {key: index for index, key in enumerate(artifact_keys)}
    missing_keys = [key for key in graph_keys if key not in artifact_index]
    if missing_keys:
        raise ValueError(
            f"Could not map {len(missing_keys)} graph cells to the frozen artifact; first missing key={missing_keys[0]}"
        )
    graph_to_artifact = np.asarray([artifact_index[key] for key in graph_keys], dtype=np.int64)
    if len(np.unique(graph_to_artifact)) != len(graph_to_artifact):
        raise ValueError("Graph-to-artifact mapping is not one-to-one.")
    mapped_nodes = nodes.iloc[graph_to_artifact].reset_index(drop=True)

    for field in ("cell_type", "cell_type_ontology_term_id"):
        if field not in graph_obs.columns or field not in mapped_nodes.columns:
            raise KeyError(f"Missing label field required for mapping audit: {field}")
        graph_values = graph_obs[field].astype(str).to_numpy()
        artifact_values = mapped_nodes[field].astype(str).to_numpy()
        mismatch = np.flatnonzero(graph_values != artifact_values)
        if mismatch.size:
            idx = int(mismatch[0])
            raise ValueError(
                f"Mapped label mismatch for {field} at graph row {idx}: "
                f"graph={graph_values[idx]!r}, artifact={artifact_values[idx]!r}"
            )

    if "paper_split" not in mapped_nodes.columns:
        raise KeyError("Frozen artifact is missing paper_split.")
    split_values = mapped_nodes["paper_split"].astype(str).to_numpy()
    split_indices = {
        split: np.flatnonzero(split_values == split).astype(np.int64)
        for split in ("train", "validation", "test")
    }
    if sum(len(indices) for indices in split_indices.values()) != len(mapped_nodes):
        unexpected = sorted(set(split_values).difference(split_indices))
        raise ValueError(f"Unexpected or missing paper_split values: {unexpected}")

    if "visibility_flags" not in mapped_nodes.columns:
        raise KeyError("Frozen artifact is missing visibility_flags.")
    reference_mask = mapped_nodes["visibility_flags"].map(_parse_visibility_flag).to_numpy(dtype=bool)
    ontology_reference_indices = np.flatnonzero(reference_mask).astype(np.int64)

    seen_class_names = tuple(str(value) for value in manifest.get("seen_classes", []))
    unseen_class_names = tuple(str(value) for value in manifest.get("unseen_classes", []))
    if not seen_class_names or not unseen_class_names:
        raise ValueError("Frozen artifact manifest must declare non-empty seen_classes and unseen_classes.")
    overlap = set(seen_class_names).intersection(unseen_class_names)
    if overlap:
        raise ValueError(f"Seen and unseen class declarations overlap: {sorted(overlap)}")

    cell_type_names = mapped_nodes["cell_type"].astype(str).to_numpy()
    seen_mask = np.isin(cell_type_names, np.asarray(seen_class_names, dtype=object))
    unseen_mask = np.isin(cell_type_names, np.asarray(unseen_class_names, dtype=object))
    if not np.all(seen_mask | unseen_mask):
        missing_classes = sorted(set(cell_type_names[~(seen_mask | unseen_mask)].tolist()))
        raise ValueError(f"Cells outside manifest seen/unseen classes: {missing_classes}")
    if np.any(seen_mask & unseen_mask):
        raise ValueError("At least one cell belongs to both seen and unseen class declarations.")
    if np.any(reference_mask & unseen_mask):
        raise ValueError("Frozen artifact exposes ontology reference labels for zero-shot unseen cells.")

    benchmark = str(manifest.get("benchmark", "unknown"))
    expected_benchmarks = set(mapped_nodes.get("benchmark", pd.Series(dtype=str)).astype(str).tolist())
    if expected_benchmarks and expected_benchmarks != {benchmark}:
        raise ValueError(
            f"Manifest/node benchmark mismatch: manifest={benchmark}, nodes={sorted(expected_benchmarks)}"
        )

    ontology_ids = mapped_nodes["cell_type_ontology_term_id"].astype(str)
    class_to_id_counts = mapped_nodes.groupby("cell_type", observed=True)[
        "cell_type_ontology_term_id"
    ].nunique()
    if int(class_to_id_counts.max()) != 1:
        raise ValueError("A cell_type name maps to multiple ontology term IDs in the frozen artifact.")

    audit = {
        "artifact_dir": str(artifact_dir),
        "benchmark": benchmark,
        "n_cells": int(len(mapped_nodes)),
        "mapping_key": ["sampled_h5ad_file", "dogma_original_obs_name"],
        "mapping_is_bijective": True,
        "cell_type_labels_match": True,
        "ontology_labels_match": True,
        "paper_split_counts": {
            key: int(len(value)) for key, value in split_indices.items()
        },
        "ontology_reference_cells": int(reference_mask.sum()),
        "zero_shot_seen_cells": int(seen_mask.sum()),
        "zero_shot_unseen_cells": int(unseen_mask.sum()),
        "zero_shot_seen_name_classes": int(len(seen_class_names)),
        "zero_shot_unseen_name_classes": int(len(unseen_class_names)),
        "zero_shot_seen_ontology_classes": int(ontology_ids[seen_mask].nunique()),
        "zero_shot_unseen_ontology_classes": int(ontology_ids[unseen_mask].nunique()),
        "split_hash": str(manifest.get("split_hash", "")),
        "artifact_hash": str(manifest.get("artifact_hash", "")),
    }

    return FixedOptunaProtocol(
        artifact_dir=artifact_dir,
        benchmark=benchmark,
        train_indices=split_indices["train"],
        validation_indices=split_indices["validation"],
        test_indices=split_indices["test"],
        ontology_reference_indices=ontology_reference_indices,
        zero_shot_seen_indices=np.flatnonzero(seen_mask).astype(np.int64),
        zero_shot_unseen_indices=np.flatnonzero(unseen_mask).astype(np.int64),
        seen_class_names=seen_class_names,
        unseen_class_names=unseen_class_names,
        audit=audit,
    )


def write_fixed_protocol_audit(protocol: FixedOptunaProtocol, output_dir: Path) -> Path:
    output_path = Path(output_dir) / "fixed_protocol_audit.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(protocol.audit, handle, ensure_ascii=False, indent=2)
    return output_path
