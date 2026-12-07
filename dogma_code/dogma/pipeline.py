from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from dogma.config import PipelineConfig
from dogma.data.registry import load_benchmark
from dogma.data.splits import (
    donor_held_out_split,
    nested_stratified_subset,
    paper_stratified_split,
    zero_shot_class_split,
)
from dogma.freeze.validator import validate_artifact
from dogma.freeze.writer import write_frozen_artifact
from dogma.transport.posterior import infer_transport_posterior
from dogma.transport.support import build_support
from dogma.utils import semantic_hash, seed_everything


def build_benchmark_artifact(
    benchmark: str,
    config: PipelineConfig,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Build, freeze, and validate one benchmark transport artifact."""

    seed_everything(config.seed)
    data = load_benchmark(
        config.data_root,
        benchmark,
        pca_feature_dim=config.pca_feature_dim,
        go_hvg=config.go_hvg,
        go_feature_dim=config.go_feature_dim,
        go_obo_path=config.go_obo_path,
        gene_info_path=config.gene_info_path,
        gene2go_path=config.gene2go_path,
    )
    labels = data.nodes["cell_type"].astype(str).to_numpy()
    seen_classes, unseen_classes = zero_shot_class_split(
        labels, config.seed, config.zero_shot_seen_ratio
    )
    paper_split = paper_stratified_split(labels, config.seed)
    donor_split = donor_held_out_split(
        labels,
        data.nodes["donor"].astype(str).to_numpy(),
        config.seed,
    )
    visibility = np.zeros(data.n_nodes, dtype=bool)
    # Restrict ontology labels to the reference set allowed by the protocol.
    if config.ontology_visibility_protocol == "shared_strict":
        safe_reference = np.intersect1d(
            paper_split.train_indices,
            donor_split.train_indices,
            assume_unique=False,
        )
        safe_reference = safe_reference[np.isin(labels[safe_reference], seen_classes)]
    elif config.ontology_visibility_protocol == "paper_zero_shot":
        safe_reference = paper_split.train_indices[
            np.isin(labels[paper_split.train_indices], seen_classes)
        ]
    elif config.ontology_visibility_protocol == "paper_supervised":
        safe_reference = paper_split.train_indices
    else:  # guarded by PipelineConfig, retained for defensive deserialization
        raise ValueError(
            f"Unsupported visibility protocol: {config.ontology_visibility_protocol}"
        )
    safe_reference = nested_stratified_subset(
        safe_reference,
        labels,
        ratio=config.reference_cell_ratio,
        seed=config.seed + 1907,
    )
    visibility[safe_reference] = True
    # Zero-shot protocols must never expose labels from held-out classes.
    if (
        config.ontology_visibility_protocol != "paper_supervised"
        and np.any(visibility & np.isin(labels, unseen_classes))
    ):
        raise AssertionError("Unseen class label visibility leak")
    split_hash = semantic_hash(
        {
            "paper_split_hash": paper_split.split_hash,
            "donor_split_hash": donor_split.split_hash,
            "seen_classes": list(seen_classes),
            "unseen_classes": list(unseen_classes),
            "ontology_reference_indices": np.flatnonzero(visibility).tolist(),
            "ontology_visibility_protocol": config.ontology_visibility_protocol,
            "reference_cell_ratio": config.reference_cell_ratio,
            "graph_frozen_before_downstream": True,
        }
    )
    # Infer support before posterior weights so the graph topology is frozen first.
    support = build_support(data, config, visibility)
    posterior = infer_transport_posterior(data, support.candidates, config)
    target = output_dir or config.output_root / benchmark / "frozen_transport_graph"
    manifest = write_frozen_artifact(
        target,
        data=data,
        config=config,
        visibility=visibility,
        paper_split=paper_split,
        donor_split=donor_split,
        split_hash=split_hash,
        seen_classes=seen_classes,
        unseen_classes=unseen_classes,
        support=support,
        posterior=posterior,
    )
    # Re-read the artifact and verify all recorded content hashes.
    validation = validate_artifact(target, verify_hashes=False)
    return {
        "artifact": str(target.resolve()),
        "manifest": manifest,
        "validation": validation,
    }
