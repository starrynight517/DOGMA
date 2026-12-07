#!/usr/bin/env python3
"""Build the three final DOGMA PyG graphs from sampled PCA100 h5ad files."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import anndata as ad
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data


SCRIPT_PATH = Path(__file__).resolve()
WORKSPACE_ROOT = SCRIPT_PATH.parents[2]
DEFAULT_SAMPLE_ROOT = WORKSPACE_ROOT / "data" / "datasets_sampled_leiden"
DEFAULT_OUTPUT_DIR = DEFAULT_SAMPLE_ROOT / "graph_pt"
PCA_KEY = "X_scRNA_pca100"
PCA_UNS_KEY = "dogma_scRNA_pca100_json"


@dataclass(frozen=True)
class DomainSpec:
    name: str
    species: str
    organ: str | None
    sampled_h5ad: str
    raw_source_file: str


@dataclass(frozen=True)
class GraphSpec:
    name: str
    domain_kind: str
    domains: tuple[DomainSpec, ...]


GRAPH_SPECS: tuple[GraphSpec, ...] = (
    GraphSpec(
        "graph1",
        "species",
        (
            DomainSpec(
                "Pan_troglodytes",
                "Pan_troglodytes",
                None,
                "graph1/Chimpanzee.h5ad",
                "Chimpanzee.h5ad",
            ),
            DomainSpec(
                "Mus_musculus",
                "Mus_musculus",
                None,
                "graph1/Mus musculus.h5ad",
                "Mus musculus.h5ad",
            ),
            DomainSpec(
                "Callithrix_jacchus",
                "Callithrix_jacchus",
                None,
                "graph1/marmoset.h5ad",
                "sources/Marmoset_dlPFC.h5ad",
            ),
        ),
    ),
    GraphSpec(
        "graph2",
        "organ",
        (
            DomainSpec(
                "lung",
                "Homo_sapiens",
                "lung",
                "graph2/Lung.h5ad",
                "Lung.h5ad",
            ),
            DomainSpec(
                "small_intestine",
                "Homo_sapiens",
                "small_intestine",
                "graph2/Small Intestine.h5ad",
                "Small Intestine.h5ad",
            ),
            DomainSpec(
                "tongue",
                "Homo_sapiens",
                "tongue",
                "graph2/Tongue.h5ad",
                "Tongue.h5ad",
            ),
        ),
    ),
    GraphSpec(
        "graph3",
        "species",
        (
            DomainSpec(
                "Mus_musculus",
                "Mus_musculus",
                None,
                "graph3/Mouse_thymus.h5ad",
                "Mouse_thymus.h5ad",
            ),
            DomainSpec(
                "Macaca_mulatta",
                "Macaca_mulatta",
                None,
                "graph3/Macaque.h5ad",
                "Macaque.h5ad",
            ),
            DomainSpec(
                "Callithrix_jacchus",
                "Callithrix_jacchus",
                None,
                "graph3/Marmoset.h5ad",
                "Marmoset.h5ad",
            ),
            DomainSpec(
                "Homo_sapiens",
                "Homo_sapiens",
                None,
                "graph3/Human_blood.h5ad",
                "Human_blood.h5ad",
            ),
        ),
    ),
)


STANDARD_TEXT_FIELDS: tuple[str, ...] = (
    "species",
    "organ",
    "source_file",
    "cell_type",
    "cell_type_ontology_term_id",
    "tissue",
    "tissue_ontology_term_id",
    "development_stage",
    "development_stage_ontology_term_id",
    "sex",
    "sex_ontology_term_id",
    "assay",
    "assay_ontology_term_id",
    "disease",
    "disease_ontology_term_id",
    "donor_id",
    "leiden_cluster",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build graph1.pt, graph2.pt, and graph3.pt from sampled PCA100 cells"
    )
    parser.add_argument("--sample-root", type=Path, default=DEFAULT_SAMPLE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--graphs",
        nargs="*",
        choices=[spec.name for spec in GRAPH_SPECS],
        help="Optional subset of graphs to build",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def normalize_text(series: pd.Series) -> pd.Series:
    values = series.astype(object).where(series.notna(), "unknown").astype(str)
    return values.replace({"": "unknown", "nan": "unknown", "None": "unknown"})


def python_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if pd.isna(value):
        return None
    return value


def parse_pca_metadata(adata: ad.AnnData, path: Path) -> dict[str, Any]:
    if PCA_UNS_KEY not in adata.uns:
        raise KeyError(f"{path} is missing uns['{PCA_UNS_KEY}']")
    value = adata.uns[PCA_UNS_KEY]
    if not isinstance(value, str):
        value = str(value)
    metadata = json.loads(value)
    if int(metadata.get("components", -1)) != 100:
        raise ValueError(f"{path} does not contain PCA100 metadata")
    return metadata


def load_domain(
    graph_spec: GraphSpec,
    domain_spec: DomainSpec,
    domain_index: int,
    sample_root: Path,
) -> dict[str, Any]:
    path = sample_root / domain_spec.sampled_h5ad
    if not path.exists():
        raise FileNotFoundError(f"Missing sampled domain h5ad: {path}")

    backed = ad.read_h5ad(path, backed="r")
    if PCA_KEY not in backed.obsm:
        backed.file.close()
        raise KeyError(f"{path} is missing obsm['{PCA_KEY}']")
    features = np.asarray(backed.obsm[PCA_KEY][:], dtype=np.float32)
    obs = backed.obs.copy()
    pca_metadata = parse_pca_metadata(backed, path)
    backed.file.close()

    if features.shape != (len(obs), 100):
        raise ValueError(f"Unexpected PCA shape for {path}: {features.shape}")
    if not np.isfinite(features).all():
        raise ValueError(f"Non-finite PCA values found in {path}")
    if "dogma_original_row" not in obs.columns:
        raise KeyError(f"{path} is missing dogma_original_row provenance")
    if "dogma_leiden" not in obs.columns:
        raise KeyError(f"{path} is missing dogma_leiden labels")

    obs["species"] = np.full(len(obs), domain_spec.species, dtype=object)
    obs["organ"] = np.full(
        len(obs), domain_spec.organ or "not_applicable", dtype=object
    )
    obs["source_file"] = np.full(
        len(obs), domain_spec.raw_source_file, dtype=object
    )
    obs["original_cell_index"] = obs["dogma_original_row"].to_numpy(
        dtype=np.int64
    )
    obs["leiden_cluster"] = normalize_text(obs["dogma_leiden"])
    obs["domain"] = np.full(len(obs), domain_spec.name, dtype=object)
    obs["domain_index"] = np.full(len(obs), domain_index, dtype=np.int64)
    obs["sampled_h5ad_file"] = np.full(
        len(obs), domain_spec.sampled_h5ad, dtype=object
    )
    obs["sampled_h5ad_row"] = np.arange(len(obs), dtype=np.int64)

    for field in STANDARD_TEXT_FIELDS:
        if field not in obs.columns:
            obs[field] = "unknown"
        obs[field] = normalize_text(obs[field])

    group_row_start = int(pca_metadata["group_row_start"])
    group_row_end = int(pca_metadata["group_row_end"])
    if group_row_end - group_row_start != len(obs):
        raise ValueError(
            f"PKL row range mismatch for {path}: "
            f"[{group_row_start}, {group_row_end}) vs {len(obs)} cells"
        )

    return {
        "features": features,
        "obs": obs,
        "pca_metadata": pca_metadata,
        "raw_expression_pkl": str(pca_metadata["group_pkl"]),
        "raw_expression_pkl_start": group_row_start,
        "raw_expression_pkl_end": group_row_end,
        "graph_name": graph_spec.name,
        "domain_spec": domain_spec,
    }


def load_sampling_stats(sample_root: Path) -> dict[str, dict[str, Any]]:
    path = sample_root / "sampling_summary.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return {group["group_id"]: group for group in payload.get("groups", [])}


def group_id_for_domain(graph_name: str, domain: DomainSpec) -> str:
    if graph_name == "graph1":
        suffix = {
            "Pan_troglodytes": "chimpanzee",
            "Mus_musculus": "mouse",
            "Callithrix_jacchus": "marmoset",
        }[domain.species]
        return f"graph1_{suffix}"
    if graph_name == "graph2":
        if domain.organ is None:
            raise ValueError("graph2 domain is missing an organ label")
        return {
            "lung": "graph2_lung",
            "small_intestine": "graph2_small_intestine",
            "tongue": "graph2_tongue",
        }[domain.organ]
    suffix = {
        "Homo_sapiens": "human",
        "Macaca_mulatta": "macaque",
        "Callithrix_jacchus": "marmoset",
        "Mus_musculus": "mouse",
    }[domain.species]
    return f"graph3_{suffix}"


def build_graph(
    graph_spec: GraphSpec,
    sample_root: Path,
    sampling_stats: dict[str, dict[str, Any]],
) -> Data:
    all_features: list[np.ndarray] = []
    all_obs: list[pd.DataFrame] = []
    mapping_records: list[dict[str, Any]] = []
    domain_ranges: dict[str, dict[str, int]] = {}
    pkl_by_domain: dict[str, dict[str, Any]] = {}
    per_domain_stats: dict[str, dict[str, Any]] = {}
    graph_index = 0

    for domain_index, domain_spec in enumerate(graph_spec.domains):
        result = load_domain(
            graph_spec,
            domain_spec,
            domain_index,
            sample_root,
        )
        features = result["features"]
        obs = result["obs"].copy()
        start = graph_index
        end = start + len(obs)
        cell_ids = [f"{graph_spec.name}_cell_{idx:06d}" for idx in range(start, end)]
        obs["graph_index"] = np.arange(start, end, dtype=np.int64)
        obs["cell_id"] = cell_ids
        obs["pca_feature_dim"] = 100
        obs["feature_space"] = "post_sampling_scRNA_pca100"
        obs.index = pd.Index(cell_ids, name="cell_id")

        pkl_start = int(result["raw_expression_pkl_start"])
        for local_index, (_, row) in enumerate(obs.iterrows()):
            mapping_records.append(
                {
                    "graph_index": int(start + local_index),
                    "cell_id": cell_ids[local_index],
                    "domain": domain_spec.name,
                    "species": domain_spec.species,
                    "organ": domain_spec.organ,
                    "sampled_h5ad_file": domain_spec.sampled_h5ad,
                    "sampled_h5ad_row": int(local_index),
                    "raw_source_file": domain_spec.raw_source_file,
                    "original_cell_index": int(row["original_cell_index"]),
                    "original_obs_name": str(
                        row.get("dogma_original_obs_name", row.name)
                    ),
                    "raw_expression_pkl": result["raw_expression_pkl"],
                    "raw_expression_pkl_row": int(pkl_start + local_index),
                    "leiden_cluster": str(row["leiden_cluster"]),
                }
            )

        domain_ranges[domain_spec.name] = {
            "start": int(start),
            "end": int(end),
            "count": int(len(obs)),
        }
        pkl_by_domain[domain_spec.name] = {
            "file": result["raw_expression_pkl"],
            "start": int(result["raw_expression_pkl_start"]),
            "end": int(result["raw_expression_pkl_end"]),
        }
        group_id = group_id_for_domain(graph_spec.name, domain_spec)
        if group_id in sampling_stats:
            per_domain_stats[domain_spec.name] = sampling_stats[group_id]

        all_features.append(features)
        all_obs.append(obs)
        graph_index = end

    combined_features = np.vstack(all_features).astype(np.float32, copy=False)
    combined_obs = pd.concat(all_obs, axis=0, join="outer", sort=False)
    if len(combined_obs) != combined_features.shape[0]:
        raise RuntimeError("Feature and metadata row counts do not match")
    if not combined_obs.index.is_unique:
        raise RuntimeError("Generated graph cell IDs are not unique")
    if not np.array_equal(
        combined_obs["graph_index"].to_numpy(dtype=np.int64),
        np.arange(len(combined_obs), dtype=np.int64),
    ):
        raise RuntimeError("Graph indices are not contiguous")

    feature_tensor = torch.from_numpy(combined_features)
    domain_tensor = torch.from_numpy(
        combined_obs["domain_index"].to_numpy(dtype=np.int64)
    )
    leiden_keys = (
        combined_obs["domain"].astype(str)
        + ":"
        + combined_obs["leiden_cluster"].astype(str)
    )
    leiden_codes, leiden_labels = pd.factorize(leiden_keys, sort=False)

    graph_data = Data(
        x=feature_tensor,
        edge_index=torch.empty((2, 0), dtype=torch.long),
        num_nodes=int(len(combined_obs)),
    )
    graph_data.pca_x = feature_tensor
    graph_data.obs = combined_obs
    graph_data.cell_ids = combined_obs.index.astype(str).tolist()
    graph_data.graph_name = graph_spec.name
    graph_data.domain_kind = graph_spec.domain_kind
    graph_data.domain_names = [domain.name for domain in graph_spec.domains]
    graph_data.domain_index = domain_tensor
    graph_data.leiden_index = torch.from_numpy(leiden_codes.astype(np.int64))
    graph_data.leiden_labels = leiden_labels.astype(str).tolist()
    graph_data.domain_cell_ranges = domain_ranges
    graph_data.feature_space = "post_sampling_scRNA_pca100"
    graph_data.feature_dim = 100
    graph_data.feature_slices = {"pca": [0, 100]}
    graph_data.source_files = [domain.raw_source_file for domain in graph_spec.domains]
    graph_data.sampled_h5ad_files = [
        domain.sampled_h5ad for domain in graph_spec.domains
    ]
    graph_data.raw_expression_pkl_by_domain = pkl_by_domain
    graph_data.raw_h5ad_mapping = mapping_records
    graph_data.cell_id_mapping = {
        "cell_id_to_index": {
            cell_id: int(index)
            for index, cell_id in enumerate(graph_data.cell_ids)
        },
        "index_to_cell_id": {
            int(index): cell_id
            for index, cell_id in enumerate(graph_data.cell_ids)
        },
    }
    graph_data.cell_metadata = {
        column: [python_scalar(value) for value in combined_obs[column].tolist()]
        for column in combined_obs.columns
    }
    graph_data.per_domain_sampling_stats = per_domain_stats
    graph_data.sampling_params = {
        "target_cells_per_domain": 2500,
        "pca_components": 100,
        "pca_key": PCA_KEY,
        "edge_state": "edgeless",
    }

    if graph_spec.domain_kind == "species":
        graph_data.species_cell_ranges = domain_ranges
        graph_data.species_mapping = {
            "species_list": graph_data.domain_names,
            "species_to_index": {
                name: index for index, name in enumerate(graph_data.domain_names)
            },
            "index_to_species": {
                index: name for index, name in enumerate(graph_data.domain_names)
            },
        }
    else:
        graph_data.organ_cell_ranges = domain_ranges
        graph_data.species_cell_ranges = {
            "Homo_sapiens": {
                "start": 0,
                "end": int(len(combined_obs)),
                "count": int(len(combined_obs)),
            }
        }
        graph_data.organ_mapping = {
            "organ_list": graph_data.domain_names,
            "organ_to_index": {
                name: index for index, name in enumerate(graph_data.domain_names)
            },
            "index_to_organ": {
                index: name for index, name in enumerate(graph_data.domain_names)
            },
            "organ_to_species": {
                name: "Homo_sapiens" for name in graph_data.domain_names
            },
        }
    return graph_data


def save_and_verify_graph(
    graph_data: Data,
    output_path: Path,
    overwrite: bool,
) -> dict[str, Any]:
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output_path}; pass --overwrite")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    if temporary.exists():
        temporary.unlink()
    torch.save(graph_data, temporary)
    os.replace(temporary, output_path)

    loaded = torch.load(output_path, map_location="cpu", weights_only=False)
    if not isinstance(loaded, Data):
        raise TypeError(f"Saved object is not a PyG Data instance: {type(loaded)}")
    if loaded.x.shape != (loaded.num_nodes, 100):
        raise ValueError(f"Invalid loaded feature shape: {tuple(loaded.x.shape)}")
    if loaded.pca_x.shape != loaded.x.shape or not torch.equal(
        loaded.x, loaded.pca_x
    ):
        raise ValueError("Loaded x and pca_x are inconsistent")
    if loaded.edge_index.shape != (2, 0):
        raise ValueError("Expected an edgeless graph")
    if not torch.isfinite(loaded.x).all():
        raise ValueError("Loaded graph has non-finite PCA features")
    if len(loaded.obs) != loaded.num_nodes or len(loaded.raw_h5ad_mapping) != loaded.num_nodes:
        raise ValueError("Loaded graph metadata length mismatch")

    return {
        "graph": str(loaded.graph_name),
        "output_file": str(output_path),
        "nodes": int(loaded.num_nodes),
        "features": list(loaded.x.shape),
        "edges": int(loaded.edge_index.shape[1]),
        "domain_kind": str(loaded.domain_kind),
        "domain_ranges": loaded.domain_cell_ranges,
        "leiden_communities": int(len(loaded.leiden_labels)),
        "bytes": int(output_path.stat().st_size),
    }


def write_summary(results: Sequence[dict[str, Any]], output_dir: Path) -> None:
    payload = {
        "format": "torch_geometric.data.Data",
        "feature_space": "post_sampling_scRNA_pca100",
        "edge_state": "edgeless",
        "graphs": list(results),
    }
    (output_dir / "graph_pt_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Final sampled DOGMA graph tensors",
        "",
        "Each PT is a torch_geometric.data.Data object. `x` and `pca_x` are",
        "identical float32 PCA100 node features; `edge_index` is empty until the",
        "DOGMA edge-construction stage. `obs` and `raw_h5ad_mapping` preserve cell",
        "metadata and original-expression provenance.",
        "",
        "| Graph | Nodes | Feature shape | Domains |",
        "| --- | ---: | --- | --- |",
    ]
    for result in results:
        domains = ", ".join(
            f"{name}={values['count']}"
            for name, values in result["domain_ranges"].items()
        )
        lines.append(
            f"| {result['graph']} | {result['nodes']} | "
            f"{tuple(result['features'])} | {domains} |"
        )
    lines.append("")
    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")

    root_readme = output_dir.parent / "README.md"
    start_marker = "<!-- final-graph-pt:start -->"
    end_marker = "<!-- final-graph-pt:end -->"
    root_lines = [
        start_marker,
        "## Final graph PTs",
        "",
        "The final model inputs are exactly three PyG files under `graph_pt/`:",
        "",
    ]
    for result in results:
        root_lines.append(
            f"- `{result['graph']}.pt`: {result['nodes']:,} cells, "
            f"`x.shape == {tuple(result['features'])}`"
        )
    root_lines.extend(
        [
            "",
            "In every PT, `x` and `pca_x` are PCA100 features; `obs` stores",
            "combined metadata and `raw_h5ad_mapping` preserves original-expression",
            "provenance. `edge_index` is empty for the later DOGMA edge-building stage.",
            end_marker,
        ]
    )
    existing = root_readme.read_text(encoding="utf-8") if root_readme.exists() else ""
    if start_marker in existing and end_marker in existing:
        prefix = existing.split(start_marker, 1)[0].rstrip()
        suffix = existing.split(end_marker, 1)[1].lstrip("\n")
        existing = prefix + ("\n\n" if prefix else "") + suffix
    separator = "\n\n" if existing.strip() else ""
    root_readme.write_text(
        existing.rstrip() + separator + "\n".join(root_lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    selected = set(args.graphs or [spec.name for spec in GRAPH_SPECS])
    specs = [spec for spec in GRAPH_SPECS if spec.name in selected]
    if not specs:
        raise ValueError("No graphs selected")
    sampling_stats = load_sampling_stats(args.sample_root)
    results: list[dict[str, Any]] = []
    for graph_spec in specs:
        print(f"Building {graph_spec.name}...", flush=True)
        graph_data = build_graph(graph_spec, args.sample_root, sampling_stats)
        result = save_and_verify_graph(
            graph_data,
            args.output_dir / f"{graph_spec.name}.pt",
            args.overwrite,
        )
        results.append(result)
        print(
            f"  {graph_spec.name}: nodes={result['nodes']}, "
            f"x={tuple(result['features'])}, domains={result['domain_ranges']}",
            flush=True,
        )
    write_summary(results, args.output_dir)
    print(f"Done: {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
