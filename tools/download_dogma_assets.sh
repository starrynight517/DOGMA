#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_ROOT="$(cd "${ROOT_DIR}/.." && pwd)"
DATA_ROOT="${DOGMA_DATA_ROOT:-${PACKAGE_ROOT}/data}"
PYTHON_BIN="${DOGMA_PYTHON:-python3}"
REFERENCE_DIR="${DATA_ROOT}/references"
COLLECTION_DIR="${REFERENCE_DIR}/cellxgene-collections"
MANIFEST_TMP="${REFERENCE_DIR}/latest-assets.tsv.tmp"
MANIFEST="${REFERENCE_DIR}/latest-assets.tsv"

mkdir -p \
  "${DATA_ROOT}/datasets/graph1/sources" \
  "${DATA_ROOT}/datasets/graph2" \
  "${DATA_ROOT}/datasets/graph3" \
  "${DATA_ROOT}/dogma_code/graph2" \
  "${DATA_ROOT}/resources/go" \
  "${COLLECTION_DIR}"

printf 'kind\tcollection_id\tdataset_id\tversion_id\tcell_count\tfeature_count\tbytes\turl\tdestination\ttitle\n' > "${MANIFEST_TMP}"

download_exact() {
  local url="$1"
  local destination="$2"
  local expected_size="$3"
  local partial="${destination}.part"
  local partial_url="${partial}.url"
  local actual_size

  if [[ -f "${destination}" ]]; then
    actual_size="$(stat -c %s "${destination}")"
    if [[ "${actual_size}" == "${expected_size}" ]]; then
      echo "[skip] ${destination} (${actual_size} bytes)"
      return 0
    fi
    echo "[replace] ${destination} is not the current asset (${actual_size} != ${expected_size})"
  fi

  if [[ -f "${partial}" ]]; then
    if [[ ! -f "${partial_url}" ]] || [[ "$(<"${partial_url}")" != "${url}" ]]; then
      echo "[discard] partial file belongs to a different asset: ${partial}"
      rm -f -- "${partial}" "${partial_url}"
    fi
  fi
  printf '%s' "${url}" > "${partial_url}"

  echo "[download] ${url}"
  curl \
    --fail \
    --location \
    --continue-at - \
    --retry 10 \
    --retry-all-errors \
    --connect-timeout 30 \
    --output "${partial}" \
    "${url}"

  actual_size="$(stat -c %s "${partial}")"
  if [[ "${actual_size}" != "${expected_size}" ]]; then
    echo "[error] Downloaded size mismatch: ${partial} (${actual_size}, expected ${expected_size})" >&2
    return 1
  fi
  mv -f -- "${partial}" "${destination}"
  rm -f -- "${partial_url}"
  echo "[done] ${destination} (${actual_size} bytes)"
}

download_current() {
  local url="$1"
  local destination="$2"
  local validator="$3"
  local partial="${destination}.current.part"

  echo "[download current] ${url}"
  curl \
    --fail \
    --location \
    --retry 10 \
    --retry-all-errors \
    --connect-timeout 30 \
    --output "${partial}" \
    "${url}"

  if [[ ! -s "${partial}" ]]; then
    echo "[error] Empty download: ${partial}" >&2
    return 1
  fi
  if [[ "${validator}" == "gzip" ]]; then
    gzip -t "${partial}"
  fi
  mv -f -- "${partial}" "${destination}"
  echo "[done] ${destination} ($(stat -c %s "${destination}") bytes)"
}

download_ncbi_gene_resources() {
  local resource_dir="${DATA_ROOT}/resources/go"
  local state_dir="${resource_dir}/ncbi-datasets"
  local refresh_args=()

  mkdir -p "${state_dir}"
  if [[ "${DOGMA_REFRESH_NCBI:-0}" == "1" ]]; then
    refresh_args+=(--refresh)
  elif [[ "${DOGMA_REUSE_NCBI:-0}" != "1" ]]; then
    refresh_args+=(--refresh-complete)
  fi
  "${PYTHON_BIN}" \
    "${ROOT_DIR}/download_ncbi_gene_resources.py" \
    --database "${state_dir}/ncbi-gene-subset.sqlite3" \
    --gene-info "${resource_dir}/gene_info.gz" \
    --gene2go "${resource_dir}/gene2go.gz" \
    --provenance "${REFERENCE_DIR}/ncbi-datasets-subset.tsv" \
    --workers 3 \
    "${refresh_args[@]}"
  gzip -t "${resource_dir}/gene_info.gz"
  gzip -t "${resource_dir}/gene2go.gz"
}

wait_batch() {
  local label="$1"
  shift
  local status=0
  local pid

  for pid in "$@"; do
    if ! wait "${pid}"; then
      status=1
    fi
  done
  if [[ "${status}" != "0" ]]; then
    echo "[error] One or more downloads failed in batch: ${label}" >&2
    return "${status}"
  fi
  echo "[batch complete] ${label}"
}

fetch_collection() {
  local collection_id="$1"
  local output="${COLLECTION_DIR}/${collection_id}.json"
  local temporary="${output}.tmp"

  curl --fail --silent --show-error --location \
    "https://api.cellxgene.cziscience.com/curation/v1/collections/${collection_id}" \
    --output "${temporary}"
  python3 -c 'import json,sys; json.load(open(sys.argv[1]))' "${temporary}"
  mv -f -- "${temporary}" "${output}"
}

download_cellxgene() {
  local collection_id="$1"
  local dataset_id="$2"
  local destination="$3"
  local collection_json="${COLLECTION_DIR}/${collection_id}.json"
  local metadata
  local version_id url size cell_count feature_count title

  metadata="$(python3 - "${collection_json}" "${dataset_id}" <<'PY'
import json
import sys

collection_path, dataset_id = sys.argv[1:]
with open(collection_path, encoding="utf-8") as handle:
    collection = json.load(handle)
dataset = next((item for item in collection["datasets"] if item["dataset_id"] == dataset_id), None)
if dataset is None:
    raise SystemExit(f"Dataset {dataset_id} not found in {collection_path}")
asset = next((item for item in dataset.get("assets", []) if item["filetype"] == "H5AD"), None)
if asset is None:
    raise SystemExit(f"No H5AD asset found for dataset {dataset_id}")
title = str(dataset.get("title", "")).replace("\t", " ").replace("\n", " ")
print("\t".join(map(str, (
    dataset["dataset_version_id"],
    asset["url"],
    asset["filesize"],
    dataset.get("cell_count", ""),
    dataset.get("feature_count", ""),
    title,
))))
PY
)"
  IFS=$'\t' read -r version_id url size cell_count feature_count title <<< "${metadata}"

  download_exact "${url}" "${destination}" "${size}"
  printf 'cellxgene\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "${collection_id}" "${dataset_id}" "${version_id}" "${cell_count}" "${feature_count}" \
    "${size}" "${url}" "${destination}" "${title}" >> "${MANIFEST_TMP}"
}

# Refresh the public collection metadata so each run resolves the latest asset.
collection_ids=(
  367d95c0-0eb0-4dae-8276-9407239421ee
  886ff63c-af9e-4fcc-9c51-64a92cb6fd48
  e1fa9900-3fc9-4b57-9dce-c95724c88716
  e5f58829-1a66-40b5-a624-9046778e74f5
  4dca242c-d302-4dba-a68f-4c61e7bad553
  7e216a15-82df-46ee-b454-d0261d99e5f5
)
for collection_id in "${collection_ids[@]}"; do
  fetch_collection "${collection_id}"
done

pids=()
download_cellxgene e1fa9900-3fc9-4b57-9dce-c95724c88716 070b36c0-773a-45d7-ac44-92f690aee9ca "${DATA_ROOT}/datasets/graph1/Chimpanzee.h5ad" & pids+=("$!")
download_cellxgene 886ff63c-af9e-4fcc-9c51-64a92cb6fd48 0e1c7067-8833-4f54-8847-ad7d33d09c10 "${DATA_ROOT}/datasets/graph1/Mus musculus.h5ad" & pids+=("$!")
download_cellxgene e1fa9900-3fc9-4b57-9dce-c95724c88716 85128368-027a-4681-8abc-b1f6bd31a33b "${DATA_ROOT}/datasets/graph1/sources/Marmoset_dlPFC.h5ad" & pids+=("$!")
download_cellxgene 367d95c0-0eb0-4dae-8276-9407239421ee 787138a6-a421-444e-8ae5-537c1842e70c "${DATA_ROOT}/datasets/graph1/sources/Marmoset_M1_non_neuron.h5ad" & pids+=("$!")
wait_batch "graph1" "${pids[@]}"

pids=()
download_cellxgene e5f58829-1a66-40b5-a624-9046778e74f5 0d2ee4ac-05ee-40b2-afb6-ebb584caa867 "${DATA_ROOT}/datasets/graph2/Lung.h5ad" & pids+=("$!")
download_cellxgene e5f58829-1a66-40b5-a624-9046778e74f5 a357414d-2042-4eb5-95f0-c58604a18bdd "${DATA_ROOT}/datasets/graph2/Small Intestine.h5ad" & pids+=("$!")
download_cellxgene e5f58829-1a66-40b5-a624-9046778e74f5 55cf0ea3-9d2b-4294-871e-bb4b49a79fc7 "${DATA_ROOT}/datasets/graph2/Tongue.h5ad" & pids+=("$!")
wait_batch "graph2" "${pids[@]}"

pids=()
download_cellxgene 7e216a15-82df-46ee-b454-d0261d99e5f5 8d819c30-9759-41b4-9871-8acddfadb0bc "${DATA_ROOT}/datasets/graph3/Mouse_thymus.h5ad" & pids+=("$!")
download_cellxgene 4dca242c-d302-4dba-a68f-4c61e7bad553 e374c7eb-d99f-4196-adb3-726eb89a37d1 "${DATA_ROOT}/datasets/graph3/Macaque.h5ad" & pids+=("$!")
download_cellxgene 4dca242c-d302-4dba-a68f-4c61e7bad553 b7a0cd4e-77c2-4ae6-9eb7-8945e27e93b8 "${DATA_ROOT}/datasets/graph3/Marmoset.h5ad" & pids+=("$!")
download_cellxgene e5f58829-1a66-40b5-a624-9046778e74f5 983d5ec9-40e8-4512-9e65-a572a9c486cb "${DATA_ROOT}/datasets/graph3/Human_blood.h5ad" & pids+=("$!")
wait_batch "graph3" "${pids[@]}"

# Resolve the latest CL release and use rolling/current endpoints for other resources.
cl_metadata="$(curl --fail --silent --show-error --location \
  https://api.github.com/repos/obophenotype/cell-ontology/releases/latest | \
  python3 -c 'import json,sys; r=json.load(sys.stdin); a=next(x for x in r["assets"] if x["name"]=="cl.owl"); print(r["tag_name"], a["browser_download_url"], a["size"], sep="\t")')"
IFS=$'\t' read -r cl_version cl_url cl_size <<< "${cl_metadata}"
download_exact "${cl_url}" "${DATA_ROOT}/cl.owl" "${cl_size}"
printf 'ontology\t\t\t%s\t\t\t%s\t%s\t%s\tCell Ontology\n' \
  "${cl_version}" "${cl_size}" "${cl_url}" "${DATA_ROOT}/cl.owl" >> "${MANIFEST_TMP}"

pids=()
download_current "https://raw.githubusercontent.com/HumanCellAtlas/ontology/master/hcao.owl" "${DATA_ROOT}/hcao.owl" plain & pids+=("$!")
download_current "https://current.geneontology.org/ontology/go-basic.obo" "${DATA_ROOT}/dogma_code/graph2/go-basic.obo" plain & pids+=("$!")
wait_batch "current ontologies" "${pids[@]}"

download_ncbi_gene_resources
echo "[batch complete] current NCBI Gene resources for DOGMA taxids"

ln -sfn "data/resources/go/gene_info.gz" "${PACKAGE_ROOT}/gene_info.gz"
ln -sfn "data/resources/go/gene2go.gz" "${PACKAGE_ROOT}/gene2go.gz"
ln -sfn "go-basic.obo" "${DATA_ROOT}/dogma_code/graph2/go.obo"
ln -sfn "sources/Marmoset_dlPFC.h5ad" "${DATA_ROOT}/datasets/graph1/marmoset.h5ad"
ln -sfn "Mouse_thymus.h5ad" "${DATA_ROOT}/datasets/graph3/923309a3-7264-4387-b544-d6e451fba142.h5ad"
ln -sfn "Human_blood.h5ad" "${DATA_ROOT}/datasets/graph3/b225ee37-5e06-4e49-9c25-c3d7b5008dab.h5ad"

"${PYTHON_BIN}" \
  "${ROOT_DIR}/validate_dogma_resources.py" \
  "${PACKAGE_ROOT}"

printf 'ontology\t\t\tcurrent\t\t\t%s\t%s\t%s\tHCAO\n' \
  "$(stat -c %s "${DATA_ROOT}/hcao.owl")" \
  "https://raw.githubusercontent.com/HumanCellAtlas/ontology/master/hcao.owl" \
  "${DATA_ROOT}/hcao.owl" >> "${MANIFEST_TMP}"
printf 'ontology\t\t\tcurrent\t\t\t%s\t%s\t%s\tGene Ontology go-basic\n' \
  "$(stat -c %s "${DATA_ROOT}/dogma_code/graph2/go-basic.obo")" \
  "https://current.geneontology.org/ontology/go-basic.obo" \
  "${DATA_ROOT}/dogma_code/graph2/go-basic.obo" >> "${MANIFEST_TMP}"
printf 'ncbi\t\t\tcurrent-v2-api\t\t\t%s\t%s\t%s\tNCBI gene_info-compatible DOGMA taxon subset\n' \
  "$(stat -c %s "${DATA_ROOT}/resources/go/gene_info.gz")" \
  "https://api.ncbi.nlm.nih.gov/datasets/v2/gene/dataset_report" \
  "${DATA_ROOT}/resources/go/gene_info.gz" >> "${MANIFEST_TMP}"
printf 'ncbi\t\t\tcurrent-v2-api\t\t\t%s\t%s\t%s\tNCBI gene2go-compatible DOGMA taxon subset\n' \
  "$(stat -c %s "${DATA_ROOT}/resources/go/gene2go.gz")" \
  "https://api.ncbi.nlm.nih.gov/datasets/v2/gene/dataset_report" \
  "${DATA_ROOT}/resources/go/gene2go.gz" >> "${MANIFEST_TMP}"

mv -f -- "${MANIFEST_TMP}" "${MANIFEST}"
date --iso-8601=seconds > "${REFERENCE_DIR}/downloaded-at.txt"

echo "All current DOGMA assets downloaded."
