#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/runs/dogma_optuna2500_3seed_pca100_go200_seed42_strict}"

usage() {
  cat <<'EOF'
Usage:
  launch_optuna2500_pca100_3seed.sh GRAPH GPU [TASK ...]

GRAPH is graph1, graph2, or graph3. TASK defaults to classification,
zero_shot, and clustering. Reusing OUTPUT_ROOT resumes each study.
EOF
}

if [[ $# -lt 2 ]]; then
  usage >&2
  exit 1
fi

GRAPH="$1"
GPU="$2"
shift 2
if [[ $# -gt 0 ]]; then
  TASKS=("$@")
else
  TASKS=(classification zero_shot clustering)
fi

DATA_ROOT="${ROOT_DIR}/../data"
GRAPH_PT="${DATA_ROOT}/datasets_sampled_leiden/graph_pt_pca100_go200/${GRAPH}.pt"
ARTIFACT="${ROOT_DIR}/runs/pca100_go200_dogma_20260726/${GRAPH}/frozen_transport_graph"
GRAPH_EXTRA_ARGS=()

case "${GRAPH}" in
  graph1|graph3)
    ONTOLOGY="${DATA_ROOT}/cl.owl"
    ;;
  graph2)
    ONTOLOGY="${DATA_ROOT}/hcao.owl"
    ;;
  *)
    echo "Unsupported graph: ${GRAPH}" >&2
    usage >&2
    exit 1
    ;;
esac
if [[ "${GRAPH}" == "graph3" ]]; then
  GRAPH_EXTRA_ARGS=(
    --extra --input-dir
    --extra "${DATA_ROOT}/datasets_sampled_leiden"
  )
fi

for required in "${PYTHON_BIN}" "${GRAPH_PT}" "${ONTOLOGY}" "${ARTIFACT}"; do
  if [[ ! -e "${required}" ]]; then
    echo "Missing required path: ${required}" >&2
    exit 1
  fi
done

mkdir -p "${OUTPUT_ROOT}/logs"
for task in "${TASKS[@]}"; do
  case "${task}" in
    classification|zero_shot|clustering) ;;
    *)
      echo "Unsupported task: ${task}" >&2
      exit 1
      ;;
  esac
  output_dir="${OUTPUT_ROOT}/${GRAPH}/${task}"
  log_file="${OUTPUT_ROOT}/logs/${GRAPH}_${task}.log"
  echo "[$(date -u +%FT%TZ)] starting ${GRAPH}/${task} on GPU ${GPU}"
  PYTHON_BIN="${PYTHON_BIN}" "${ROOT_DIR}/run_optuna_resume_task.sh" \
    --graph "${GRAPH}" \
    --task "${task}" \
    --n-trials 2500 \
    --output-dir "${output_dir}" \
    --gpu "${GPU}" \
    --log-file "${log_file}" \
    --checkpoint-every 10 \
    --stage1-repeats 3 \
    --stage2-top-k 20 \
    --stage2-repeats 3 \
    --stage3-top-k 5 \
    --stage3-repeats 10 \
    --classification-epochs 100 \
    --zero-shot-epochs 100 \
    --graph-pt "${GRAPH_PT}" \
    --ontology-owl-path "${ONTOLOGY}" \
    --extra --fixed-artifact-dir \
    --extra "${ARTIFACT}" \
    --extra --classification-selection-split \
    --extra validation \
    --extra --zero-shot-selection-split \
    --extra validation \
    --extra --clustering-selection-split \
    --extra validation \
    --extra --fixed-leiden-resolution \
    --extra 1.0 \
    --extra --clustering-score-mode \
    --extra ari \
    --extra --wide-search \
    "${GRAPH_EXTRA_ARGS[@]}"
  echo "[$(date -u +%FT%TZ)] completed ${GRAPH}/${task}"
done
