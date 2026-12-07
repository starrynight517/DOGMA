#!/usr/bin/env bash
# Launch one (graph, task) Optuna cell of the 3x3 grid.
#
# Same fixed-protocol contract as launch_optuna2500_3seed.sh (same frozen
# artifacts, same validation-only selection splits, same 3-seed Stage1
# repeats); the only differences are the trial target (2000) and that each
# (graph, task) cell is one process so all nine run concurrently.
#
# Usage: launch_optuna2000_grid9.sh GRAPH GPU TASK
# Reusing OUTPUT_ROOT resumes the study for that cell.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/runs/dogma_optuna2000_grid9_pca50_go200_hcao_seed42_strict}"
N_TRIALS="${N_TRIALS:-2000}"

usage() {
  cat <<'EOF'
Usage:
  launch_optuna2000_grid9.sh GRAPH GPU TASK

GRAPH is graph1, graph2, or graph3.
TASK  is classification, zero_shot, or clustering.
Env:  OUTPUT_ROOT, N_TRIALS (default 2000), PYTHON_BIN.
EOF
}

if [[ $# -ne 3 ]]; then
  usage >&2
  exit 1
fi

GRAPH="$1"
GPU="$2"
TASK="$3"

case "${TASK}" in
  classification|zero_shot|clustering) ;;
  *)
    echo "Unsupported task: ${TASK}" >&2
    usage >&2
    exit 1
    ;;
esac

DATA_ROOT="${ROOT_DIR}/../data"
GRAPH_PT="${DATA_ROOT}/datasets_sampled_leiden/graph_pt_pca50_go200/${GRAPH}.pt"
GRAPH_EXTRA_ARGS=()

case "${GRAPH}" in
  graph1)
    ONTOLOGY="${DATA_ROOT}/cl.owl"
    ARTIFACT="${ROOT_DIR}/runs/leakage_safe_pca50_go200_hcao_seed42/graph1/frozen_transport_graph"
    ;;
  graph2)
    ONTOLOGY="${DATA_ROOT}/hcao.owl"
    ARTIFACT="${ROOT_DIR}/runs/m2m4_graph2_screen/artifacts/annotate_k8_legacy_soft025/frozen_transport_graph"
    ;;
  graph3)
    ONTOLOGY="${DATA_ROOT}/cl.owl"
    ARTIFACT="${ROOT_DIR}/runs/m2m4_crossgraph/artifacts/graph3_annotate_k8_legacy_soft025_uniform/frozen_transport_graph"
    GRAPH_EXTRA_ARGS=(
      --extra --input-dir
      --extra "${DATA_ROOT}/datasets_sampled_leiden"
    )
    ;;
  *)
    echo "Unsupported graph: ${GRAPH}" >&2
    usage >&2
    exit 1
    ;;
esac

for required in "${PYTHON_BIN}" "${GRAPH_PT}" "${ONTOLOGY}" "${ARTIFACT}"; do
  if [[ ! -e "${required}" ]]; then
    echo "Missing required path: ${required}" >&2
    exit 1
  fi
done

mkdir -p "${OUTPUT_ROOT}/logs"

output_dir="${OUTPUT_ROOT}/${GRAPH}/${TASK}"
log_file="${OUTPUT_ROOT}/logs/${GRAPH}_${TASK}.log"
echo "[$(date -u +%FT%TZ)] starting ${GRAPH}/${TASK} on GPU ${GPU} (${N_TRIALS} trials)"

PYTHON_BIN="${PYTHON_BIN}" "${ROOT_DIR}/run_optuna_resume_task.sh" \
  --graph "${GRAPH}" \
  --task "${TASK}" \
  --n-trials "${N_TRIALS}" \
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

echo "[$(date -u +%FT%TZ)] completed ${GRAPH}/${TASK}"
