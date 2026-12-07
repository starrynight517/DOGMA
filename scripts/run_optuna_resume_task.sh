#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CODE_DIR="${ROOT_DIR}/dogma_code"
RUN_LOG_DIR="${ROOT_DIR}/run_logs"

usage() {
  cat <<'EOF'
Usage:
  run_optuna_resume_task.sh --graph {graph1|graph2|graph3} --task {classification|zero_shot|clustering|all} --n-trials N --output-dir DIR [options]

Required:
  --graph GRAPH              graph1 | graph2 | graph3
  --task TASK                classification | zero_shot | clustering | all
  --n-trials N               target total Stage1 trials
  --output-dir DIR           output directory reused for resume

Optional:
  --gpu ID                   CUDA_VISIBLE_DEVICES value, default: unset
  --log-file PATH            tee stdout/stderr to a log file
  --checkpoint-every N       write progress/trials.csv every N finished trials, default: 10
  --stage1-repeats N         optional Stage1 repeated-evaluation seed count
  --stage2-top-k N           default: 20
  --stage2-repeats N         default: 3
  --stage3-top-k N           default: 5
  --stage3-repeats N         default: 10
  --graph-pt PATH            override default graph pt
  --ontology-owl-path PATH   override default ontology owl
  --quick-eval               pass through quick eval
  --classification-epochs N  pass through
  --zero-shot-epochs N       pass through
  --extra ARG                append one extra raw argument; may be repeated

Notes:
  - Resume works only when you reuse the same --output-dir.
  - graph1 defaults to the GO250 edgeless graph.
  - graph1/graph3 default to cl.owl, graph2 defaults to hcao.owl.
EOF
}

GRAPH=""
TASK=""
N_TRIALS=""
OUTPUT_DIR=""
GPU_ID=""
LOG_FILE=""
CHECKPOINT_EVERY="10"
STAGE2_TOP_K="20"
STAGE2_REPEATS="3"
STAGE3_TOP_K="5"
STAGE3_REPEATS="10"
STAGE1_REPEATS=""
QUICK_EVAL=0
CLASSIFICATION_EPOCHS=""
ZERO_SHOT_EPOCHS=""
GRAPH_PT_OVERRIDE=""
ONTOLOGY_OWL_OVERRIDE=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --graph)
      GRAPH="${2:-}"
      shift 2
      ;;
    --task)
      TASK="${2:-}"
      shift 2
      ;;
    --n-trials)
      N_TRIALS="${2:-}"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="${2:-}"
      shift 2
      ;;
    --gpu)
      GPU_ID="${2:-}"
      shift 2
      ;;
    --log-file)
      LOG_FILE="${2:-}"
      shift 2
      ;;
    --checkpoint-every)
      CHECKPOINT_EVERY="${2:-}"
      shift 2
      ;;
    --stage2-top-k)
      STAGE2_TOP_K="${2:-}"
      shift 2
      ;;
    --stage1-repeats)
      STAGE1_REPEATS="${2:-}"
      shift 2
      ;;
    --stage2-repeats)
      STAGE2_REPEATS="${2:-}"
      shift 2
      ;;
    --stage3-top-k)
      STAGE3_TOP_K="${2:-}"
      shift 2
      ;;
    --stage3-repeats)
      STAGE3_REPEATS="${2:-}"
      shift 2
      ;;
    --quick-eval)
      QUICK_EVAL=1
      shift
      ;;
    --graph-pt)
      GRAPH_PT_OVERRIDE="${2:-}"
      shift 2
      ;;
    --ontology-owl-path)
      ONTOLOGY_OWL_OVERRIDE="${2:-}"
      shift 2
      ;;
    --classification-epochs)
      CLASSIFICATION_EPOCHS="${2:-}"
      shift 2
      ;;
    --zero-shot-epochs)
      ZERO_SHOT_EPOCHS="${2:-}"
      shift 2
      ;;
    --extra)
      EXTRA_ARGS+=("${2:-}")
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ -z "${GRAPH}" || -z "${TASK}" || -z "${N_TRIALS}" || -z "${OUTPUT_DIR}" ]]; then
  usage >&2
  exit 1
fi

case "${GRAPH}" in
  graph1)
    SCRIPT_PATH="${CODE_DIR}/graph1/optuna_graph1_optimization.py"
    GRAPH_PT="${ROOT_DIR}/graph1/graph_from_h5ad_go_features/edgeless_cell_graph.pt"
    ONTOLOGY_OWL="${ROOT_DIR}/cl.owl"
    ;;
  graph2)
    SCRIPT_PATH="${CODE_DIR}/graph2/optuna_graph2_optimization.py"
    GRAPH_PT=""
    ONTOLOGY_OWL="${ROOT_DIR}/hcao.owl"
    ;;
  graph3)
    SCRIPT_PATH="${CODE_DIR}/graph3/optuna_graph3_optimization.py"
    GRAPH_PT=""
    ONTOLOGY_OWL="${ROOT_DIR}/cl.owl"
    ;;
  *)
    echo "Unsupported --graph: ${GRAPH}" >&2
    exit 1
    ;;
esac

if [[ -n "${GRAPH_PT_OVERRIDE}" ]]; then
  GRAPH_PT="${GRAPH_PT_OVERRIDE}"
fi

if [[ -n "${ONTOLOGY_OWL_OVERRIDE}" ]]; then
  ONTOLOGY_OWL="${ONTOLOGY_OWL_OVERRIDE}"
fi

mkdir -p "${RUN_LOG_DIR}"
mkdir -p "$(dirname "${OUTPUT_DIR}")"

CMD=(
  "${PYTHON_BIN}" -u "${SCRIPT_PATH}"
  --single-task "${TASK}"
  --n-trials "${N_TRIALS}"
  --output-dir "${OUTPUT_DIR}"
  --checkpoint-every "${CHECKPOINT_EVERY}"
  --stage2-top-k "${STAGE2_TOP_K}"
  --stage2-repeats "${STAGE2_REPEATS}"
  --stage3-top-k "${STAGE3_TOP_K}"
  --stage3-repeats "${STAGE3_REPEATS}"
  --ontology-owl-path "${ONTOLOGY_OWL}"
)

if [[ -n "${GRAPH_PT}" ]]; then
  CMD+=(--graph-pt "${GRAPH_PT}")
fi

if [[ "${QUICK_EVAL}" == "1" ]]; then
  CMD+=(--quick-eval)
fi

if [[ -n "${STAGE1_REPEATS}" ]]; then
  CMD+=(--stage1-repeats "${STAGE1_REPEATS}")
fi

if [[ -n "${CLASSIFICATION_EPOCHS}" ]]; then
  CMD+=(--classification-epochs "${CLASSIFICATION_EPOCHS}")
fi

if [[ -n "${ZERO_SHOT_EPOCHS}" ]]; then
  CMD+=(--zero-shot-epochs "${ZERO_SHOT_EPOCHS}")
fi

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

echo "Graph: ${GRAPH}"
echo "Task: ${TASK}"
echo "Trials target: ${N_TRIALS}"
echo "Output dir: ${OUTPUT_DIR}"
echo "Ontology: ${ONTOLOGY_OWL}"
if [[ -n "${GRAPH_PT}" ]]; then
  echo "Graph pt: ${GRAPH_PT}"
fi
if [[ -n "${GPU_ID}" ]]; then
  echo "CUDA_VISIBLE_DEVICES=${GPU_ID}"
fi
printf 'Command:'
printf ' %q' "${CMD[@]}"
printf '\n'

if [[ -n "${GPU_ID}" ]]; then
  export CUDA_VISIBLE_DEVICES="${GPU_ID}"
fi

if [[ -n "${LOG_FILE}" ]]; then
  mkdir -p "$(dirname "${LOG_FILE}")"
  "${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
else
  "${CMD[@]}"
fi
