#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 3 ]]; then
  echo "usage: $0 STRESS_SEED GPU_INDEX TASK" >&2
  exit 2
fi

STRESS_SEED="$1"
GPU_INDEX="$2"
TASK="$3"
case "${TASK}" in
  evaluate-clustering|evaluate-zero-shot|evaluate-supervised|report) ;;
  *)
    echo "unsupported task: ${TASK}" >&2
    exit 2
    ;;
esac

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${DOGMA_PYTHON:-python}"
RUNNER="${ROOT_DIR}/dogma_code/run_dogma_comprehensive_ablation_prior_robustness.py"
CANONICAL="${ROOT_DIR}/runs/pca100_go200_dogma_20260726"
EXPERIMENT="${ROOT_DIR}/runs/pca100_go200_multimask_robustness_v2"
OUTPUT="${EXPERIMENT}/mask_${STRESS_SEED}"
LOG_DIR="${EXPERIMENT}/logs"
LOG="${LOG_DIR}/${TASK}_mask_${STRESS_SEED}_gpu${GPU_INDEX}.log"

mkdir -p "${LOG_DIR}"

export CUDA_VISIBLE_DEVICES="${GPU_INDEX}"
export PYTHONPATH="${ROOT_DIR}/dogma_code"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

exec "${PYTHON}" -u "${RUNNER}" "${TASK}" \
  --canonical-root "${CANONICAL}" \
  --output-root "${OUTPUT}" \
  --support-source frozen_retained \
  --tracks baseline evidence_robustness prior_robustness \
  --stress-seed "${STRESS_SEED}" \
  --posterior-samples 0 \
  --seeds 42 43 44 45 46 47 48 49 50 51 \
  --clustering-seeds 42 43 44 45 46 47 48 49 50 51 \
  --supervised-tasks cell_type development_stage sex tissue \
  --epochs 100 \
  --patience 20 \
  --learning-rate 0.01 \
  --model-type transport \
  --device cuda:0 \
  --cpu-threads 4 \
  2>&1 | tee -a "${LOG}"
