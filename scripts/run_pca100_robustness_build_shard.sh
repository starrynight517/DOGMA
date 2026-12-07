#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -lt 2 || "$#" -gt 3 ]]; then
  echo "usage: $0 STRESS_SEED BENCHMARK [PRIOR_TARGET]" >&2
  exit 2
fi

STRESS_SEED="$1"
BENCHMARK="$2"
PRIOR_TARGET="${3:-}"
case "${BENCHMARK}" in
  graph1|graph2|graph3) ;;
  *)
    echo "unsupported benchmark: ${BENCHMARK}" >&2
    exit 2
    ;;
esac

if [[ -n "${PRIOR_TARGET}" ]]; then
  case "${BENCHMARK}:${PRIOR_TARGET}" in
    graph1:within_expression|graph1:cross_expression|graph1:ontology|graph1:evolution|graph1:go) ;;
    graph2:within_expression|graph2:cross_expression|graph2:ontology|graph2:go) ;;
    graph3:within_expression|graph3:cross_expression|graph3:ontology|graph3:evolution|graph3:pseudotime|graph3:go) ;;
    *)
      echo "unsupported benchmark/prior pair: ${BENCHMARK}/${PRIOR_TARGET}" >&2
      exit 2
      ;;
  esac
fi

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${DOGMA_PYTHON:-python}"
RUNNER="${ROOT_DIR}/dogma_code/run_dogma_comprehensive_ablation_prior_robustness.py"
CANONICAL="${ROOT_DIR}/runs/pca100_go200_dogma_20260726"
EXPERIMENT="${ROOT_DIR}/runs/pca100_go200_multimask_robustness_v2"
OUTPUT="${EXPERIMENT}/mask_${STRESS_SEED}"
LOG_DIR="${EXPERIMENT}/logs"
SHARD_SUFFIX="${BENCHMARK}${PRIOR_TARGET:+_${PRIOR_TARGET}}"
LOG="${LOG_DIR}/build_mask_${STRESS_SEED}_${SHARD_SUFFIX}.log"

mkdir -p "${LOG_DIR}"

export PYTHONPATH="${ROOT_DIR}/dogma_code"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

VARIANT_ARGS=()
if [[ -n "${PRIOR_TARGET}" ]]; then
  VARIANT_ARGS=(--variant-patterns "prior__${PRIOR_TARGET}__*")
fi

exec "${PYTHON}" -u "${RUNNER}" build \
  --canonical-root "${CANONICAL}" \
  --output-root "${OUTPUT}" \
  --support-source frozen_retained \
  --benchmarks "${BENCHMARK}" \
  --tracks baseline evidence_robustness prior_robustness \
  "${VARIANT_ARGS[@]}" \
  --stress-seed "${STRESS_SEED}" \
  --posterior-samples 0 \
  --cpu-threads 4 \
  --rerun \
  2>&1 | tee -a "${LOG}"
