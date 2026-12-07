#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU="${GPU:-7}"
BASELINE_ROOT="${ROOT_DIR}/../data/datasets_sampled_leiden/baseline_reproduction"
ARTIFACT="${ROOT_DIR}/runs/leakage_safe_pca50_go200_hcao_seed42/graph1/frozen_transport_graph"

ensemble_output="${ROOT_DIR}/runs/zero_shot_score_ensemble_graph1_allseen_confirm_seeds45_51"
mkdir -p "${ensemble_output}"
CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u \
  "${ROOT_DIR}/dogma_code/run_zero_shot_score_ensemble.py" \
  --artifact "${ARTIFACT}" \
  --baseline-root "${BASELINE_ROOT}" \
  --output-dir "${ensemble_output}" \
  --seeds 45 46 47 48 49 50 51 \
  --epochs 60 \
  --device cuda:0 \
  --hidden-dim 128 \
  --training-scope all_seen \
  --fixed-weights 0.0 0.1 0.9 \
  --fixed-temperature 0.5 \
  --fixed-confidence-power 1.0 \
  > "${ensemble_output}/run.log" 2>&1

baseline_output="${ROOT_DIR}/runs/foundation_validation_graph1_sccello_confirm_seeds45_51"
mkdir -p "${baseline_output}"
CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u \
  "${ROOT_DIR}/dogma_code/run_foundation_validation_screen.py" \
  --artifacts "${ARTIFACT}" \
  --baseline-root "${BASELINE_ROOT}" \
  --output-dir "${baseline_output}" \
  --methods sccello \
  --seeds 45 46 47 48 49 50 51 \
  --epochs 100 \
  --device cuda:0 \
  > "${baseline_output}/run.log" 2>&1
