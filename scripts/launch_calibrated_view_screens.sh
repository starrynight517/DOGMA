#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU="${GPU:-7}"
BASELINE_ROOT="${ROOT_DIR}/../data/datasets_sampled_leiden/baseline_reproduction"
ARTIFACT="${ROOT_DIR}/runs/leakage_safe_pca50_go200_hcao_seed42/graph1/frozen_transport_graph"

run_screen() {
  local name="$1"
  shift
  local output_dir="${ROOT_DIR}/runs/${name}"
  mkdir -p "${output_dir}"
  CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u \
    "${ROOT_DIR}/dogma_code/run_multiview_architecture_screen.py" \
    --artifact "${ARTIFACT}" \
    --baseline-root "${BASELINE_ROOT}" \
    --output-dir "${output_dir}" \
    --candidates all_dogma \
    --tasks zero_shot \
    --seeds 42 43 44 \
    --epochs 60 \
    --device cuda:0 \
    --hidden-dim 128 \
    "$@" \
    > "${output_dir}/run.log" 2>&1
}

run_screen multiview_zero_graph1_bounded_uniform_v2
run_screen \
  multiview_zero_graph1_calibrated_sccello_v2 \
  --initial-view-weights 0.1 0.1 0.8 \
  --gate-delta-scale 0.25 \
  --freeze-view-prior
