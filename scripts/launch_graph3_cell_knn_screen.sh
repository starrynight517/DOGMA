#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU="${GPU:-7}"
ARTIFACT="${ROOT_DIR}/runs/m2m4_crossgraph/artifacts/graph3_annotate_k8_legacy_soft025_uniform/frozen_transport_graph"
BASELINE_ROOT="${ROOT_DIR}/../data/datasets_sampled_leiden/baseline_reproduction"

for k in 5 15 20 30; do
  output_dir="${ROOT_DIR}/runs/supervised_multiview_topology_graph3_knn${k}_v1"
  mkdir -p "${output_dir}"
  CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u \
    "${ROOT_DIR}/dogma_code/run_supervised_multiview_topology_screen.py" \
    --artifact "${ARTIFACT}" \
    --baseline-root "${BASELINE_ROOT}" \
    --output-dir "${output_dir}" \
    --seeds 42 43 44 \
    --epochs 60 \
    --device cuda:0 \
    --knn-k "${k}" \
    --learning-rate 0.005 \
    --features all_concat \
    --graphs knn \
    --models gcn \
    > "${output_dir}/run.log" 2>&1
done
