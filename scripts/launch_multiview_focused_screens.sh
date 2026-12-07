#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU="${GPU:-7}"
BASELINE_ROOT="${ROOT_DIR}/../data/datasets_sampled_leiden/baseline_reproduction"

artifact_for() {
  case "$1" in
    graph1)
      echo "${ROOT_DIR}/runs/leakage_safe_pca50_go200_hcao_seed42/graph1/frozen_transport_graph"
      ;;
    graph2)
      echo "${ROOT_DIR}/runs/m2m4_graph2_screen/artifacts/annotate_k8_legacy_soft025/frozen_transport_graph"
      ;;
    graph3)
      echo "${ROOT_DIR}/runs/m2m4_crossgraph/artifacts/graph3_annotate_k8_legacy_soft025_uniform/frozen_transport_graph"
      ;;
    *)
      return 1
      ;;
  esac
}

if [[ "${SKIP_ZERO:-0}" != "1" ]]; then
  for graph in graph1 graph2 graph3; do
    artifact="$(artifact_for "${graph}")"
    output_dir="${ROOT_DIR}/runs/multiview_zero_view_screen_${graph}_v1"
    mkdir -p "${output_dir}"
    CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u \
      "${ROOT_DIR}/dogma_code/run_multiview_architecture_screen.py" \
      --artifact "${artifact}" \
      --baseline-root "${BASELINE_ROOT}" \
      --output-dir "${output_dir}" \
      --candidates scgpt_dogma sccello_dogma foundation_dogma all_dogma \
      --tasks zero_shot \
      --seeds 42 43 44 \
      --epochs 60 \
      --device cuda:0 \
      --hidden-dim 128 \
      > "${output_dir}/run.log" 2>&1
  done
fi

graph2_artifact="$(artifact_for graph2)"
metadata_output="${ROOT_DIR}/runs/multiview_metadata_screen_graph2_ce_v1"
mkdir -p "${metadata_output}"
CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u \
  "${ROOT_DIR}/dogma_code/run_multiview_architecture_screen.py" \
  --artifact "${graph2_artifact}" \
  --baseline-root "${BASELINE_ROOT}" \
  --output-dir "${metadata_output}" \
  --candidates pca_go_dogma foundation_dogma all_dogma all_multirelation \
  --tasks development_stage sex tissue \
  --seeds 42 43 44 \
  --epochs 80 \
  --device cuda:0 \
  --hidden-dim 128 \
  --metadata-loss cross_entropy \
  --metadata-selection-metric accuracy \
  --view-dropout 0.0 \
  > "${metadata_output}/run.log" 2>&1

baseline_output="${ROOT_DIR}/runs/foundation_validation_screen_3seed"
mkdir -p "${baseline_output}"
CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u \
  "${ROOT_DIR}/dogma_code/run_foundation_validation_screen.py" \
  --artifacts \
    "$(artifact_for graph1)" \
    "$(artifact_for graph2)" \
    "$(artifact_for graph3)" \
  --baseline-root "${BASELINE_ROOT}" \
  --output-dir "${baseline_output}" \
  --seeds 42 43 44 \
  --epochs 100 \
  --device cuda:0 \
  > "${baseline_output}/run.log" 2>&1
