#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU="${GPU:-7}"
BASELINE_ROOT="${ROOT_DIR}/../data/datasets_sampled_leiden/baseline_reproduction"

artifact_for() {
  case "$1" in
    graph1) echo "${ROOT_DIR}/runs/leakage_safe_pca50_go200_hcao_seed42/graph1/frozen_transport_graph" ;;
    graph2) echo "${ROOT_DIR}/runs/m2m4_graph2_screen/artifacts/annotate_k8_legacy_soft025/frozen_transport_graph" ;;
    graph3) echo "${ROOT_DIR}/runs/m2m4_crossgraph/artifacts/graph3_annotate_k8_legacy_soft025_uniform/frozen_transport_graph" ;;
    *) return 1 ;;
  esac
}

for graph in graph1 graph2 graph3; do
  output_dir="${ROOT_DIR}/runs/multiview_zero_allseen_${graph}_v1"
  mkdir -p "${output_dir}"
  if [[ "${graph}" == "graph1" ]]; then
    candidates=(scgpt_dogma sccello_dogma foundation_dogma all_dogma)
  else
    candidates=(all_dogma)
  fi
  CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u \
    "${ROOT_DIR}/dogma_code/run_multiview_architecture_screen.py" \
    --artifact "$(artifact_for "${graph}")" \
    --baseline-root "${BASELINE_ROOT}" \
    --output-dir "${output_dir}" \
    --candidates "${candidates[@]}" \
    --tasks zero_shot \
    --seeds 42 43 44 \
    --epochs 60 \
    --device cuda:0 \
    --hidden-dim 128 \
    --zero-shot-training-scope all_seen \
    > "${output_dir}/run.log" 2>&1
done

ensemble_output="${ROOT_DIR}/runs/zero_shot_score_ensemble_graph1_allseen_v1"
mkdir -p "${ensemble_output}"
CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u \
  "${ROOT_DIR}/dogma_code/run_zero_shot_score_ensemble.py" \
  --artifact "$(artifact_for graph1)" \
  --baseline-root "${BASELINE_ROOT}" \
  --output-dir "${ensemble_output}" \
  --seeds 42 43 44 \
  --epochs 60 \
  --device cuda:0 \
  --hidden-dim 128 \
  --training-scope all_seen \
  > "${ensemble_output}/run.log" 2>&1
