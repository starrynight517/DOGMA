#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU="${GPU:-7}"
BASELINE_ROOT="${ROOT_DIR}/../data/datasets_sampled_leiden/baseline_reproduction"

if [[ $# -gt 0 ]]; then
  GRAPHS=("$@")
else
  GRAPHS=(graph2 graph1)
fi

for graph in "${GRAPHS[@]}"; do
  case "${graph}" in
    graph1)
      artifact="${ROOT_DIR}/runs/leakage_safe_pca50_go200_hcao_seed42/graph1/frozen_transport_graph"
      ;;
    graph2)
      artifact="${ROOT_DIR}/runs/m2m4_graph2_screen/artifacts/annotate_k8_legacy_soft025/frozen_transport_graph"
      ;;
    graph3)
      artifact="${ROOT_DIR}/runs/m2m4_crossgraph/artifacts/graph3_annotate_k8_legacy_soft025_uniform/frozen_transport_graph"
      ;;
    *)
      echo "Unsupported graph: ${graph}" >&2
      exit 1
      ;;
  esac

  output_dir="${ROOT_DIR}/runs/multiview_architecture_screen_${graph}_v1"
  mkdir -p "${output_dir}"
  echo "[$(date -u +%FT%TZ)] starting multiview validation screen for ${graph}"
  CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u \
    "${ROOT_DIR}/dogma_code/run_multiview_architecture_screen.py" \
    --artifact "${artifact}" \
    --baseline-root "${BASELINE_ROOT}" \
    --output-dir "${output_dir}" \
    --candidates pca_go_dogma foundation_dogma all_dogma all_multirelation \
    --tasks cell_type development_stage sex tissue zero_shot clustering \
    --seeds 42 43 44 \
    --epochs 60 \
    --device cuda:0 \
    --hidden-dim 128 \
    > "${output_dir}/run.log" 2>&1
  echo "[$(date -u +%FT%TZ)] completed multiview validation screen for ${graph}"
done
