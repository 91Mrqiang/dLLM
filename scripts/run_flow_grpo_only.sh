#!/usr/bin/env bash
# Flow-GRPO-only runner: reuse an existing SFT checkpoint -> Flow-GRPO train -> full test eval
#
# Usage:
#   # Default (uses existing runs/sft_sflm_4xa30/checkpoints/best):
#   bash scripts/run_flow_grpo_only.sh
#
#   # Specify GPU(s) and custom SFT checkpoint path (e.g. from a previous server run):
#   CUDA_VISIBLE_DEVICES=0 SFT_BEST=/path/to/sft/checkpoints/best bash scripts/run_flow_grpo_only.sh
#
#   # Multi-GPU (auto-detects NPROC from CUDA_VISIBLE_DEVICES unless NPROC is set):
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_flow_grpo_only.sh
#
#   # Only run training or only run eval:
#   bash scripts/run_flow_grpo_only.sh train
#   bash scripts/run_flow_grpo_only.sh eval

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

STAGE="${1:-all}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [[ -z "${NPROC:-}" ]]; then
  IFS=',' read -ra _GPUS <<< "${CUDA_VISIBLE_DEVICES}"
  NPROC="${#_GPUS[@]}"
fi
MASTER_PORT="${MASTER_PORT:-29510}"
ROUND="${ROUND:-5}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

GRPO_CONFIG="${GRPO_CONFIG:-configs/train/flow_grpo_sflm_sft.yaml}"
EVAL_CONFIG="${EVAL_CONFIG:-configs/eval/sflm_sft_a30.yaml}"

DATA_DIR="${DATA_DIR:-data/mixture_v1.1_sft}"
SFT_BEST="${SFT_BEST:-runs/sft_sflm_4xa30/checkpoints/best}"
GRPO_OUT="${GRPO_OUT:-runs/flow_grpo_sflm_sft_4xa30}"
EVAL_GRPO_OUT="${EVAL_GRPO_OUT:-runs/eval_flow_grpo_sflm_sft_round${ROUND}}"

LOG_DIR="runs/logs"
mkdir -p "${LOG_DIR}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

check_inputs() {
  if [[ ! -d "${SFT_BEST}" ]]; then
    echo "[ERROR] SFT checkpoint not found: ${SFT_BEST}" >&2
    echo "        Pass SFT_BEST=/path/to/sft_sflm_4xa30/checkpoints/best" >&2
    exit 1
  fi
  local manifest="${DATA_DIR}/dataset_manifest.json"
  if [[ ! -f "${manifest}" ]] || ! grep -q '"sudoku_format": "compact"' "${manifest}"; then
    echo "=== [prepare-data] Building compact ${DATA_DIR} ==="
    python scripts/prepare_sft_datasets.py --out-dir "${DATA_DIR}" --sudoku-format compact
  fi
}

run_train() {
  check_inputs
  local log_file="${LOG_DIR}/flow_grpo_only_${TIMESTAMP}.log"
  echo "=== [flow-grpo] Dry-run check ==="
  python -m kde_dfm.train_flow_grpo \
    --config "${GRPO_CONFIG}" \
    --model-path "${SFT_BEST}" \
    --dry-run

  echo "=== [flow-grpo] ${NPROC}x GPU (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}) from ${SFT_BEST} -> ${GRPO_OUT} ==="
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" \
    -m kde_dfm.train_flow_grpo \
    --config "${GRPO_CONFIG}" \
    --model-path "${SFT_BEST}" \
    --output-dir "${GRPO_OUT}" \
    2>&1 | tee "${log_file}"
}

run_eval() {
  check_inputs
  local adapter_dir="${GRPO_OUT}/checkpoints/round_${ROUND}"
  if [[ ! -d "${adapter_dir}" ]]; then
    echo "[ERROR] Flow-GRPO adapter not found: ${adapter_dir}" >&2
    exit 1
  fi
  local log_file="${LOG_DIR}/eval_flow_grpo_only_round${ROUND}_${TIMESTAMP}.log"
  echo "=== [eval-flow-grpo] ${NPROC}x GPU Full Test Eval (${SFT_BEST} + round_${ROUND}) -> ${EVAL_GRPO_OUT} ==="
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" \
    -m kde_dfm.eval.evaluate \
    --config "${EVAL_CONFIG}" \
    --checkpoint "${SFT_BEST}" \
    --adapter-path "${adapter_dir}" \
    --batch-size "${EVAL_BATCH_SIZE}" \
    --output-dir "${EVAL_GRPO_OUT}" \
    2>&1 | tee "${log_file}"
}

case "${STAGE}" in
  train)
    run_train
    ;;
  eval)
    run_eval
    ;;
  all)
    run_train
    run_eval
    ;;
  *)
    echo "Unknown stage: ${STAGE}" >&2
    echo "Usage: bash scripts/run_flow_grpo_only.sh {train|eval|all}" >&2
    exit 1
    ;;
esac

echo "=== Done (${STAGE}) ==="
