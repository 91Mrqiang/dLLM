#!/usr/bin/env bash
# 4x NVIDIA A30 Route-A Runner: Leak-free SFT Warm-Start -> Eval -> Flow-GRPO -> Eval
#
# Usage:
#   bash scripts/run_sflm_sft_flow_grpo_4xa30.sh all            # Full Route-A pipeline
#   bash scripts/run_sflm_sft_flow_grpo_4xa30.sh prepare-data   # Build data/mixture_v1.1_sft
#   bash scripts/run_sflm_sft_flow_grpo_4xa30.sh sft            # 4xA30 full-param Masked Diffusion SFT
#   bash scripts/run_sflm_sft_flow_grpo_4xa30.sh eval-sft       # Evaluate SFT best checkpoint on full test
#   bash scripts/run_sflm_sft_flow_grpo_4xa30.sh flow-grpo      # 4xA30 Flow-GRPO starting from SFT best
#   bash scripts/run_sflm_sft_flow_grpo_4xa30.sh eval-flow-grpo # Evaluate SFT + Flow-GRPO LoRA checkpoint
#
# Optional env overrides:
#   NPROC=4 CUDA_VISIBLE_DEVICES=0,1,2,3 MASTER_PORT=29500 ROUND=2 bash scripts/run_sflm_sft_flow_grpo_4xa30.sh all

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

STAGE="${1:-all}"
NPROC="${NPROC:-4}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
MASTER_PORT="${MASTER_PORT:-29500}"
ROUND="${ROUND:-2}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

SFT_CONFIG="${SFT_CONFIG:-configs/train/sft_sflm.yaml}"
GRPO_CONFIG="${GRPO_CONFIG:-configs/train/flow_grpo_sflm_sft.yaml}"
EVAL_CONFIG="${EVAL_CONFIG:-configs/eval/sflm_sft_a30.yaml}"

DATA_DIR="${DATA_DIR:-data/mixture_v1.1_sft}"
SFT_OUT="${SFT_OUT:-runs/sft_sflm_4xa30}"
SFT_BEST="${SFT_BEST:-${SFT_OUT}/checkpoints/best}"
GRPO_OUT="${GRPO_OUT:-runs/flow_grpo_sflm_sft_4xa30}"
EVAL_SFT_OUT="${EVAL_SFT_OUT:-runs/eval_sflm_sft_a30}"
EVAL_GRPO_OUT="${EVAL_GRPO_OUT:-runs/eval_flow_grpo_sflm_sft_round${ROUND}}"

LOG_DIR="runs/logs"
mkdir -p "${LOG_DIR}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

run_prepare_data() {
  if [[ -f "${DATA_DIR}/dataset_manifest.json" ]]; then
    echo "=== [prepare-data] ${DATA_DIR} already exists, skipping ==="
    return 0
  fi
  local log_file="${LOG_DIR}/prepare_sft_data_${TIMESTAMP}.log"
  echo "=== [prepare-data] Building leak-free ${DATA_DIR} ==="
  python scripts/prepare_sft_datasets.py --out-dir "${DATA_DIR}" 2>&1 | tee "${log_file}"
}

run_sft() {
  run_prepare_data
  local log_file="${LOG_DIR}/sft_sflm_${TIMESTAMP}.log"
  echo "=== [sft] Dry-run check ==="
  python -m kde_dfm.train_sft --config "${SFT_CONFIG}" --dry-run

  echo "=== [sft] 4xA30 DDP Masked Diffusion SFT -> ${SFT_OUT} ==="
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" \
    -m kde_dfm.train_sft \
    --config "${SFT_CONFIG}" \
    --output-dir "${SFT_OUT}" \
    2>&1 | tee "${log_file}"
}

run_eval_sft() {
  if [[ ! -d "${SFT_BEST}" ]]; then
    echo "[ERROR] SFT checkpoint not found: ${SFT_BEST}" >&2
    exit 1
  fi
  local log_file="${LOG_DIR}/eval_sflm_sft_${TIMESTAMP}.log"
  echo "=== [eval-sft] 4xA30 Full Test Eval (${SFT_BEST}) -> ${EVAL_SFT_OUT} ==="
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" \
    -m kde_dfm.eval.evaluate \
    --config "${EVAL_CONFIG}" \
    --checkpoint "${SFT_BEST}" \
    --output-dir "${EVAL_SFT_OUT}" \
    2>&1 | tee "${log_file}"
}

run_flow_grpo() {
  if [[ ! -d "${SFT_BEST}" ]]; then
    echo "[ERROR] SFT checkpoint not found: ${SFT_BEST}" >&2
    exit 1
  fi
  local log_file="${LOG_DIR}/flow_grpo_sflm_sft_${TIMESTAMP}.log"
  echo "=== [flow-grpo] Dry-run check ==="
  python -m kde_dfm.train_flow_grpo --config "${GRPO_CONFIG}" --model-path "${SFT_BEST}" --dry-run

  echo "=== [flow-grpo] 4xA30 Flow-GRPO from SFT (${SFT_BEST}) -> ${GRPO_OUT} ==="
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" \
    -m kde_dfm.train_flow_grpo \
    --config "${GRPO_CONFIG}" \
    --model-path "${SFT_BEST}" \
    --output-dir "${GRPO_OUT}" \
    2>&1 | tee "${log_file}"
}

run_eval_flow_grpo() {
  local adapter_dir="${GRPO_OUT}/checkpoints/round_${ROUND}"
  if [[ ! -d "${SFT_BEST}" ]]; then
    echo "[ERROR] SFT checkpoint not found: ${SFT_BEST}" >&2
    exit 1
  fi
  if [[ ! -d "${adapter_dir}" ]]; then
    echo "[ERROR] Flow-GRPO adapter not found: ${adapter_dir}" >&2
    exit 1
  fi
  local log_file="${LOG_DIR}/eval_flow_grpo_sflm_sft_round${ROUND}_${TIMESTAMP}.log"
  echo "=== [eval-flow-grpo] 4xA30 Full Test Eval (SFT + round_${ROUND}) -> ${EVAL_GRPO_OUT} ==="
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" \
    -m kde_dfm.eval.evaluate \
    --config "${EVAL_CONFIG}" \
    --checkpoint "${SFT_BEST}" \
    --adapter-path "${adapter_dir}" \
    --output-dir "${EVAL_GRPO_OUT}" \
    2>&1 | tee "${log_file}"
}

case "${STAGE}" in
  prepare-data)
    run_prepare_data
    ;;
  sft)
    run_sft
    ;;
  eval-sft)
    run_eval_sft
    ;;
  flow-grpo)
    run_flow_grpo
    ;;
  eval-flow-grpo)
    run_eval_flow_grpo
    ;;
  all)
    run_sft
    run_eval_sft
    run_flow_grpo
    run_eval_flow_grpo
    ;;
  *)
    echo "Unknown stage: ${STAGE}" >&2
    echo "Usage: bash scripts/run_sflm_sft_flow_grpo_4xa30.sh {prepare-data|sft|eval-sft|flow-grpo|eval-flow-grpo|all}" >&2
    exit 1
    ;;
esac

echo "=== Done (${STAGE}) ==="
