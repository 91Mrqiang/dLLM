#!/usr/bin/env bash
# 4x NVIDIA A30 (24GB x 4) S-FLM Baseline & Flow-GRPO Runner
#
# Usage:
#   bash scripts/run_sflm_4xa30.sh all                  # Full pipeline: baseline eval -> Flow-GRPO train -> post-train eval
#   bash scripts/run_sflm_4xa30.sh eval-baseline        # S-FLM baseline full test evaluation (2819 samples)
#   bash scripts/run_sflm_4xa30.sh eval-baseline-quick  # S-FLM baseline quick evaluation (50 samples/task)
#   bash scripts/run_sflm_4xa30.sh train                # S-FLM Flow-GRPO 4xA30 DDP training (3 rounds)
#   bash scripts/run_sflm_4xa30.sh eval-flow-grpo       # Evaluate Flow-GRPO checkpoint (default: round_2)
#   bash scripts/run_sflm_4xa30.sh setup                # Install editable package + training dependencies
#
# Optional environment variable overrides:
#   NPROC=4 CUDA_VISIBLE_DEVICES=0,1,2,3 MASTER_PORT=29500 ROUND=2 bash scripts/run_sflm_4xa30.sh all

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

BASE_CKPT="${BASE_CKPT:-checkpoints/base/sflm/tinygsm/mdlm.ckpt}"
TRAIN_CONFIG="${TRAIN_CONFIG:-configs/train/flow_grpo_sflm.yaml}"
EVAL_CONFIG="${EVAL_CONFIG:-configs/eval/sflm_a30.yaml}"

TRAIN_OUT="${TRAIN_OUT:-runs/flow_grpo_sflm_4xa30}"
EVAL_BASE_OUT="${EVAL_BASE_OUT:-runs/eval_sflm_baseline_a30}"
EVAL_BASE_QUICK_OUT="${EVAL_BASE_QUICK_OUT:-runs/eval_sflm_baseline_a30_quick}"
EVAL_GRPO_OUT="${EVAL_GRPO_OUT:-runs/eval_flow_grpo_sflm_round${ROUND}}"

LOG_DIR="runs/logs"
mkdir -p "${LOG_DIR}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

check_assets() {
  if [[ ! -f "${BASE_CKPT}" ]]; then
    echo "[ERROR] Base checkpoint not found: ${BASE_CKPT}" >&2
    exit 1
  fi
  if [[ ! -d "data/mixture_v1.0" ]]; then
    echo "[ERROR] Dataset directory not found: data/mixture_v1.0" >&2
    echo "        Run: python scripts/prepare_datasets.py" >&2
    exit 1
  fi
}

run_setup() {
  echo "=== [setup] Installing kde-dfm[train] ==="
  pip install -e ".[train]"
  nvidia-smi --query-gpu=index,name,memory.total --format=csv
}

run_eval_baseline() {
  check_assets
  local log_file="${LOG_DIR}/eval_baseline_${TIMESTAMP}.log"
  echo "=== [eval-baseline] 4xA30 S-FLM Baseline Full Test Eval -> ${EVAL_BASE_OUT} ==="
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" \
    -m kde_dfm.eval.evaluate \
    --config "${EVAL_CONFIG}" \
    --checkpoint "${BASE_CKPT}" \
    --output-dir "${EVAL_BASE_OUT}" \
    2>&1 | tee "${log_file}"
}

run_eval_baseline_quick() {
  check_assets
  local log_file="${LOG_DIR}/eval_baseline_quick_${TIMESTAMP}.log"
  echo "=== [eval-baseline-quick] 4xA30 S-FLM Quick Eval (50/task) -> ${EVAL_BASE_QUICK_OUT} ==="
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" \
    -m kde_dfm.eval.evaluate \
    --config "${EVAL_CONFIG}" \
    --checkpoint "${BASE_CKPT}" \
    --samples-per-task 50 \
    --pass-at-k-prompts 10 \
    --output-dir "${EVAL_BASE_QUICK_OUT}" \
    2>&1 | tee "${log_file}"
}

run_train() {
  check_assets
  local log_file="${LOG_DIR}/train_flow_grpo_${TIMESTAMP}.log"
  echo "=== [train] Dry-run verification ==="
  python -m kde_dfm.train_flow_grpo --config "${TRAIN_CONFIG}" --dry-run

  echo "=== [train] 4xA30 S-FLM Flow-GRPO DDP Training -> ${TRAIN_OUT} ==="
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" \
    -m kde_dfm.train_flow_grpo \
    --config "${TRAIN_CONFIG}" \
    --output-dir "${TRAIN_OUT}" \
    2>&1 | tee "${log_file}"
}

run_eval_flow_grpo() {
  check_assets
  local adapter_dir="${TRAIN_OUT}/checkpoints/round_${ROUND}"
  if [[ ! -d "${adapter_dir}" ]]; then
    echo "[ERROR] Trained adapter directory not found: ${adapter_dir}" >&2
    exit 1
  fi
  local log_file="${LOG_DIR}/eval_flow_grpo_round${ROUND}_${TIMESTAMP}.log"
  echo "=== [eval-flow-grpo] 4xA30 S-FLM Flow-GRPO (round_${ROUND}) Eval -> ${EVAL_GRPO_OUT} ==="
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" \
    -m kde_dfm.eval.evaluate \
    --config "${EVAL_CONFIG}" \
    --checkpoint "${BASE_CKPT}" \
    --adapter-path "${adapter_dir}" \
    --output-dir "${EVAL_GRPO_OUT}" \
    2>&1 | tee "${log_file}"
}

case "${STAGE}" in
  setup)
    run_setup
    ;;
  eval-baseline)
    run_eval_baseline
    ;;
  eval-baseline-quick)
    run_eval_baseline_quick
    ;;
  train)
    run_train
    ;;
  eval-flow-grpo)
    run_eval_flow_grpo
    ;;
  all)
    run_eval_baseline
    run_train
    run_eval_flow_grpo
    ;;
  *)
    echo "Unknown stage: ${STAGE}" >&2
    echo "Usage: bash scripts/run_sflm_4xa30.sh {setup|eval-baseline|eval-baseline-quick|train|eval-flow-grpo|all}" >&2
    exit 1
    ;;
esac

echo "=== Done (${STAGE}) ==="
