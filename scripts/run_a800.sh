#!/usr/bin/env bash
# Single-node NVIDIA A800 (80GB) Runner for xy-a800 (6 CPU, 1 GPU, 120 GB RAM)
#
# Usage (recommended in WebSSH via nohup so browser disconnect won't kill the job):
#   nohup bash scripts/run_a800.sh all > runs/a800_all.log 2>&1 &
#   tail -f runs/a800_all.log
#
# Stages:
#   prepare-data   : Build leak-free data/mixture_v1.1_sft (compact 9-line Sudoku)
#   sft            : Full-param Masked Diffusion SFT (B=64, 16 epochs, ~10-15 min on A800)
#   eval-sft       : Full test eval on SFT best checkpoint (B=64, ~3-4 min on A800)
#   flow-grpo      : 6-round Flow-GRPO from SFT best (batched 64-seq rollouts, ~15-20 min)
#   eval-flow-grpo : Full test eval on SFT + Flow-GRPO round_${ROUND}
#   grpo-only      : Skip SFT; run flow-grpo + eval-flow-grpo from existing SFT_BEST
#   kde-ce         : (Ready when baseline is verified) 6-round KDE-CE from SFT best
#   eval-kde-ce    : Full test eval on SFT + KDE-CE round_${ROUND}
#   all            : Baseline pipeline (sft -> eval-sft -> flow-grpo -> eval-flow-grpo)
#
# Optional env overrides:
#   SFT_BEST=/path/to/checkpoints/best ROUND=5 EVAL_BATCH_SIZE=64 bash scripts/run_a800.sh grpo-only

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

STAGE="${1:-all}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [[ -z "${NPROC:-}" ]]; then
  IFS=',' read -ra _GPUS <<< "${CUDA_VISIBLE_DEVICES}"
  NPROC="${#_GPUS[@]}"
fi
MASTER_PORT="${MASTER_PORT:-29520}"
ROUND="${ROUND:-best}"
SUDOKU_FORMAT="${SUDOKU_FORMAT:-compact}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"

# Tuned for 6 CPU cores + 1x A800 80GB K8s container
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

SFT_CONFIG="${SFT_CONFIG:-configs/train/sft_sflm.yaml}"
GRPO_CONFIG="${GRPO_CONFIG:-configs/train/flow_grpo_sflm_sft.yaml}"
KDE_CONFIG="${KDE_CONFIG:-configs/train/kde_ce_sflm_sft.yaml}"
EVAL_CONFIG="${EVAL_CONFIG:-configs/eval/sflm_sft_a30.yaml}"

DATA_DIR="${DATA_DIR:-data/mixture_v1.1_sft}"
SFT_OUT="${SFT_OUT:-runs/sft_sflm_2task_a800}"
SFT_BEST="${SFT_BEST:-${SFT_OUT}/checkpoints/best}"
GRPO_OUT="${GRPO_OUT:-runs/flow_grpo_sflm_2task_a800}"
KDE_OUT="${KDE_OUT:-runs/kde_ce_sflm_2task_a800}"
EVAL_SFT_OUT="${EVAL_SFT_OUT:-runs/eval_sflm_sft_2task_a800}"
EVAL_GRPO_OUT="${EVAL_GRPO_OUT:-runs/eval_flow_grpo_sflm_2task_a800_${ROUND}}"
EVAL_KDE_OUT="${EVAL_KDE_OUT:-runs/eval_kde_ce_sflm_2task_a800_${ROUND}}"

LOG_DIR="runs/logs"
mkdir -p "${LOG_DIR}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

launch_py() {
  if [[ "${NPROC}" -gt 1 ]]; then
    torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" "$@"
  else
    python "$@"
  fi
}

run_prepare_data() {
  local manifest="${DATA_DIR}/dataset_manifest.json"
  if [[ -f "${manifest}" ]] && grep -q "\"sudoku_format\": \"${SUDOKU_FORMAT}\"" "${manifest}"; then
    echo "=== [prepare-data] ${DATA_DIR} (sudoku_format=${SUDOKU_FORMAT}) already exists, skipping ==="
    return 0
  fi
  local log_file="${LOG_DIR}/prepare_sft_data_${TIMESTAMP}.log"
  echo "=== [prepare-data] Building leak-free ${DATA_DIR} (sudoku_format=${SUDOKU_FORMAT}) ==="
  python scripts/prepare_sft_datasets.py --out-dir "${DATA_DIR}" --sudoku-format "${SUDOKU_FORMAT}" 2>&1 | tee "${log_file}"
}

run_sft() {
  run_prepare_data
  local log_file="${LOG_DIR}/sft_sflm_a800_${TIMESTAMP}.log"
  echo "=== [sft] Dry-run check ==="
  python -m kde_dfm.train_sft --config "${SFT_CONFIG}" --dry-run

  echo "=== [sft] ${NPROC}x A800 Masked Diffusion SFT -> ${SFT_OUT} ==="
  launch_py -m kde_dfm.train_sft \
    --config "${SFT_CONFIG}" \
    --output-dir "${SFT_OUT}" \
    2>&1 | tee "${log_file}"
}

run_eval_sft() {
  if [[ ! -d "${SFT_BEST}" ]]; then
    echo "[ERROR] SFT checkpoint not found: ${SFT_BEST}" >&2
    exit 1
  fi
  local log_file="${LOG_DIR}/eval_sflm_sft_a800_${TIMESTAMP}.log"
  echo "=== [eval-sft] ${NPROC}x A800 Full Test Eval (B=${EVAL_BATCH_SIZE}) -> ${EVAL_SFT_OUT} ==="
  launch_py -m kde_dfm.eval.evaluate \
    --config "${EVAL_CONFIG}" \
    --checkpoint "${SFT_BEST}" \
    --batch-size "${EVAL_BATCH_SIZE}" \
    --output-dir "${EVAL_SFT_OUT}" \
    2>&1 | tee "${log_file}"
}

run_flow_grpo() {
  run_prepare_data
  if [[ ! -d "${SFT_BEST}" ]]; then
    echo "[ERROR] SFT checkpoint not found: ${SFT_BEST}" >&2
    exit 1
  fi
  local log_file="${LOG_DIR}/flow_grpo_a800_${TIMESTAMP}.log"
  echo "=== [flow-grpo] Dry-run check ==="
  python -m kde_dfm.train_flow_grpo --config "${GRPO_CONFIG}" --model-path "${SFT_BEST}" --dry-run

  echo "=== [flow-grpo] ${NPROC}x A800 Flow-GRPO from ${SFT_BEST} -> ${GRPO_OUT} ==="
  launch_py -m kde_dfm.train_flow_grpo \
    --config "${GRPO_CONFIG}" \
    --model-path "${SFT_BEST}" \
    --output-dir "${GRPO_OUT}" \
    2>&1 | tee "${log_file}"
}

resolve_adapter_dir() {
  local run_dir="$1"
  local tag="$2"
  if [[ "${tag}" == "best" ]] && [[ -d "${run_dir}/checkpoints/best" ]]; then
    echo "${run_dir}/checkpoints/best"
  else
    echo "${run_dir}/checkpoints/round_${tag}"
  fi
}

run_eval_flow_grpo() {
  local adapter_dir
  adapter_dir="$(resolve_adapter_dir "${GRPO_OUT}" "${ROUND}")"
  if [[ ! -d "${SFT_BEST}" ]]; then
    echo "[ERROR] SFT checkpoint not found: ${SFT_BEST}" >&2
    exit 1
  fi
  if [[ ! -d "${adapter_dir}" ]]; then
    echo "[ERROR] Flow-GRPO adapter not found: ${adapter_dir}" >&2
    exit 1
  fi
  local log_file="${LOG_DIR}/eval_flow_grpo_2task_a800_${ROUND}_${TIMESTAMP}.log"
  echo "=== [eval-flow-grpo] ${NPROC}x A800 Full Test Eval (SFT + ${ROUND}, B=${EVAL_BATCH_SIZE}) -> ${EVAL_GRPO_OUT} ==="
  launch_py -m kde_dfm.eval.evaluate \
    --config "${EVAL_CONFIG}" \
    --checkpoint "${SFT_BEST}" \
    --adapter-path "${adapter_dir}" \
    --batch-size "${EVAL_BATCH_SIZE}" \
    --output-dir "${EVAL_GRPO_OUT}" \
    2>&1 | tee "${log_file}"
}

run_kde_ce() {
  run_prepare_data
  if [[ ! -d "${SFT_BEST}" ]]; then
    echo "[ERROR] SFT checkpoint not found: ${SFT_BEST}" >&2
    exit 1
  fi
  local log_file="${LOG_DIR}/kde_ce_a800_${TIMESTAMP}.log"
  echo "=== [kde-ce] Dry-run check ==="
  python -m kde_dfm.train_kde --config "${KDE_CONFIG}" --model-path "${SFT_BEST}" --dry-run

  echo "=== [kde-ce] ${NPROC}x A800 KDE-CE from ${SFT_BEST} -> ${KDE_OUT} ==="
  launch_py -m kde_dfm.train_kde \
    --config "${KDE_CONFIG}" \
    --model-path "${SFT_BEST}" \
    --output-dir "${KDE_OUT}" \
    2>&1 | tee "${log_file}"
}

run_eval_kde_ce() {
  local adapter_dir
  adapter_dir="$(resolve_adapter_dir "${KDE_OUT}" "${ROUND}")"
  if [[ ! -d "${SFT_BEST}" ]]; then
    echo "[ERROR] SFT checkpoint not found: ${SFT_BEST}" >&2
    exit 1
  fi
  if [[ ! -d "${adapter_dir}" ]]; then
    echo "[ERROR] KDE-CE adapter not found: ${adapter_dir}" >&2
    exit 1
  fi
  local log_file="${LOG_DIR}/eval_kde_ce_2task_a800_${ROUND}_${TIMESTAMP}.log"
  echo "=== [eval-kde-ce] ${NPROC}x A800 Full Test Eval (SFT + KDE ${ROUND}, B=${EVAL_BATCH_SIZE}) -> ${EVAL_KDE_OUT} ==="
  launch_py -m kde_dfm.eval.evaluate \
    --config "${EVAL_CONFIG}" \
    --checkpoint "${SFT_BEST}" \
    --adapter-path "${adapter_dir}" \
    --batch-size "${EVAL_BATCH_SIZE}" \
    --output-dir "${EVAL_KDE_OUT}" \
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
  grpo-only)
    run_flow_grpo
    run_eval_flow_grpo
    ;;
  kde-ce)
    run_kde_ce
    ;;
  eval-kde-ce)
    run_eval_kde_ce
    ;;
  all)
    run_sft
    run_eval_sft
    run_flow_grpo
    run_eval_flow_grpo
    ;;
  *)
    echo "Unknown stage: ${STAGE}" >&2
    echo "Usage: bash scripts/run_a800.sh {prepare-data|sft|eval-sft|flow-grpo|eval-flow-grpo|grpo-only|kde-ce|eval-kde-ce|all}" >&2
    exit 1
    ;;
esac

echo "=== Done (${STAGE}) ==="
