#!/usr/bin/env bash
# Native TinyGSM GSM8K Post-Training Pipeline on 1x A800 80GB (NFE=64, max_length=256)
#
# Stages:
#   0. Evaluate zero-shot EMA mdlm.ckpt baseline on full GSM8K test (N=1,319)
#   1. Train Flow-GRPO (10 rounds, mu=1, cosine LR) -> eval checkpoints/best on GSM8K test
#   2. Train KDE-CE    (10 rounds, h=0.12, cosine LR) -> eval checkpoints/best on GSM8K test
#   3. Generate 300 DPI training curves, Pareto frontier, diversity diagnostics & test summary bars

set -euo pipefail

cd "$(dirname "$0")/.."
source env_zjq.sh

export PYTHONPATH="${PYTHONPATH:-}:."
export PYTHONUNBUFFERED=1

ROOT="runs/gsm8k_native"
mkdir -p "${ROOT}/logs" "${ROOT}/plots"

echo "================================================================="
echo "[Stage 0] Zero-Shot Base Eval: mdlm.ckpt (EMA, len=256, NFE=64)"
echo "================================================================="
python -m kde_dfm.eval.evaluate \
  --config configs/eval/sflm_gsm8k_native_a800.yaml \
  --output-dir "${ROOT}/eval_base_gsm8k" \
  2>&1 | tee "${ROOT}/logs/stage0_eval_base.log"

echo "================================================================="
echo "[Stage 1] Flow-GRPO Training on GSM8K (len=256, NFE=64, 10 rounds)"
echo "================================================================="
python -m kde_dfm.train_flow_grpo \
  --config configs/train/flow_grpo_gsm8k_native_a800.yaml \
  2>&1 | tee "${ROOT}/logs/stage1_flow_grpo_train.log"

python -m kde_dfm.eval.evaluate \
  --config configs/eval/sflm_gsm8k_native_a800.yaml \
  --adapter-path "${ROOT}/flow_grpo_gsm8k_a800/checkpoints/best" \
  --output-dir "${ROOT}/eval_flow_grpo_gsm8k_best" \
  2>&1 | tee "${ROOT}/logs/stage1_flow_grpo_eval.log"

echo "================================================================="
echo "[Stage 2] KDE-CE Training on GSM8K (len=256, NFE=64, 10 rounds)"
echo "================================================================="
python -m kde_dfm.train_kde \
  --config configs/train/kde_ce_gsm8k_native_a800.yaml \
  2>&1 | tee "${ROOT}/logs/stage2_kde_ce_train.log"

python -m kde_dfm.eval.evaluate \
  --config configs/eval/sflm_gsm8k_native_a800.yaml \
  --adapter-path "${ROOT}/kde_ce_gsm8k_a800/checkpoints/best" \
  --output-dir "${ROOT}/eval_kde_ce_gsm8k_best" \
  2>&1 | tee "${ROOT}/logs/stage2_kde_ce_eval.log"

echo "================================================================="
echo "[Stage 3] Generating 300 DPI Training & Comparison Plots"
echo "================================================================="
python scripts/plot_training_curves.py \
  --run-dir "${ROOT}/flow_grpo_gsm8k_a800" \
  --run-dir "${ROOT}/kde_ce_gsm8k_a800" \
  --compare-task gsm8k \
  --grpo-dir "${ROOT}/flow_grpo_gsm8k_a800" \
  --kde-dir "${ROOT}/kde_ce_gsm8k_a800" \
  --summary-suite "${ROOT}" \
  --sft-eval "${ROOT}/eval_base_gsm8k/metrics.json" \
  --out-dir "${ROOT}/plots" \
  2>&1 | tee "${ROOT}/logs/stage3_plots.log"

echo "[DONE] Native GSM8K Flow-GRPO vs KDE-CE pipeline finished successfully!"
