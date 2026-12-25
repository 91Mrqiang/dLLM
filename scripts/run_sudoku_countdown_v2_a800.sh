#!/usr/bin/env bash
# Upgraded Single-Task Suite (v2): Sudoku & Countdown (Flow-GRPO v3 vs KDE-CE v2, 48-Layer LoRA, Full 500 Val)
# Runs 4 matched experiments sequentially on 1x A800 80GB, evaluates each checkpoints/best on N=500 test,
# and generates all 300 DPI training curves, Pareto plots, format/diversity diagnostics, and test bar charts.

set -euo pipefail

cd "$(dirname "$0")/.."
source env_zjq.sh

export PYTHONPATH="${PYTHONPATH:-}:."
export PYTHONUNBUFFERED=1

ROOT="runs/single_task_v2"
SFT_EVAL="runs/eval_sflm_sft_2task_a800/metrics.json"
mkdir -p "${ROOT}/logs" "${ROOT}/plots"

echo "================================================================="
echo "[Stage 1] Sudoku — Flow-GRPO v3 (token-level + 48-layer LoRA)"
echo "================================================================="
python -m kde_dfm.train_flow_grpo \
  --config configs/train/flow_grpo_sudoku_v3_a800.yaml \
  2>&1 | tee "${ROOT}/logs/stage1_sudoku_grpo_train.log"

python -m kde_dfm.eval.evaluate \
  --config configs/eval/sflm_sudoku_a800.yaml \
  --adapter-path "${ROOT}/flow_grpo_sudoku_a800/checkpoints/best" \
  --output-dir "${ROOT}/eval_flow_grpo_sudoku_best" \
  2>&1 | tee "${ROOT}/logs/stage1_sudoku_grpo_eval.log"

echo "================================================================="
echo "[Stage 2] Sudoku — KDE-CE v2 (disagreement kernel + 48-layer LoRA)"
echo "================================================================="
python -m kde_dfm.train_kde \
  --config configs/train/kde_ce_sudoku_v2_a800.yaml \
  2>&1 | tee "${ROOT}/logs/stage2_sudoku_kde_train.log"

python -m kde_dfm.eval.evaluate \
  --config configs/eval/sflm_sudoku_a800.yaml \
  --adapter-path "${ROOT}/kde_ce_sudoku_a800/checkpoints/best" \
  --output-dir "${ROOT}/eval_kde_ce_sudoku_best" \
  2>&1 | tee "${ROOT}/logs/stage2_sudoku_kde_eval.log"

echo "================================================================="
echo "[Stage 3] Countdown — Flow-GRPO v3 (token-level + 48-layer LoRA)"
echo "================================================================="
python -m kde_dfm.train_flow_grpo \
  --config configs/train/flow_grpo_countdown_v3_a800.yaml \
  2>&1 | tee "${ROOT}/logs/stage3_countdown_grpo_train.log"

python -m kde_dfm.eval.evaluate \
  --config configs/eval/sflm_countdown_a800.yaml \
  --adapter-path "${ROOT}/flow_grpo_countdown_a800/checkpoints/best" \
  --output-dir "${ROOT}/eval_flow_grpo_countdown_best" \
  2>&1 | tee "${ROOT}/logs/stage3_countdown_grpo_eval.log"

echo "================================================================="
echo "[Stage 4] Countdown — KDE-CE v2 (full_disagreement + 48-layer LoRA)"
echo "================================================================="
python -m kde_dfm.train_kde \
  --config configs/train/kde_ce_countdown_v2_a800.yaml \
  2>&1 | tee "${ROOT}/logs/stage4_countdown_kde_train.log"

python -m kde_dfm.eval.evaluate \
  --config configs/eval/sflm_countdown_a800.yaml \
  --adapter-path "${ROOT}/kde_ce_countdown_a800/checkpoints/best" \
  --output-dir "${ROOT}/eval_kde_ce_countdown_best" \
  2>&1 | tee "${ROOT}/logs/stage4_countdown_kde_eval.log"

echo "================================================================="
echo "[Stage 5] Generating 300 DPI Training & Comparison Plots"
echo "================================================================="
python scripts/plot_training_curves.py \
  --run-dir "${ROOT}/flow_grpo_sudoku_a800" \
  --run-dir "${ROOT}/kde_ce_sudoku_a800" \
  --run-dir "${ROOT}/flow_grpo_countdown_a800" \
  --run-dir "${ROOT}/kde_ce_countdown_a800" \
  --compare-task sudoku \
  --grpo-dir "${ROOT}/flow_grpo_sudoku_a800" \
  --kde-dir "${ROOT}/kde_ce_sudoku_a800" \
  --sft-eval "${SFT_EVAL}" \
  --out-dir "${ROOT}/plots" \
  2>&1 | tee "${ROOT}/logs/stage5_plots_sudoku.log"

python scripts/plot_training_curves.py \
  --compare-task countdown \
  --grpo-dir "${ROOT}/flow_grpo_countdown_a800" \
  --kde-dir "${ROOT}/kde_ce_countdown_a800" \
  --summary-suite "${ROOT}" \
  --sft-eval "${SFT_EVAL}" \
  --out-dir "${ROOT}/plots" \
  2>&1 | tee "${ROOT}/logs/stage5_plots_countdown.log"

echo "[DONE] Sudoku & Countdown v2 suite finished successfully!"
