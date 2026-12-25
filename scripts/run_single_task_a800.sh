#!/usr/bin/env bash
# Single-Task LoRA 2x2 Head-to-Head Pipeline on 1x NVIDIA A800 (80GB)
#
# Module role:
#   Executes independent per-task LoRA RL post-training (aligned with d1 / diffu-GRPO)
#   starting from the exact same shared SFT checkpoint:
#     1. Sudoku Single-Task:    Flow-GRPO -> Eval -> KDE-CE -> Eval -> Plot Sudoku comparison
#     2. Countdown Single-Task: Flow-GRPO -> Eval -> KDE-CE -> Eval -> Plot Countdown comparison
#     3. Generate SFT dashboard + per-run dashboards + Reward-KL trajectories + final Test bar chart
#
# Inputs (environment overrides optional):
#   SFT_BEST       : Shared SFT base checkpoint (default: runs/sft_sflm_2task_a800/checkpoints/best)
#   SFT_EVAL_JSON  : Shared SFT baseline test metrics.json (default: runs/eval_sflm_sft_2task_a800/metrics.json)
#   EVAL_BATCH_SIZE: GPU batch size for evaluation (default: 64)
#
# Outputs (written under runs/single_task/):
#   - flow_grpo_{sudoku,countdown}_a800/{metrics.jsonl,checkpoints/best,plots/training_curves.png}
#   - kde_ce_{sudoku,countdown}_a800/{metrics.jsonl,checkpoints/best,plots/training_curves.png}
#   - eval_{flow_grpo,kde_ce}_{sudoku,countdown}_best/{metrics.json,summary.md,case_study_20.md}
#   - plots/{sudoku,countdown}_{training_comparison,reward_kl_trajectory,format_diversity}.png
#   - plots/single_task_test_summary.png

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

SFT_BEST="${SFT_BEST:-runs/sft_sflm_2task_a800/checkpoints/best}"
SFT_EVAL_JSON="${SFT_EVAL_JSON:-runs/eval_sflm_sft_2task_a800/metrics.json}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
SUITE_ROOT="runs/single_task"
PLOTS_DIR="${SUITE_ROOT}/plots"
mkdir -p "${SUITE_ROOT}" "${PLOTS_DIR}"

resolve_adapter() {
  local run_dir="$1"
  if [[ -d "${run_dir}/checkpoints/best" ]]; then
    echo "${run_dir}/checkpoints/best"
  else
    echo "${run_dir}/checkpoints/round_7"
  fi
}

run_task_pair() {
  local task="$1"
  local eval_cfg="configs/eval/sflm_${task}_a800.yaml"
  local grpo_cfg="configs/train/flow_grpo_${task}_a800.yaml"
  local kde_cfg="configs/train/kde_ce_${task}_a800.yaml"
  local grpo_dir="${SUITE_ROOT}/flow_grpo_${task}_a800"
  local kde_dir="${SUITE_ROOT}/kde_ce_${task}_a800"
  local grpo_eval="${SUITE_ROOT}/eval_flow_grpo_${task}_best"
  local kde_eval="${SUITE_ROOT}/eval_kde_ce_${task}_best"

  echo "=================================================================="
  echo "=== [$(date '+%F %T')] SINGLE-TASK ${task^^}: Flow-GRPO ==="
  echo "=================================================================="
  python -m kde_dfm.train_flow_grpo --config "${grpo_cfg}" --model-path "${SFT_BEST}" --output-dir "${grpo_dir}" --dry-run
  python -m kde_dfm.train_flow_grpo --config "${grpo_cfg}" --model-path "${SFT_BEST}" --output-dir "${grpo_dir}"

  echo "=== [$(date '+%F %T')] Evaluating Flow-GRPO (${task} best) ==="
  python -m kde_dfm.eval.evaluate \
    --config "${eval_cfg}" \
    --checkpoint "${SFT_BEST}" \
    --adapter-path "$(resolve_adapter "${grpo_dir}")" \
    --batch-size "${EVAL_BATCH_SIZE}" \
    --output-dir "${grpo_eval}"

  python scripts/plot_training_curves.py --run-dir "${grpo_dir}"

  echo "=================================================================="
  echo "=== [$(date '+%F %T')] SINGLE-TASK ${task^^}: KDE-CE ==="
  echo "=================================================================="
  python -m kde_dfm.train_kde --config "${kde_cfg}" --model-path "${SFT_BEST}" --output-dir "${kde_dir}" --dry-run
  python -m kde_dfm.train_kde --config "${kde_cfg}" --model-path "${SFT_BEST}" --output-dir "${kde_dir}"

  echo "=== [$(date '+%F %T')] Evaluating KDE-CE (${task} best) ==="
  python -m kde_dfm.eval.evaluate \
    --config "${eval_cfg}" \
    --checkpoint "${SFT_BEST}" \
    --adapter-path "$(resolve_adapter "${kde_dir}")" \
    --batch-size "${EVAL_BATCH_SIZE}" \
    --output-dir "${kde_eval}"

  python scripts/plot_training_curves.py \
    --run-dir "${kde_dir}" \
    --compare-task "${task}" \
    --grpo-dir "${grpo_dir}" \
    --kde-dir "${kde_dir}" \
    --sft-eval "${SFT_EVAL_JSON}" \
    --out-dir "${PLOTS_DIR}"
}

# Plot existing SFT base run curves if metrics.jsonl is present
if [[ -f "runs/sft_sflm_2task_a800/metrics.jsonl" ]]; then
  python scripts/plot_training_curves.py --run-dir runs/sft_sflm_2task_a800
fi

# 1. Sudoku Single-Task (Flow-GRPO vs KDE-CE)
run_task_pair "sudoku"

# 2. Countdown Single-Task (Flow-GRPO vs KDE-CE)
run_task_pair "countdown"

# 3. Final Cross-Task Summary Bar Chart
echo "=== [$(date '+%F %T')] Generating Final Summary Plots ==="
python scripts/plot_training_curves.py \
  --summary-suite "${SUITE_ROOT}" \
  --sft-eval "${SFT_EVAL_JSON}" \
  --out-dir "${PLOTS_DIR}"

echo "=== [$(date '+%F %T')] ALL SINGLE-TASK 2x2 EXPERIMENTS & PLOTS COMPLETED ==="
