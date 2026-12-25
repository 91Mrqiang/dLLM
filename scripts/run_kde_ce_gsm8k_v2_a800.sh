#!/usr/bin/env bash
# Native TinyGSM KDE-CE v2 Pipeline on 1x A800 80GB (NFE=64, max_length=256)
#
# Stages:
#   1. Train KDE-CE v2 (full_disagreement kernel h=0.03, PAD-masked, prompt-balanced, 48-layer LoRA, 10 rounds)
#   2. Evaluate checkpoints/best AND checkpoints/round_9 on full GSM8K test (N=1,319)
#   3. Generate 300 DPI KDE-CE v2 dashboard + full Head-to-Head Flow-GRPO v2 vs KDE-CE v2 comparison plots

set -euo pipefail

cd "$(dirname "$0")/.."
source env_zjq.sh

export PYTHONPATH="${PYTHONPATH:-}:."
export PYTHONUNBUFFERED=1

ROOT="runs/gsm8k_native"
RUN_DIR="${ROOT}/kde_ce_gsm8k_v2_a800"
mkdir -p "${ROOT}/logs" "${ROOT}/plots_v2"

echo "================================================================="
echo "[Stage 1] KDE-CE v2 Training on GSM8K (len=256, NFE=64, 10 rounds)"
echo "================================================================="
python -m kde_dfm.train_kde \
  --config configs/train/kde_ce_gsm8k_native_v2_a800.yaml \
  2>&1 | tee "${ROOT}/logs/v2_kde_ce_train.log"

echo "================================================================="
echo "[Stage 2a] Test Eval (N=1319): KDE-CE v2 checkpoints/best"
echo "================================================================="
python -m kde_dfm.eval.evaluate \
  --config configs/eval/sflm_gsm8k_native_a800.yaml \
  --adapter-path "${RUN_DIR}/checkpoints/best" \
  --output-dir "${ROOT}/eval_kde_ce_gsm8k_v2_best" \
  2>&1 | tee "${ROOT}/logs/v2_kde_ce_eval_best.log"

echo "================================================================="
echo "[Stage 2b] Test Eval (N=1319): KDE-CE v2 checkpoints/round_9"
echo "================================================================="
python -m kde_dfm.eval.evaluate \
  --config configs/eval/sflm_gsm8k_native_a800.yaml \
  --adapter-path "${RUN_DIR}/checkpoints/round_9" \
  --output-dir "${ROOT}/eval_kde_ce_gsm8k_v2_final" \
  2>&1 | tee "${ROOT}/logs/v2_kde_ce_eval_final.log"

echo "================================================================="
echo "[Stage 3] Generating 300 DPI Training & Head-to-Head Plots"
echo "================================================================="
python scripts/plot_training_curves.py \
  --run-dir "${RUN_DIR}" \
  --compare-task gsm8k \
  --grpo-dir "${ROOT}/flow_grpo_gsm8k_v2_a800" \
  --kde-dir "${RUN_DIR}" \
  --sft-eval "${ROOT}/eval_base_gsm8k/metrics.json" \
  --out-dir "${ROOT}/plots_v2" \
  2>&1 | tee "${ROOT}/logs/v2_kde_plots.log"

python - << 'PY'
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path("runs/gsm8k_native")
entries = [
    ("Zero-Shot Base", root / "eval_base_gsm8k/metrics.json", "#5E81AC"),
    ("Flow-GRPO v2\n(best R6)", root / "eval_flow_grpo_gsm8k_v2_best/metrics.json", "#D95F02"),
    ("KDE-CE v1\n(h=0.12)", root / "eval_kde_ce_gsm8k_best/metrics.json", "#A3BE8C"),
    ("KDE-CE v2\n(best val)", root / "eval_kde_ce_gsm8k_v2_best/metrics.json", "#1B9E77"),
    ("KDE-CE v2\n(final R9)", root / "eval_kde_ce_gsm8k_v2_final/metrics.json", "#0F6E52"),
]
loaded = [(lbl, json.loads(p.read_text(encoding="utf-8"))["tasks"]["gsm8k"], col) for lbl, p, col in entries if p.is_file()]
metrics = [
    ("pass_at_1", "Test pass@1 (%)"),
    ("stochastic_pass_at_1", "Stoch pass@1 (%)"),
    ("pass_at_4", "Test pass@4 (%)"),
    ("format_valid_rate", "Format Valid (%)"),
]

fig, ax = plt.subplots(figsize=(11.2, 5.2), dpi=300)
x = np.arange(len(metrics))
w = 0.82 / max(len(loaded), 1)
for idx, (lbl, m, col) in enumerate(loaded):
    vals = [float(m.get(k, 0.0) or 0.0) * 100.0 for k, _ in metrics]
    offset = (idx - (len(loaded) - 1) / 2.0) * w
    bars = ax.bar(x + offset, vals, w, label=lbl, color=col, alpha=0.92)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([t for _, t in metrics], fontsize=9.5)
ax.set_ylim(0, 105)
ax.set_ylabel("Score (%)", fontsize=10)
ax.set_title("GSM8K (N=1319, max_length=256, NFE=64): Zero-Shot Base vs Flow-GRPO v2 vs KDE-CE v2", fontsize=11.5, fontweight="bold")
ax.grid(True, axis="y", linestyle="--", alpha=0.35)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, fontsize=8.3, ncol=len(loaded), loc="upper left")
fig.tight_layout()
out = root / "plots_v2" / "gsm8k_v2_head_to_head_test.png"
fig.savefig(out, bbox_inches="tight")
print(f"Saved plot: {out}")
PY

echo "[DONE] KDE-CE v2 GSM8K pipeline finished successfully!"
