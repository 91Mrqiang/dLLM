#!/usr/bin/env python3
"""Training & Evaluation Curve Visualization Suite for KDE-DFM.

Module role:
    Reads JSONL training logs (``metrics.jsonl``) and JSON evaluation reports
    (``metrics.json``) produced by SFT, Flow-GRPO, and KDE-CE runs, and saves
    publication-ready 300 DPI PNG figures for loss curves, KL divergence, learning
    rate schedules, rollout rewards, diversity, format validity, validation pass@1,
    Reward-KL Pareto trajectories, and final test-set comparisons.

Supported CLI modes:
    1. Per-run dashboard (works for SFT, Flow-GRPO, or KDE-CE):
        python scripts/plot_training_curves.py \\
            --run-dir runs/single_task/kde_ce_sudoku_a800

    2. Per-task Flow-GRPO vs KDE-CE comparison + Reward-KL trajectory:
        python scripts/plot_training_curves.py \\
            --compare-task sudoku \\
            --grpo-dir runs/single_task/flow_grpo_sudoku_a800 \\
            --kde-dir runs/single_task/kde_ce_sudoku_a800 \\
            --sft-eval runs/eval_sflm_sft_2task_a800/metrics.json \\
            --out-dir runs/single_task/plots

    3. Multi-task final test metrics grouped bar chart:
        python scripts/plot_training_curves.py \\
            --summary-suite runs/single_task \\
            --sft-eval runs/eval_sflm_sft_2task_a800/metrics.json \\
            --out-dir runs/single_task/plots

Inputs:
    - ``<run_dir>/metrics.jsonl``: Line-delimited JSON objects logged per epoch and per
      validation event (``event == "val"``).
    - ``<eval_dir>/metrics.json``: Structured evaluation output from ``kde_dfm.eval.evaluate``.

Outputs:
    - ``<run_dir>/plots/training_curves.png`` (per-run 4-panel dashboard)
    - ``<out_dir>/<task>_training_comparison.png`` (4-panel Flow-GRPO vs KDE-CE curves)
    - ``<out_dir>/<task>_reward_kl_trajectory.png`` (Val pass@1 vs KL Pareto curve)
    - ``<out_dir>/<task>_format_diversity.png`` (Val format_valid & rollout diversity)
    - ``<out_dir>/single_task_test_summary.png`` (Grouped test-set bar chart)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

# Use headless Agg backend so plotting works reliably on remote GPU servers without X11.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Visual palette chosen for high contrast and colorblind safety.
COLORS = {
    "sft": "#4C566A",
    "grpo": "#D95F02",
    "kde": "#1B9E77",
    "accent": "#7570B3",
    "secondary": "#E7298A",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL log file into a list of dictionaries.

    Args:
        path: Path to ``metrics.jsonl``.

    Returns:
        List of parsed JSON objects in chronological order (empty if file is missing).
    """

    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_json(path: Path | None) -> dict[str, Any]:
    """Read a JSON file (such as ``metrics.json``) if it exists.

    Args:
        path: Optional path to a JSON file.

    Returns:
        Parsed dictionary, or empty dictionary if ``path`` is None or absent.
    """

    if path is None or not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def parse_rl_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Split RL ``metrics.jsonl`` rows into per-epoch training series and per-round val series.

    Args:
        rows: Raw list of JSONL dictionaries from Flow-GRPO or KDE-CE training.

    Returns:
        Dictionary with keys:
          - ``algo``: ``"kde_ce"`` or ``"flow_grpo"``
          - ``tasks``: sorted list of task names discovered in ``reward_<task>`` keys
          - ``train``: list of epoch-level dictionaries sorted by ``(round, epoch)``
          - ``val``: list of round-level validation dictionaries sorted by ``round``
          - ``x_epoch``: continuous round-aligned x coordinates (``round + epoch / epochs_per_round``)
    """

    train_rows = [r for r in rows if r.get("event") != "val" and "round" in r]
    val_rows = [r for r in rows if r.get("event") == "val" and "round" in r]

    train_rows.sort(key=lambda r: (int(r["round"]), int(r.get("epoch", 0))))
    val_rows.sort(key=lambda r: int(r["round"]))

    algo = "kde_ce" if any("kde_ce_loss" in r for r in train_rows) else "flow_grpo"
    tasks = sorted(
        {
            k[len("reward_") :]
            for r in train_rows
            for k in r
            if k.startswith("reward_")
        }
    )

    max_epoch = max((int(r.get("epoch", 0)) for r in train_rows), default=0) + 1
    x_epoch = [float(r["round"]) + float(r.get("epoch", 0)) / float(max_epoch) for r in train_rows]

    return {
        "algo": algo,
        "tasks": tasks,
        "train": train_rows,
        "val": val_rows,
        "x_epoch": x_epoch,
    }


def _style_axis(ax, title: str, xlabel: str, ylabel: str) -> None:
    """Apply consistent grid, spine, and typography styling to a matplotlib axis."""

    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_sft_run(run_dir: Path, out_path: Path) -> Path:
    """Plot loss, validation loss, LR, and validation pass@1 curves for an SFT run.

    Args:
        run_dir: SFT output directory containing ``metrics.jsonl``.
        out_path: Destination PNG file path.

    Returns:
        Path to the saved PNG image.
    """

    rows = load_jsonl(run_dir / "metrics.jsonl")
    if not rows:
        raise FileNotFoundError(f"No metrics found in {run_dir / 'metrics.jsonl'}")

    epochs = [int(r.get("epoch", idx)) for idx, r in enumerate(rows)]
    train_loss = [float(r.get("train_loss", np.nan)) for r in rows]
    val_loss = [float(r.get("val_loss", np.nan)) for r in rows]
    lrs = [float(r.get("lr", np.nan)) for r in rows]
    val_avg = [float(r.get("val_pass1_avg", np.nan)) * 100.0 for r in rows]
    tasks = sorted(
        {
            k[len("val_pass1_") :]
            for r in rows
            for k in r
            if k.startswith("val_pass1_") and k != "val_pass1_avg"
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=300)

    # Panel 1: Train & Val Loss
    axes[0].plot(epochs, train_loss, marker="o", ms=3, color=COLORS["grpo"], label="Train Loss")
    if not all(np.isnan(val_loss)):
        axes[0].plot(epochs, val_loss, marker="s", ms=3, color=COLORS["kde"], label="Val Loss")
    _style_axis(axes[0], "SFT Loss Curves", "Epoch", "Masked CE Loss")
    axes[0].legend(frameon=False, fontsize=8.5)

    # Panel 2: Validation pass@1
    if not all(np.isnan(val_avg)):
        axes[1].plot(epochs, val_avg, marker="o", ms=3.5, lw=2.0, color=COLORS["sft"], label="Macro Avg")
    for idx, task in enumerate(tasks):
        vals = [float(r.get(f"val_pass1_{task}", np.nan)) * 100.0 for r in rows]
        axes[1].plot(epochs, vals, linestyle="--", marker=".", ms=3, label=task.capitalize())
    _style_axis(axes[1], "SFT Validation Pass@1 (%)", "Epoch", "Pass@1 (%)")
    axes[1].legend(frameon=False, fontsize=8.5)

    # Panel 3: Learning Rate
    axes[2].plot(epochs, lrs, color=COLORS["accent"], lw=2.0)
    _style_axis(axes[2], "Learning Rate Schedule", "Epoch", "LR")
    axes[2].ticklabel_format(style="sci", axis="y", scilimits=(0, 0))

    fig.suptitle(f"SFT Training Dashboard: {run_dir.name}", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_rl_run(run_dir: Path, out_path: Path) -> Path:
    """Plot a 4-panel training dashboard for a single Flow-GRPO or KDE-CE run.

    Panels generated:
        1. Total Loss & Primary Objective Loss (``kde_ce_loss`` or ``pg_loss``)
        2. KL Divergence (left axis) & Learning Rate Schedule (right axis)
        3. Rollout Training Reward (%) & Rollout Diversity (``uniq_<task>``)
        4. Held-out Validation ``pass@1`` (%) & ``format_valid`` (%) + best-round star

    Args:
        run_dir: Run directory containing ``metrics.jsonl``.
        out_path: Destination PNG file path.

    Returns:
        Path to the saved PNG image.
    """

    rows = load_jsonl(run_dir / "metrics.jsonl")
    if not rows:
        raise FileNotFoundError(f"No metrics found in {run_dir / 'metrics.jsonl'}")
    if any("train_loss" in r for r in rows):
        return plot_sft_run(run_dir, out_path)

    parsed = parse_rl_metrics(rows)
    train_rows = parsed["train"]
    val_rows = parsed["val"]
    x_ep = parsed["x_epoch"]
    algo = parsed["algo"]
    tasks = parsed["tasks"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=300)
    primary_color = COLORS["kde"] if algo == "kde_ce" else COLORS["grpo"]

    # Panel 1: Loss curves
    ax = axes[0, 0]
    total_loss = [float(r["loss"]) for r in train_rows]
    ax.plot(x_ep, total_loss, marker="o", ms=4, lw=2.0, color=primary_color, label="Total Loss")
    if algo == "kde_ce":
        ce_loss = [float(r.get("kde_ce_loss", np.nan)) for r in train_rows]
        ax.plot(x_ep, ce_loss, linestyle="--", marker="s", ms=3, color=COLORS["accent"], label="KDE-CE Loss")
        title_loss = "KDE-CE Loss Curves"
    else:
        pg_loss = [float(r.get("pg_loss", np.nan)) for r in train_rows]
        ax.plot(x_ep, pg_loss, linestyle="--", marker="s", ms=3, color=COLORS["accent"], label="PG Surrogate Loss")
        title_loss = "Flow-GRPO Loss Curves"
    _style_axis(ax, title_loss, "Round", "Loss")
    ax.legend(frameon=False, fontsize=8.5)

    # Panel 2: KL Divergence + Learning Rate
    ax = axes[0, 1]
    kl_vals = [float(r.get("kl_loss", 0.0)) for r in train_rows]
    ln1 = ax.plot(x_ep, kl_vals, marker="o", ms=4, lw=2.0, color=COLORS["secondary"], label="KL Divergence")
    _style_axis(ax, "KL Regularization & LR Schedule", "Round", "KL Loss")
    lrs = [float(r["lr"]) for r in train_rows if "lr" in r]
    if len(lrs) == len(x_ep):
        ax2 = ax.twinx()
        ln2 = ax2.plot(x_ep, lrs, linestyle=":", marker="^", ms=3.5, color=COLORS["sft"], label="Learning Rate")
        ax2.set_ylabel("Learning Rate", fontsize=9.5, color=COLORS["sft"])
        ax2.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
        ax2.spines["top"].set_visible(False)
        lines = ln1 + ln2
        ax.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=8.5, loc="best")
    else:
        ax.legend(frameon=False, fontsize=8.5)

    # Panel 3: Rollout Reward & Diversity (deduplicated per round)
    ax = axes[1, 0]
    seen_rounds: set[int] = set()
    round_rows: list[dict[str, Any]] = []
    for r in train_rows:
        rd = int(r["round"])
        if rd not in seen_rounds:
            seen_rounds.add(rd)
            round_rows.append(r)
    r_idx = [int(r["round"]) for r in round_rows]
    lines_p3 = []
    for t in tasks:
        rew = [float(r.get(f"reward_{t}", 0.0)) * 100.0 for r in round_rows]
        lines_p3 += ax.plot(r_idx, rew, marker="o", lw=2.0, label=f"Reward: {t} (%)")
    _style_axis(ax, "Rollout Reward & Sample Diversity", "Round", "Rollout Reward (%)")
    ax3 = ax.twinx()
    for t in tasks:
        uniq = [float(r.get(f"uniq_{t}", np.nan)) for r in round_rows]
        if not all(np.isnan(uniq)):
            lines_p3 += ax3.plot(
                r_idx, uniq, linestyle="--", marker="x", ms=4.5, color=COLORS["accent"], label=f"Unique/8: {t}"
            )
    ax3.set_ylabel("Unique Responses per Group (max 8)", fontsize=9.5, color=COLORS["accent"])
    ax3.spines["top"].set_visible(False)
    ax.legend(lines_p3, [l.get_label() for l in lines_p3], frameon=False, fontsize=8.0, loc="best")

    # Panel 4: Held-out Val pass@1 + Format Validity / Diagnostic
    ax = axes[1, 1]
    if val_rows:
        vx = [int(r["round"]) for r in val_rows]
        v_avg = [float(r.get("val_pass1_avg", 0.0)) * 100.0 for r in val_rows]
        lns = ax.plot(vx, v_avg, marker="o", lw=2.2, color=primary_color, label="Val pass@1 (%)")
        best_pts = [(int(r["round"]), float(r["val_pass1_avg"]) * 100.0) for r in val_rows if r.get("is_best")]
        if best_pts:
            bx, by = best_pts[-1]
            ax.scatter([bx], [by], marker="*", s=180, color="#E6AB02", zorder=5, label=f"Best (R{bx}: {by:.1f}%)")
        if any("val_format_valid_avg" in r for r in val_rows):
            v_fmt = [float(r.get("val_format_valid_avg", np.nan)) * 100.0 for r in val_rows]
            lns += ax.plot(vx, v_fmt, linestyle="--", marker="s", ms=3.5, color=COLORS["sft"], label="Val format_valid (%)")
        _style_axis(ax, "Held-Out Validation Pass@1 & Format", "Round", "Rate (%)")
        ax.legend(frameon=False, fontsize=8.5, loc="best")
    else:
        diag_key = "mean_ess" if algo == "kde_ce" else "clip_fraction"
        diag_vals = [float(r.get(diag_key, 0.0)) for r in train_rows]
        ax.plot(x_ep, diag_vals, marker="o", color=COLORS["accent"], label=diag_key)
        _style_axis(ax, f"Training Diagnostic ({diag_key})", "Round", diag_key)
        ax.legend(frameon=False, fontsize=8.5)

    fig.suptitle(f"{algo.upper()} Training Dashboard: {run_dir.name}", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_task_comparison(
    task: str,
    grpo_dir: Path,
    kde_dir: Path,
    out_dir: Path,
    *,
    sft_eval_path: Path | None = None,
) -> list[Path]:
    """Generate head-to-head Flow-GRPO vs KDE-CE comparison plots for one task.

    Generates three figures under ``out_dir``:
      1. ``<task>_training_comparison.png``: 2x2 curves (Loss, KL, Rollout Reward, Val pass@1)
      2. ``<task>_reward_kl_trajectory.png``: Val pass@1 vs KL trajectory across rounds
      3. ``<task>_format_diversity.png``: Val format_valid & rollout uniqueness curves

    Args:
        task: Benchmark task name (e.g. ``"sudoku"`` or ``"countdown"``).
        grpo_dir: Flow-GRPO run directory containing ``metrics.jsonl``.
        kde_dir: KDE-CE run directory containing ``metrics.jsonl``.
        out_dir: Output directory for PNG figures.
        sft_eval_path: Optional path to SFT baseline ``metrics.json`` for reference dashed line.

    Returns:
        List of Paths to generated PNG files.
    """

    grpo = parse_rl_metrics(load_jsonl(grpo_dir / "metrics.jsonl"))
    kde = parse_rl_metrics(load_jsonl(kde_dir / "metrics.jsonl"))
    sft_json = load_json(sft_eval_path)
    sft_pass1 = None
    if task in sft_json.get("tasks", {}):
        sft_pass1 = float(sft_json["tasks"][task]["pass_at_1"]) * 100.0

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # ---- Figure 1: 2x2 Training Curves Comparison ----
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=300)

    # (0,0) Training Loss (normalized dual-axis since PG surrogate and CE have different scales)
    ax = axes[0, 0]
    l1 = ax.plot(
        kde["x_epoch"],
        [float(r["loss"]) for r in kde["train"]],
        marker="o",
        ms=4,
        lw=2.0,
        color=COLORS["kde"],
        label="KDE-CE Total Loss (left)",
    )
    _style_axis(ax, f"{task.capitalize()}: Training Loss Curves", "Round", "KDE-CE Loss")
    ax_r = ax.twinx()
    l2 = ax_r.plot(
        grpo["x_epoch"],
        [float(r["loss"]) for r in grpo["train"]],
        marker="s",
        ms=4,
        lw=2.0,
        linestyle="--",
        color=COLORS["grpo"],
        label="Flow-GRPO Total Loss (right)",
    )
    ax_r.set_ylabel("Flow-GRPO Loss", fontsize=9.5, color=COLORS["grpo"])
    ax_r.spines["top"].set_visible(False)
    ax.legend(l1 + l2, [l.get_label() for l in l1 + l2], frameon=False, fontsize=8.5, loc="best")

    # (0,1) KL Divergence
    ax = axes[0, 1]
    ax.plot(
        grpo["x_epoch"],
        [float(r.get("kl_loss", 0.0)) for r in grpo["train"]],
        marker="s",
        ms=4,
        lw=2.0,
        color=COLORS["grpo"],
        label="Flow-GRPO (k3 KL)",
    )
    ax.plot(
        kde["x_epoch"],
        [float(r.get("kl_loss", 0.0)) for r in kde["train"]],
        marker="o",
        ms=4,
        lw=2.0,
        color=COLORS["kde"],
        label="KDE-CE (exact KL)",
    )
    _style_axis(ax, f"{task.capitalize()}: KL Divergence vs SFT Reference", "Round", "KL Loss")
    ax.legend(frameon=False, fontsize=8.5)

    # (1,0) Rollout Training Reward (%)
    ax = axes[1, 0]
    for name, data, col, mk in [
        ("Flow-GRPO", grpo, COLORS["grpo"], "s"),
        ("KDE-CE", kde, COLORS["kde"], "o"),
    ]:
        seen: set[int] = set()
        rx, ry = [], []
        for r in data["train"]:
            rd = int(r["round"])
            if rd not in seen:
                seen.add(rd)
                rx.append(rd)
                ry.append(float(r.get(f"reward_{task}", 0.0)) * 100.0)
        ax.plot(rx, ry, marker=mk, ms=5, lw=2.0, color=col, label=name)
    _style_axis(ax, f"{task.capitalize()}: Training Rollout Reward (%)", "Round", "Rollout Accuracy (%)")
    ax.legend(frameon=False, fontsize=8.5)

    # (1,1) Held-out Validation pass@1 (%)
    ax = axes[1, 1]
    for name, data, col, mk in [
        ("Flow-GRPO", grpo, COLORS["grpo"], "s"),
        ("KDE-CE", kde, COLORS["kde"], "o"),
    ]:
        vx = [int(r["round"]) for r in data["val"]]
        vy = [float(r.get(f"val_pass1_{task}", r.get("val_pass1_avg", 0.0))) * 100.0 for r in data["val"]]
        ax.plot(vx, vy, marker=mk, ms=5, lw=2.2, color=col, label=name)
    if sft_pass1 is not None:
        ax.axhline(sft_pass1, linestyle=":", lw=1.8, color=COLORS["sft"], label=f"SFT Test Base ({sft_pass1:.1f}%)")
    _style_axis(ax, f"{task.capitalize()}: Held-Out Validation Pass@1 (%)", "Round", "Val Pass@1 (%)")
    ax.legend(frameon=False, fontsize=8.5)

    fig.suptitle(f"Single-Task Head-to-Head: {task.capitalize()} (Flow-GRPO vs KDE-CE)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p1 = out_dir / f"{task}_training_comparison.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # ---- Figure 2: Reward-KL Pareto Trajectory ----
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=300)
    for name, data, col, mk in [
        ("Flow-GRPO", grpo, COLORS["grpo"], "s"),
        ("KDE-CE", kde, COLORS["kde"], "o"),
    ]:
        kl_by_round: dict[int, float] = {}
        for r in data["train"]:
            kl_by_round[int(r["round"])] = float(r.get("kl_loss", 0.0))
        xs, ys, labels = [], [], []
        for vr in data["val"]:
            rd = int(vr["round"])
            if rd in kl_by_round:
                xs.append(kl_by_round[rd])
                ys.append(float(vr.get(f"val_pass1_{task}", vr.get("val_pass1_avg", 0.0))) * 100.0)
                labels.append(f"R{rd}")
        if xs:
            ax.plot(xs, ys, marker=mk, ms=6, lw=2.0, color=col, label=name)
            for x_pt, y_pt, lb in zip(xs, ys, labels):
                ax.annotate(lb, (x_pt, y_pt), textcoords="offset points", xytext=(4, 4), fontsize=8, color=col)
    if sft_pass1 is not None:
        ax.axhline(sft_pass1, linestyle=":", lw=1.6, color=COLORS["sft"], label=f"SFT Base ({sft_pass1:.1f}%)")
    _style_axis(ax, f"{task.capitalize()}: Validation Accuracy vs KL Trajectory", "End-of-Round KL Divergence", "Val Pass@1 (%)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    p2 = out_dir / f"{task}_reward_kl_trajectory.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # ---- Figure 3: Format Validity & Rollout Diversity ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)
    ax = axes[0]
    for name, data, col, mk in [
        ("Flow-GRPO", grpo, COLORS["grpo"], "s"),
        ("KDE-CE", kde, COLORS["kde"], "o"),
    ]:
        vx = [int(r["round"]) for r in data["val"] if f"val_format_valid_{task}" in r]
        vf = [float(r[f"val_format_valid_{task}"]) * 100.0 for r in data["val"] if f"val_format_valid_{task}" in r]
        if vx:
            ax.plot(vx, vf, marker=mk, ms=5, lw=2.2, color=col, label=name)
    _style_axis(ax, f"{task.capitalize()}: Validation Format Validity (%)", "Round", "Format Valid (%)")
    ax.set_ylim(bottom=max(0.0, ax.get_ylim()[0] - 5.0), top=102.0)
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    for name, data, col, mk in [
        ("Flow-GRPO", grpo, COLORS["grpo"], "s"),
        ("KDE-CE", kde, COLORS["kde"], "o"),
    ]:
        seen = set()
        rx, ru = [], []
        for r in data["train"]:
            rd = int(r["round"])
            if rd not in seen and f"uniq_{task}" in r:
                seen.add(rd)
                rx.append(rd)
                ru.append(float(r[f"uniq_{task}"]))
        if rx:
            ax.plot(rx, ru, marker=mk, ms=5, lw=2.2, color=col, label=name)
    _style_axis(ax, f"{task.capitalize()}: Rollout Diversity (Unique / 8)", "Round", "Unique Responses per Group")
    ax.legend(frameon=False, fontsize=9)

    fig.suptitle(f"{task.capitalize()}: Structural Integrity & Diversity Diagnostics", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    p3 = out_dir / f"{task}_format_diversity.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    return saved


def plot_single_task_test_summary(
    suite_root: Path,
    sft_eval_path: Path,
    out_path: Path,
    *,
    tasks: tuple[str, ...] = ("sudoku", "countdown", "gsm8k"),
    extra_sft_evals: dict[str, Path] | None = None,
    grpo_eval_overrides: dict[str, str] | None = None,
) -> Path | None:
    """Plot grouped bar charts comparing SFT vs Flow-GRPO vs KDE-CE on final test metrics.

    Expects evaluation JSON files at:
      - ``sft_eval_path`` (or task-specific path in ``extra_sft_evals``)
      - ``<suite_root>/eval_flow_grpo_<task>_best/metrics.json`` (or override in ``grpo_eval_overrides``)
      - ``<suite_root>/eval_kde_ce_<task>_best/metrics.json``

    Args:
        suite_root: Directory containing single-task evaluation outputs.
        sft_eval_path: Path to default SFT baseline ``metrics.json``.
        out_path: Destination PNG file path.
        tasks: Ordered tuple of tasks to include when all three eval JSONs exist.
        extra_sft_evals: Optional per-task override paths for dedicated single-task SFT evals.
        grpo_eval_overrides: Optional mapping ``{task: eval_dir_name}`` (e.g. for Flow-GRPO v2).

    Returns:
        Path to saved PNG chart, or None if no evaluation files are ready yet.
    """

    default_sft_data = load_json(sft_eval_path).get("tasks", {})
    extra_sft = extra_sft_evals or {}
    grpo_ov = grpo_eval_overrides or {}
    metrics_spec = [
        ("pass_at_1", "Test pass@1 (%)"),
        ("stochastic_pass_at_1", "Stochastic pass@1 (%)"),
        ("pass_at_4", "Test pass@4 (%)"),
        ("format_valid_rate", "Format Valid (%)"),
    ]

    task_records: dict[str, dict[str, dict[str, float]]] = {}
    for task in tasks:
        grpo_dir_name = grpo_ov.get(task, f"eval_flow_grpo_{task}_best")
        grpo_m = load_json(suite_root / grpo_dir_name / "metrics.json").get("tasks", {}).get(task)
        kde_m = load_json(suite_root / f"eval_kde_ce_{task}_best" / "metrics.json").get("tasks", {}).get(task)
        if task in extra_sft and extra_sft[task].is_file():
            sft_m = load_json(extra_sft[task]).get("tasks", {}).get(task)
        else:
            sft_m = default_sft_data.get(task)
        if sft_m and grpo_m and kde_m:
            task_records[task] = {"SFT Base": sft_m, "Flow-GRPO": grpo_m, "KDE-CE": kde_m}

    if not task_records:
        return None

    fig, axes = plt.subplots(1, len(task_records), figsize=(6.2 * len(task_records), 5.0), dpi=300)
    if len(task_records) == 1:
        axes = [axes]

    method_order = [("SFT Base", COLORS["sft"]), ("Flow-GRPO", COLORS["grpo"]), ("KDE-CE", COLORS["kde"])]
    x = np.arange(len(metrics_spec))
    width = 0.25

    for ax, (task, methods) in zip(axes, task_records.items()):
        n_test = int(methods["SFT Base"].get("num_samples", 500))
        for idx, (m_name, col) in enumerate(method_order):
            vals = [float(methods[m_name].get(k, 0.0)) * 100.0 for k, _ in metrics_spec]
            bars = ax.bar(x + (idx - 1) * width, vals, width, label=m_name, color=col, alpha=0.92)
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 1.0,
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold",
                )
        ax.set_xticks(x)
        ax.set_xticklabels([label for _, label in metrics_spec], fontsize=8.5)
        ax.set_ylim(0, 114)
        _style_axis(ax, f"{task.upper()} (Single-Task LoRA, N={n_test})", "Metric", "Score (%)")
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.suptitle("Single-Task LoRA Final Test Evaluation: SFT vs Flow-GRPO vs KDE-CE", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``plot_training_curves.py``."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        action="append",
        default=[],
        help="One or more run directories containing metrics.jsonl to plot individual dashboards.",
    )
    parser.add_argument("--compare-task", type=str, default=None, help="Task name for head-to-head comparison.")
    parser.add_argument("--grpo-dir", type=Path, default=None, help="Flow-GRPO run directory for --compare-task.")
    parser.add_argument("--kde-dir", type=Path, default=None, help="KDE-CE run directory for --compare-task.")
    parser.add_argument("--summary-suite", type=Path, default=None, help="Root directory of single-task evals.")
    parser.add_argument("--sft-eval", type=Path, default=None, help="Path to default SFT baseline metrics.json.")
    parser.add_argument(
        "--gsm8k-sft-eval",
        type=Path,
        default=None,
        help="Optional dedicated GSM8K SFT baseline metrics.json.",
    )
    parser.add_argument(
        "--use-grpo-v2",
        action="store_true",
        help="Use eval_flow_grpo_{sudoku,countdown}_v2_best for Sudoku/Countdown summary bars.",
    )
    parser.add_argument(
        "--summary-filename",
        type=str,
        default="single_task_test_summary.png",
        help="Output filename for the grouped summary bar chart.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/single_task/plots"),
        help="Destination folder for comparative figures.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for generating all requested training and evaluation figures."""

    args = build_parser().parse_args(argv)
    generated: list[Path] = []

    for run_dir in args.run_dir:
        out = plot_rl_run(run_dir, run_dir / "plots" / "training_curves.png")
        generated.append(out)

    if args.compare_task and args.grpo_dir and args.kde_dir:
        generated.extend(
            plot_task_comparison(
                args.compare_task,
                args.grpo_dir,
                args.kde_dir,
                args.out_dir,
                sft_eval_path=args.sft_eval,
            )
        )

    if args.summary_suite and args.sft_eval:
        extra_sft = {"gsm8k": args.gsm8k_sft_eval} if args.gsm8k_sft_eval else {}
        grpo_ov = (
            {
                "sudoku": "eval_flow_grpo_sudoku_v2_best",
                "countdown": "eval_flow_grpo_countdown_v2_best",
            }
            if args.use_grpo_v2
            else {}
        )
        bar_path = plot_single_task_test_summary(
            args.summary_suite,
            args.sft_eval,
            args.out_dir / args.summary_filename,
            extra_sft_evals=extra_sft,
            grpo_eval_overrides=grpo_ov,
        )
        if bar_path is not None:
            generated.append(bar_path)

    for path in generated:
        print(f"Saved plot: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
