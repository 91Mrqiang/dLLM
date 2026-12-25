"""Unit tests for round-level cosine LR scheduling and training curve plotting."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kde_dfm.train_flow_grpo import compute_round_lr
from scripts.plot_training_curves import (
    plot_rl_run,
    plot_single_task_test_summary,
    plot_task_comparison,
)


class LRSchedulerAndPlotTests(unittest.TestCase):
    """Verify cosine LR annealing values and end-to-end matplotlib chart generation."""

    def test_compute_round_lr_constant_and_cosine(self) -> None:
        # Constant schedule preserves base_lr at every round
        for r in range(8):
            self.assertAlmostEqual(
                compute_round_lr(2e-5, r, 8, schedule="constant"), 2e-5, places=12
            )

        # Cosine schedule starts at base_lr, decays monotonically, and lands at min_lr_ratio * base_lr
        lrs = [compute_round_lr(1e-5, r, 8, schedule="cosine", min_lr_ratio=0.1) for r in range(8)]
        self.assertAlmostEqual(lrs[0], 1e-5, places=12)
        self.assertAlmostEqual(lrs[-1], 1e-6, places=12)
        for prev, nxt in zip(lrs, lrs[1:]):
            self.assertGreater(prev, nxt)

    def test_plot_training_curves_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grpo_dir = root / "flow_grpo_sudoku_a800"
            kde_dir = root / "kde_ce_sudoku_a800"
            grpo_dir.mkdir(parents=True)
            kde_dir.mkdir(parents=True)

            # Write synthetic Flow-GRPO & KDE-CE JSONL metrics
            grpo_rows = [
                {
                    "round": 0,
                    "epoch": 0,
                    "lr": 2.5e-5,
                    "loss": -0.01,
                    "pg_loss": -0.015,
                    "kl_loss": 0.02,
                    "clip_fraction": 0.05,
                    "reward_sudoku": 0.27,
                    "uniq_sudoku": 2.3,
                },
                {
                    "round": 0,
                    "event": "val",
                    "is_best": True,
                    "val_pass1_sudoku": 0.28,
                    "val_pass1_avg": 0.28,
                    "val_format_valid_sudoku": 0.96,
                    "val_format_valid_avg": 0.96,
                },
                {
                    "round": 1,
                    "epoch": 0,
                    "lr": 2.0e-5,
                    "loss": -0.02,
                    "pg_loss": -0.025,
                    "kl_loss": 0.04,
                    "clip_fraction": 0.08,
                    "reward_sudoku": 0.25,
                    "uniq_sudoku": 2.1,
                },
                {
                    "round": 1,
                    "event": "val",
                    "is_best": False,
                    "val_pass1_sudoku": 0.25,
                    "val_pass1_avg": 0.25,
                    "val_format_valid_sudoku": 0.92,
                    "val_format_valid_avg": 0.92,
                },
            ]
            kde_rows = [
                {
                    "round": 0,
                    "epoch": 0,
                    "lr": 1.2e-5,
                    "loss": 0.20,
                    "kde_ce_loss": 0.195,
                    "kl_loss": 0.015,
                    "mean_ess": 4.6,
                    "reward_sudoku": 0.28,
                    "uniq_sudoku": 2.4,
                },
                {
                    "round": 0,
                    "event": "val",
                    "is_best": True,
                    "val_pass1_sudoku": 0.30,
                    "val_pass1_avg": 0.30,
                    "val_format_valid_sudoku": 1.0,
                    "val_format_valid_avg": 1.0,
                },
                {
                    "round": 1,
                    "epoch": 0,
                    "lr": 1.0e-5,
                    "loss": 0.17,
                    "kde_ce_loss": 0.162,
                    "kl_loss": 0.025,
                    "mean_ess": 4.5,
                    "reward_sudoku": 0.31,
                    "uniq_sudoku": 2.5,
                },
                {
                    "round": 1,
                    "event": "val",
                    "is_best": True,
                    "val_pass1_sudoku": 0.32,
                    "val_pass1_avg": 0.32,
                    "val_format_valid_sudoku": 1.0,
                    "val_format_valid_avg": 1.0,
                },
            ]
            (grpo_dir / "metrics.jsonl").write_text(
                "\n".join(json.dumps(r) for r in grpo_rows) + "\n", encoding="utf-8"
            )
            (kde_dir / "metrics.jsonl").write_text(
                "\n".join(json.dumps(r) for r in kde_rows) + "\n", encoding="utf-8"
            )

            # Synthetic eval metrics.json
            sft_eval = root / "sft_metrics.json"
            sft_eval.write_text(
                json.dumps(
                    {
                        "tasks": {
                            "sudoku": {
                                "pass_at_1": 0.272,
                                "stochastic_pass_at_1": 0.2525,
                                "pass_at_4": 0.37,
                                "format_valid_rate": 1.0,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            for tag, p1, p4, fmt in [
                ("eval_flow_grpo_sudoku_best", 0.24, 0.33, 0.94),
                ("eval_kde_ce_sudoku_best", 0.31, 0.43, 1.0),
            ]:
                ev_dir = root / tag
                ev_dir.mkdir(parents=True)
                (ev_dir / "metrics.json").write_text(
                    json.dumps(
                        {
                            "tasks": {
                                "sudoku": {
                                    "pass_at_1": p1,
                                    "stochastic_pass_at_1": p1,
                                    "pass_at_4": p4,
                                    "format_valid_rate": fmt,
                                }
                            }
                        }
                    ),
                    encoding="utf-8",
                )

            p_grpo = plot_rl_run(grpo_dir, grpo_dir / "plots" / "training_curves.png")
            p_kde = plot_rl_run(kde_dir, kde_dir / "plots" / "training_curves.png")
            comp_paths = plot_task_comparison(
                "sudoku", grpo_dir, kde_dir, root / "plots", sft_eval_path=sft_eval
            )
            bar_path = plot_single_task_test_summary(
                root, sft_eval, root / "plots" / "single_task_test_summary.png"
            )

            for path in [p_grpo, p_kde, *comp_paths, bar_path]:
                self.assertIsNotNone(path)
                self.assertTrue(path.is_file() and path.stat().st_size > 1000)


if __name__ == "__main__":
    unittest.main()
