from __future__ import annotations

import unittest
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn

from kde_dfm.data.datasets import load_task_pools, score_response
from kde_dfm.rollouts.collect import RolloutRecord
from kde_dfm.targets.flow_grpo import (
    FlowGRPOConfig,
    flow_grpo_loss,
    sample_masked_inputs,
)
from kde_dfm.train_flow_grpo import build_cached_samples, run_flow_grpo_epoch


class _TinyDummyAdapter:
    """Minimal CPU-only diffusion model adapter for unit testing Flow-GRPO."""

    def __init__(self, vocab_size: int = 32, hidden: int = 16, mask_token_id: int = 31):
        self.mask_token_id = mask_token_id
        self.device = torch.device("cpu")
        self.model = nn.Sequential(
            nn.Embedding(vocab_size, hidden),
            nn.Linear(hidden, vocab_size),
        )

    @contextmanager
    def reference_mode(self):
        yield

    def score_tokens(self, token_ids, masked_positions=None):
        logits = self.model(token_ids)
        if masked_positions is not None:
            return logits.index_select(0, masked_positions)
        return logits

    def trainable_parameters(self):
        return list(self.model.parameters())


class FlowGRPOTests(unittest.TestCase):
    def test_sample_masked_inputs_preserves_prompt(self) -> None:
        full_ids = torch.arange(12, dtype=torch.long)
        gen = torch.Generator().manual_seed(0)
        masked_ids, masked_pos = sample_masked_inputs(
            full_ids, prompt_length=5, mask_token_id=99, mask_ratio=0.5, generator=gen
        )
        self.assertTrue(torch.equal(masked_ids[:5], full_ids[:5]))
        self.assertGreaterEqual(masked_pos.numel(), 1)
        self.assertTrue(bool((masked_pos >= 5).all()))
        self.assertTrue(bool((masked_ids[masked_pos] == 99).all()))

    def test_flow_grpo_loss_clipping_and_k3_kl(self) -> None:
        cfg = FlowGRPOConfig(clip_eps=0.2, lambda_kl=0.1, kl_estimator="k3")
        old_lp = torch.tensor([-2.0, -2.0], dtype=torch.float32)
        # Ratios: exp(0.5) ~= 1.6487 (clipped to 1.2 for +adv), exp(-0.5) ~= 0.6065 (clipped to 0.8 for -adv)
        cur_lp = torch.tensor([-1.5, -2.5], dtype=torch.float32, requires_grad=True)
        adv = torch.tensor([1.0, -1.0], dtype=torch.float32)
        ref_lp = torch.tensor([-2.0, -2.0], dtype=torch.float32)

        out = flow_grpo_loss(cur_lp, old_lp, adv, ref_log_probs=ref_lp, config=cfg)
        self.assertAlmostEqual(out.clip_fraction, 1.0, places=5)
        self.assertGreaterEqual(float(out.kl_loss.item()), 0.0)

        # When cur == ref, k3 KL must be exactly 0
        out_zero_kl = flow_grpo_loss(ref_lp, old_lp, adv, ref_log_probs=ref_lp, config=cfg)
        self.assertAlmostEqual(float(out_zero_kl.kl_loss.item()), 0.0, places=6)

    def test_cpu_flow_grpo_epoch_updates_weights(self) -> None:
        torch.manual_seed(42)
        adapter = _TinyDummyAdapter()
        before = adapter.model[1].weight.detach().clone()

        group_records = [
            RolloutRecord(
                round_index=0,
                prompt_id="p0",
                task="gsm8k",
                prompt="1+1=?",
                group_id="0:p0",
                sample_id=i,
                response="#### 2" if i % 2 == 0 else "#### 3",
                reward=1.0 if i % 2 == 0 else 0.0,
                token_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                shared_visible_mask=[True] * 4 + [False] * 6,
                metadata={"prompt_length": 4},
            )
            for i in range(4)
        ]

        flow_cfg = FlowGRPOConfig(num_mask_samples=2, lambda_kl=0.04)
        cached = build_cached_samples(adapter, group_records, flow_cfg, seed=42)
        self.assertEqual(len(cached), 8)

        optimizer = torch.optim.AdamW(adapter.trainable_parameters(), lr=1e-2)
        metrics = run_flow_grpo_epoch(
            adapter,
            cached,
            optimizer,
            flow_cfg,
            grad_accum_steps=2,
            use_bf16=False,
        )
        self.assertGreater(metrics["steps"], 0.0)
        after = adapter.model[1].weight.detach()
        self.assertFalse(torch.allclose(before, after))

    def test_mixture_v1_datasets_loaded_and_scorable(self) -> None:
        data_dir = Path("data/mixture_v1.0")
        if not data_dir.is_dir():
            self.skipTest("data/mixture_v1.0 not prepared yet")

        train_pools = load_task_pools(data_dir, split="train")
        test_pools = load_task_pools(data_dir, split="test")

        self.assertEqual(len(train_pools["gsm8k"]), 7473)
        self.assertEqual(len(test_pools["gsm8k"]), 1319)
        self.assertEqual(len(train_pools["math500"]), 500)
        self.assertEqual(len(test_pools["math500"]), 500)
        self.assertEqual(len(test_pools["countdown"]), 500)
        self.assertEqual(len(test_pools["sudoku"]), 500)

        # Verify ground-truth references score 1.0 on every task
        self.assertEqual(
            score_response("gsm8k", train_pools["gsm8k"][0]["answer"], train_pools["gsm8k"][0]),
            1.0,
        )
        self.assertEqual(
            score_response(
                "math500",
                f"\\boxed{{{train_pools['math500'][0]['reference']}}}",
                train_pools["math500"][0],
            ),
            1.0,
        )
        self.assertEqual(
            score_response(
                "countdown",
                f"<answer>{train_pools['countdown'][0]['reference_expression']}</answer>",
                train_pools["countdown"][0],
            ),
            1.0,
        )
        sudoku_sol = "".join(
            str(v) for row in train_pools["sudoku"][0]["solution"] for v in row
        )
        self.assertEqual(score_response("sudoku", sudoku_sol, train_pools["sudoku"][0]), 1.0)


if __name__ == "__main__":
    unittest.main()
