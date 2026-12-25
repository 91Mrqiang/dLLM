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
    masked_sequence_log_prob,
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

    def test_full_grpo_step_old_vs_fused_gradients_match(self) -> None:
        """Compare a complete Flow-GRPO step (loss + per-param grads + weight update)
        between legacy log_softmax+gather and fused -F.cross_entropy."""

        def _legacy_masked_sequence_log_prob(logits, target_ids, positions, reduction="mean"):
            sel = logits.index_select(0, positions).float()
            lps = torch.log_softmax(sel, dim=-1)
            tok_lps = lps.gather(-1, target_ids.index_select(0, positions).unsqueeze(-1)).squeeze(-1)
            return tok_lps.mean() if reduction == "mean" else tok_lps.sum()

        for reduction in ("mean", "sum"):
            torch.manual_seed(123)
            adapter_old = _TinyDummyAdapter(vocab_size=64, hidden=24, mask_token_id=63)
            adapter_new = _TinyDummyAdapter(vocab_size=64, hidden=24, mask_token_id=63)
            adapter_new.model.load_state_dict(adapter_old.model.state_dict())

            flow_cfg = FlowGRPOConfig(clip_eps=0.2, lambda_kl=0.04, kl_estimator="k3")
            opt_old = torch.optim.AdamW(adapter_old.trainable_parameters(), lr=1e-3)
            opt_new = torch.optim.AdamW(adapter_new.trainable_parameters(), lr=1e-3)
            opt_old.zero_grad(set_to_none=True)
            opt_new.zero_grad(set_to_none=True)

            # Simulate a 4-sample accumulated Flow-GRPO step with mixed advantages & non-unit ratios
            gen = torch.Generator().manual_seed(7)
            batch_specs = [
                (1.2, 0.85, -0.15),   # +adv, ratio != 1 (unclipped)
                (-1.1, 1.10, 0.25),   # -adv, ratio != 1 (clipped)
                (0.7, 0.95, 0.30),    # +adv, ratio != 1 (clipped)
                (-0.8, 1.10, -0.08),  # -adv, ratio != 1 (unclipped)
            ]

            for adv_val, t_w, lp_shift in batch_specs:
                clean_ids = torch.randint(0, 62, (16,), generator=gen, dtype=torch.long)
                masked_ids, masked_pos = sample_masked_inputs(
                    clean_ids, prompt_length=5, mask_token_id=63, mask_ratio=0.5, generator=gen
                )

                with torch.no_grad():
                    base_lp = masked_sequence_log_prob(
                        adapter_old.score_tokens(masked_ids),
                        clean_ids,
                        masked_pos,
                        reduction=reduction,
                    )
                    self.assertEqual(base_lp.shape, torch.Size([]))
                    old_lp = (base_lp + lp_shift).unsqueeze(0)
                    ref_lp = (base_lp - 0.12).unsqueeze(0)

                adv = torch.tensor([adv_val], dtype=torch.float32)
                tw = torch.tensor([t_w], dtype=torch.float32)

                # Legacy path
                logits_old = adapter_old.score_tokens(masked_ids)
                cur_lp_old = _legacy_masked_sequence_log_prob(
                    logits_old, clean_ids, masked_pos, reduction=reduction
                )
                self.assertEqual(cur_lp_old.shape, torch.Size([]))
                out_old = flow_grpo_loss(
                    cur_lp_old.unsqueeze(0),
                    old_lp,
                    adv,
                    ref_log_probs=ref_lp,
                    time_weights=tw,
                    config=flow_cfg,
                )
                (out_old.loss / len(batch_specs)).backward()

                # New fused path (exact GRPO call pattern: .unsqueeze(0))
                logits_new = adapter_new.score_tokens(masked_ids)
                cur_lp_new = masked_sequence_log_prob(
                    logits_new, clean_ids, masked_pos, reduction=reduction
                )
                self.assertEqual(cur_lp_new.shape, torch.Size([]))
                out_new = flow_grpo_loss(
                    cur_lp_new.unsqueeze(0),
                    old_lp,
                    adv,
                    ref_log_probs=ref_lp,
                    time_weights=tw,
                    config=flow_cfg,
                )
                (out_new.loss / len(batch_specs)).backward()

                self.assertAlmostEqual(
                    float(cur_lp_old.item()), float(cur_lp_new.item()), places=5
                )
                self.assertAlmostEqual(
                    float(out_old.loss.item()), float(out_new.loss.item()), places=5
                )
                self.assertAlmostEqual(
                    float(out_old.pg_loss.item()), float(out_new.pg_loss.item()), places=5
                )
                self.assertAlmostEqual(
                    float(out_old.kl_loss.item()), float(out_new.kl_loss.item()), places=5
                )

            # Verify every parameter's accumulated gradient matches
            for (name, p_old), (_, p_new) in zip(
                adapter_old.model.named_parameters(), adapter_new.model.named_parameters()
            ):
                self.assertIsNotNone(p_old.grad, msg=f"Missing old grad on {name}")
                self.assertIsNotNone(p_new.grad, msg=f"Missing new grad on {name}")
                max_diff = float((p_old.grad - p_new.grad).abs().max().item())
                self.assertLess(
                    max_diff,
                    1e-5,
                    msg=f"Grad mismatch on {name} (reduction={reduction}): max_diff={max_diff}",
                )

            # Verify optimizer step produces identical parameter updates
            opt_old.step()
            opt_new.step()
            for (name, p_old), (_, p_new) in zip(
                adapter_old.model.named_parameters(), adapter_new.model.named_parameters()
            ):
                self.assertTrue(
                    torch.allclose(p_old, p_new, atol=1e-6, rtol=1e-5),
                    msg=f"Post-step weight mismatch on {name}",
                )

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

    def test_resolve_grad_accum_keeps_global_batch_invariant(self) -> None:
        from kde_dfm.train_flow_grpo import resolve_grad_accum_steps

        cfg = {"per_device_batch_size": 1, "global_batch_size": 16, "gradient_accumulation_steps": 4}
        self.assertEqual(resolve_grad_accum_steps(cfg, world_size=1), 16)
        self.assertEqual(resolve_grad_accum_steps(cfg, world_size=2), 8)
        self.assertEqual(resolve_grad_accum_steps(cfg, world_size=4), 4)
        fallback = {"per_device_batch_size": 1, "gradient_accumulation_steps": 6}
        self.assertEqual(resolve_grad_accum_steps(fallback, world_size=1), 6)

    def test_collect_group_generations_batched_prompts(self) -> None:
        from types import SimpleNamespace
        from kde_dfm.train_flow_grpo import collect_group_generations

        class _BatchedAdapter:
            def generate_batch(self, prompts, **kwargs):
                out = []
                for idx, p in enumerate(prompts):
                    plen = len(p.split())
                    resp = [10 + idx, 20 + idx]
                    out.append(
                        {
                            "prompt_length": plen,
                            "prompt_token_ids": list(range(plen)),
                            "token_ids": list(range(plen)) + resp,
                            "response_token_ids": resp,
                            "response_text": "ok",
                        }
                    )
                return out

        items = [
            (0, SimpleNamespace(payload={"prompt_id": "p0"}), "a b"),
            (1, SimpleNamespace(payload={"prompt_id": "p1"}), "a b c"),
        ]
        grouped = collect_group_generations(
            _BatchedAdapter(),
            items,
            group_size=3,
            max_new_tokens=8,
            denoising_steps=4,
            block_length=4,
            temperature=1.0,
            remasking="low_confidence",
            model_family="sflm_mdlm",
        )
        self.assertEqual(len(grouped), 2)
        self.assertEqual(len(grouped[0]), 3)
        self.assertEqual(len(grouped[1]), 3)
        self.assertEqual(grouped[0][0].prompt_id, "p0")
        self.assertEqual(grouped[1][2].prompt_id, "p1")
        self.assertEqual(grouped[1][2].metadata["prompt_length"], 3)

    def test_token_level_flow_grpo_epoch_updates_weights(self) -> None:
        if torch is None:
            self.skipTest("PyTorch not installed")

        adapter = _TinyDummyAdapter(vocab_size=32, hidden=16)
        group = [
            RolloutRecord(
                round_index=0,
                prompt_id="p_tok",
                task="gsm8k",
                prompt="q",
                group_id="0:p_tok",
                sample_id=i,
                response="r",
                reward=1.0 if i < 2 else 0.0,
                token_ids=[1, 2, 3, 4, 5 + i, 6 + i, 7, 8],
                shared_visible_mask=[True, True, True, True, False, False, False, False],
                metadata={"prompt_length": 4},
            )
            for i in range(4)
        ]
        cfg = FlowGRPOConfig(
            num_mask_samples=2,
            lambda_kl=0.02,
            granularity="token",
        )
        cached = build_cached_samples(adapter, group, cfg, seed=7, use_bf16=False)
        self.assertEqual(len(cached), 8)
        self.assertIsInstance(cached[0].old_log_prob, torch.Tensor)
        self.assertEqual(cached[0].old_log_prob.shape, cached[0].masked_positions.shape)
        self.assertEqual(cached[0].ref_log_prob.shape, cached[0].masked_positions.shape)

        before = adapter.model[1].weight.detach().clone()
        opt = torch.optim.AdamW(adapter.trainable_parameters(), lr=1e-2)
        metrics = run_flow_grpo_epoch(
            adapter, cached, opt, cfg, grad_accum_steps=2, seed=7, use_bf16=False
        )
        after = adapter.model[1].weight.detach()
        self.assertGreater(metrics["steps"], 0)
        self.assertFalse(torch.allclose(before, after))


if __name__ == "__main__":
    unittest.main()
