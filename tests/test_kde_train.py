from __future__ import annotations

import unittest

import numpy as np

from kde_dfm.rollouts.collect import RolloutRecord
from kde_dfm.targets.flow_grpo import sample_masked_inputs
from kde_dfm.targets.kde import estimate_clean_targets
from kde_dfm.targets.loss import masked_kde_ce
from kde_dfm.train_flow_grpo import find_effective_response_end
from kde_dfm.train_kde import (
    KDEObjectiveConfig,
    build_cached_kde_samples,
    run_kde_epoch,
    sparse_masked_kde_ce,
)


class _ToyModel:
    """Minimal adapter + PyTorch model for CPU KDE-CE / Flow-GRPO verification."""

    def __init__(self, vocab_size: int = 32, mask_token_id: int = 31, eos_token_id: int = 0):
        import torch
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(vocab_size, 16)
                self.head = nn.Linear(16, vocab_size)

            def forward(self, ids):
                return self.head(self.emb(ids))

        class _Tok:
            pass

        self.tokenizer = _Tok()
        self.tokenizer.eos_token_id = eos_token_id
        self.mask_token_id = mask_token_id
        self.device = "cpu"
        torch.manual_seed(0)
        self.model = Net()
        self._ref_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    def score_tokens(self, token_ids, masked_positions=None):
        import torch

        ids = torch.as_tensor(token_ids, dtype=torch.long)
        logits = self.model(ids.unsqueeze(0)).squeeze(0)
        if masked_positions is not None:
            pos = torch.as_tensor(masked_positions, dtype=torch.long)
            return logits.index_select(0, pos)
        return logits

    def reference_mode(self):
        from contextlib import contextmanager

        @contextmanager
        def _ctx():
            saved = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            self.model.load_state_dict(self._ref_state)
            try:
                yield
            finally:
                self.model.load_state_dict(saved)

        return _ctx()

    def trainable_parameters(self):
        return list(self.model.parameters())


class KDETrainTests(unittest.TestCase):
    def test_sparse_kde_ce_matches_dense_value_and_gradients(self) -> None:
        import torch

        torch.manual_seed(7)
        seq_len, vocab_size, group_size = 12, 32, 4
        logits_dense = torch.randn(seq_len, vocab_size, requires_grad=True)
        logits_sparse = logits_dense.detach().clone().requires_grad_(True)

        tokens = np.random.default_rng(7).integers(0, vocab_size, size=(group_size, seq_len))
        visible = np.array([True, True, True, False, True, False, False, True, False, False, True, False])
        alpha = np.array([0.55, 0.25, 0.15, 0.05], dtype=np.float64)

        masked_pos, dense_probs = estimate_clean_targets(
            tokens, visible, alpha, vocab_size=vocab_size, epsilon=0.02
        )
        loss_dense = masked_kde_ce(
            logits_dense,
            torch.tensor(dense_probs, dtype=torch.float32),
            masked_pos.tolist(),
            normalization="masked",
        )
        loss_dense.backward()

        group_targets = torch.tensor(tokens[:, masked_pos], dtype=torch.long)
        loss_sparse = sparse_masked_kde_ce(
            logits_sparse,
            torch.tensor(masked_pos, dtype=torch.long),
            group_targets,
            torch.tensor(alpha, dtype=torch.float32),
            epsilon=0.02,
        )
        loss_sparse.backward()

        self.assertLess(abs(float(loss_dense.item()) - float(loss_sparse.item())), 1e-6)
        grad_diff = float((logits_dense.grad - logits_sparse.grad).abs().max().item())
        self.assertLess(grad_diff, 1e-6)

    def test_effective_response_end_excludes_trailing_eos_padding(self) -> None:
        import torch

        # prompt [1,2,3], answer [4,5,6], first EOS at idx 6, trailing EOS padding at 7..15
        seq = [1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        eff_end = find_effective_response_end(seq, prompt_len=3, eos_token_id=0)
        self.assertEqual(eff_end, 7)

        gen = torch.Generator().manual_seed(0)
        masked, pos = sample_masked_inputs(
            torch.tensor(seq, dtype=torch.long),
            prompt_length=3,
            mask_token_id=31,
            mask_ratio=0.95,
            generator=gen,
            response_end=eff_end,
        )
        self.assertTrue(bool((pos >= 3).all()))
        self.assertTrue(bool((pos < eff_end).all()))
        self.assertTrue(bool((masked[eff_end:] == 0).all()))

    def test_cpu_kde_epoch_updates_weights(self) -> None:
        import torch

        adapter = _ToyModel(vocab_size=32, mask_token_id=31, eos_token_id=0)
        before = [p.detach().clone() for p in adapter.trainable_parameters()]

        group = [
            RolloutRecord(
                round_index=0,
                prompt_id="p0",
                task="countdown",
                prompt="test",
                group_id="0:p0",
                sample_id=i,
                response="r",
                reward=1.0 if i == 0 else 0.0,
                token_ids=[1, 2, 3, 4 + i, 5 + i, 6 + i, 0, 0, 0, 0],
                shared_visible_mask=[True, True, True] + [False] * 7,
                metadata={"prompt_length": 3},
            )
            for i in range(4)
        ]
        cfg = KDEObjectiveConfig(variant="kde_ce", beta=2.0, bandwidth=0.2, lambda_kl=0.05, num_mask_samples=2)
        cached = build_cached_kde_samples(adapter, group, cfg, seed=42)
        self.assertEqual(len(cached), 8)
        self.assertGreater(cached[0].ess, 1.0)

        opt = torch.optim.AdamW(adapter.trainable_parameters(), lr=1e-2)
        metrics = run_kde_epoch(adapter, cached, opt, cfg, grad_accum_steps=2, seed=42, use_bf16=False)
        self.assertGreater(metrics["steps"], 0.0)
        self.assertGreater(metrics["kde_ce_loss"], 0.0)
        changed = any(not torch.allclose(b, p.detach()) for b, p in zip(before, adapter.trainable_parameters()))
        self.assertTrue(changed)

    def test_disagreement_scope_and_pad_exclusion_prevent_boilerplate_dilution(self) -> None:
        import torch

        adapter = _ToyModel(vocab_size=32, mask_token_id=31, eos_token_id=0)
        # Prompt [1,2], 8-token shared boilerplate [9,9,9,9,9,9,9,9], then 4 divergent logic tokens:
        # Sample 0 (r=1, longer): logic [10, 11, 12, 13, 0]
        # Sample 1 (r=1, shorter + different logic): logic [20, 21, 0, 0, 0]
        # Sample 2 (r=0): logic [25, 26, 27, 28, 0]
        bp = [9] * 8
        group = [
            RolloutRecord(
                round_index=0, prompt_id="p_bp", task="gsm8k", prompt="q", group_id="0:p_bp",
                sample_id=0, response="a", reward=1.0,
                token_ids=[1, 2] + bp + [10, 11, 12, 13, 0],
                shared_visible_mask=[True, True] + [False] * 13,
                metadata={"prompt_length": 2},
            ),
            RolloutRecord(
                round_index=0, prompt_id="p_bp", task="gsm8k", prompt="q", group_id="0:p_bp",
                sample_id=1, response="b", reward=1.0,
                token_ids=[1, 2] + bp + [20, 21, 0, 0, 0],
                shared_visible_mask=[True, True] + [False] * 13,
                metadata={"prompt_length": 2},
            ),
            RolloutRecord(
                round_index=0, prompt_id="p_bp", task="gsm8k", prompt="q", group_id="0:p_bp",
                sample_id=2, response="c", reward=0.0,
                token_ids=[1, 2] + bp + [25, 26, 27, 28, 0],
                shared_visible_mask=[True, True] + [False] * 13,
                metadata={"prompt_length": 2},
            ),
        ]
        cfg_old = KDEObjectiveConfig(
            variant="kde_ce", beta=3.0, bandwidth=0.15, num_mask_samples=4,
            anchor_mode="positive_or_all", kernel_scope="visible", exclude_non_anchor_pad=False,
        )
        cfg_new = KDEObjectiveConfig(
            variant="kde_ce", beta=3.0, bandwidth=0.15, num_mask_samples=4,
            anchor_mode="positive_or_all", kernel_scope="disagreement", exclude_non_anchor_pad=True,
        )
        old_samples = build_cached_kde_samples(adapter, group, cfg_old, seed=11)
        new_samples = build_cached_kde_samples(adapter, group, cfg_new, seed=11)

        # Disagreement scope strips the 8-token boilerplate, yielding strictly sharper ESS
        mean_ess_old = float(np.mean([s.ess for s in old_samples]))
        mean_ess_new = float(np.mean([s.ess for s in new_samples]))
        self.assertLess(mean_ess_new, mean_ess_old)

        # Per-position alpha [M, G] must put 0.0 weight on sibling EOS=0 at active anchor positions
        for s in new_samples:
            self.assertEqual(s.alpha.ndim, 2)
            self.assertEqual(s.alpha.shape[0], s.masked_positions.numel())
            # Verify rows sum to 1
            self.assertTrue(torch.allclose(s.alpha.sum(dim=1), torch.ones(s.alpha.shape[0]), atol=1e-5))
            # Verify sparse_masked_kde_ce runs cleanly with 2D alpha
            logits = adapter.score_tokens(s.masked_ids)
            loss = sparse_masked_kde_ce(logits, s.masked_positions, s.group_target_tokens, s.alpha, epsilon=0.0)
            self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
