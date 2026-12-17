from __future__ import annotations

import re
import unittest
from pathlib import Path

import numpy as np
import torch

from kde_dfm.data.datasets import load_jsonl, load_task_pools, score_response
from kde_dfm.train_sft import (
    build_epoch_examples,
    collate_masked_sft_batch,
    compute_masked_sft_loss,
    extract_gold_response,
)


class _DummyTokenizer:
    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [1 + (ord(ch) % 29) for ch in text[:24]]


class _DummySFTAdapter:
    mask_token_id = 31
    tokenizer = _DummyTokenizer()

    def encode_prompt(self, prompt: str) -> list[int]:
        return self.tokenizer.encode(prompt, add_special_tokens=True)


class SFTTests(unittest.TestCase):
    def test_collate_preserves_prompt_and_masks_response(self) -> None:
        adapter = _DummySFTAdapter()
        batch = [
            ("countdown", {"prompt": "Numbers: [2, 3] Target: 5", "reference_expression": "(2 + 3)"}),
            ("gsm8k", {"prompt": "1+1=?", "answer": "1+1=2\n#### 2"}),
        ]
        rng = np.random.default_rng(42)
        masked_ids, target_ids, mask_bool, weights = collate_masked_sft_batch(
            batch,
            adapter,  # type: ignore[arg-type]
            max_seq_len=64,
            eos_pad_weight=0.2,
            rng=rng,
            device="cpu",
        )
        self.assertEqual(masked_ids.shape, target_ids.shape)
        self.assertEqual(masked_ids.shape[0], 2)
        # Prompt prefix is never masked
        for idx, (_, rec) in enumerate(batch):
            plen = len(adapter.encode_prompt(rec["prompt"]))
            self.assertFalse(bool(mask_bool[idx, :plen].any()))
            self.assertTrue(torch.equal(masked_ids[idx, :plen], target_ids[idx, :plen]))
            self.assertTrue(bool(mask_bool[idx, plen:].any()))

        # Masked SFT loss runs forward + backward cleanly
        logits = torch.randn(masked_ids.shape[0], masked_ids.shape[1], 32, requires_grad=True)
        loss = compute_masked_sft_loss(logits, target_ids, mask_bool, weights)
        self.assertEqual(loss.shape, torch.Size([]))
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_mixture_v1_1_sft_zero_leakage_and_gold_valid(self) -> None:
        data_dir = Path("data/mixture_v1.1_sft")
        if not data_dir.is_dir():
            self.skipTest("data/mixture_v1.1_sft not prepared yet")

        def norm(s: str) -> str:
            return re.sub(r"\s+", " ", s.strip()).lower()

        for task in ("gsm8k", "math500", "countdown", "sudoku"):
            tr = load_jsonl(data_dir / f"{task}_train.jsonl")
            va = load_jsonl(data_dir / f"{task}_val.jsonl")
            te = load_jsonl(data_dir / f"{task}_test.jsonl")

            self.assertGreater(len(tr), 1000)
            self.assertEqual(len(va), 500)
            self.assertGreaterEqual(len(te), 500)

            tr_set = {norm(r["prompt"]) for r in tr}
            va_set = {norm(r["prompt"]) for r in va}
            te_set = {norm(r["prompt"]) for r in te}
            self.assertTrue(tr_set.isdisjoint(va_set), f"{task} train/val overlap")
            self.assertTrue(tr_set.isdisjoint(te_set), f"{task} train/test overlap")
            self.assertTrue(va_set.isdisjoint(te_set), f"{task} val/test overlap")

            # Verify first 10 gold responses score 1.0
            for row in tr[:10]:
                gold = extract_gold_response(task, row)
                self.assertEqual(score_response(task, gold, row), 1.0, f"{task} gold failed")

        pools = load_task_pools(data_dir, split="train")
        epoch_ex = build_epoch_examples(pools, samples_per_task=10, seed=42, epoch=0)
        self.assertEqual(len(epoch_ex), 40)


if __name__ == "__main__":
    unittest.main()
