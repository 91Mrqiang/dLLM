from __future__ import annotations

import unittest

from kde_dfm.data.mixture import build_balanced_mixture


class MixtureTests(unittest.TestCase):
    def test_round_is_task_balanced_and_deterministic(self) -> None:
        pools = {
            "gsm8k": list(range(20)),
            "math500": list(range(10)),
            "countdown": list(range(10)),
            "sudoku": list(range(10)),
        }
        first = build_balanced_mixture(pools, samples_per_task=4, seed=42, round_index=0)
        second = build_balanced_mixture(pools, samples_per_task=4, seed=42, round_index=0)
        self.assertEqual(first, second)
        for task in pools:
            self.assertEqual(sum(item.task == task for item in first), 4)


if __name__ == "__main__":
    unittest.main()
