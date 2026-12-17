from __future__ import annotations

import unittest

from kde_dfm.rewards.countdown import countdown_reward
from kde_dfm.rewards.math import exact_match_reward, extract_final_answer
from kde_dfm.rewards.sudoku import is_valid_solution, sudoku_reward


class RewardTests(unittest.TestCase):
    def test_math_answer_extraction(self) -> None:
        self.assertEqual(extract_final_answer("work\n#### 42"), "42")
        self.assertEqual(exact_match_reward("answer is 42", "42"), 1.0)

    def test_countdown_requires_exact_numbers(self) -> None:
        self.assertEqual(countdown_reward("(2 + 3) * 4", 20, [2, 3, 4]), 1.0)
        self.assertEqual(countdown_reward("2 + 3", 5, [2, 3, 4]), 0.0)

    def test_sudoku_solution(self) -> None:
        solution = [
            [5, 3, 4, 6, 7, 8, 9, 1, 2],
            [6, 7, 2, 1, 9, 5, 3, 4, 8],
            [1, 9, 8, 3, 4, 2, 5, 6, 7],
            [8, 5, 9, 7, 6, 1, 4, 2, 3],
            [4, 2, 6, 8, 5, 3, 7, 9, 1],
            [7, 1, 3, 9, 2, 4, 8, 5, 6],
            [9, 6, 1, 5, 3, 7, 2, 8, 4],
            [2, 8, 7, 4, 1, 9, 6, 3, 5],
            [3, 4, 5, 2, 8, 6, 1, 7, 9],
        ]
        self.assertTrue(is_valid_solution(solution))
        self.assertEqual(sudoku_reward("".join(str(x) for row in solution for x in row), solution), 1.0)


if __name__ == "__main__":
    unittest.main()
