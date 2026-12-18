from __future__ import annotations

import unittest

from kde_dfm.data.datasets import extract_countdown_expression, score_response
from kde_dfm.eval.evaluate import safe_eval_tinygsm_python
from kde_dfm.rewards.countdown import countdown_reward
from kde_dfm.rewards.math import exact_match_reward, extract_final_answer
from kde_dfm.rewards.sudoku import is_valid_solution, sudoku_reward


class RewardTests(unittest.TestCase):
    def test_math_answer_extraction(self) -> None:
        self.assertEqual(extract_final_answer("work\n#### 42"), "42")
        self.assertEqual(extract_final_answer("work\n####\n42"), "42")
        self.assertEqual(exact_match_reward("answer is 42", "42"), 1.0)

    def test_math_answer_extraction_handles_trailing_empty_hashes(self) -> None:
        # Regression tests for IndexError when model outputs "#### " or control linebreaks
        for bad in ["#### ", "####   \n", "####\r\n", "####\t  ", "####\u2028", ""]:
            self.assertEqual(exact_match_reward(bad, "42"), 0.0)
        self.assertEqual(extract_final_answer("step 1\n#### 42\n####   "), "42")
        self.assertEqual(exact_match_reward("step 1\n#### 42\n####   ", "42"), 1.0)

    def test_countdown_requires_exact_numbers(self) -> None:
        self.assertEqual(countdown_reward("(2 + 3) * 4", 20, [2, 3, 4]), 1.0)
        self.assertEqual(countdown_reward("2 + 3", 5, [2, 3, 4]), 0.0)

    def test_countdown_handles_malformed_outputs(self) -> None:
        self.assertEqual(extract_countdown_expression("####   "), "####")
        self.assertEqual(extract_countdown_expression("####\r\n"), "####")
        self.assertEqual(extract_countdown_expression("#### (2 + 3) * 4\n####   "), "(2 + 3) * 4")
        rec = {"target": 20, "numbers": [2, 3, 4]}
        for bad in [
            "####   ",
            "####\r\n",
            "True + 19",
            "1\x00+2",
            "(" * 400 + "1" + ")" * 400,
            "1e500 + 2",
        ]:
            self.assertEqual(score_response("countdown", bad, rec), 0.0)

    def test_safe_eval_tinygsm_python_handles_malformed_code(self) -> None:
        self.assertIsNone(safe_eval_tinygsm_python("x = 1\x00\nreturn x"))
        self.assertIsNone(safe_eval_tinygsm_python("return " + "(" * 400 + "1" + ")" * 400))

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
        flat = "".join(str(x) for row in solution for x in row)
        self.assertEqual(sudoku_reward(flat, solution), 1.0)
        # Unicode superscript digits should not crash parse_grid
        self.assertEqual(sudoku_reward(flat + "²³", solution), 1.0)


if __name__ == "__main__":
    unittest.main()
