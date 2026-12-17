from __future__ import annotations

import unittest

import numpy as np

from kde_dfm.targets.kde import compute_weights, estimate_clean_targets, standardized_advantages
from kde_dfm.targets.kernels import hamming_distances, hamming_kernel, kernel_density


class KernelTests(unittest.TestCase):
    def test_normalized_hamming_distance_uses_visible_positions(self) -> None:
        samples = [[0, 0, 9], [0, 1, 9], [1, 1, 9]]
        mask = [True, True, False]
        actual = hamming_distances(samples, mask)
        expected = np.array([[0.0, 0.5, 1.0], [0.5, 0.0, 0.5], [1.0, 0.5, 0.0]])
        np.testing.assert_allclose(actual, expected)

    def test_exponential_kernel_and_density(self) -> None:
        samples = [[0, 0], [0, 1]]
        kernel = hamming_kernel(samples, [True, True], bandwidth=0.5)
        expected = np.exp(-np.array([[0.0, 0.5], [0.5, 0.0]]) / 0.5)
        np.testing.assert_allclose(kernel, expected)
        density = kernel_density(kernel)
        np.testing.assert_allclose(density, expected.mean(axis=1))


class KDETests(unittest.TestCase):
    def test_constant_reward_has_zero_advantage(self) -> None:
        np.testing.assert_allclose(standardized_advantages([1, 1, 1]), np.zeros(3))

    def test_constant_kernel_recovers_rwr(self) -> None:
        rewards = [0.0, 1.0, 2.0, 3.0]
        weights = compute_weights(np.ones(4), rewards, beta=1.0)
        rwr = compute_weights(np.ones(4), rewards, beta=1.0)
        np.testing.assert_allclose(weights.alpha, rwr.alpha)
        self.assertAlmostEqual(float(weights.alpha.sum()), 1.0)
        self.assertGreaterEqual(weights.ess, 1.0)

    def test_soft_target_only_contains_masked_positions(self) -> None:
        tokens = [[1, 2, 3, 4], [1, 5, 3, 5]]
        visible = [True, False, True, False]
        positions, target = estimate_clean_targets(
            tokens, visible, alpha=[0.75, 0.25], vocab_size=6, epsilon=0.0
        )
        np.testing.assert_array_equal(positions, np.array([1, 3]))
        np.testing.assert_allclose(target[0], [0, 0, 0.75, 0, 0, 0.25])
        np.testing.assert_allclose(target[1], [0, 0, 0, 0, 0.75, 0.25])


if __name__ == "__main__":
    unittest.main()
