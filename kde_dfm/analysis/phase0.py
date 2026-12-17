"""Phase 0 diagnostics before expensive post-training runs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def summarize_group_rewards(groups: Sequence[Sequence[float]]) -> dict[str, float]:
    """Report reward variance and all-correct/all-wrong group rates."""

    if not groups:
        raise ValueError("groups must not be empty")
    variances = np.asarray([np.var(group, ddof=0) for group in groups], dtype=np.float64)
    means = np.asarray([np.mean(group) for group in groups], dtype=np.float64)
    return {
        "num_groups": float(len(groups)),
        "mean_reward": float(means.mean()),
        "mean_group_std": float(np.sqrt(variances).mean()),
        "zero_variance_rate": float(np.mean(variances == 0.0)),
        "all_correct_rate": float(np.mean(means == 1.0)),
        "all_wrong_rate": float(np.mean(means == 0.0)),
    }


def bandwidth_scan(kernel_scores_by_bandwidth: Mapping[float, Sequence[float]]) -> dict[float, dict[str, float]]:
    """Summarize concentration of KDE weights across bandwidth choices."""

    result: dict[float, dict[str, float]] = {}
    for bandwidth, scores in sorted(kernel_scores_by_bandwidth.items()):
        values = np.asarray(scores, dtype=np.float64)
        probabilities = values / values.sum()
        result[float(bandwidth)] = {
            "max_weight": float(probabilities.max()),
            "ess": float(1.0 / np.square(probabilities).sum()),
        }
    return result
