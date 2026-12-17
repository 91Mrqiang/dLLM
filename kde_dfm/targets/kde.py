"""Advantage normalization, KDE weights and clean-target construction."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KDEWeights:
    alpha: np.ndarray
    advantages: np.ndarray
    kernel_scores: np.ndarray
    ess: float


def standardized_advantages(
    rewards: Sequence[float],
    clip: float = 2.0,
    std_eps: float = 0.05,
) -> np.ndarray:
    """Return group-relative advantages ``clip((r - mean(r)) / (std(r) + eps))``."""

    values = np.asarray(rewards, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("rewards must be a non-empty 1-D sequence")
    centered = values - values.mean()
    advantages = centered / (values.std(ddof=0) + float(std_eps))
    return np.clip(advantages, -float(clip), float(clip))


def softmax(logits: Sequence[float]) -> np.ndarray:
    """Numerically stable softmax."""

    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("softmax expects a non-empty 1-D sequence")
    shifted = values - np.max(values)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum()


def compute_weights(
    kernel_scores: Sequence[float],
    rewards: Sequence[float],
    beta: float = 1.0,
    advantage_clip: float = 2.0,
    advantage_std_eps: float = 0.05,
    log_floor: float = 1e-12,
) -> KDEWeights:
    """Compute ``softmax(log K + beta * A)`` and effective sample size.

    ``beta=0`` yields pure consistency distillation; a constant kernel yields
    RWR. The two limits are covered explicitly by tests.
    """

    scores = np.asarray(kernel_scores, dtype=np.float64)
    rewards_array = np.asarray(rewards, dtype=np.float64)
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("kernel_scores must be a non-empty 1-D sequence")
    if rewards_array.shape != scores.shape:
        raise ValueError("kernel_scores and rewards must have the same shape")
    if np.any(scores < 0):
        raise ValueError("kernel_scores must be non-negative")

    advantages = standardized_advantages(
        rewards_array, clip=advantage_clip, std_eps=advantage_std_eps
    )
    logits = np.log(np.maximum(scores, float(log_floor))) + float(beta) * advantages
    alpha = softmax(logits)
    ess = float(1.0 / np.sum(np.square(alpha)))
    return KDEWeights(
        alpha=alpha,
        advantages=advantages,
        kernel_scores=scores,
        ess=ess,
    )


def estimate_clean_targets(
    token_ids: Sequence[Sequence[int]],
    shared_visible_mask: Sequence[bool],
    alpha: Sequence[float],
    vocab_size: int,
    epsilon: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Build smoothed soft labels only at masked positions.

    Returns:
        masked_positions: int array ``[M]``
        target_probs: float array ``[M, vocab_size]``
    """

    tokens = np.asarray(token_ids)
    if tokens.ndim != 2:
        raise ValueError(f"token_ids must have shape [G, L], got {tokens.shape}")
    num_samples, sequence_length = tokens.shape

    mask = np.asarray(shared_visible_mask, dtype=bool)
    if mask.shape != (sequence_length,):
        raise ValueError(f"shared_visible_mask must have shape [{sequence_length}], got {mask.shape}")

    weights = np.asarray(alpha, dtype=np.float64)
    if weights.shape != (num_samples,):
        raise ValueError(f"alpha must have shape [{num_samples}], got {weights.shape}")
    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive")
    if not 0.0 <= epsilon < 1.0:
        raise ValueError("epsilon must be in [0, 1)")
    if np.any(tokens < 0) or np.any(tokens >= vocab_size):
        raise ValueError("token_ids contain values outside [0, vocab_size)")

    masked_positions = np.flatnonzero(~mask)
    target = np.zeros((masked_positions.size, vocab_size), dtype=np.float64)
    row_ids = np.arange(masked_positions.size)
    for sample_index, weight in enumerate(weights):
        np.add.at(
            target,
            (row_ids, tokens[sample_index, masked_positions]),
            float(weight),
        )

    target = (1.0 - float(epsilon)) * target + float(epsilon) / float(vocab_size)
    return masked_positions, target
