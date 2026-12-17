"""Discrete kernels used to estimate the clean-data posterior.

All token tensors use shape ``[G, L]``. Masks use shape ``[L]`` and mark the
visible / participating positions. Hamming distance is normalized by the number
of visible positions, so kernel bandwidth ``h`` is comparable across prompts.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _as_token_matrix(samples: Sequence[Sequence[int]]) -> np.ndarray:
    array = np.asarray(samples)
    if array.ndim != 2:
        raise ValueError(f"samples must have shape [G, L], got {array.shape}")
    return array


def _as_visible_mask(mask: Sequence[bool], length: int) -> np.ndarray:
    result = np.asarray(mask, dtype=bool)
    if result.ndim != 1 or result.shape[0] != length:
        raise ValueError(f"mask must have shape [{length}], got {result.shape}")
    if not result.any():
        raise ValueError("mask must contain at least one visible position")
    return result


def hamming_distances(
    samples: Sequence[Sequence[int]],
    visible_mask: Sequence[bool],
    reference: Sequence[int] | None = None,
) -> np.ndarray:
    """Return normalized pairwise or reference-conditioned Hamming distances.

    If ``reference`` is omitted, the result has shape ``[G, G]`` and element
    ``[i, j]`` is the mismatch rate between rollout ``i`` and rollout ``j]``.
    Otherwise the result has shape ``[G]``.
    """

    tokens = _as_token_matrix(samples)
    mask = _as_visible_mask(visible_mask, tokens.shape[1])

    if reference is None:
        mismatch = tokens[:, None, :] != tokens[None, :, :]
        counts = np.sum(mismatch & mask[None, None, :], axis=-1)
        return counts.astype(np.float64) / float(mask.sum())

    ref = np.asarray(reference)
    if ref.shape != (tokens.shape[1],):
        raise ValueError(f"reference must have shape [{tokens.shape[1]}], got {ref.shape}")
    mismatch = tokens != ref[None, :]
    counts = np.sum(mismatch & mask[None, :], axis=-1)
    return counts.astype(np.float64) / float(mask.sum())


def hamming_kernel(
    samples: Sequence[Sequence[int]],
    visible_mask: Sequence[bool],
    bandwidth: float,
    reference: Sequence[int] | None = None,
) -> np.ndarray:
    """Exponential Hamming kernel.

    ``bandwidth <= 0`` is interpreted as the hard-kernel limit: only exact
    matches receive non-zero weight. For pairwise output, the diagonal is 1.
    """

    distances = hamming_distances(samples, visible_mask, reference=reference)
    if bandwidth > 0:
        return np.exp(-distances / float(bandwidth))
    return (distances == 0).astype(np.float64)


def kernel_density(pairwise_kernel: Sequence[Sequence[float]], include_self: bool = True) -> np.ndarray:
    """Average a pairwise kernel matrix into one KDE score per rollout."""

    matrix = np.asarray(pairwise_kernel, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"pairwise_kernel must be square, got {matrix.shape}")
    if include_self:
        return matrix.mean(axis=1)
    if matrix.shape[0] == 1:
        return matrix[:, 0].copy()
    return (matrix.sum(axis=1) - np.diag(matrix)) / float(matrix.shape[0] - 1)


def hard_kernel(
    samples: Sequence[Sequence[int]],
    visible_mask: Sequence[bool],
    reference: Sequence[int] | None = None,
) -> np.ndarray:
    """Hard match kernel used by the A1 ablation."""

    return hamming_kernel(samples, visible_mask, bandwidth=0.0, reference=reference)


def semantic_kernel(*_args, **_kwargs) -> np.ndarray:
    """Placeholder for the A1 semantic-kernel ablation."""

    raise NotImplementedError(
        "Semantic kernel requires an embedding model; add it behind this interface "
        "so the KDE target construction remains unchanged."
    )
