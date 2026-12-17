"""KDE cross-entropy and optional KL regularization.

The PyTorch import is local so the CPU-only KDE utilities can be used without a
deep-learning installation.
"""

from __future__ import annotations

from collections.abc import Sequence


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Install the 'train' optional dependencies to use losses") from exc
    return torch


def masked_kde_ce(
    student_logits,
    target_probs,
    masked_positions: Sequence[int],
    normalization: str = "masked",
    sequence_length: int | None = None,
):
    """Cross-entropy ``CE(p_hat || p_theta)`` on masked positions only."""

    torch = _require_torch()
    positions = torch.as_tensor(masked_positions, dtype=torch.long, device=student_logits.device)
    if positions.numel() == 0:
        raise ValueError("masked_positions must contain at least one index")
    if target_probs.shape != (positions.numel(), student_logits.shape[-1]):
        raise ValueError(
            "target_probs must have shape [len(masked_positions), vocab_size], "
            f"got {tuple(target_probs.shape)}"
        )

    selected_logits = student_logits.index_select(0, positions)
    log_probs = torch.log_softmax(selected_logits.float(), dim=-1)
    per_position = -(target_probs.to(log_probs.dtype) * log_probs).sum(dim=-1)
    total = per_position.sum()

    if normalization == "masked":
        return total / positions.numel()
    if normalization == "length":
        length = int(sequence_length or student_logits.shape[0])
        return total / float(length)
    if normalization == "sum":
        return total
    raise ValueError(f"Unknown normalization: {normalization}")


def kl_regularizer(
    student_log_probs,
    reference_log_probs,
    masked_positions: Sequence[int] | None = None,
):
    """KL(reference || student) on selected positions, in log-domain."""

    torch = _require_torch()
    if masked_positions is not None:
        positions = torch.as_tensor(
            masked_positions, dtype=torch.long, device=student_log_probs.device
        )
        student_log_probs = student_log_probs.index_select(0, positions)
        reference_log_probs = reference_log_probs.index_select(0, positions)
    return torch.nn.functional.kl_div(
        student_log_probs.float(),
        reference_log_probs.float(),
        log_target=True,
        reduction="batchmean",
    )


def total_objective(kde_ce_loss, kl_loss=None, lambda_kl: float = 0.0):
    """Combine KDE-CE and the optional KL regularizer."""

    if lambda_kl == 0.0 or kl_loss is None:
        return kde_ce_loss
    return kde_ce_loss + float(lambda_kl) * kl_loss
