"""Flow-GRPO objective for discrete flow matching / masked diffusion language models.

Implements group-relative policy optimization over masked denoising steps:
  1. Group-relative advantage ``A_i = clip((r_i - mean(r)) / (std(r) + eps), -c, c)``.
  2. Masked-position log-likelihood ``ell_theta(y_i, x_t)`` with optional time weighting.
  3. PPO/GRPO clipped surrogate ratio ``rho_i(t) = exp(ell_theta - ell_old)``.
  4. Unbiased Schulman k3 KL penalty ``exp(ell_ref - ell_theta) - (ell_ref - ell_theta) - 1``
     (or exact categorical KL when reference logits are supplied).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Install PyTorch ('train' optional dependencies) to use Flow-GRPO") from exc
    return torch


@dataclass(frozen=True)
class FlowGRPOConfig:
    clip_eps: float = 0.2
    clip_eps_high: float | None = None
    lambda_kl: float = 0.04
    advantage_clip: float = 2.0
    advantage_std_eps: float = 0.05
    num_mask_samples: int = 2
    min_mask_ratio: float = 0.15
    max_mask_ratio: float = 0.95
    time_weighting: str = "uniform"  # uniform | inv_t | sqrt_t | sqrt_1_minus_t
    log_ratio_clip: float = 20.0
    kl_estimator: str = "k3"  # k3 (Schulman) | linear
    granularity: str = "sequence"  # sequence (mean over M) | token (per-masked-token PPO & KL)


@dataclass
class FlowGRPOLossOutput:
    loss: Any
    pg_loss: Any
    kl_loss: Any
    clip_fraction: float
    mean_ratio: float
    approx_kl: float
    mean_advantage: float


def compute_time_weight(mask_ratio: float, scheme: str = "uniform") -> float:
    """Return scalar time weight ``w(u)`` for masking ratio ``u in (0, 1]``."""

    u = max(min(float(mask_ratio), 1.0 - 1e-6), 1e-6)
    if scheme == "uniform":
        return 1.0
    if scheme == "inv_t":
        return 1.0 / u
    if scheme == "sqrt_t":
        return u**0.5
    if scheme == "sqrt_1_minus_t":
        return (1.0 - u) ** 0.5
    raise ValueError(f"Unknown time_weighting scheme: {scheme}")


def sample_masked_inputs(
    full_token_ids,
    prompt_length: int,
    mask_token_id: int,
    mask_ratio: float,
    generator=None,
    *,
    response_end: int | None = None,
):
    """Apply independent forward masking to response positions only.

    Args:
        full_token_ids: LongTensor of shape ``[L]`` containing prompt + response.
        prompt_length: Number of prefix prompt tokens that must remain visible.
        mask_token_id: Special ``[MASK]`` token ID of the diffusion model.
        mask_ratio: Target masking probability ``u in (0, 1]``.
        generator: Optional ``torch.Generator`` for deterministic masking.
        response_end: Optional exclusive upper bound on response indices to mask
            (e.g. index right after the first EOS token to avoid diluting gradients
            with trailing EOS padding). Defaults to ``seq_len``.

    Returns:
        masked_ids: LongTensor ``[L]`` with response tokens replaced by ``mask_token_id``.
        masked_positions: LongTensor ``[M]`` of masked indices (guaranteed ``M >= 1``).
    """

    torch = _require_torch()
    seq_len = int(full_token_ids.shape[0])
    end_idx = seq_len if response_end is None else min(seq_len, int(response_end))
    resp_len = end_idx - int(prompt_length)
    if resp_len <= 0:
        raise ValueError(
            f"Response length must be positive (end_idx={end_idx}, prompt={prompt_length})"
        )

    probs = torch.rand(resp_len, device=full_token_ids.device, generator=generator)
    resp_mask = probs < float(mask_ratio)
    if not bool(resp_mask.any()):
        # Ensure at least one response token is masked so loss is well-defined.
        idx = int(torch.randint(0, resp_len, (1,), device=full_token_ids.device, generator=generator).item())
        resp_mask[idx] = True

    masked_ids = full_token_ids.clone()
    masked_positions = torch.nonzero(resp_mask, as_tuple=False).squeeze(-1) + int(prompt_length)
    masked_ids[masked_positions] = int(mask_token_id)
    return masked_ids, masked_positions


def masked_token_log_probs(
    logits,
    target_token_ids,
    masked_positions,
):
    """Compute per-token log-probabilities ``[M]`` of ``target_token_ids`` at ``masked_positions``.

    Module role:
        Core primitive for token-level Flow-GRPO / diffu-GRPO where each masked position ``m``
        gets its own importance ratio ``r_m = exp(log p_cur[m] - log p_old[m])`` and unbiased
        per-token Schulman k3 KL divergence (preventing cross-token error cancellation).

    Args:
        logits: Float tensor ``[L, V]`` for a single sequence.
        target_token_ids: Long tensor ``[L]`` (clean rollout tokens).
        masked_positions: Long tensor ``[M]`` of masked indices.

    Returns:
        Float32 tensor ``[M]`` containing ``log p_theta(y_m | x_t)`` at each masked position.
    """

    torch = _require_torch()
    if logits.ndim != 2:
        raise ValueError(f"masked_token_log_probs expects 2D logits [L, V], got {tuple(logits.shape)}")
    positions = torch.as_tensor(masked_positions, dtype=torch.long, device=logits.device)
    if positions.numel() == 0:
        raise ValueError("masked_positions must be non-empty")

    selected_logits = logits.index_select(0, positions).float()
    targets = torch.as_tensor(target_token_ids, dtype=torch.long, device=logits.device).index_select(
        0, positions
    )
    return -torch.nn.functional.cross_entropy(selected_logits, targets, reduction="none")


def masked_sequence_log_prob(
    logits,
    target_token_ids,
    masked_positions,
    *,
    reduction: str = "mean",
):
    """Compute log-probability of ``target_token_ids`` at ``masked_positions``.

    Args:
        logits: Float tensor ``[L, V]`` for a single sequence.
        target_token_ids: Long tensor ``[L]`` (clean rollout tokens).
        masked_positions: Long tensor ``[M]`` of masked indices.
        reduction: ``"mean"`` (per-masked-token average, default) or ``"sum"``.
    """

    torch = _require_torch()
    if logits.ndim != 2:
        raise ValueError(f"masked_sequence_log_prob expects 2D logits [L, V], got {tuple(logits.shape)}")
    positions = torch.as_tensor(masked_positions, dtype=torch.long, device=logits.device)
    if positions.numel() == 0:
        raise ValueError("masked_positions must be non-empty")

    selected_logits = logits.index_select(0, positions).float()
    targets = torch.as_tensor(target_token_ids, dtype=torch.long, device=logits.device).index_select(
        0, positions
    )
    # Fused -cross_entropy is mathematically identical to log_softmax().gather()
    # while avoiding an extra [M, V] float32 log_probs buffer in the autograd graph.
    if reduction not in {"mean", "sum"}:
        raise ValueError(f"Unknown reduction: {reduction}")
    return -torch.nn.functional.cross_entropy(selected_logits, targets, reduction=reduction)


def flow_grpo_loss(
    current_log_probs,
    old_log_probs,
    advantages,
    *,
    ref_log_probs=None,
    time_weights=None,
    config: FlowGRPOConfig | None = None,
) -> FlowGRPOLossOutput:
    """Compute the clipped Flow-GRPO surrogate loss and optional KL penalty.

    All tensor inputs have shape ``[N]`` (flattened over group members and sampled
    denoising/masking steps).
    """

    torch = _require_torch()
    cfg = config or FlowGRPOConfig()

    cur = current_log_probs.float()
    old = old_log_probs.detach().float()
    adv = advantages.detach().float()
    if cur.shape != old.shape or cur.shape != adv.shape:
        raise ValueError(
            f"Shape mismatch: current={tuple(cur.shape)}, old={tuple(old.shape)}, adv={tuple(adv.shape)}"
        )

    if time_weights is not None:
        weights = time_weights.detach().float()
        if weights.shape != cur.shape:
            raise ValueError(f"time_weights shape {tuple(weights.shape)} != {tuple(cur.shape)}")
        weights = weights / weights.mean().clamp_min(1e-8)
    else:
        weights = torch.ones_like(cur)

    log_ratio = torch.clamp(cur - old, -cfg.log_ratio_clip, cfg.log_ratio_clip)
    ratio = torch.exp(log_ratio)

    eps_low = float(cfg.clip_eps)
    eps_high = float(cfg.clip_eps_high if cfg.clip_eps_high is not None else cfg.clip_eps)
    clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)

    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    pg_loss = -(weights * torch.minimum(surr1, surr2)).mean()

    if ref_log_probs is not None and cfg.lambda_kl > 0.0:
        ref = ref_log_probs.detach().float()
        log_ref_diff = torch.clamp(ref - cur, -cfg.log_ratio_clip, cfg.log_ratio_clip)
        if cfg.kl_estimator == "k3":
            # Non-negative, unbiased Schulman k3 KL estimator: E[r - log r - 1]
            per_sample_kl = torch.exp(log_ref_diff) - log_ref_diff - 1.0
        elif cfg.kl_estimator == "linear":
            per_sample_kl = cur - ref
        else:
            raise ValueError(f"Unknown kl_estimator: {cfg.kl_estimator}")
        kl_loss = (weights * per_sample_kl).mean()
    else:
        kl_loss = torch.zeros((), dtype=cur.dtype, device=cur.device)

    total = pg_loss + float(cfg.lambda_kl) * kl_loss

    with torch.no_grad():
        is_clipped = ((ratio > 1.0 + eps_high) & (adv > 0)) | ((ratio < 1.0 - eps_low) & (adv < 0))
        clip_fraction = float(is_clipped.float().mean().item())
        mean_ratio = float(ratio.mean().item())
        approx_kl = float((0.5 * (log_ratio ** 2)).mean().item())
        mean_advantage = float(adv.mean().item())

    return FlowGRPOLossOutput(
        loss=total,
        pg_loss=pg_loss,
        kl_loss=kl_loss,
        clip_fraction=clip_fraction,
        mean_ratio=mean_ratio,
        approx_kl=approx_kl,
        mean_advantage=mean_advantage,
    )
