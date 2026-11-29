"""Differentiable PyTorch ops bridging DeepResearch RL algorithms into verl/core_algos.py.

`torch` is imported lazily inside each function so this module remains importable
in lightweight local Mac environments where only NumPy is installed.
"""

from __future__ import annotations

from typing import Any

from deepresearch_rl.algorithms.opd_rlvr import OPDConfig, get_opd_weight


def compute_gspo_policy_loss_torch(
    old_log_prob: Any,
    log_prob: Any,
    advantages: Any,
    response_mask: Any,
    clip_low: float = 3e-4,
    clip_high: float = 4e-4,
    tis_seq_weights: Any | None = None,
) -> tuple[Any, dict[str, float]]:
    """Differentiable GSPO sequence-level policy loss strictly over response_mask (obs_mask).

    Args:
        old_log_prob: [B, T]
        log_prob: [B, T] (requires_grad=True)
        advantages: [B] or [B, T] (reduced over active tokens if 2D)
        response_mask: [B, T] binary float tensor (1.0 only on assistant action tokens)
    """
    import torch

    mask = response_mask.to(dtype=log_prob.dtype)
    seq_counts = mask.sum(dim=-1)
    valid = seq_counts > 0

    if not torch.any(valid):
        zero = log_prob.sum() * 0.0
        return zero, {"gspo/clip_frac": 0.0, "gspo/seq_ratio_mean": 1.0}

    token_diff = torch.where(mask > 0, log_prob - old_log_prob, torch.zeros_like(log_prob))
    seq_log_ratio = token_diff[valid].sum(dim=-1) / seq_counts[valid]
    seq_log_ratio = torch.clamp(seq_log_ratio, -20.0, 20.0)
    seq_ratio = torch.exp(seq_log_ratio)

    if advantages.ndim == 2:
        seq_adv = (advantages * mask)[valid].sum(dim=-1) / seq_counts[valid]
    else:
        seq_adv = advantages[valid]

    clipped_ratio = torch.clamp(seq_ratio, 1.0 - clip_low, 1.0 + clip_high)
    surr1 = seq_ratio * seq_adv
    surr2 = clipped_ratio * seq_adv
    seq_loss = -torch.minimum(surr1, surr2)

    if tis_seq_weights is not None:
        seq_loss = seq_loss * tis_seq_weights[valid].detach()

    loss = seq_loss.mean()
    with torch.no_grad():
        is_clipped = ((seq_adv > 0) & (seq_ratio > 1.0 + clip_high)) | (
            (seq_adv < 0) & (seq_ratio < 1.0 - clip_low)
        )
        metrics = {
            "gspo/clip_frac": float(is_clipped.float().mean().item()),
            "gspo/seq_ratio_mean": float(seq_ratio.mean().item()),
            "gspo/seq_ratio_max": float(seq_ratio.max().item()),
        }
    return loss, metrics


def compute_opd_rlvr_advantages_torch(
    rlvr_advantages: Any,
    old_log_prob: Any,
    teacher_log_prob: Any,
    response_mask: Any,
    step: int,
    config: OPDConfig | None = None,
) -> tuple[Any, dict[str, float]]:
    """Compute obs-masked OPD-RLVR combined token advantages in PyTorch."""
    import torch

    cfg = config or OPDConfig()
    mask = response_mask.to(dtype=old_log_prob.dtype)
    active = mask > 0

    raw_delta = torch.where(active, teacher_log_prob - old_log_prob, torch.zeros_like(old_log_prob))
    clipped_delta = torch.where(
        active, torch.clamp(raw_delta, -cfg.delta_clip, cfg.delta_clip), torch.zeros_like(old_log_prob)
    )
    w_opd = get_opd_weight(step, cfg)

    if rlvr_advantages.ndim == 1:
        rlvr = rlvr_advantages.unsqueeze(-1).expand_as(old_log_prob)
    else:
        rlvr = rlvr_advantages

    combined = torch.where(active, cfg.rlvr_weight * rlvr + w_opd * clipped_delta, torch.zeros_like(old_log_prob))

    with torch.no_grad():
        denom = active.float().sum().clamp(min=1.0)
        clip_frac = ((raw_delta.abs() > cfg.delta_clip) & active).float().sum() / denom
        mean_rev_kl = (-clipped_delta * mask).sum() / denom
        metrics = {
            "opd/current_weight": float(w_opd),
            "opd/mean_reverse_kl": float(mean_rev_kl.item()),
            "opd/delta_clip_frac": float(clip_frac.item()),
        }
    return combined, metrics


def compute_tis_weights_torch(
    old_log_prob: Any,
    rollout_log_prob: Any,
    response_mask: Any,
    truncation_cap: float = 2.0,
    min_ratio: float = 0.0,
) -> tuple[Any, dict[str, float]]:
    """Compute detached obs-masked TIS weights and D1/D2 mismatch diagnostics in PyTorch."""
    import torch

    with torch.no_grad():
        active = response_mask > 0
        log_diff = torch.where(active, old_log_prob - rollout_log_prob, torch.zeros_like(old_log_prob))
        log_diff_clamped = torch.clamp(log_diff, -20.0, 20.0)
        raw_ratio = torch.where(active, torch.exp(log_diff_clamped), torch.zeros_like(old_log_prob))
        weights = torch.where(
            active, torch.clamp(raw_ratio, min=min_ratio, max=truncation_cap), torch.zeros_like(old_log_prob)
        )

        active_w = weights[active]
        active_raw = raw_ratio[active]
        if active_w.numel() == 0:
            return weights, {"tis/ess_ratio": 1.0, "tis/clip_fraction": 0.0, "tis/kl_rollout_to_train": 0.0}

        sum_w = active_w.sum()
        sum_w2 = (active_w * active_w).sum().clamp(min=1e-12)
        ess_ratio = (sum_w * sum_w) / (sum_w2 * active_w.numel())
        metrics = {
            "tis/kl_rollout_to_train": float((-log_diff[active]).mean().item()),
            "tis/mean_abs_logp_diff": float(log_diff[active].abs().mean().item()),
            "tis/ess_ratio": float(ess_ratio.item()),
            "tis/clip_fraction": float((active_raw > truncation_cap).float().mean().item()),
            "tis/ratio_max": float(active_raw.max().item()),
        }
    return weights, metrics
