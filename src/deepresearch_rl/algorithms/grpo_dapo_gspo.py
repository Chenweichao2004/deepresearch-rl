"""GRPO, DAPO (Clip-Higher, Dynamic Sampling, Overlong Shaping), and GSPO algorithms.

All losses strictly respect `obs_mask` (environment observation tokens = 0.0):
mutating logprobs on masked-out tokens has identically 0.0 effect on losses and metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class PolicyLossOutput:
    loss: float
    pg_loss: float
    kl_loss: float
    clip_frac: float
    approx_kl: float
    active_tokens: int
    extra: dict[str, float]


def apply_overlong_penalty(
    rewards: np.ndarray,
    response_lengths: np.ndarray,
    max_response_length: int,
    buffer_tokens: int = 512,
    penalty_factor: float = 1.0,
) -> np.ndarray:
    """DAPO soft overlong reward shaping.

    Linearly penalizes trajectories whose response length falls into
    (max_response_length - buffer_tokens, max_response_length], capping penalty at -penalty_factor.
    """
    r = np.asarray(rewards, dtype=np.float64).copy()
    lengths = np.asarray(response_lengths, dtype=np.float64)
    if buffer_tokens <= 0 or penalty_factor <= 0.0:
        return r

    soft_start = max_response_length - buffer_tokens
    excess = np.clip((lengths - soft_start) / float(buffer_tokens), 0.0, 1.0)
    return r - penalty_factor * excess


def compute_group_advantages(
    rewards: np.ndarray,
    group_ids: np.ndarray,
    eps: float = 1e-6,
    norm_by_std: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute GRPO/DAPO group-normalized scalar advantages per trajectory."""
    r = np.asarray(rewards, dtype=np.float64)
    gids = np.asarray(group_ids)
    if r.shape != gids.shape or r.ndim != 1:
        raise ValueError("rewards and group_ids must be 1D arrays of equal length")

    advantages = np.zeros_like(r, dtype=np.float64)
    unique_groups = np.unique(gids)
    zero_var_groups = 0

    for gid in unique_groups:
        idx = np.where(gids == gid)[0]
        grp_r = r[idx]
        mean = float(np.mean(grp_r))
        std = float(np.std(grp_r))
        if std < 1e-8:
            zero_var_groups += 1
        if norm_by_std:
            advantages[idx] = (grp_r - mean) / (std + eps)
        else:
            advantages[idx] = grp_r - mean

    stats = {
        "num_groups": float(len(unique_groups)),
        "zero_var_group_frac": float(zero_var_groups) / max(1, len(unique_groups)),
        "reward_mean": float(np.mean(r)) if r.size else 0.0,
        "reward_std": float(np.std(r)) if r.size else 0.0,
    }
    return advantages, stats


def filter_dynamic_sampling(
    rewards: np.ndarray,
    group_ids: np.ndarray,
    min_std: float = 1e-4,
) -> tuple[np.ndarray, dict[str, float]]:
    """DAPO Dynamic Sampling: return boolean keep-mask dropping zero-variance prompt groups."""
    r = np.asarray(rewards, dtype=np.float64)
    gids = np.asarray(group_ids)
    keep = np.zeros(r.shape[0], dtype=bool)
    unique_groups = np.unique(gids)
    kept_groups = 0

    for gid in unique_groups:
        idx = np.where(gids == gid)[0]
        if float(np.std(r[idx])) >= min_std:
            keep[idx] = True
            kept_groups += 1

    total_groups = max(1, len(unique_groups))
    stats = {
        "kept_group_frac": kept_groups / total_groups,
        "dropped_group_frac": (len(unique_groups) - kept_groups) / total_groups,
        "kept_samples": float(np.sum(keep)),
    }
    return keep, stats


def _broadcast_advantages(advantages: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    adv = np.asarray(advantages, dtype=np.float64)
    if adv.ndim == 1:
        if adv.shape[0] != target_shape[0]:
            raise ValueError(f"1D advantages length {adv.shape[0]} != batch size {target_shape[0]}")
        return np.broadcast_to(adv[:, None], target_shape)
    if adv.shape != target_shape:
        raise ValueError(f"2D advantages shape {adv.shape} != {target_shape}")
    return adv


def compute_grpo_dapo_loss(
    new_logprobs: np.ndarray,
    old_logprobs: np.ndarray,
    advantages: np.ndarray,
    obs_mask: np.ndarray,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    loss_agg_mode: Literal["token-mean", "seq-mean-token-mean"] = "token-mean",
    ref_logprobs: np.ndarray | None = None,
    kl_coef: float = 0.0,
    tis_weights: np.ndarray | None = None,
) -> PolicyLossOutput:
    """Compute obs-masked GRPO / DAPO clipped surrogate policy loss.

    - GRPO default: clip_low=0.2, clip_high=0.2, loss_agg_mode='seq-mean-token-mean'
    - DAPO default: clip_low=0.2, clip_high=0.28 (Clip-Higher), loss_agg_mode='token-mean'
    - Optional TIS weights multiply token surrogate objectives for off-policy / mismatch correction.
    """
    new_lp = np.asarray(new_logprobs, dtype=np.float64)
    old_lp = np.asarray(old_logprobs, dtype=np.float64)
    mask = np.asarray(obs_mask, dtype=np.float64)
    if new_lp.ndim != 2 or old_lp.shape != new_lp.shape or mask.shape != new_lp.shape:
        raise ValueError("new_logprobs, old_logprobs, and obs_mask must be 2D arrays of same shape")

    adv = _broadcast_advantages(advantages, new_lp.shape)

    # Zero out log_ratio strictly on masked tokens BEFORE exp() to prevent NaN/Inf leakage
    log_ratio = np.where(mask > 0.0, new_lp - old_lp, 0.0)
    log_ratio_clamped = np.clip(log_ratio, -20.0, 20.0)
    ratio = np.where(mask > 0.0, np.exp(log_ratio_clamped), 0.0)
    clipped_ratio = np.clip(ratio, 1.0 - clip_low, 1.0 + clip_high)

    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    token_pg_loss = -np.minimum(surr1, surr2)

    if tis_weights is not None:
        tis_w = np.asarray(tis_weights, dtype=np.float64)
        if tis_w.shape != new_lp.shape:
            raise ValueError(f"tis_weights shape {tis_w.shape} != {new_lp.shape}")
        token_pg_loss = token_pg_loss * np.where(mask > 0.0, tis_w, 0.0)

    token_pg_loss = np.where(mask > 0.0, token_pg_loss, 0.0)

    active_tokens = int(np.sum(mask > 0.0))
    if active_tokens == 0:
        return PolicyLossOutput(
            loss=0.0,
            pg_loss=0.0,
            kl_loss=0.0,
            clip_frac=0.0,
            approx_kl=0.0,
            active_tokens=0,
            extra={},
        )

    if loss_agg_mode == "token-mean":
        pg_loss = float(np.sum(token_pg_loss) / active_tokens)
    elif loss_agg_mode == "seq-mean-token-mean":
        seq_counts = np.sum(mask, axis=1)
        valid_seqs = seq_counts > 0.0
        seq_losses = np.sum(token_pg_loss[valid_seqs], axis=1) / seq_counts[valid_seqs]
        pg_loss = float(np.mean(seq_losses)) if seq_losses.size else 0.0
    else:
        raise ValueError(f"Unsupported loss_agg_mode: {loss_agg_mode}")

    # Schulman k3 unbiased non-negative KL penalty wrt reference policy (obs-masked)
    kl_loss = 0.0
    if ref_logprobs is not None and kl_coef > 0.0:
        ref_lp = np.asarray(ref_logprobs, dtype=np.float64)
        ref_diff = np.where(mask > 0.0, np.clip(ref_lp - new_lp, -20.0, 20.0), 0.0)
        k3 = np.where(mask > 0.0, np.exp(ref_diff) - ref_diff - 1.0, 0.0)
        kl_loss = float(kl_coef * np.sum(k3) / active_tokens)

    # Clip fraction & approx KL strictly over active action tokens
    is_clipped = ((adv > 0.0) & (ratio > 1.0 + clip_high)) | (
        (adv < 0.0) & (ratio < 1.0 - clip_low)
    )
    clip_frac = float(np.sum(np.where(mask > 0.0, is_clipped, 0.0)) / active_tokens)
    approx_kl = float(np.sum(np.where(mask > 0.0, -log_ratio, 0.0)) / active_tokens)

    return PolicyLossOutput(
        loss=pg_loss + kl_loss,
        pg_loss=pg_loss,
        kl_loss=kl_loss,
        clip_frac=clip_frac,
        approx_kl=approx_kl,
        active_tokens=active_tokens,
        extra={"mean_ratio": float(np.sum(ratio) / active_tokens)},
    )


def compute_gspo_loss(
    new_logprobs: np.ndarray,
    old_logprobs: np.ndarray,
    seq_advantages: np.ndarray,
    obs_mask: np.ndarray,
    clip_low: float = 3e-4,
    clip_high: float = 4e-4,
    tis_seq_weights: np.ndarray | None = None,
) -> PolicyLossOutput:
    """Compute GSPO (Group Sequence Policy Optimization) loss strictly over obs_mask==1 tokens.

    Sequence-level geometric-mean importance ratio:
        log s_i(theta) = (1 / |A_i|) * sum_{t in A_i} (log pi_theta(y_{i,t}) - log pi_old(y_{i,t}))
        s_i(theta) = exp(log s_i(theta))
    where A_i = {t : obs_mask[i, t] == 1} excludes prompt, <tool_response>, and pad tokens.
    """
    new_lp = np.asarray(new_logprobs, dtype=np.float64)
    old_lp = np.asarray(old_logprobs, dtype=np.float64)
    mask = np.asarray(obs_mask, dtype=np.float64)
    adv = np.asarray(seq_advantages, dtype=np.float64)
    if new_lp.ndim != 2 or old_lp.shape != new_lp.shape or mask.shape != new_lp.shape:
        raise ValueError("new_logprobs, old_logprobs, and obs_mask must be 2D arrays of same shape")
    if adv.ndim != 1 or adv.shape[0] != new_lp.shape[0]:
        raise ValueError("seq_advantages must be a 1D array matching batch size")

    token_diff = np.where(mask > 0.0, new_lp - old_lp, 0.0)
    seq_active_counts = np.sum(mask > 0.0, axis=1)
    valid = seq_active_counts > 0
    active_tokens = int(np.sum(seq_active_counts))
    if not np.any(valid):
        return PolicyLossOutput(
            loss=0.0,
            pg_loss=0.0,
            kl_loss=0.0,
            clip_frac=0.0,
            approx_kl=0.0,
            active_tokens=0,
            extra={"seq_ratio_mean": 1.0},
        )

    seq_log_ratio = np.sum(token_diff[valid], axis=1) / seq_active_counts[valid]
    seq_log_ratio_clamped = np.clip(seq_log_ratio, -20.0, 20.0)
    seq_ratio = np.exp(seq_log_ratio_clamped)
    clipped_seq_ratio = np.clip(seq_ratio, 1.0 - clip_low, 1.0 + clip_high)

    adv_valid = adv[valid]
    surr1 = seq_ratio * adv_valid
    surr2 = clipped_seq_ratio * adv_valid
    seq_pg_loss = -np.minimum(surr1, surr2)

    if tis_seq_weights is not None:
        w = np.asarray(tis_seq_weights, dtype=np.float64)
        if w.shape != (new_lp.shape[0],):
            raise ValueError(f"tis_seq_weights shape {w.shape} != ({new_lp.shape[0]},)")
        seq_pg_loss = seq_pg_loss * w[valid]

    pg_loss = float(np.mean(seq_pg_loss))
    is_clipped = ((adv_valid > 0.0) & (seq_ratio > 1.0 + clip_high)) | (
        (adv_valid < 0.0) & (seq_ratio < 1.0 - clip_low)
    )
    clip_frac = float(np.mean(is_clipped))
    approx_kl = float(np.mean(-seq_log_ratio))

    return PolicyLossOutput(
        loss=pg_loss,
        pg_loss=pg_loss,
        kl_loss=0.0,
        clip_frac=clip_frac,
        approx_kl=approx_kl,
        active_tokens=active_tokens,
        extra={
            "seq_ratio_mean": float(np.mean(seq_ratio)),
            "seq_ratio_max": float(np.max(seq_ratio)),
        },
    )
