"""OPD-RLVR: On-Policy Distillation (Qwen3-14B Teacher) + RLVR Outcome Advantage.

Combines sparse verifiable outcome advantages (from EM/F1 reward) with dense
token-level on-policy reverse-KL feedback from a frozen larger teacher model
evaluated on the student's own multi-turn trajectories.

CRITICAL INVARIANT:
Observation tokens (<tool_response>, prompt, padding; obs_mask == 0) MUST receive
identically 0.0 teacher distillation signal so we never waste capacity distilling
teacher likelihoods over environment-returned search snippets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from deepresearch_rl.algorithms.grpo_dapo_gspo import PolicyLossOutput, compute_grpo_dapo_loss


@dataclass(frozen=True)
class OPDConfig:
    mode: Literal["advantage_shaping", "hybrid_loss"] = "advantage_shaping"
    rlvr_weight: float = 1.0
    opd_weight_init: float = 0.25
    opd_weight_final: float = 0.05
    anneal_schedule: Literal["constant", "linear", "cosine"] = "cosine"
    total_steps: int = 400
    delta_clip: float = 5.0
    kl_estimator: Literal["k1", "k3"] = "k1"


@dataclass(frozen=True)
class OPDOutput:
    combined_advantages: np.ndarray   # float64 [B, T]
    opd_signal: np.ndarray            # float64 [B, T], strictly 0 where obs_mask == 0
    current_opd_weight: float
    mean_reverse_kl: float
    delta_clip_frac: float
    mean_teacher_minus_student: float


def get_opd_weight(step: int, config: OPDConfig) -> float:
    """Compute annealed OPD teacher distillation weight at the given training step."""
    if config.anneal_schedule == "constant" or config.total_steps <= 0:
        return float(config.opd_weight_init)

    progress = min(1.0, max(0.0, float(step) / float(config.total_steps)))
    w0 = float(config.opd_weight_init)
    w1 = float(config.opd_weight_final)

    if config.anneal_schedule == "linear":
        return w0 + (w1 - w0) * progress
    if config.anneal_schedule == "cosine":
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return w1 + (w0 - w1) * cosine
    raise ValueError(f"Unsupported anneal_schedule: {config.anneal_schedule}")


def compute_reverse_kl_signal(
    student_logprobs: np.ndarray,
    teacher_logprobs: np.ndarray,
    obs_mask: np.ndarray,
    delta_clip: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Compute obs-masked token-level reverse-KL advantage signal and k3 divergence.

    Returns:
      - advantage_delta: clip(log pi_teacher - log pi_student, -c, c) * obs_mask
        (positive when teacher prefers the sampled student token more than student does)
      - k3_kl: non-negative Schulman k3 reverse KL D_KL(pi_student || pi_teacher) * obs_mask
      - stats: diagnostic scalars computed strictly over obs_mask == 1 tokens
    """
    s_lp = np.asarray(student_logprobs, dtype=np.float64)
    t_lp = np.asarray(teacher_logprobs, dtype=np.float64)
    mask = np.asarray(obs_mask, dtype=np.float64)
    if s_lp.shape != t_lp.shape or s_lp.shape != mask.shape:
        raise ValueError("student_logprobs, teacher_logprobs, and obs_mask must share the same shape")

    raw_delta = np.where(mask > 0.0, t_lp - s_lp, 0.0)
    clipped_delta = np.where(mask > 0.0, np.clip(raw_delta, -delta_clip, delta_clip), 0.0)

    # Reverse KL D_KL(student || teacher) = E_{y ~ student}[log pi_s(y) - log pi_t(y)]
    # k3 estimator with log r = log pi_t - log pi_s: exp(log r) - log r - 1 >= 0
    k3 = np.where(mask > 0.0, np.exp(clipped_delta) - clipped_delta - 1.0, 0.0)

    active = int(np.sum(mask > 0.0))
    if active == 0:
        stats = {
            "mean_reverse_kl_k1": 0.0,
            "mean_reverse_kl_k3": 0.0,
            "delta_clip_frac": 0.0,
            "mean_teacher_minus_student": 0.0,
        }
    else:
        was_clipped = np.abs(raw_delta) > delta_clip
        stats = {
            "mean_reverse_kl_k1": float(np.sum(-clipped_delta) / active),
            "mean_reverse_kl_k3": float(np.sum(k3) / active),
            "delta_clip_frac": float(np.sum(np.where(mask > 0.0, was_clipped, 0.0)) / active),
            "mean_teacher_minus_student": float(np.sum(clipped_delta) / active),
        }
    return clipped_delta, k3, stats


def compute_opd_rlvr_advantages(
    rlvr_advantages: np.ndarray,
    student_old_logprobs: np.ndarray,
    teacher_logprobs: np.ndarray,
    obs_mask: np.ndarray,
    step: int = 0,
    config: OPDConfig | None = None,
) -> OPDOutput:
    """Fuse RLVR outcome advantages with dense obs-masked OPD teacher signals."""
    cfg = config or OPDConfig()
    s_lp = np.asarray(student_old_logprobs, dtype=np.float64)
    mask = np.asarray(obs_mask, dtype=np.float64)
    if s_lp.ndim != 2:
        raise ValueError("student_old_logprobs must be 2D [B, T]")

    rlvr = np.asarray(rlvr_advantages, dtype=np.float64)
    if rlvr.ndim == 1:
        rlvr = np.broadcast_to(rlvr[:, None], s_lp.shape)
    elif rlvr.shape != s_lp.shape:
        raise ValueError(f"rlvr_advantages shape {rlvr.shape} incompatible with {s_lp.shape}")

    delta, _k3, stats = compute_reverse_kl_signal(
        student_logprobs=s_lp,
        teacher_logprobs=teacher_logprobs,
        obs_mask=mask,
        delta_clip=cfg.delta_clip,
    )
    w_opd = get_opd_weight(step, cfg)

    if cfg.mode == "advantage_shaping":
        combined = np.where(mask > 0.0, cfg.rlvr_weight * rlvr + w_opd * delta, 0.0)
    elif cfg.mode == "hybrid_loss":
        # In hybrid_loss mode, policy gradient uses pure RLVR advantages and OPD is added as explicit KL loss
        combined = np.where(mask > 0.0, cfg.rlvr_weight * rlvr, 0.0)
    else:
        raise ValueError(f"Unsupported OPD mode: {cfg.mode}")

    mean_kl = (
        stats["mean_reverse_kl_k3"] if cfg.kl_estimator == "k3" else stats["mean_reverse_kl_k1"]
    )
    return OPDOutput(
        combined_advantages=combined,
        opd_signal=delta,
        current_opd_weight=w_opd,
        mean_reverse_kl=mean_kl,
        delta_clip_frac=stats["delta_clip_frac"],
        mean_teacher_minus_student=stats["mean_teacher_minus_student"],
    )


def compute_opd_rlvr_loss(
    new_logprobs: np.ndarray,
    old_logprobs: np.ndarray,
    teacher_logprobs: np.ndarray,
    rlvr_advantages: np.ndarray,
    obs_mask: np.ndarray,
    step: int = 0,
    config: OPDConfig | None = None,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    tis_weights: np.ndarray | None = None,
) -> PolicyLossOutput:
    """Compute end-to-end OPD-RLVR loss supporting advantage_shaping and hybrid_loss modes."""
    cfg = config or OPDConfig()
    opd_out = compute_opd_rlvr_advantages(
        rlvr_advantages=rlvr_advantages,
        student_old_logprobs=old_logprobs,
        teacher_logprobs=teacher_logprobs,
        obs_mask=obs_mask,
        step=step,
        config=cfg,
    )

    pg_out = compute_grpo_dapo_loss(
        new_logprobs=new_logprobs,
        old_logprobs=old_logprobs,
        advantages=opd_out.combined_advantages,
        obs_mask=obs_mask,
        clip_low=clip_low,
        clip_high=clip_high,
        loss_agg_mode="token-mean",
        tis_weights=tis_weights,
    )

    opd_kl_loss = 0.0
    if cfg.mode == "hybrid_loss" and pg_out.active_tokens > 0:
        _delta, k3, stats = compute_reverse_kl_signal(
            student_logprobs=new_logprobs,
            teacher_logprobs=teacher_logprobs,
            obs_mask=obs_mask,
            delta_clip=cfg.delta_clip,
        )
        kl_val = stats["mean_reverse_kl_k3"] if cfg.kl_estimator == "k3" else stats["mean_reverse_kl_k1"]
        opd_kl_loss = opd_out.current_opd_weight * kl_val

    extra = dict(pg_out.extra)
    extra.update(
        {
            "opd_weight": opd_out.current_opd_weight,
            "opd_mean_reverse_kl": opd_out.mean_reverse_kl,
            "opd_delta_clip_frac": opd_out.delta_clip_frac,
            "opd_teacher_minus_student": opd_out.mean_teacher_minus_student,
        }
    )

    return PolicyLossOutput(
        loss=pg_out.pg_loss + opd_kl_loss,
        pg_loss=pg_out.pg_loss,
        kl_loss=opd_kl_loss,
        clip_frac=pg_out.clip_frac,
        approx_kl=pg_out.approx_kl,
        active_tokens=pg_out.active_tokens,
        extra=extra,
    )
