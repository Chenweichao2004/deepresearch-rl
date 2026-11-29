"""TIS (Truncated Importance Sampling) and Async Partial Rollout Staleness management.

Addresses two core failure modes in Agentic RL on verl:
1. Diagnostic D1 (Train-Inference Mismatch):
   vLLM/SGLang rollout logprobs differ from FSDP actor recomputed logprobs due to
   kernel/bf16/batching numerical divergence. TIS multiplies policy updates by:
       w_t = clip(exp(logp_train_old[t] - logp_rollout[t]), min_ratio, C)
   strictly over obs_mask == 1 action tokens.
2. Experiment E4 & Diagnostic D2 (2+2 Async Partial Rollout + Staleness):
   Long-tail multi-turn trajectories pause at weight sync and resume under newer
   policy versions. Each token tracks its originating policy_version and rollout
   logprob; staleness filtering drops overly stale samples while TIS corrects
   mild off-policy lag (s = 1..2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class TISConfig:
    truncation_cap: float = 2.0
    min_ratio: float = 0.0
    level: Literal["token", "sequence_geo"] = "token"
    max_staleness: int = 2
    log_ratio_clamp: float = 20.0


@dataclass(frozen=True)
class TISOutput:
    weights: np.ndarray            # float64 [B, T] (token) or [B] (sequence_geo)
    raw_ratios: np.ndarray         # float64, unclipped ratios on active positions
    kl_rollout_to_train: float     # E[logp_rollout - logp_train_old] over active tokens
    k3_mismatch_kl: float          # Non-negative k3 mismatch divergence
    mean_abs_logp_diff: float
    ess_ratio: float               # Kish Effective Sample Size / N in (0, 1]
    clip_fraction: float           # Fraction of active tokens/seqs hitting truncation_cap
    ratio_mean: float
    ratio_p99: float
    ratio_max: float


@dataclass(frozen=True)
class StalenessReport:
    keep_mask: np.ndarray          # bool [B]
    sample_max_staleness: np.ndarray   # int64 [B]
    sample_mean_staleness: np.ndarray  # float64 [B]
    staleness_mean: float
    staleness_p95: float
    dropped_fraction: float


@dataclass
class PartialRolloutState:
    """Tracks an in-flight multi-turn trajectory across async policy version updates."""

    sample_id: str
    prompt_token_ids: list[int]
    generated_token_ids: list[int] = field(default_factory=list)
    obs_mask: list[float] = field(default_factory=list)
    rollout_logprobs: list[float] = field(default_factory=list)
    policy_versions: list[int] = field(default_factory=list)
    turns_completed: int = 0
    finished: bool = False

    def append_assistant_turn(
        self,
        token_ids: list[int],
        logprobs: list[float],
        policy_version: int,
    ) -> None:
        if len(token_ids) != len(logprobs):
            raise ValueError("token_ids and logprobs length mismatch")
        self.generated_token_ids.extend(token_ids)
        self.obs_mask.extend([1.0] * len(token_ids))
        self.rollout_logprobs.extend(float(x) for x in logprobs)
        self.policy_versions.extend([int(policy_version)] * len(token_ids))
        self.turns_completed += 1

    def append_observation_turn(self, token_ids: list[int]) -> None:
        self.generated_token_ids.extend(token_ids)
        self.obs_mask.extend([0.0] * len(token_ids))
        self.rollout_logprobs.extend([0.0] * len(token_ids))
        self.policy_versions.extend([-1] * len(token_ids))

    def active_policy_versions(self) -> list[int]:
        return [v for v, m in zip(self.policy_versions, self.obs_mask) if m > 0.0]

    def max_staleness(self, current_train_step: int) -> int:
        active = self.active_policy_versions()
        if not active:
            return 0
        return max(0, current_train_step - min(active))


def _kish_ess_ratio(weights: np.ndarray) -> float:
    if weights.size == 0:
        return 1.0
    sum_w = float(np.sum(weights))
    sum_w2 = float(np.sum(weights * weights))
    if sum_w2 <= 0.0:
        return 0.0
    ess = (sum_w * sum_w) / sum_w2
    return float(ess / weights.size)


def compute_tis_weights(
    train_old_logprobs: np.ndarray,
    rollout_logprobs: np.ndarray,
    obs_mask: np.ndarray,
    config: TISConfig | None = None,
) -> TISOutput:
    """Compute Truncated Importance Sampling weights and train-inference diagnostics.

    Strictly masks out observation/prompt/pad tokens (obs_mask == 0) before exponentiation.
    """
    cfg = config or TISConfig()
    train_lp = np.asarray(train_old_logprobs, dtype=np.float64)
    roll_lp = np.asarray(rollout_logprobs, dtype=np.float64)
    mask = np.asarray(obs_mask, dtype=np.float64)

    if train_lp.ndim != 2 or roll_lp.shape != train_lp.shape or mask.shape != train_lp.shape:
        raise ValueError("train_old_logprobs, rollout_logprobs, and obs_mask must be 2D of same shape")

    active_bool = mask > 0.0
    active_count = int(np.sum(active_bool))

    log_diff = np.where(active_bool, train_lp - roll_lp, 0.0)
    log_diff_clamped = np.clip(log_diff, -cfg.log_ratio_clamp, cfg.log_ratio_clamp)

    if active_count == 0:
        empty_w = (
            np.zeros_like(train_lp, dtype=np.float64)
            if cfg.level == "token"
            else np.zeros(train_lp.shape[0], dtype=np.float64)
        )
        return TISOutput(
            weights=empty_w,
            raw_ratios=empty_w.copy(),
            kl_rollout_to_train=0.0,
            k3_mismatch_kl=0.0,
            mean_abs_logp_diff=0.0,
            ess_ratio=1.0,
            clip_fraction=0.0,
            ratio_mean=1.0,
            ratio_p99=1.0,
            ratio_max=1.0,
        )

    active_log_diff = log_diff[active_bool]
    kl_r2t = float(np.mean(-active_log_diff))
    k3_vals = np.exp(log_diff_clamped[active_bool]) - log_diff_clamped[active_bool] - 1.0
    k3_kl = float(np.mean(k3_vals))
    mean_abs_diff = float(np.mean(np.abs(active_log_diff)))

    if cfg.level == "token":
        raw_ratios = np.where(active_bool, np.exp(log_diff_clamped), 0.0)
        weights = np.where(
            active_bool,
            np.clip(raw_ratios, cfg.min_ratio, cfg.truncation_cap),
            0.0,
        )
        active_raw = raw_ratios[active_bool]
        active_w = weights[active_bool]
    elif cfg.level == "sequence_geo":
        seq_counts = np.sum(active_bool, axis=1)
        valid_seq = seq_counts > 0
        seq_log_diff = np.zeros(train_lp.shape[0], dtype=np.float64)
        seq_log_diff[valid_seq] = (
            np.sum(log_diff[valid_seq], axis=1) / seq_counts[valid_seq]
        )
        seq_log_diff = np.clip(seq_log_diff, -cfg.log_ratio_clamp, cfg.log_ratio_clamp)
        raw_ratios = np.where(valid_seq, np.exp(seq_log_diff), 0.0)
        weights = np.where(
            valid_seq,
            np.clip(raw_ratios, cfg.min_ratio, cfg.truncation_cap),
            0.0,
        )
        active_raw = raw_ratios[valid_seq]
        active_w = weights[valid_seq]
    else:
        raise ValueError(f"Unsupported TIS level: {cfg.level}")

    clip_frac = float(np.mean(active_raw > cfg.truncation_cap))
    return TISOutput(
        weights=weights,
        raw_ratios=raw_ratios,
        kl_rollout_to_train=kl_r2t,
        k3_mismatch_kl=k3_kl,
        mean_abs_logp_diff=mean_abs_diff,
        ess_ratio=_kish_ess_ratio(active_w),
        clip_fraction=clip_frac,
        ratio_mean=float(np.mean(active_raw)),
        ratio_p99=float(np.percentile(active_raw, 99)),
        ratio_max=float(np.max(active_raw)),
    )


def filter_by_staleness(
    policy_versions: np.ndarray,
    obs_mask: np.ndarray,
    current_train_step: int,
    max_staleness: int,
) -> StalenessReport:
    """Filter trajectories whose oldest active action token exceeds max_staleness.

    For partial rollouts spanning multiple policy versions, staleness of a sample is
    defined conservatively by its stalest (minimum) active action token version.
    """
    versions = np.asarray(policy_versions, dtype=np.int64)
    mask = np.asarray(obs_mask, dtype=np.float64) > 0.0
    if versions.ndim != 2 or versions.shape != mask.shape:
        raise ValueError("policy_versions and obs_mask must be 2D arrays of same shape")

    batch_size = versions.shape[0]
    sample_max_s = np.zeros(batch_size, dtype=np.int64)
    sample_mean_s = np.zeros(batch_size, dtype=np.float64)
    keep = np.zeros(batch_size, dtype=bool)

    for i in range(batch_size):
        active_v = versions[i][mask[i]]
        if active_v.size == 0:
            keep[i] = False
            sample_max_s[i] = 0
            sample_mean_s[i] = 0.0
            continue
        token_staleness = np.maximum(0, int(current_train_step) - active_v)
        max_s = int(np.max(token_staleness))
        mean_s = float(np.mean(token_staleness))
        sample_max_s[i] = max_s
        sample_mean_s[i] = mean_s
        keep[i] = max_s <= int(max_staleness)

    return StalenessReport(
        keep_mask=keep,
        sample_max_staleness=sample_max_s,
        sample_mean_staleness=sample_mean_s,
        staleness_mean=float(np.mean(sample_mean_s)) if batch_size else 0.0,
        staleness_p95=float(np.percentile(sample_max_s, 95)) if batch_size else 0.0,
        dropped_fraction=float(1.0 - np.mean(keep)) if batch_size else 0.0,
    )
