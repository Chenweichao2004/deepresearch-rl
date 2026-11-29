"""Zero-cost numerical dry-run simulators for Diagnostics D1 and D2.

Why build a dry-run simulator BEFORE renting 4xA800 GPUs?
1. Verifies the exact telemetry schema & edge-case behavior of our TIS and Staleness
   code under realistic heavy-tailed vLLM-vs-FSDP logprob divergence.
2. Builds concrete engineering intuition for how truncation cap C (D1) and max_staleness
   s (D2) trade off gradient variance / ESS against rollout throughput.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

from deepresearch_rl.algorithms.tis import TISConfig, compute_tis_weights, filter_by_staleness


@dataclass(frozen=True)
class D1VariantResult:
    variant: str
    truncation_cap: float | None
    kl_rollout_to_train: float
    mean_abs_logp_diff: float
    ratio_p99: float
    ratio_max: float
    clip_fraction: float
    ess_ratio: float
    weighted_adv_std: float
    max_effective_weight: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class D2StalenessPoint:
    max_staleness: int
    mean_staleness: float
    p95_staleness: float
    dropped_fraction: float
    kept_ess_ratio: float
    kept_clip_fraction: float
    estimated_throughput_speedup: float
    effective_throughput_index: float  # speedup * (1 - dropped_fraction) * kept_ess_ratio

    def to_dict(self) -> dict:
        return asdict(self)


def simulate_d1_tis_mismatch(
    batch_size: int = 64,
    seq_len: int = 256,
    obs_fraction: float = 0.45,
    mismatch_sigma: float = 0.18,
    outlier_prob: float = 0.015,
    outlier_shift: float = 3.2,
    caps: Sequence[float | None] = (None, 2.0, 5.0),
    seed: int = 42,
) -> list[D1VariantResult]:
    """Simulate D1: heavy-tailed train(FSDP) vs rollout(vLLM) logprob mismatch.

    Notice how rare ~1.5% outlier tokens (typical in bf16 RoPE/FlashAttn/MoE or
    greedy boundary flips) explode raw importance ratio (max > 25x) and collapse ESS
    when TIS is disabled (`cap=None`), whereas `cap=2.0` bounds variance cleanly.
    """
    rng = np.random.default_rng(seed)

    obs_mask = (rng.random((batch_size, seq_len)) >= obs_fraction).astype(np.float64)
    # Ensure every sequence has at least 1 active action token
    obs_mask[:, -1] = 1.0

    rollout_lp = rng.uniform(-3.0, -0.1, size=(batch_size, seq_len))
    noise = rng.normal(loc=0.0, scale=mismatch_sigma, size=(batch_size, seq_len))
    outliers = (rng.random((batch_size, seq_len)) < outlier_prob).astype(np.float64) * outlier_shift
    train_old_lp = rollout_lp + noise + outliers

    # Also inject extreme garbage into obs_mask == 0 positions to confirm zero leakage
    train_old_lp = np.where(obs_mask > 0.0, train_old_lp, 1e4)
    rollout_lp = np.where(obs_mask > 0.0, rollout_lp, -1e4)

    advantages = rng.normal(0.0, 1.0, size=(batch_size, 1))
    active = obs_mask > 0.0

    results: list[D1VariantResult] = []
    for cap in caps:
        effective_cap = 1e6 if cap is None else float(cap)
        name = "tis_off_raw_is" if cap is None else f"tis_c{cap:g}"
        tis = compute_tis_weights(
            train_old_logprobs=train_old_lp,
            rollout_logprobs=rollout_lp,
            obs_mask=obs_mask,
            config=TISConfig(truncation_cap=effective_cap),
        )
        eff_adv = (tis.weights * advantages)[active]
        results.append(
            D1VariantResult(
                variant=name,
                truncation_cap=cap,
                kl_rollout_to_train=tis.kl_rollout_to_train,
                mean_abs_logp_diff=tis.mean_abs_logp_diff,
                ratio_p99=tis.ratio_p99,
                ratio_max=tis.ratio_max,
                clip_fraction=tis.clip_fraction if cap is not None else 0.0,
                ess_ratio=tis.ess_ratio,
                weighted_adv_std=float(np.std(eff_adv)),
                max_effective_weight=float(np.max(tis.weights[active])),
            )
        )
    return results


def simulate_d2_staleness_tradeoff(
    staleness_caps: Sequence[int] = (0, 1, 2, 4),
    batch_size: int = 128,
    seq_len: int = 128,
    tis_cap: float = 2.0,
    drift_per_step: float = 0.28,
    seed: int = 7,
) -> list[D2StalenessPoint]:
    """Simulate D2: 2+2 async partial rollout throughput vs staleness/ESS Pareto frontier."""
    rng = np.random.default_rng(seed)
    current_step = 50
    obs_mask = (rng.random((batch_size, seq_len)) >= 0.4).astype(np.float64)
    obs_mask[:, -1] = 1.0

    # Simulate partial rollout trajectories whose segments span step-k .. step
    # Base staleness distribution mirrors multi-turn long-tail latency in 2+2 async
    raw_lags = rng.choice([0, 1, 2, 3, 4], size=batch_size, p=[0.30, 0.35, 0.20, 0.10, 0.05])
    versions = np.full((batch_size, seq_len), -1, dtype=np.int64)
    roll_lp = rng.uniform(-2.5, -0.2, size=(batch_size, seq_len))
    train_lp = roll_lp.copy()

    for i in range(batch_size):
        lag = int(raw_lags[i])
        # First half generated at older version (current_step - lag), second half resumed newer
        mid = seq_len // 2
        v_first = current_step - lag
        v_second = current_step - max(0, lag - 1)
        versions[i, :mid] = np.where(obs_mask[i, :mid] > 0.0, v_first, -1)
        versions[i, mid:] = np.where(obs_mask[i, mid:] > 0.0, v_second, -1)

        # Policy logprob drift grows with staleness lag
        sig_first = 0.08 + drift_per_step * lag
        sig_second = 0.08 + drift_per_step * max(0, lag - 1)
        train_lp[i, :mid] += rng.normal(0.0, sig_first, size=mid)
        train_lp[i, mid:] += rng.normal(0.0, sig_second, size=seq_len - mid)

    # Modeled relative wall-clock speedup vs synchronous (s=0) under 2+2 async partial rollout
    speedup_model = {0: 1.00, 1: 1.48, 2: 1.78, 3: 1.88, 4: 1.93}

    points: list[D2StalenessPoint] = []
    for s_cap in staleness_caps:
        rep = filter_by_staleness(versions, obs_mask, current_train_step=current_step, max_staleness=s_cap)
        kept = rep.keep_mask
        if np.any(kept):
            tis = compute_tis_weights(
                train_old_logprobs=train_lp[kept],
                rollout_logprobs=roll_lp[kept],
                obs_mask=obs_mask[kept],
                config=TISConfig(truncation_cap=tis_cap),
            )
            ess = tis.ess_ratio
            clip_f = tis.clip_fraction
        else:
            ess = 0.0
            clip_f = 0.0

        speedup = speedup_model.get(s_cap, 1.95)
        eff_idx = speedup * (1.0 - rep.dropped_fraction) * ess
        points.append(
            D2StalenessPoint(
                max_staleness=s_cap,
                mean_staleness=rep.staleness_mean,
                p95_staleness=rep.staleness_p95,
                dropped_fraction=rep.dropped_fraction,
                kept_ess_ratio=ess,
                kept_clip_fraction=clip_f,
                estimated_throughput_speedup=speedup,
                effective_throughput_index=eff_idx,
            )
        )
    return points


def format_d1_d2_markdown(
    d1: Sequence[D1VariantResult],
    d2: Sequence[D2StalenessPoint],
) -> str:
    lines = [
        "# Day 2 Diagnostic Dry-Run Report (D1 & D2)",
        "",
        "## D1: TIS Train-Inference Mismatch Stabilization",
        "",
        "| Variant | Cap C | KL(roll->train) | Ratio P99 | Ratio Max | Clip Frac | ESS Ratio | Weighted Adv Std |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in d1:
        cap_s = "None" if r.truncation_cap is None else f"{r.truncation_cap:.1f}"
        lines.append(
            f"| {r.variant} | {cap_s} | {r.kl_rollout_to_train:.4f} | "
            f"{r.ratio_p99:.2f} | {r.ratio_max:.2f} | {r.clip_fraction:.3f} | "
            f"{r.ess_ratio:.3f} | {r.weighted_adv_std:.3f} |"
        )

    lines.extend(
        [
            "",
            "## D2: 2+2 Async Partial Rollout Staleness Trade-off (TIS C=2.0)",
            "",
            "| Max Staleness `s` | Drop Frac | Kept ESS | Kept Clip Frac | Raw Speedup | Effective Throughput Index |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for p in d2:
        lines.append(
            f"| {p.max_staleness} | {p.dropped_fraction:.3f} | {p.kept_ess_ratio:.3f} | "
            f"{p.kept_clip_fraction:.3f} | {p.estimated_throughput_speedup:.2f}x | "
            f"**{p.effective_throughput_index:.3f}** |"
        )
    lines.append("")
    return "\n".join(lines)
