"""Zero-cost numerical dry-run simulators for Diagnostics D1 (Raw IS vs TIS vs IcePop) & D2."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

from deepresearch_rl.algorithms.tis import TISConfig, compute_tis_weights, filter_by_staleness


@dataclass(frozen=True)
class D1VariantResult:
    variant: str
    mode: str
    bounds_label: str
    truncation_cap: float | None
    kl_rollout_to_train: float
    mean_abs_logp_diff: float
    ratio_p99: float
    ratio_max: float
    clip_fraction: float
    masked_low_fraction: float
    masked_high_fraction: float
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
    effective_throughput_index: float

    def to_dict(self) -> dict:
        return asdict(self)


def simulate_d1_tis_mismatch(
    batch_size: int = 64,
    seq_len: int = 256,
    obs_fraction: float = 0.45,
    mismatch_sigma: float = 0.18,
    outlier_prob: float = 0.015,
    outlier_shift: float = 3.2,
    neg_outlier_prob: float = 0.015,
    neg_outlier_shift: float = -2.5,
    caps: Sequence[float | None] | None = None,
    seed: int = 42,
) -> list[D1VariantResult]:
    """Simulate D1: two-sided heavy-tailed train(FSDP) vs rollout(vLLM) mismatch.

    Compares Raw IS vs one-sided TIS vs 2026 IcePop double-sided trust-region masking.
    """
    rng = np.random.default_rng(seed)

    obs_mask = (rng.random((batch_size, seq_len)) >= obs_fraction).astype(np.float64)
    obs_mask[:, -1] = 1.0

    rollout_lp = rng.uniform(-3.0, -0.1, size=(batch_size, seq_len))
    noise = rng.normal(loc=0.0, scale=mismatch_sigma, size=(batch_size, seq_len))
    pos_out = (rng.random((batch_size, seq_len)) < outlier_prob).astype(np.float64) * outlier_shift
    neg_out = (rng.random((batch_size, seq_len)) < neg_outlier_prob).astype(np.float64) * neg_outlier_shift
    train_old_lp = rollout_lp + noise + pos_out + neg_out

    # Inject extreme garbage into obs_mask == 0 positions to confirm zero leakage
    train_old_lp = np.where(obs_mask > 0.0, train_old_lp, 1e4)
    rollout_lp = np.where(obs_mask > 0.0, rollout_lp, -1e4)

    advantages = rng.normal(0.0, 1.0, size=(batch_size, 1))
    active = obs_mask > 0.0

    if caps is not None:
        specs: list[tuple[str, str, float | None, float]] = [
            ("tis_off_raw_is" if c is None else f"tis_c{c:g}", "tis", c, 0.0) for c in caps
        ]
    else:
        specs = [
            ("tis_off_raw_is", "tis", None, 0.0),
            ("tis_c2", "tis", 2.0, 0.0),
            ("tis_c5", "tis", 5.0, 0.0),
            ("icepop_0.5_2.0", "icepop", 2.0, 0.5),
            ("icepop_0.5_5.0", "icepop", 5.0, 0.5),
        ]

    results: list[D1VariantResult] = []
    for name, mode, cap, low in specs:
        effective_cap = 1e6 if cap is None else float(cap)
        cfg = TISConfig(
            mode=mode,  # type: ignore[arg-type]
            truncation_cap=effective_cap,
            lower_bound=low,
        )
        tis = compute_tis_weights(
            train_old_logprobs=train_old_lp,
            rollout_logprobs=rollout_lp,
            obs_mask=obs_mask,
            config=cfg,
        )
        eff_adv = (tis.weights * advantages)[active]
        bounds_lbl = "None" if cap is None else (f"[{low:g}, {cap:g}]" if mode == "icepop" else f"<= {cap:g}")
        results.append(
            D1VariantResult(
                variant=name,
                mode=mode,
                bounds_label=bounds_lbl,
                truncation_cap=cap,
                kl_rollout_to_train=tis.kl_rollout_to_train,
                mean_abs_logp_diff=tis.mean_abs_logp_diff,
                ratio_p99=tis.ratio_p99,
                ratio_max=tis.ratio_max,
                clip_fraction=tis.clip_fraction if cap is not None else 0.0,
                masked_low_fraction=tis.masked_low_fraction if mode == "icepop" else 0.0,
                masked_high_fraction=tis.masked_high_fraction if cap is not None else 0.0,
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
    correction_mode: str = "icepop",
    drift_per_step: float = 0.28,
    seed: int = 7,
) -> list[D2StalenessPoint]:
    """Simulate D2: async partial rollout throughput vs staleness/ESS Pareto frontier."""
    rng = np.random.default_rng(seed)
    current_step = 50
    obs_mask = (rng.random((batch_size, seq_len)) >= 0.4).astype(np.float64)
    obs_mask[:, -1] = 1.0

    raw_lags = rng.choice([0, 1, 2, 3, 4], size=batch_size, p=[0.30, 0.35, 0.20, 0.10, 0.05])
    versions = np.full((batch_size, seq_len), -1, dtype=np.int64)
    roll_lp = rng.uniform(-2.5, -0.2, size=(batch_size, seq_len))
    train_lp = roll_lp.copy()

    for i in range(batch_size):
        lag = int(raw_lags[i])
        mid = seq_len // 2
        v_first = current_step - lag
        v_second = current_step - max(0, lag - 1)
        versions[i, :mid] = np.where(obs_mask[i, :mid] > 0.0, v_first, -1)
        versions[i, mid:] = np.where(obs_mask[i, mid:] > 0.0, v_second, -1)

        sig_first = 0.08 + drift_per_step * lag
        sig_second = 0.08 + drift_per_step * max(0, lag - 1)
        train_lp[i, :mid] += rng.normal(0.0, sig_first, size=mid)
        train_lp[i, mid:] += rng.normal(0.0, sig_second, size=seq_len - mid)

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
                config=TISConfig(
                    mode=correction_mode,  # type: ignore[arg-type]
                    truncation_cap=tis_cap,
                    lower_bound=0.5,
                ),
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
        "# Diagnostic Dry-Run Report (D1: Raw IS vs TIS vs IcePop & D2: Staleness)",
        "",
        "## D1: Train-Inference Mismatch Stabilization (TIS vs 2026 IcePop Double-Sided Masking)",
        "",
        "| Variant | Bounds | Ratio P99 | Ratio Max | Mask/Clip Frac | Low Mask | High Mask | ESS Ratio | Weighted Adv Std |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in d1:
        lines.append(
            f"| {r.variant} | {r.bounds_label} | {r.ratio_p99:.2f} | {r.ratio_max:.2f} | "
            f"{r.clip_fraction:.3f} | {r.masked_low_fraction:.3f} | {r.masked_high_fraction:.3f} | "
            f"{r.ess_ratio:.3f} | {r.weighted_adv_std:.3f} |"
        )

    lines.extend(
        [
            "",
            "## D2: Async Partial Rollout Staleness Trade-off (IcePop [0.5, 2.0])",
            "",
            "| Max Staleness `s` | Drop Frac | Kept ESS | Kept Mask Frac | Raw Speedup | Effective Throughput Index |",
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
