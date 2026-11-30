"""Unit tests for Day 2 D1 (TIS mismatch) & D2 (Staleness trade-off) diagnostic simulators."""

from __future__ import annotations

import unittest

from deepresearch_rl.diagnostics.sim_d1_d2 import (
    format_d1_d2_markdown,
    simulate_d1_tis_mismatch,
    simulate_d2_staleness_tradeoff,
)


class TestDiagnosticsD1D2(unittest.TestCase):
    def test_d1_tis_truncation_reduces_variance_and_improves_ess(self) -> None:
        results = simulate_d1_tis_mismatch(batch_size=32, seq_len=128, caps=(None, 2.0, 5.0), seed=42)
        self.assertEqual(len(results), 3)
        by_name = {r.variant: r for r in results}

        raw = by_name["tis_off_raw_is"]
        c2 = by_name["tis_c2"]
        c5 = by_name["tis_c5"]

        # Without truncation, rare outliers blow up max weight and variance, crushing ESS
        self.assertGreater(raw.max_effective_weight, 10.0)
        self.assertLessEqual(c2.max_effective_weight, 2.0 + 1e-9)
        self.assertLessEqual(c5.max_effective_weight, 5.0 + 1e-9)
        self.assertGreater(c2.ess_ratio, raw.ess_ratio)
        self.assertLess(c2.weighted_adv_std, raw.weighted_adv_std)

        # Default 5-way comparison includes 2026 IcePop double-sided masking
        full = simulate_d1_tis_mismatch(batch_size=32, seq_len=128, seed=42)
        full_by_name = {r.variant: r for r in full}
        self.assertIn("icepop_0.5_2.0", full_by_name)
        ice = full_by_name["icepop_0.5_2.0"]
        self.assertGreater(ice.masked_low_fraction, 0.0)
        self.assertGreater(ice.masked_high_fraction, 0.0)
        self.assertGreater(ice.ess_ratio, 0.9)

    def test_d2_staleness_sweep_tracks_drop_rate_and_pareto_curve(self) -> None:
        points = simulate_d2_staleness_tradeoff(staleness_caps=(0, 1, 2, 4), batch_size=128, seq_len=64, seed=7)
        self.assertEqual([p.max_staleness for p in points], [0, 1, 2, 4])

        # Allowing larger staleness strictly reduces drop fraction (monotone non-increasing)
        drops = [p.dropped_fraction for p in points]
        self.assertGreaterEqual(drops[0], drops[1])
        self.assertGreaterEqual(drops[1], drops[2])
        self.assertGreaterEqual(drops[2], drops[3])

        # Sync (s=0) should have highest kept ESS, while mild async (s=1 or 2) beats sync in effective throughput
        self.assertGreater(points[0].kept_ess_ratio, points[-1].kept_ess_ratio)
        self.assertGreater(points[2].effective_throughput_index, points[0].effective_throughput_index)

        md = format_d1_d2_markdown(simulate_d1_tis_mismatch(batch_size=16, seq_len=32), points)
        self.assertIn("D1: Train-Inference Mismatch", md)
        self.assertIn("D2: Async Partial Rollout", md)


if __name__ == "__main__":
    unittest.main()
