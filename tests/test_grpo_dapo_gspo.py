"""Unit tests for GRPO, DAPO (Clip-Higher, Dynamic Sampling, Overlong), and GSPO."""

from __future__ import annotations

import unittest

import numpy as np

from deepresearch_rl.algorithms.grpo_dapo_gspo import (
    apply_overlong_penalty,
    compute_group_advantages,
    compute_grpo_dapo_loss,
    compute_gspo_loss,
    filter_dynamic_sampling,
)


class TestGRPODAPOGSPO(unittest.TestCase):
    def test_group_advantages_and_dynamic_sampling(self) -> None:
        # Group 0: all 1.0 (zero variance -> dropped by dynamic sampling)
        # Group 1: mixed [0.0, 1.0, 0.5, 0.5] (kept)
        # Group 2: all 0.0 (zero variance -> dropped)
        rewards = np.array([1.0, 1.0, 0.0, 1.0, 0.5, 0.5, 0.0, 0.0])
        group_ids = np.array([0, 0, 1, 1, 1, 1, 2, 2])

        adv, stats = compute_group_advantages(rewards, group_ids)
        self.assertAlmostEqual(stats["zero_var_group_frac"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(float(np.mean(adv[2:6])), 0.0, places=6)
        self.assertGreater(adv[3], adv[2])

        keep, ds_stats = filter_dynamic_sampling(rewards, group_ids, min_std=1e-4)
        np.testing.assert_array_equal(keep, [False, False, True, True, True, True, False, False])
        self.assertAlmostEqual(ds_stats["kept_group_frac"], 1.0 / 3.0, places=6)

    def test_overlong_penalty_shaping(self) -> None:
        rewards = np.array([1.0, 1.0, 1.0, 1.0])
        lengths = np.array([1000, 3584, 3840, 4096])
        shaped = apply_overlong_penalty(
            rewards, lengths, max_response_length=4096, buffer_tokens=512, penalty_factor=1.0
        )
        np.testing.assert_allclose(shaped, [1.0, 1.0, 0.5, 0.0], atol=1e-6)

    def test_grpo_dapo_strict_zero_leakage_on_masked_tokens(self) -> None:
        old_lp = np.array([[-1.0, -0.5, -2.0, -0.8, -0.3], [-0.4, -1.2, -0.9, -0.7, -0.6]])
        new_lp = np.array([[-0.9, -0.4, -2.1, -0.7, -0.2], [-0.5, -1.1, -0.8, -0.6, -0.5]])
        ref_lp = np.array([[-1.1, -0.6, -2.2, -0.9, -0.4], [-0.3, -1.0, -1.0, -0.8, -0.7]])
        # Positions 0 and 2 are masked-out prompt / <tool_response> tokens
        obs_mask = np.array([[0.0, 1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0, 0.0]])
        adv = np.array([1.2, -0.8])

        base_out = compute_grpo_dapo_loss(
            new_lp, old_lp, adv, obs_mask, ref_logprobs=ref_lp, kl_coef=0.01
        )

        # Corrupt masked positions with extreme values; result must be bit-for-bit identical
        corrupt_new = new_lp.copy()
        corrupt_old = old_lp.copy()
        corrupt_ref = ref_lp.copy()
        corrupt_new[obs_mask == 0] = 1e6
        corrupt_old[obs_mask == 0] = -1e6
        corrupt_ref[obs_mask == 0] = 1e6

        corrupt_out = compute_grpo_dapo_loss(
            corrupt_new, corrupt_old, adv, obs_mask, ref_logprobs=corrupt_ref, kl_coef=0.01
        )
        self.assertEqual(base_out.loss, corrupt_out.loss)
        self.assertEqual(base_out.pg_loss, corrupt_out.pg_loss)
        self.assertEqual(base_out.kl_loss, corrupt_out.kl_loss)
        self.assertEqual(base_out.clip_frac, corrupt_out.clip_frac)
        self.assertEqual(base_out.approx_kl, corrupt_out.approx_kl)

    def test_dapo_clip_higher_asymmetry(self) -> None:
        # Ratio = exp(0.22314355) ~= 1.25 -> clipped under GRPO (high=0.20), unclipped under DAPO (high=0.28)
        old_lp = np.array([[-1.0, -1.0]])
        new_lp = np.array([[-1.0 + np.log(1.25), -1.0 + np.log(1.25)]])
        obs_mask = np.array([[1.0, 1.0]])
        adv = np.array([1.0])

        grpo_out = compute_grpo_dapo_loss(new_lp, old_lp, adv, obs_mask, clip_low=0.2, clip_high=0.2)
        dapo_out = compute_grpo_dapo_loss(new_lp, old_lp, adv, obs_mask, clip_low=0.2, clip_high=0.28)
        self.assertAlmostEqual(grpo_out.clip_frac, 1.0, places=6)
        self.assertAlmostEqual(dapo_out.clip_frac, 0.0, places=6)
        self.assertAlmostEqual(grpo_out.pg_loss, -1.2, places=6)
        self.assertAlmostEqual(dapo_out.pg_loss, -1.25, places=6)

    def test_gspo_sequence_level_ratio_and_zero_leakage(self) -> None:
        old_lp = np.array([[-1.0, -1.0, -1.0, -1.0], [-1.0, -1.0, -1.0, -1.0]])
        # Seq 0 active tokens (idx 1,3): diffs +0.0002 and +0.0004 -> mean log ratio = +0.0003 -> ratio ~ 1.0003 (inside 4e-4)
        # Seq 1 active tokens (idx 0,2): diffs +0.002 and +0.002 -> mean log ratio = +0.002 -> clipped at 1.0004
        new_lp = np.array(
            [
                [-100.0, -0.9998, 500.0, -0.9996],
                [-0.998, -999.0, -0.998, 999.0],
            ]
        )
        obs_mask = np.array([[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0]])
        adv = np.array([1.0, 1.0])

        out = compute_gspo_loss(new_lp, old_lp, adv, obs_mask, clip_low=3e-4, clip_high=4e-4)
        expected_r0 = np.exp(0.0003)
        expected_r1_clipped = 1.0004
        expected_loss = -0.5 * (expected_r0 + expected_r1_clipped)

        self.assertAlmostEqual(out.pg_loss, expected_loss, places=7)
        self.assertAlmostEqual(out.clip_frac, 0.5, places=6)
        self.assertEqual(out.active_tokens, 4)


if __name__ == "__main__":
    unittest.main()
