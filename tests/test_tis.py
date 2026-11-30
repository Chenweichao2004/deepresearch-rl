"""Unit tests for TIS (Truncated Importance Sampling) and 2+2 Async Partial Rollout Staleness."""

from __future__ import annotations

import unittest

import numpy as np

from deepresearch_rl.algorithms.grpo_dapo_gspo import compute_grpo_dapo_loss, compute_gspo_loss
from deepresearch_rl.algorithms.tis import (
    PartialRolloutState,
    TISConfig,
    compute_tis_weights,
    filter_by_staleness,
)


class TestTISAndPartialRollout(unittest.TestCase):
    def test_tis_identity_when_train_matches_rollout(self) -> None:
        lp = np.array([[-0.5, -1.2, -0.3, -0.8]])
        obs_mask = np.array([[0.0, 1.0, 1.0, 0.0]])
        out = compute_tis_weights(lp, lp, obs_mask, TISConfig(truncation_cap=2.0))

        np.testing.assert_allclose(out.weights, [[0.0, 1.0, 1.0, 0.0]], atol=1e-7)
        self.assertAlmostEqual(out.ess_ratio, 1.0, places=6)
        self.assertAlmostEqual(out.kl_rollout_to_train, 0.0, places=6)
        self.assertAlmostEqual(out.k3_mismatch_kl, 0.0, places=6)
        self.assertAlmostEqual(out.clip_fraction, 0.0, places=6)

    def test_tis_truncates_outliers_and_masks_observations(self) -> None:
        # Active tokens at cols 1, 2, 3:
        # col 1: diff = +log(1.5) -> w = 1.5
        # col 2: diff = +log(10.0) -> truncated to C = 2.0
        # col 3: diff = +log(0.5) -> w = 0.5
        # col 0: observation token with extreme garbage must remain 0.0
        roll_lp = np.array([[-1e5, -1.0, -3.0, -1.0]])
        train_lp = np.array([[1e5, -1.0 + np.log(1.5), -3.0 + np.log(10.0), -1.0 + np.log(0.5)]])
        obs_mask = np.array([[0.0, 1.0, 1.0, 1.0]])

        out = compute_tis_weights(train_lp, roll_lp, obs_mask, TISConfig(truncation_cap=2.0))
        np.testing.assert_allclose(out.weights[0], [0.0, 1.5, 2.0, 0.5], atol=1e-6)
        self.assertAlmostEqual(out.clip_fraction, 1.0 / 3.0, places=6)
        self.assertGreater(out.ratio_max, 9.9)
        self.assertGreater(out.k3_mismatch_kl, 0.0)
        self.assertLess(out.ess_ratio, 1.0)
        self.assertGreater(out.ess_ratio, 0.0)

    def test_tis_sequence_geo_level_integrates_with_gspo(self) -> None:
        roll_lp = np.array([[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]])
        train_old_lp = np.array([[-1.0, -1.0 + np.log(4.0), -1.0 + np.log(4.0)], [-1.0, -1.0, -1.0]])
        new_lp = train_old_lp + 0.0001
        obs_mask = np.array([[0.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
        adv = np.array([1.0, 1.0])

        tis_seq = compute_tis_weights(
            train_old_lp, roll_lp, obs_mask, TISConfig(truncation_cap=2.0, level="sequence_geo")
        )
        np.testing.assert_allclose(tis_seq.weights, [2.0, 1.0], atol=1e-6)

        gspo_no_tis = compute_gspo_loss(new_lp, train_old_lp, adv, obs_mask)
        gspo_with_tis = compute_gspo_loss(
            new_lp, train_old_lp, adv, obs_mask, tis_seq_weights=tis_seq.weights
        )
        # Weighting sample 0 by 2.0 and sample 1 by 1.0 scales average loss by 1.5x
        self.assertAlmostEqual(gspo_with_tis.pg_loss, 1.5 * gspo_no_tis.pg_loss, places=6)

        # Token-level TIS integration into GRPO/DAPO
        tis_tok = compute_tis_weights(train_old_lp, roll_lp, obs_mask, TISConfig(truncation_cap=2.0))
        dapo_with_tis = compute_grpo_dapo_loss(
            new_lp, train_old_lp, adv, obs_mask, tis_weights=tis_tok.weights
        )
        self.assertLess(dapo_with_tis.pg_loss, 0.0)

    def test_partial_rollout_state_and_staleness_filtering(self) -> None:
        # Simulate a trajectory paused at policy v=10 and resumed at v=12
        state = PartialRolloutState(sample_id="s1", prompt_token_ids=[1, 2])
        state.append_assistant_turn([10, 11], [-0.4, -0.5], policy_version=10)
        state.append_observation_turn([20, 21])
        state.append_assistant_turn([30, 31], [-0.2, -0.3], policy_version=12)
        state.finished = True

        self.assertEqual(state.max_staleness(current_train_step=12), 2)
        self.assertEqual(state.max_staleness(current_train_step=13), 3)

        # Batch of 3 trajectories evaluated at current_train_step=12 with max_staleness=2:
        # sample 0: versions [10, 12] -> max staleness 2 -> KEEP
        # sample 1: versions [12, 12] -> max staleness 0 -> KEEP
        # sample 2: versions [8, 11]  -> max staleness 4 -> DROP
        versions = np.array(
            [
                [-1, 10, -1, 12],
                [-1, 12, -1, 12],
                [-1, 8, -1, 11],
            ]
        )
        obs_mask = np.array(
            [
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
            ]
        )
        report = filter_by_staleness(versions, obs_mask, current_train_step=12, max_staleness=2)
        np.testing.assert_array_equal(report.keep_mask, [True, True, False])
        np.testing.assert_array_equal(report.sample_max_staleness, [2, 0, 4])
        self.assertAlmostEqual(report.dropped_fraction, 1.0 / 3.0, places=6)

    def test_icepop_double_sided_trust_region_masking(self) -> None:
        # Active cols 1..4 have raw ratios: [0.2 (too low -> 0), 0.8 (keep), 1.5 (keep), 4.0 (too high -> 0)]
        # Col 0 is masked observation with huge garbage
        roll_lp = np.array([[-1e4, -1.0, -1.0, -1.0, -1.0]])
        train_lp = np.array(
            [[1e4, -1.0 + np.log(0.2), -1.0 + np.log(0.8), -1.0 + np.log(1.5), -1.0 + np.log(4.0)]]
        )
        obs_mask = np.array([[0.0, 1.0, 1.0, 1.0, 1.0]])

        out = compute_tis_weights(
            train_lp,
            roll_lp,
            obs_mask,
            TISConfig(mode="icepop", lower_bound=0.5, truncation_cap=2.0),
        )
        np.testing.assert_allclose(out.weights[0], [0.0, 0.0, 0.8, 1.5, 0.0], atol=1e-6)
        self.assertAlmostEqual(out.masked_low_fraction, 0.25, places=6)
        self.assertAlmostEqual(out.masked_high_fraction, 0.25, places=6)
        self.assertAlmostEqual(out.clip_fraction, 0.5, places=6)
        self.assertGreater(out.ess_ratio, 0.9)


if __name__ == "__main__":
    unittest.main()
