"""Unit tests for OPD-RLVR (Qwen3-14B Teacher On-Policy Distillation + RLVR)."""

from __future__ import annotations

import unittest

import numpy as np

from deepresearch_rl.algorithms.opd_rlvr import (
    OPDConfig,
    compute_opd_rlvr_advantages,
    compute_opd_rlvr_loss,
    compute_reverse_kl_signal,
    get_opd_weight,
)
from deepresearch_rl.verl_ext.teacher_client import MockTeacherClient


class TestOPDRLVR(unittest.TestCase):
    def test_opd_weight_annealing_schedules(self) -> None:
        cos_cfg = OPDConfig(opd_weight_init=0.25, opd_weight_final=0.05, anneal_schedule="cosine", total_steps=400)
        self.assertAlmostEqual(get_opd_weight(0, cos_cfg), 0.25, places=6)
        self.assertAlmostEqual(get_opd_weight(200, cos_cfg), 0.15, places=6)
        self.assertAlmostEqual(get_opd_weight(400, cos_cfg), 0.05, places=6)
        self.assertAlmostEqual(get_opd_weight(600, cos_cfg), 0.05, places=6)

        lin_cfg = OPDConfig(opd_weight_init=0.4, opd_weight_final=0.0, anneal_schedule="linear", total_steps=100)
        self.assertAlmostEqual(get_opd_weight(25, lin_cfg), 0.3, places=6)
        self.assertAlmostEqual(get_opd_weight(100, lin_cfg), 0.0, places=6)

    def test_reverse_kl_directionality_clipping_and_k3_nonnegativity(self) -> None:
        student_lp = np.array([[-2.0, -0.5, -1.0, -10.0]])
        teacher_lp = np.array([[-0.5, -2.0, -1.0, -0.1]])
        obs_mask = np.array([[1.0, 1.0, 1.0, 1.0]])

        delta, k3, stats = compute_reverse_kl_signal(student_lp, teacher_lp, obs_mask, delta_clip=5.0)
        # Token 0: teacher > student (+1.5); Token 1: teacher < student (-1.5); Token 2: equal (0); Token 3: clipped (+5.0)
        np.testing.assert_allclose(delta[0], [1.5, -1.5, 0.0, 5.0], atol=1e-6)
        self.assertTrue(np.all(k3 >= -1e-12))
        self.assertAlmostEqual(float(k3[0, 2]), 0.0, places=7)
        self.assertAlmostEqual(stats["delta_clip_frac"], 0.25, places=6)

    def test_opd_zero_leakage_on_observation_tokens(self) -> None:
        rlvr_adv = np.array([1.0, -0.5])
        old_lp = np.array([[-1.0, -1.2, -0.8, -0.4], [-0.5, -0.9, -1.1, -0.3]])
        new_lp = old_lp + 0.05
        teacher_lp = np.array([[-0.5, -0.7, -0.2, -0.4], [-0.6, -0.4, -0.3, -0.8]])
        # Observation tokens at col 0 and col 2 MUST receive zero teacher distillation
        obs_mask = np.array([[0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]])
        cfg = OPDConfig(mode="advantage_shaping", rlvr_weight=1.0, opd_weight_init=0.2, anneal_schedule="constant")

        out_clean = compute_opd_rlvr_advantages(rlvr_adv, old_lp, teacher_lp, obs_mask, step=0, config=cfg)
        self.assertTrue(np.all(out_clean.combined_advantages[obs_mask == 0] == 0.0))
        self.assertTrue(np.all(out_clean.opd_signal[obs_mask == 0] == 0.0))

        # Corrupt teacher logprobs heavily on observation tokens
        corrupt_teacher = teacher_lp.copy()
        corrupt_teacher[obs_mask == 0] = 1e9
        out_corrupt = compute_opd_rlvr_advantages(rlvr_adv, old_lp, corrupt_teacher, obs_mask, step=0, config=cfg)

        np.testing.assert_array_equal(out_clean.combined_advantages, out_corrupt.combined_advantages)
        self.assertEqual(out_clean.mean_reverse_kl, out_corrupt.mean_reverse_kl)

        loss_clean = compute_opd_rlvr_loss(new_lp, old_lp, teacher_lp, rlvr_adv, obs_mask, step=0, config=cfg)
        loss_corrupt = compute_opd_rlvr_loss(new_lp, old_lp, corrupt_teacher, rlvr_adv, obs_mask, step=0, config=cfg)
        self.assertEqual(loss_clean.loss, loss_corrupt.loss)

    def test_opd_hybrid_loss_mode_adds_explicit_kl_term(self) -> None:
        rlvr_adv = np.array([0.5])
        old_lp = np.array([[-1.0, -1.0]])
        new_lp = np.array([[-1.0, -1.0]])
        teacher_lp = np.array([[-0.2, -0.2]])
        obs_mask = np.array([[1.0, 1.0]])

        cfg = OPDConfig(
            mode="hybrid_loss",
            opd_weight_init=0.5,
            anneal_schedule="constant",
            kl_estimator="k3",
        )
        out = compute_opd_rlvr_loss(new_lp, old_lp, teacher_lp, rlvr_adv, obs_mask, step=0, config=cfg)
        self.assertGreater(out.kl_loss, 0.0)
        self.assertAlmostEqual(out.loss, out.pg_loss + out.kl_loss, places=7)

    def test_opdvr_relu_correctness_gating_and_mock_teacher(self) -> None:
        # Row 0: correct trajectory (+1.0), deltas = [+1.5, -1.2, +0.8(obs)] -> gated = [+1.5, 0.0, 0.0]
        # Row 1: wrong trajectory (-1.0),   deltas = [+1.5, -1.2, -0.8(obs)] -> gated = [0.0, -1.2, 0.0]
        rlvr_adv = np.array([1.0, -1.0])
        old_lp = np.array([[-2.0, -0.5, -1.0], [-2.0, -0.5, -1.0]])
        teacher_lp = np.array([[-0.5, -1.7, 999.0], [-0.5, -1.7, -999.0]])
        obs_mask = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])

        cfg = OPDConfig(mode="opdvr_gated", rlvr_weight=1.0, opd_weight_init=0.5, anneal_schedule="constant")
        out = compute_opd_rlvr_advantages(
            rlvr_adv, old_lp, teacher_lp, obs_mask, step=0, config=cfg, trajectory_correct=np.array([True, False])
        )
        np.testing.assert_allclose(out.opd_signal[0], [1.5, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(out.opd_signal[1], [0.0, -1.2, 0.0], atol=1e-6)
        np.testing.assert_allclose(out.combined_advantages[0], [1.75, 1.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(out.combined_advantages[1], [-1.0, -1.6, 0.0], atol=1e-6)
        self.assertAlmostEqual(out.opdvr_gated_zero_frac, 0.5, places=6)

        # Verify MockTeacherClient strictly masks obs_mask == 0 positions
        teacher = MockTeacherClient()
        t_lps = teacher.score_batch([[10, 20, 30], [11, 21, 31]], obs_mask)
        self.assertEqual(t_lps.shape, (2, 3))
        self.assertTrue(np.all(t_lps[obs_mask == 0] == 0.0))
        self.assertTrue(np.all(t_lps[obs_mask == 1] < 0.0))


if __name__ == "__main__":
    unittest.main()
