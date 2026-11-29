"""Unit tests for Observation Masking (Obs Mask) in multi-turn agentic RL."""

from __future__ import annotations

import unittest

import numpy as np

from deepresearch_rl.algorithms.obs_mask import (
    TurnSegment,
    assemble_multiturn_trajectory,
    build_obs_mask_from_spans,
    build_obs_mask_from_tag_offsets,
    validate_obs_mask,
)


class TestObsMask(unittest.TestCase):
    def test_assemble_multiturn_trajectory_masks_prompt_obs_and_pad(self) -> None:
        segments = [
            TurnSegment(role="prompt", token_ids=[1, 2, 3]),
            TurnSegment(role="assistant", token_ids=[10, 11], policy_version=5, logprobs=[-0.5, -0.3]),
            TurnSegment(role="observation", token_ids=[20, 21, 22]),
            TurnSegment(role="assistant", token_ids=[30, 31, 32], policy_version=6, logprobs=[-0.2, -0.4, -0.1]),
            TurnSegment(role="pad", token_ids=[0, 0]),
        ]
        traj = assemble_multiturn_trajectory(segments)

        np.testing.assert_array_equal(traj.obs_mask, [0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0])
        np.testing.assert_array_equal(traj.attention_mask, [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0])
        np.testing.assert_array_equal(traj.policy_versions, [-1, -1, -1, 5, 5, -1, -1, -1, 6, 6, 6, -1, -1])
        np.testing.assert_allclose(
            traj.rollout_logprobs, [0, 0, 0, -0.5, -0.3, 0, 0, 0, -0.2, -0.4, -0.1, 0, 0], atol=1e-6
        )
        self.assertEqual(traj.prompt_len, 3)
        self.assertFalse(traj.truncated)

    def test_truncation_mid_observation_preserves_zero_leakage(self) -> None:
        segments = [
            TurnSegment(role="prompt", token_ids=[1, 2]),
            TurnSegment(role="assistant", token_ids=[10, 11], logprobs=[-0.1, -0.2]),
            TurnSegment(role="observation", token_ids=[20, 21, 22, 23, 24]),
            TurnSegment(role="assistant", token_ids=[30, 31], logprobs=[-0.3, -0.4]),
        ]
        traj = assemble_multiturn_trajectory(segments, max_length=6)
        self.assertTrue(traj.truncated)
        self.assertEqual(len(traj.token_ids), 6)
        np.testing.assert_array_equal(traj.obs_mask, [0, 0, 1, 1, 0, 0])
        np.testing.assert_array_equal(traj.attention_mask, [1, 1, 1, 1, 1, 1])

    def test_build_obs_mask_from_spans(self) -> None:
        mask = build_obs_mask_from_spans(
            seq_len=12,
            prompt_len=2,
            obs_spans=[(4, 7), (9, 10)],
            pad_start=11,
        )
        np.testing.assert_array_equal(mask, [0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0])

    def test_build_obs_mask_from_tag_offsets_including_truncated_tag(self) -> None:
        text = (
            "Q: Who? "
            "<think>search</think><search>foo</search>"
            "<tool_response>doc1 snippet</tool_response>"
            "<think>more</think>"
            "<tool_response>truncated observation without closing tag"
        )
        # Character-level tokens for exact boundary verification
        offsets = [(i, i + 1) for i in range(len(text))]
        prompt_end = text.index("<think>")
        mask = build_obs_mask_from_tag_offsets(text, offsets, prompt_char_end=prompt_end)

        # Prompt must be 0
        self.assertTrue(np.all(mask[:prompt_end] == 0.0))

        # First assistant turn must be 1
        a1_start = text.index("<think>search")
        a1_end = text.index("<tool_response>doc1")
        self.assertTrue(np.all(mask[a1_start:a1_end] == 1.0))

        # First <tool_response>...</tool_response> must be 0
        o1_end = text.index("</tool_response>") + len("</tool_response>")
        self.assertTrue(np.all(mask[a1_end:o1_end] == 0.0))

        # Second assistant turn must be 1
        o2_start = text.index("<tool_response>truncated")
        self.assertTrue(np.all(mask[o1_end:o2_start] == 1.0))

        # Unclosed truncated <tool_response> must be masked through end of text
        self.assertTrue(np.all(mask[o2_start:] == 0.0))

    def test_validate_obs_mask_catches_leakage(self) -> None:
        with self.assertRaises(ValueError):
            validate_obs_mask(np.array([1.0, 0.0, 1.0]), prompt_len=1)
        with self.assertRaises(ValueError):
            validate_obs_mask(np.array([0.0, 1.0, 1.0]), attention_mask=np.array([1, 1, 0]))
        with self.assertRaises(ValueError):
            validate_obs_mask(np.array([0.0, 1.0, 1.0]), obs_spans=[(1, 2)])
        with self.assertRaises(ValueError):
            validate_obs_mask(np.array([0.0, 0.5, 1.0]))


if __name__ == "__main__":
    unittest.main()
