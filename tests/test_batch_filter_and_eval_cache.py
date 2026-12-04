"""Unit tests for strict staleness fallback, OPDVR EM-only gating, eval cache binding, and 2x2 analysis."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from deepresearch_rl.algorithms.batch_filter import (
    compute_opdvr_correctness_mask,
    select_kept_indices,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestBatchFilterAndEvalCache(unittest.TestCase):
    def test_select_kept_indices_never_readmits_stale_in_fallback(self) -> None:
        # 6 trajectories: indices 0,1 are stale; 2,3,4,5 are fresh & active; DS dropped all
        stale_keep = np.array([False, False, True, True, True, True])
        ds_keep = np.array([False, False, False, False, False, False])
        has_active = np.array([True, True, True, True, True, True])

        kept, used_fallback = select_kept_indices(stale_keep, ds_keep, has_active, world_size=2)
        self.assertTrue(used_fallback)
        self.assertEqual(kept, [2, 3, 4, 5])
        self.assertTrue(all(stale_keep[i] for i in kept))

        # If fewer than world_size non-stale trajectories exist, return empty so step is skipped cleanly
        mostly_stale = np.array([False, False, False, False, True, False])
        kept_skip, fb2 = select_kept_indices(mostly_stale, ds_keep, has_active, world_size=2)
        self.assertTrue(fb2)
        self.assertEqual(kept_skip, [])

    def test_opdvr_correctness_mask_rejects_em0_wrong_answers(self) -> None:
        ems = np.array([1.0, 0.0, 0.0, 1.0])
        f1s = np.array([1.0, 0.65, 0.20, 1.0])

        strict_mask = compute_opdvr_correctness_mask(ems, f1s, mode="em")
        np.testing.assert_array_equal(strict_mask, np.array([True, False, False, True]))

        soft_mask = compute_opdvr_correctness_mask(ems, f1s, mode="em_or_f1_0.5")
        np.testing.assert_array_equal(soft_mask, np.array([True, True, False, True]))

    def test_eval_resume_cache_bound_to_config_fingerprint(self) -> None:
        rce = _load_script_module("run_cloud_eval_mod", "scripts/run_cloud_eval.py")
        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            val_p = td / "val.jsonl"
            val_p.write_text('{"id":"1"}\n', encoding="utf-8")
            traj_p = td / "hotpotqa_trajectories.jsonl"
            sample_rec = {
                "turns": [{"turn_idx": 0}],
                "num_search_calls": 1,
                "num_browse_calls": 0,
                "reward": {
                    "em": 1.0,
                    "f1": 1.0,
                    "cover_em": 1.0,
                    "evidence_covered": 1.0,
                    "grounded_em": 1.0,
                    "total_tool_calls": 1,
                    "duplicate_tool_calls": 0,
                    "total_reward": 1.25,
                    "format_valid": True,
                },
            }
            traj_p.write_text(json.dumps(sample_rec) + "\n", encoding="utf-8")

            meta_t8 = rce.build_eval_metadata(
                model="/data/models/Qwen3-4B",
                model_label="Qwen3-4B (Initial)",
                model_revision="revA",
                backend="openai",
                val_jsonl=val_p,
                max_per_ds=None,
                max_turns=8,
                final_turn_prompt=True,
                temperature=0.0,
                max_tokens=1024,
                retrieval_url="http://127.0.0.1:8080",
                index_path=None,
                retrieval_num_docs=137432,
            )

            # Without eval_meta.json, resume MUST be rejected
            ok_no_meta, _, reason0 = rce.can_resume_cached_dataset(td, traj_p, 1, meta_t8)
            self.assertFalse(ok_no_meta)
            self.assertEqual(reason0, "missing_eval_meta")

            # Write matching eval_meta.json -> resume succeeds
            (td / "eval_meta.json").write_text(json.dumps(meta_t8), encoding="utf-8")
            ok_match, rep, reason1 = rce.can_resume_cached_dataset(td, traj_p, 1, meta_t8)
            self.assertTrue(ok_match)
            self.assertEqual(reason1, "ok")
            self.assertIsNotNone(rep)
            self.assertAlmostEqual(rep.em, 1.0)

            # Changing max_turns (8 -> 6) or final_turn_prompt MUST invalidate cache
            meta_t6 = rce.build_eval_metadata(
                model="/data/models/Qwen3-4B",
                model_label="Qwen3-4B (Initial)",
                model_revision="revA",
                backend="openai",
                val_jsonl=val_p,
                max_per_ds=None,
                max_turns=6,
                final_turn_prompt=True,
                temperature=0.0,
                max_tokens=1024,
                retrieval_url="http://127.0.0.1:8080",
                index_path=None,
                retrieval_num_docs=137432,
            )
            ok_mismatch, _, reason2 = rce.can_resume_cached_dataset(td, traj_p, 1, meta_t6)
            self.assertFalse(ok_mismatch)
            self.assertEqual(reason2, "config_fingerprint_mismatch")

    def test_analyze_results_2x2_bottleneck_breakdown(self) -> None:
        ar = _load_script_module("analyze_results_mod", "scripts/analyze_results.py")
        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            (td / "eval_meta.json").write_text(
                json.dumps(
                    {
                        "model_label": "V2 merged_final",
                        "model_revision": "abc123456789",
                        "max_turns": 8,
                        "final_turn_prompt": True,
                        "retrieval_num_docs": 137432,
                        "config_fingerprint": "fp99999999",
                    }
                ),
                encoding="utf-8",
            )
            # 4 samples:
            # 1) Evid=1, EM=1, Fmt=True
            # 2) Evid=1, EM=0, Fmt=True  -> P(EM=1|Evid=1) = 50.0%, Evid=1&EM=0 = 25.0%
            # 3) Evid=0, EM=1, Fmt=True
            # 4) Evid=0, EM=0, Fmt=False -> P(EM=1|Evid=0) = 50.0%, NoAnswer% = 25.0%
            trajs = [
                {"reward": {"evidence_covered": 1.0, "em": 1.0, "format_valid": True}},
                {"reward": {"evidence_covered": 1.0, "em": 0.0, "format_valid": True}},
                {"reward": {"evidence_covered": 0.0, "em": 1.0, "format_valid": True}},
                {"reward": {"evidence_covered": 0.0, "em": 0.0, "format_valid": False}},
            ]
            (td / "bamboogle_trajectories.jsonl").write_text(
                "\n".join(json.dumps(x) for x in trajs) + "\n", encoding="utf-8"
            )
            summary = [
                {
                    "dataset": "bamboogle",
                    "split_type": "OOD",
                    "em": 0.5,
                    "f1": 0.5,
                    "evidence_coverage": 0.5,
                    "grounded_em": 0.25,
                    "duplicate_call_rate": 0.0,
                    "format_compliance": 0.75,
                    "avg_turns": 3.0,
                    "avg_search_calls": 1.5,
                    "avg_browse_calls": 0.2,
                }
            ]
            md = ar.build_eval_comparison_md([("V2 merged_final", summary, td)])
            self.assertIn("Evaluation Provenance", md)
            self.assertIn("2×2 Bottleneck Breakdown", md)
            self.assertIn("**50.0%** (2)", md)
            self.assertIn("| 25.0% | 25.0% |", md)


if __name__ == "__main__":
    unittest.main()
