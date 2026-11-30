"""Unit and end-to-end smoke tests for Protocol, QA Rewards, verl Reward Hook, and Eval Harness."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from deepresearch_rl.eval.agent import DeepResearchAgent, MockSearchBrowseBackend
from deepresearch_rl.eval.datasets import load_qa_dataset
from deepresearch_rl.eval.harness import EvalHarness
from deepresearch_rl.protocol import parse_model_turn
from deepresearch_rl.retrieval.client import LocalRetrievalClient
from deepresearch_rl.retrieval.index import BM25DocumentStore
from deepresearch_rl.rewards.qa_reward import (
    compute_gca_reward,
    compute_qa_reward,
    exact_match_score,
    f1_score,
)
from deepresearch_rl.verl_ext.reward_manager import compute_score
from deepresearch_rl.verl_ext.tool_env import DeepResearchToolEnv

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_DIR = REPO_ROOT / "data" / "smoke"


class TestEvalHarnessAndRewards(unittest.TestCase):
    def test_protocol_parser_variants(self) -> None:
        t1 = '<think>need search</think><tool_call>{"name": "search", "arguments": {"query": "Utrecht"}}</tool_call>'
        p1 = parse_model_turn(t1)
        self.assertTrue(p1.format_valid)
        self.assertEqual(p1.tool_call.name, "search")
        self.assertEqual(p1.tool_call.arguments["query"], "Utrecht")

        t2 = "<think>read page 2</think><browse>wiki_utrecht | page=2 | query=Dom Tower</browse>"
        p2 = parse_model_turn(t2)
        self.assertTrue(p2.format_valid)
        self.assertEqual(p2.tool_call.name, "browse")
        self.assertEqual(p2.tool_call.arguments["doc_id"], "wiki_utrecht")
        self.assertEqual(p2.tool_call.arguments["page"], 2)

        t3 = "<think>bad json</think><tool_call>{invalid</tool_call>"
        p3 = parse_model_turn(t3)
        self.assertFalse(p3.format_valid)
        self.assertIsNotNone(p3.error)

        t4 = "<think>done</think><answer>Utrecht</answer>"
        p4 = parse_model_turn(t4)
        self.assertTrue(p4.format_valid)
        self.assertEqual(p4.answer, "Utrecht")

    def test_qa_reward_and_verl_compute_score(self) -> None:
        self.assertEqual(exact_match_score("The Utrecht!", ["Utrecht"]), 1.0)
        self.assertAlmostEqual(f1_score("Dom Tower of Utrecht", ["Dom Tower"]), 2 * 2 / (4 + 2), places=6)

        traj = "<think>found it</think><answer>Lukas Weber</answer>"
        rb = compute_qa_reward(traj, ["Lukas Weber"], em_weight=0.5, f1_weight=0.5, format_bonus=0.1)
        self.assertAlmostEqual(rb.total_reward, 1.1, places=6)
        self.assertEqual(rb.em, 1.0)
        self.assertTrue(rb.format_valid)

        verl_score = compute_score("musique", traj, {"answers": ["Lukas Weber"]})
        self.assertAlmostEqual(verl_score, 1.1, places=6)

        # GCA hierarchical reward: grounded answer beats ungrounded guess and penalizes duplicate calls
        grounded_traj = (
            '<think>search</think><tool_call>{"name": "search", "arguments": {"query": "Meridian Optics"}}</tool_call>'
            '<tool_response>Meridian Precision Optics founded by Lukas Weber.</tool_response>'
            '<think>done</think><answer>Lukas Weber</answer>'
        )
        ungrounded_traj = "<think>guessing</think><answer>Lukas Weber</answer>"
        dup_traj = (
            '<think>s1</think><search>Meridian Optics</search>'
            '<tool_response>Meridian Precision Optics founded by Lukas Weber.</tool_response>'
            '<think>s2 dup</think><search>meridian optics!</search>'
            '<tool_response>Meridian Precision Optics founded by Lukas Weber.</tool_response>'
            '<think>done</think><answer>Lukas Weber</answer>'
        )
        r_grounded = compute_gca_reward(grounded_traj, ["Lukas Weber"])
        r_ungrounded = compute_gca_reward(ungrounded_traj, ["Lukas Weber"])
        r_dup = compute_gca_reward(dup_traj, ["Lukas Weber"])

        self.assertEqual(r_grounded.grounded_em, 1.0)
        self.assertEqual(r_grounded.evidence_covered, 1.0)
        self.assertEqual(r_grounded.duplicate_tool_calls, 0)
        self.assertEqual(r_ungrounded.grounded_em, 0.0)
        self.assertGreater(r_grounded.total_reward, r_ungrounded.total_reward)
        self.assertEqual(r_dup.duplicate_tool_calls, 1)
        self.assertAlmostEqual(r_dup.duplicate_call_rate, 0.5, places=6)
        self.assertLess(r_dup.total_reward, r_grounded.total_reward)

        verl_gca = compute_score(
            "musique", grounded_traj, {"answers": ["Lukas Weber"]}, extra_info={"reward_mode": "gca"}
        )
        self.assertAlmostEqual(verl_gca, r_grounded.total_reward, places=6)

    def test_end_to_end_smoke_eval_across_4_benchmarks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            store = BM25DocumentStore(tmp / "smoke.db", cache_mb=16, mmap_mb=0)
            store.build_from_jsonl(SMOKE_DIR / "corpus.jsonl")
            client = LocalRetrievalClient(store)

            # Verify verl ToolEnv adapter as well
            tool_env = DeepResearchToolEnv(retrieval_client=client)
            step_res = tool_env.step('<search>Aurora Photonics Labs</search>')
            self.assertFalse(step_res.done)
            self.assertIn("<tool_response>", step_res.observation_text)
            self.assertIn("wiki_aurora_labs", step_res.observation_text)

            agent = DeepResearchAgent(
                backend=MockSearchBrowseBackend(),
                retrieval_client=client,
                max_turns=6,
            )
            harness = EvalHarness(agent=agent)
            suite = {
                "hotpotqa": ("ID", load_qa_dataset(SMOKE_DIR / "hotpotqa_smoke.jsonl", "hotpotqa")),
                "musique": ("ID", load_qa_dataset(SMOKE_DIR / "musique_smoke.jsonl", "musique")),
                "2wikimultihopqa": ("OOD", load_qa_dataset(SMOKE_DIR / "twowiki_smoke.jsonl", "2wikimultihopqa")),
                "bamboogle": ("OOD", load_qa_dataset(SMOKE_DIR / "bamboogle_smoke.jsonl", "bamboogle")),
            }
            out_dir = tmp / "eval_out"
            reports = harness.evaluate_suite(suite, output_dir=out_dir)
            store.close()

            self.assertEqual(len(reports), 4)
            for rep in reports:
                self.assertEqual(rep.num_samples, 2)
                self.assertEqual(rep.format_compliance, 1.0)
                self.assertGreaterEqual(rep.avg_search_calls, 1.0)
                self.assertGreaterEqual(rep.avg_browse_calls, 1.0)
                self.assertEqual(rep.em, 1.0, f"Dataset {rep.dataset} failed smoke EM")

            self.assertTrue((out_dir / "summary.md").exists())
            summary_data = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(summary_data), 4)


if __name__ == "__main__":
    unittest.main()
