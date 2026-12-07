"""Unit tests for native veRL BaseTool plugins, rich RewardManager, multi-turn data converter,
and holdout/paired statistical analysis."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

from deepresearch_rl.retrieval.client import LocalRetrievalClient
from deepresearch_rl.retrieval.index import BM25DocumentStore
from deepresearch_rl.verl_ext.reward_manager import compute_score, compute_score_with_metrics
from deepresearch_rl.verl_ext.verl_tools import DeepResearchBrowseTool, DeepResearchSearchTool

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_DIR = REPO_ROOT / "data" / "smoke"


def _load_script_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestVerlToolsAndHoldout(unittest.TestCase):
    def test_verl_search_and_browse_tools_async_lifecycle(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmpdir:
                store = BM25DocumentStore(Path(tmpdir) / "smoke.db", cache_mb=16, mmap_mb=0)
                store.build_from_jsonl(SMOKE_DIR / "corpus.jsonl")
                client = LocalRetrievalClient(store)

                search_tool = DeepResearchSearchTool(config={"_client": client, "default_top_k": 3})
                browse_tool = DeepResearchBrowseTool(config={"_client": client, "default_chunk_chars": 800})

                sid, _ = await search_tool.create()
                bid, _ = await browse_tool.create(instance_id=sid)
                self.assertEqual(sid, bid)

                resp1, rew1, info1 = await search_tool.execute(sid, {"query": "Aurora Photonics Labs", "top_k": 3})
                self.assertEqual(rew1, 0.0)
                self.assertFalse(info1["is_duplicate"])
                self.assertGreaterEqual(info1["num_hits"], 1)
                self.assertIn("wiki_aurora_labs", resp1.text)

                # Repeating the exact same query (case/punct normalized) triggers duplicate hint
                resp2, _, info2 = await search_tool.execute(sid, {"query": "aurora photonics labs!"})
                self.assertTrue(info2["is_duplicate"])
                self.assertIn("already ran this exact search query", resp2.text)

                # Browse the retrieved document
                bresp1, brew1, binfo1 = await browse_tool.execute(
                    bid, {"doc_id": "wiki_aurora_labs", "page": 1, "query": "founder"}
                )
                self.assertEqual(brew1, 0.0)
                self.assertFalse(binfo1["is_duplicate"])
                self.assertIn("wiki_aurora_labs", bresp1.text)
                self.assertNotIn("<tool_response>", bresp1.text)

                # Duplicate browse detection
                bresp2, _, binfo2 = await browse_tool.execute(
                    bid, {"doc_id": "wiki_aurora_labs", "page": 1, "query": "founder"}
                )
                self.assertTrue(binfo2["is_duplicate"])
                self.assertIn("already browsed", bresp2.text)

                self.assertEqual(await search_tool.calc_reward(sid), 0.0)
                await search_tool.release(sid)
                await browse_tool.release(bid)
                self.assertNotIn(sid, search_tool._sessions)
                self.assertNotIn(bid, browse_tool._sessions)
                store.close()

        asyncio.run(_run())

    def test_verl_reward_manager_rich_dict_and_scalar_parity(self) -> None:
        grounded_traj = (
            '<think>search</think><search>Meridian Optics</search>'
            '<tool_response>Meridian Precision Optics founded by Lukas Weber.</tool_response>'
            '<think>answer</think><answer>Lukas Weber</answer>'
        )
        metrics = compute_score_with_metrics("musique", grounded_traj, {"answers": ["Lukas Weber"]})
        self.assertAlmostEqual(metrics["score"], 1.25, places=6)
        self.assertEqual(metrics["em"], 1.0)
        self.assertEqual(metrics["grounded_em"], 1.0)
        self.assertEqual(metrics["format_valid"], 1.0)
        self.assertEqual(metrics["duplicate_call_rate"], 0.0)

        scalar = compute_score(
            "musique", grounded_traj, {"answers": ["Lukas Weber"]}, extra_info={"reward_mode": "gca"}
        )
        self.assertAlmostEqual(scalar, metrics["score"], places=6)

        # Missing answer returns negative score under GCA v2
        missing_metrics = compute_score_with_metrics("musique", "<think>no answer</think>", ["Lukas Weber"])
        self.assertAlmostEqual(missing_metrics["score"], -0.35, places=6)
        self.assertEqual(missing_metrics["format_valid"], 0.0)

    def test_prepare_verl_multiturn_data_enriches_tools_kwargs_and_minival(self) -> None:
        mod = _load_script_module("prep_verl_mt", "scripts/prepare_verl_multiturn_data.py")
        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            in_jsonl = td / "val.jsonl"
            sample_rows = [
                {
                    "data_source": "hotpotqa",
                    "prompt": [{"role": "user", "content": f"Q{i}?"}],
                    "reward_model": {"ground_truth": {"answers": [f"A{i}"]}},
                    "extra_info": {"id": f"hp_{i}", "dataset": "hotpotqa"},
                }
                for i in range(4)
            ]
            in_jsonl.write_text("\n".join(json.dumps(r) for r in sample_rows) + "\n", encoding="utf-8")

            res = mod.convert_jsonl_to_verl_multiturn(
                in_jsonl, td / "out", "val", mark_first_n_per_ds_as_minival=2, write_parquet=False
            )
            self.assertEqual(res["num_rows"], 4)
            self.assertEqual(res["minival_marked"], 2)

            out_rows = [
                json.loads(line)
                for line in (td / "out" / "val.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(out_rows[0]["agent_name"], "tool_agent")
            self.assertTrue(out_rows[0]["extra_info"]["need_tools_kwargs"])
            self.assertIn("search", out_rows[0]["extra_info"]["tools_kwargs"])
            self.assertIn("browse", out_rows[0]["extra_info"]["tools_kwargs"])
            # PyArrow Parquet cannot serialize empty structs; create_kwargs must have non-empty child fields.
            self.assertTrue(out_rows[0]["extra_info"]["tools_kwargs"]["search"]["create_kwargs"])
            self.assertTrue(out_rows[0]["extra_info"]["tools_kwargs"]["browse"]["create_kwargs"])
            self.assertEqual(
                out_rows[0]["extra_info"]["tools_kwargs"]["search"]["create_kwargs"]["sample_id"],
                "hp_0",
            )
            self.assertTrue(out_rows[0]["extra_info"]["is_minival"])
            self.assertTrue(out_rows[1]["extra_info"]["is_minival"])
            self.assertFalse(out_rows[2]["extra_info"]["is_minival"])
            self.assertFalse(out_rows[3]["extra_info"]["is_minival"])

    def test_eval_holdout_and_paired_significance_and_bad_cases(self) -> None:
        mod = _load_script_module("holdout_paired", "scripts/eval_holdout_and_paired.py")

        def _rec(sid: str, em: float, evid: float, fmt: bool = True, dups: int = 0) -> dict:
            return {
                "sample_id": sid,
                "question": f"Question {sid}",
                "ground_truths": ["gold"],
                "full_transcript": f"<think>t</think><answer>{'gold' if em else 'wrong'}</answer>",
                "num_search_calls": 1,
                "num_browse_calls": 0,
                "reward": {
                    "em": em,
                    "f1": em,
                    "evidence_covered": evid,
                    "grounded_em": 1.0 if (em >= 1.0 and evid >= 1.0) else 0.0,
                    "format_valid": fmt,
                    "total_tool_calls": 1 + dups,
                    "duplicate_tool_calls": dups,
                    "extracted_answer": "gold" if em else ("wrong" if fmt else None),
                },
            }

        # 6 samples in hotpotqa: first 2 are MiniVal; last 4 are strict holdout
        # On holdout (hp_2..hp_5): base gets 0/4, cand gets 3/4 (+3 newly solved, 0 regressed)
        base_trajs = {
            "hotpotqa": {
                "hp_0": _rec("hp_0", 1.0, 1.0),
                "hp_1": _rec("hp_1", 0.0, 0.0),
                "hp_2": _rec("hp_2", 0.0, 0.0),
                "hp_3": _rec("hp_3", 0.0, 1.0),
                "hp_4": _rec("hp_4", 0.0, 0.0),
                "hp_5": _rec("hp_5", 0.0, 0.0),
            }
        }
        cand_trajs = {
            "hotpotqa": {
                "hp_0": _rec("hp_0", 1.0, 1.0),
                "hp_1": _rec("hp_1", 0.0, 1.0, fmt=True, dups=1),  # duplicate_loop
                "hp_2": _rec("hp_2", 1.0, 1.0),
                "hp_3": _rec("hp_3", 1.0, 1.0),
                "hp_4": _rec("hp_4", 1.0, 1.0),
                "hp_5": _rec("hp_5", 0.0, 1.0),  # retrieved_but_wrong
            }
        }
        report_md, bad_md, stats = mod.run_paired_analysis(
            base_trajs, cand_trajs, minival_ids={"hp_0", "hp_1"}, sample_errors=10
        )
        self.assertIn("Strict Holdout Set", report_md)
        holdout = stats["splits"]["Strict Holdout Set (Excluding MiniVal Selection Samples)"]["hotpotqa"]
        self.assertEqual(holdout["n"], 4)
        self.assertAlmostEqual(holdout["base"]["em"], 0.0)
        self.assertAlmostEqual(holdout["cand"]["em"], 0.75)
        self.assertEqual(holdout["newly_solved"], 3)
        self.assertEqual(holdout["regressed"], 0)
        self.assertIn("retrieved_but_wrong", bad_md)
        self.assertIn("duplicate_loop", bad_md)
        self.assertIn("Stratified Macro Bootstrap", report_md)
        macro_s = stats["splits"]["Strict Holdout Set (Excluding MiniVal Selection Samples)"]["macro"]
        self.assertAlmostEqual(
            macro_s["delta_macro_em"],
            macro_s["cand_macro_em"] - macro_s["base_macro_em"],
            places=6,
        )

        # Missing sample IDs MUST raise ValueError unless allow_partial=True
        incomplete_cand = {"hotpotqa": {k: v for k, v in cand_trajs["hotpotqa"].items() if k != "hp_5"}}
        with self.assertRaises(ValueError):
            mod.run_paired_analysis(base_trajs, incomplete_cand, minival_ids=set())
        # With allow_partial=True, intersection succeeds
        _, _, partial_stats = mod.run_paired_analysis(
            base_trajs, incomplete_cand, minival_ids=set(), allow_partial=True
        )
        self.assertEqual(partial_stats["splits"]["Full Eval Set (All Samples)"]["hotpotqa"]["n"], 5)


if __name__ == "__main__":
    unittest.main()
