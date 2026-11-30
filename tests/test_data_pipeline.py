"""Unit tests for Day 2 data normalization, anti-leakage guard, corpus extraction, and verl schema."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from deepresearch_rl.data.pipeline import (
    deduplicate_and_prevent_leakage,
    extract_corpus_from_raw_records,
    normalize_bamboogle_record,
    normalize_hotpotqa_record,
    normalize_musique_record,
    normalize_twowiki_record,
    to_verl_record,
    validate_verl_record,
    write_verl_dataset,
)
from deepresearch_rl.verl_ext.reward_manager import compute_score


class TestDataPipeline(unittest.TestCase):
    def test_heterogeneous_normalizers_and_musique_unanswerable_filter(self) -> None:
        hp = normalize_hotpotqa_record(
            {"_id": "hp1", "question": "Where was X born?", "answer": "Utrecht", "type": "bridge"},
            split="train",
        )
        self.assertIsNotNone(hp)
        self.assertEqual(hp.dataset, "hotpotqa")
        self.assertEqual(hp.answers, ["Utrecht"])

        mq_unans = normalize_musique_record(
            {"id": "mq_bad", "question": "Impossible?", "answer": "", "answerable": False},
            split="train",
        )
        self.assertIsNone(mq_unans)

        mq_ok = normalize_musique_record(
            {
                "id": "mq1",
                "question": "Who founded Y?",
                "answer": "Lukas Weber",
                "answer_aliases": ["Lukas Weber", "L. Weber"],
                "answerable": True,
                "question_decomposition": [{"id": 1}, {"id": 2}],
            },
            split="train",
        )
        self.assertIsNotNone(mq_ok)
        self.assertEqual(mq_ok.answers, ["Lukas Weber", "L. Weber"])
        self.assertEqual(mq_ok.metadata["num_hops"], 2)

        tw = normalize_twowiki_record({"_id": "tw1", "question": "Who taught Z?", "answer": "Kodaly"})
        self.assertEqual(tw.dataset, "2wikimultihopqa")

        bm = normalize_bamboogle_record({"Question": "Capital of Mars?", "Answer": "None"})
        self.assertEqual(bm.dataset, "bamboogle")
        self.assertEqual(bm.answers, ["None"])

        # FlashRAG Bamboogle schema uses 'golden_answers'
        bm_flashrag = normalize_bamboogle_record(
            {"id": "test_0", "question": "Who founded X?", "golden_answers": ["Alice", "Alice Smith"]}
        )
        self.assertIsNotNone(bm_flashrag)
        self.assertEqual(bm_flashrag.answers, ["Alice", "Alice Smith"])

    def test_deduplication_and_cross_split_leakage_guard(self) -> None:
        eval_q = normalize_twowiki_record({"_id": "e1", "question": "Who founded Meridian?", "answer": "Weber"})
        train_leak = normalize_hotpotqa_record(
            {"_id": "t_leak", "question": "who founded meridian?!", "answer": "Weber"}
        )
        train_ok = normalize_hotpotqa_record({"_id": "t1", "question": "Where is Utrecht?", "answer": "Netherlands"})
        train_dup = normalize_hotpotqa_record({"_id": "t1_dup", "question": "Where is Utrecht", "answer": "Netherlands"})

        clean_train, clean_eval, stats = deduplicate_and_prevent_leakage(
            [train_leak, train_ok, train_dup], [eval_q]
        )
        self.assertEqual(len(clean_train), 1)
        self.assertEqual(clean_train[0].sample_id, "t1")
        self.assertEqual(len(clean_eval), 1)
        self.assertEqual(stats["train_eval_leaks_dropped"], 1)
        self.assertEqual(stats["train_dups_dropped"], 1)

    def test_verl_record_contract_and_reward_manager_compatibility(self) -> None:
        sample = normalize_hotpotqa_record(
            {"_id": "hp_verl", "question": "What is the tallest tower in Utrecht?", "answer": "Dom Tower"}
        )
        rec = to_verl_record(sample)
        validate_verl_record(rec)

        # Confirm verl reward_manager accepts reward_model.ground_truth directly
        score = compute_score(
            rec["data_source"],
            "<think>checked</think><answer>Dom Tower</answer>",
            rec["reward_model"]["ground_truth"],
        )
        self.assertAlmostEqual(score, 1.1, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            info = write_verl_dataset([rec], Path(tmp) / "train_test", write_parquet=False)
            self.assertEqual(info["num_records"], 1)
            loaded = json.loads(Path(info["jsonl_path"]).read_text(encoding="utf-8").strip())
            validate_verl_record(loaded)

    def test_corpus_extractor_handles_hotpot_hf_and_musique_formats(self) -> None:
        raw_records = [
            # HotpotQA official list-of-pairs format
            {"context": [["Utrecht", ["Utrecht is in the Netherlands.", "Famous for Dom Tower."]]]},
            # HotpotQA HuggingFace columnar format (duplicate title/body should deduplicate)
            {"context": {"title": ["Utrecht"], "sentences": [["Utrecht is in the Netherlands.", "Famous for Dom Tower."]]}},
            # MuSiQue paragraphs format
            {"paragraphs": [{"title": "Meridian Optics", "paragraph_text": "Founded by Lukas Weber in 2008."}]},
        ]
        docs = extract_corpus_from_raw_records(raw_records)
        self.assertEqual(len(docs), 2)
        titles = {d["title"] for d in docs}
        self.assertEqual(titles, {"Utrecht", "Meridian Optics"})


if __name__ == "__main__":
    unittest.main()
