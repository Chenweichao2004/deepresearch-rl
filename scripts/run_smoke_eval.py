#!/usr/bin/env python3
"""One-command zero-cost local smoke evaluation across HotpotQA, MuSiQue, 2Wiki, Bamboogle."""

from __future__ import annotations

import argparse
from pathlib import Path

from deepresearch_rl.eval.agent import (
    DeepResearchAgent,
    MockSearchBrowseBackend,
    OpenAICompatibleBackend,
)
from deepresearch_rl.eval.datasets import load_qa_dataset
from deepresearch_rl.eval.harness import EvalHarness, format_reports_markdown
from deepresearch_rl.retrieval.client import HTTPRetrievalClient, LocalRetrievalClient
from deepresearch_rl.retrieval.index import BM25DocumentStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DeepResearch Eval Harness.")
    parser.add_argument("--index", default="data/indexes/smoke.db", help="Local SQLite BM25 DB")
    parser.add_argument("--retrieval-url", default=None, help="Optional remote retrieval HTTP URL")
    parser.add_argument("--data-dir", default="data/smoke", help="Directory containing smoke JSONL files")
    parser.add_argument("--output-dir", default="outputs/smoke_eval", help="Output report directory")
    parser.add_argument("--backend", choices=["mock", "openai"], default="mock")
    parser.add_argument("--llm-base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--max-turns", type=int, default=6)
    args = parser.parse_args()

    store: BM25DocumentStore | None = None
    if args.retrieval_url:
        client = HTTPRetrievalClient(base_url=args.retrieval_url)
    else:
        store = BM25DocumentStore(db_path=args.index, cache_mb=128, mmap_mb=0, read_only=True)
        client = LocalRetrievalClient(store)

    if args.backend == "mock":
        backend = MockSearchBrowseBackend()
    else:
        backend = OpenAICompatibleBackend(base_url=args.llm_base_url, model=args.model)

    agent = DeepResearchAgent(backend=backend, retrieval_client=client, max_turns=args.max_turns)
    harness = EvalHarness(agent=agent)

    data_dir = Path(args.data_dir)
    suite = {
        "hotpotqa": ("ID", load_qa_dataset(data_dir / "hotpotqa_smoke.jsonl", "hotpotqa")),
        "musique": ("ID", load_qa_dataset(data_dir / "musique_smoke.jsonl", "musique")),
        "2wikimultihopqa": ("OOD", load_qa_dataset(data_dir / "twowiki_smoke.jsonl", "2wikimultihopqa")),
        "bamboogle": ("OOD", load_qa_dataset(data_dir / "bamboogle_smoke.jsonl", "bamboogle")),
    }

    try:
        reports = harness.evaluate_suite(suite, output_dir=args.output_dir)
        print(format_reports_markdown(reports))
        print(f"Saved trajectories and summary to: {args.output_dir}")
    finally:
        if store is not None:
            store.close()


if __name__ == "__main__":
    main()
