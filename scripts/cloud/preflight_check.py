#!/usr/bin/env python3
"""Pre-flight engineering sanity & anti-OOM checker before launching cloud 4xA800 RL runs.

Catches broken verl schemas, missing retrieval indexes, RAM ceiling violations, and
reward/tool integration issues in ~1 second before spending GPU hours.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from deepresearch_rl.data.pipeline import validate_verl_record
from deepresearch_rl.retrieval.client import HTTPRetrievalClient, LocalRetrievalClient
from deepresearch_rl.retrieval.index import BM25DocumentStore
from deepresearch_rl.retrieval.server import get_process_rss_mb
from deepresearch_rl.verl_ext.reward_manager import compute_score
from deepresearch_rl.verl_ext.tool_env import DeepResearchToolEnv


def _get_total_ram_gb() -> float | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return (pages * page_size) / (1024 ** 3)
    except (ValueError, OSError, AttributeError):
        return None
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-flight check for DeepResearch RL training.")
    parser.add_argument("--train-file", default="data/processed/train_hotpot_musique.jsonl")
    parser.add_argument("--val-file", default="data/processed/val_all_4benchmarks.jsonl")
    parser.add_argument("--index", default="data/indexes/smoke.db")
    parser.add_argument("--retrieval-url", default=None)
    parser.add_argument("--strict-cloud", action="store_true", help="Fail if torch/verl not installed")
    args = parser.parse_args()

    failures: list[str] = []
    warnings: list[str] = []

    print("=== DeepResearch RL Pre-Flight Engineering Check ===")

    # 1. Host RAM check
    ram_gb = _get_total_ram_gb()
    if ram_gb is not None:
        print(f"[OK] Host RAM detected: {ram_gb:.1f} GB")
        if ram_gb <= 70.0:
            warnings.append(
                "Host RAM <= 70GB: enforce `ray start --object-store-memory=8589934592`, "
                "`param_offload=False`, `optimizer_offload=False`, and BM25 RSS < 6GB."
            )

    # 2. Validate train/val verl schema
    for label, path_str in [("train", args.train_file), ("val", args.val_file)]:
        p = Path(path_str)
        if not p.exists():
            failures.append(f"Missing {label} file: {p}")
            continue
        checked = 0
        try:
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    validate_verl_record(json.loads(line))
                    checked += 1
                    if checked >= 50:
                        break
            print(f"[OK] {label} verl schema verified ({checked} sampled records from {p})")
        except Exception as exc:  # noqa: BLE001
            failures.append(f"Invalid {label} verl schema in {p}: {exc}")

    # 3. Verify reward_manager smoke call
    s_good = compute_score("hotpotqa", "<think>ok</think><answer>Utrecht</answer>", {"answers": ["Utrecht"]})
    s_bad = compute_score("hotpotqa", "no answer tag here", {"answers": ["Utrecht"]})
    if s_good > 1.0 and s_bad == 0.0:
        print(f"[OK] verl reward_manager.compute_score verified (good={s_good:.2f}, bad={s_bad:.2f})")
    else:
        failures.append(f"Unexpected reward_manager output: good={s_good}, bad={s_bad}")

    # 4. Verify Retrieval + ToolEnv round-trip
    store: BM25DocumentStore | None = None
    try:
        if args.retrieval_url:
            client = HTTPRetrievalClient(args.retrieval_url)
            health = client.health()
            rss_mb = float(health.get("rss_mb", 0.0))
            num_docs = int(health.get("num_docs", 0))
        else:
            idx_path = Path(args.index)
            if not idx_path.exists():
                raise FileNotFoundError(f"Index not found: {idx_path}")
            store = BM25DocumentStore(idx_path, cache_mb=128, mmap_mb=0, read_only=True)
            client = LocalRetrievalClient(store)
            rss_mb = get_process_rss_mb()
            num_docs = store.num_documents()

        env = DeepResearchToolEnv(retrieval_client=client)
        step = env.step("<search>Aurora Photonics Labs</search>")
        if "<tool_response>" not in step.observation_text:
            raise RuntimeError("ToolEnv did not wrap output in <tool_response>")
        if rss_mb > 8192.0:
            failures.append(f"Retrieval RSS {rss_mb:.1f} MB exceeds 8192 MB budget")
        print(f"[OK] Retrieval + ToolEnv verified ({num_docs} docs, RSS={rss_mb:.1f} MB)")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"Retrieval check failed: {exc}")
    finally:
        if store is not None:
            store.close()

    # 5. Optional cloud runtime packages (torch / verl / pyarrow)
    for pkg in ("torch", "verl", "pyarrow", "ray"):
        try:
            __import__(pkg)
            print(f"[OK] Package available: {pkg}")
        except ImportError:
            msg = f"Package not installed in current env: {pkg}"
            if args.strict_cloud:
                failures.append(msg)
            else:
                warnings.append(msg + " (normal on local Mac; required on cloud 4xA800)")

    for w in warnings:
        print(f"[WARN] {w}")

    if failures:
        for f_msg in failures:
            print(f"[FAIL] {f_msg}")
        sys.exit(1)

    print("ALL PRE-FLIGHT CHECKS PASSED.")


if __name__ == "__main__":
    main()
