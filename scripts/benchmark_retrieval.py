#!/usr/bin/env python3
"""Concurrent load benchmark for the BM25 search + browse retrieval service.

Simulates multi-worker verl rollout concurrency, measuring QPS, P50/P95/P99 latency,
and process RSS memory against the < 8GB host RAM safety budget.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from deepresearch_rl.retrieval.client import HTTPRetrievalClient, LocalRetrievalClient
from deepresearch_rl.retrieval.index import BM25DocumentStore
from deepresearch_rl.retrieval.server import get_process_rss_mb

DEFAULT_QUERIES = [
    "Aurora Photonics Labs Helios chief architect",
    "Elena Vance Utrecht Lorentz Medal",
    "Solaris Deep-Sky Observatory Meridian Mirror laser",
    "Meridian Precision Optics Munich Jena",
    "Kestrel Orbital Launch Vehicle Andoya Spaceport",
    "Symphony No 9 Cobalt Istvan Kovacs",
    "verl GRPO DAPO GSPO OPD-RLVR",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark BM25 search + browse concurrency & latency.")
    parser.add_argument("--index", default="data/indexes/smoke.db", help="Local SQLite BM25 DB")
    parser.add_argument("--retrieval-url", default=None, help="Optional live HTTP server URL")
    parser.add_argument("--threads", type=int, default=8, help="Concurrent rollout worker threads")
    parser.add_argument("--requests", type=int, default=200, help="Total search+browse pairs")
    args = parser.parse_args()

    store: BM25DocumentStore | None = None
    if args.retrieval_url:
        client = HTTPRetrievalClient(base_url=args.retrieval_url)
    else:
        store = BM25DocumentStore(db_path=args.index, cache_mb=256, mmap_mb=0, read_only=True)
        client = LocalRetrievalClient(store)

    def _one_call(i: int) -> tuple[float, float]:
        q = DEFAULT_QUERIES[i % len(DEFAULT_QUERIES)]
        t0 = time.perf_counter()
        res = client.search(q, top_k=5)
        t_search = (time.perf_counter() - t0) * 1000.0

        hits = res.get("hits", [])
        t1 = time.perf_counter()
        if hits:
            client.browse(hits[0]["doc_id"], page=1, query=q)
        t_browse = (time.perf_counter() - t1) * 1000.0
        return t_search, t_browse

    wall0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        results = list(pool.map(_one_call, range(args.requests)))
    wall_s = time.perf_counter() - wall0

    search_ms = np.array([r[0] for r in results], dtype=np.float64)
    browse_ms = np.array([r[1] for r in results], dtype=np.float64)
    total_ops = args.requests * 2
    qps = total_ops / max(wall_s, 1e-6)
    rss_mb = get_process_rss_mb()

    print("=== BM25 Retrieval Concurrency Benchmark ===")
    print(f"Threads: {args.threads} | Requests: {args.requests} search + {args.requests} browse | Wall: {wall_s:.3f}s")
    print(f"Throughput: {qps:.1f} ops/s | Process Max RSS: {rss_mb:.1f} MB (Budget < 8192 MB)")
    print(
        f"Search latency (ms): P50={np.percentile(search_ms, 50):.2f} | "
        f"P95={np.percentile(search_ms, 95):.2f} | P99={np.percentile(search_ms, 99):.2f}"
    )
    print(
        f"Browse latency (ms): P50={np.percentile(browse_ms, 50):.2f} | "
        f"P95={np.percentile(browse_ms, 95):.2f} | P99={np.percentile(browse_ms, 99):.2f}"
    )
    if store is not None:
        store.close()


if __name__ == "__main__":
    main()
