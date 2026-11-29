#!/usr/bin/env python3
"""Build a RAM-bounded SQLite FTS5 BM25 index from a JSONL corpus."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from deepresearch_rl.retrieval.index import BM25DocumentStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SQLite FTS5 BM25 index from JSONL corpus.")
    parser.add_argument("--corpus", required=True, help="Path to JSONL corpus file")
    parser.add_argument("--output", required=True, help="Output SQLite DB path")
    parser.add_argument("--batch-size", type=int, default=2000, help="Streaming insert batch size")
    parser.add_argument("--cache-mb", type=int, default=512, help="SQLite cache ceiling in MB")
    parser.add_argument("--overwrite", action="store_true", help="Remove existing DB before build")
    args = parser.parse_args()

    out_path = Path(args.output)
    if args.overwrite and out_path.exists():
        out_path.unlink()
        for suffix in ("-shm", "-wal"):
            sidecar = Path(f"{out_path}{suffix}")
            if sidecar.exists():
                sidecar.unlink()

    t0 = time.perf_counter()
    store = BM25DocumentStore(db_path=out_path, cache_mb=args.cache_mb, mmap_mb=0)
    count = store.build_from_jsonl(args.corpus, batch_size=args.batch_size)
    store.close()
    dt = time.perf_counter() - t0
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Indexed {count} documents -> {out_path} ({size_mb:.2f} MB) in {dt:.2f}s")


if __name__ == "__main__":
    main()
