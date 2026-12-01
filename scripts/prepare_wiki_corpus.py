#!/usr/bin/env python3
"""Stream-build SQLite FTS5 BM25 index from DPR/FlashRAG Wikipedia TSV or JSONL dumps.

Memory engineering:
  Processes arbitrarily large Wikipedia dumps (e.g., 21M psgs_w100.tsv) in streaming
  batches of `batch_size` rows so peak host RAM stays < 1.5GB even on a 64GB cloud node.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Iterable

from deepresearch_rl.retrieval.index import BM25DocumentStore

csv.field_size_limit(min(sys.maxsize, 10_000_000))


def iter_dpr_tsv(path: Path, max_docs: int | None = None) -> Iterable[dict[str, str]]:
    """Stream DPR wiki18 `id\\ttext\\ttitle` TSV format."""
    with path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        if header is None:
            return
        # Support both headered ('id', 'text', 'title') and headerless TSV
        count = 0
        if header[0].lower() != "id":
            yield {"doc_id": f"wiki_{header[0]}", "title": header[2] if len(header) > 2 else "", "content": header[1]}
            count += 1
        for row in reader:
            if max_docs is not None and count >= max_docs:
                break
            if len(row) < 2:
                continue
            doc_id = f"wiki_{row[0]}"
            text = row[1]
            title = row[2] if len(row) > 2 else ""
            yield {"doc_id": doc_id, "title": title, "content": text, "url": f"local://wiki/{doc_id}"}
            count += 1


def iter_jsonl(path: Path, max_docs: int | None = None) -> Iterable[dict[str, str]]:
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if max_docs is not None and count >= max_docs:
                break
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            yield {
                "doc_id": str(row.get("doc_id") or row.get("id") or f"doc_{count}"),
                "title": str(row.get("title", "")),
                "content": str(row.get("content") or row.get("contents") or row.get("text") or ""),
                "url": str(row.get("url", "")),
            }
            count += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream-index Wikipedia TSV/JSONL into SQLite FTS5 BM25.")
    parser.add_argument("--input", required=True, help="Input .tsv or .jsonl corpus path")
    parser.add_argument("--format", choices=["dpr_tsv", "jsonl"], default="jsonl")
    parser.add_argument("--output", required=True, help="Output SQLite DB path")
    parser.add_argument("--max-docs", type=int, default=None, help="Optional cap for fast dev builds")
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--cache-mb", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.output)
    if args.overwrite and out_path.exists():
        out_path.unlink()

    in_path = Path(args.input)
    stream = iter_dpr_tsv(in_path, args.max_docs) if args.format == "dpr_tsv" else iter_jsonl(in_path, args.max_docs)

    t0 = time.perf_counter()
    store = BM25DocumentStore(db_path=out_path, cache_mb=args.cache_mb, mmap_mb=0)
    indexed = store.add_documents(stream, batch_size=args.batch_size, log_every=20000)
    store.close()
    dt = time.perf_counter() - t0
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Stream-indexed {indexed} docs -> {out_path} ({size_mb:.2f} MB) in {dt:.2f}s ({indexed / max(dt, 1e-6):.0f} docs/s)")


if __name__ == "__main__":
    main()
