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


def iter_jsonl(
    path: Path,
    max_docs: int | None = None,
    id_prefix: str = "",
) -> Iterable[dict[str, str]]:
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if max_docs is not None and count >= max_docs:
                break
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            raw_id = str(row.get("doc_id") or row.get("id") or f"doc_{count}")
            doc_id = f"{id_prefix}{raw_id}" if id_prefix and not raw_id.startswith(id_prefix) else raw_id
            yield {
                "doc_id": doc_id,
                "title": str(row.get("title", "")),
                "content": str(row.get("content") or row.get("contents") or row.get("text") or ""),
                "url": str(row.get("url", "")),
            }
            count += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream-index Wikipedia TSV/JSONL into SQLite FTS5 BM25.")
    parser.add_argument("--input", required=True, help="Primary input .tsv or .jsonl corpus path")
    parser.add_argument("--format", choices=["dpr_tsv", "jsonl"], default="jsonl")
    parser.add_argument(
        "--extra-jsonl",
        action="append",
        default=[],
        help="Optional extra JSONL corpus file(s) streamed BEFORE --input (e.g., supporting_corpus.jsonl)",
    )
    parser.add_argument(
        "--primary-id-prefix",
        default="",
        help="Optional prefix for --input doc_ids (e.g., 'wiki18_') to guarantee zero collisions with --extra-jsonl",
    )
    parser.add_argument("--output", required=True, help="Output SQLite DB path")
    parser.add_argument("--max-docs", type=int, default=None, help="Optional cap on --input docs for fast builds")
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--cache-mb", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.output)
    if args.overwrite and out_path.exists():
        out_path.unlink()

    in_path = Path(args.input)

    def _combined_stream() -> Iterable[dict[str, str]]:
        for extra in args.extra_jsonl:
            yield from iter_jsonl(Path(extra), max_docs=None)
        if args.format == "dpr_tsv":
            for doc in iter_dpr_tsv(in_path, args.max_docs):
                if args.primary_id_prefix and not doc["doc_id"].startswith(args.primary_id_prefix):
                    doc["doc_id"] = f"{args.primary_id_prefix}{doc['doc_id']}"
                yield doc
        else:
            yield from iter_jsonl(in_path, args.max_docs, id_prefix=args.primary_id_prefix)

    t0 = time.perf_counter()
    store = BM25DocumentStore(db_path=out_path, cache_mb=args.cache_mb, mmap_mb=0)
    indexed = store.add_documents(_combined_stream(), batch_size=args.batch_size, log_every=50000)
    store.close()
    dt = time.perf_counter() - t0
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Stream-indexed {indexed} docs -> {out_path} ({size_mb:.2f} MB) in {dt:.2f}s ({indexed / max(dt, 1e-6):.0f} docs/s)")


if __name__ == "__main__":
    main()
