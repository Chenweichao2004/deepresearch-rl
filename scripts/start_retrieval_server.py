#!/usr/bin/env python3
"""Launch the local lightweight BM25 search + browse HTTP retrieval service."""

from __future__ import annotations

import argparse

from deepresearch_rl.retrieval.index import BM25DocumentStore
from deepresearch_rl.retrieval.server import create_http_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Start BM25 search + browse retrieval server.")
    parser.add_argument("--index", required=True, help="Path to SQLite FTS5 BM25 DB")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8080, help="Bind port")
    parser.add_argument("--cache-mb", type=int, default=1024, help="SQLite RAM cache cap in MB")
    parser.add_argument("--backend", choices=["stdlib", "uvicorn"], default="stdlib")
    parser.add_argument("--workers", type=int, default=2, help="Uvicorn workers (uvicorn mode)")
    args = parser.parse_args()

    store = BM25DocumentStore(
        db_path=args.index,
        cache_mb=args.cache_mb,
        mmap_mb=0,
        read_only=True,
    )
    print(
        f"Loaded BM25 index {args.index} ({store.num_documents()} docs, cache_cap={args.cache_mb}MB)"
    )

    if args.backend == "uvicorn":
        import uvicorn

        from deepresearch_rl.retrieval.server import create_fastapi_app

        app = create_fastapi_app(store)
        uvicorn.run(app, host=args.host, port=args.port, workers=1)
        return

    server = create_http_server(store=store, host=args.host, port=args.port)
    print(f"Serving BM25 search + browse at http://{args.host}:{args.port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down retrieval server.")
    finally:
        server.server_close()
        store.close()


if __name__ == "__main__":
    main()
