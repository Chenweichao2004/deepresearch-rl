"""HTTP retrieval server (zero-dependency stdlib ThreadingHTTPServer + optional FastAPI app)."""

from __future__ import annotations

import json
import resource
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from deepresearch_rl.retrieval.index import BM25DocumentStore


def get_process_rss_mb() -> float:
    """Return current process max RSS in MB (macOS reports bytes, Linux reports KB)."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024 * 1024)
    return usage / 1024.0


class RetrievalServiceRouter:
    """Protocol-agnostic request router shared by stdlib HTTP, FastAPI, and tests."""

    def __init__(
        self,
        store: BM25DocumentStore,
        default_top_k: int = 5,
        snippet_chars: int = 320,
        browse_chunk_chars: int = 1800,
    ) -> None:
        self.store = store
        self.default_top_k = default_top_k
        self.snippet_chars = snippet_chars
        self.browse_chunk_chars = browse_chunk_chars

    def dispatch(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> tuple[int, dict[str, Any]]:
        method_up = method.upper()
        data = body or {}

        if method_up == "GET" and path == "/health":
            return (
                int(HTTPStatus.OK),
                {
                    "status": "ok",
                    "num_docs": self.store.num_documents(),
                    "rss_mb": round(get_process_rss_mb(), 2),
                },
            )

        if method_up == "POST" and path == "/search":
            query = str(data.get("query", ""))
            top_k = int(data.get("top_k", self.default_top_k))
            snippet_chars = int(data.get("snippet_chars", self.snippet_chars))
            hits = self.store.search(query=query, top_k=top_k, snippet_chars=snippet_chars)
            return int(HTTPStatus.OK), {"query": query, "hits": [h.to_dict() for h in hits]}

        if method_up == "POST" and path == "/batch_search":
            queries = data.get("queries", [])
            top_k = int(data.get("top_k", self.default_top_k))
            snippet_chars = int(data.get("snippet_chars", self.snippet_chars))
            results = []
            for q in queries:
                hits = self.store.search(query=str(q), top_k=top_k, snippet_chars=snippet_chars)
                results.append({"query": str(q), "hits": [h.to_dict() for h in hits]})
            return int(HTTPStatus.OK), {"results": results}

        if method_up == "POST" and path == "/browse":
            doc_id = str(data.get("doc_id", ""))
            page = int(data.get("page", 1))
            chunk_chars = int(data.get("chunk_chars", self.browse_chunk_chars))
            query = data.get("query")
            res = self.store.browse(
                doc_id=doc_id,
                page=page,
                chunk_chars=chunk_chars,
                query=str(query) if query else None,
            )
            status = int(HTTPStatus.NOT_FOUND) if res.error else int(HTTPStatus.OK)
            return status, res.to_dict()

        return int(HTTPStatus.NOT_FOUND), {"error": f"Unknown endpoint: {method_up} {path}"}


class _RetrievalRequestHandler(BaseHTTPRequestHandler):
    router: RetrievalServiceRouter

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Quiet default access log to keep test/training output clean
        return

    def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(body.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        status, payload = self.router.dispatch("GET", self.path)
        self._send_json(payload, status=status)

    def do_POST(self) -> None:  # noqa: N802
        try:
            data = self._read_json()
        except json.JSONDecodeError as exc:
            self._send_json({"error": f"Invalid JSON: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            return
        status, payload = self.router.dispatch("POST", self.path, data)
        self._send_json(payload, status=status)


def create_http_server(
    store: BM25DocumentStore,
    host: str = "127.0.0.1",
    port: int = 8080,
    default_top_k: int = 5,
    snippet_chars: int = 320,
    browse_chunk_chars: int = 1800,
) -> ThreadingHTTPServer:
    """Create a multi-threaded stdlib HTTP server backed by BM25DocumentStore."""
    router = RetrievalServiceRouter(
        store=store,
        default_top_k=default_top_k,
        snippet_chars=snippet_chars,
        browse_chunk_chars=browse_chunk_chars,
    )
    handler_cls = type(
        "BoundRetrievalRequestHandler",
        (_RetrievalRequestHandler,),
        {"router": router},
    )
    return ThreadingHTTPServer((host, port), handler_cls)


def create_fastapi_app(
    store: BM25DocumentStore,
    default_top_k: int = 5,
    snippet_chars: int = 320,
    browse_chunk_chars: int = 1800,
) -> Any:
    """Optional FastAPI app factory for high-concurrency uvicorn deployment on cloud nodes."""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    app = FastAPI(title="DeepResearch BM25 Retrieval Service")

    class SearchRequest(BaseModel):
        query: str
        top_k: int = default_top_k
        snippet_chars: int = snippet_chars

    class BatchSearchRequest(BaseModel):
        queries: list[str]
        top_k: int = default_top_k
        snippet_chars: int = snippet_chars

    class BrowseRequest(BaseModel):
        doc_id: str
        page: int = 1
        chunk_chars: int = browse_chunk_chars
        query: str | None = None

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "num_docs": store.num_documents(),
            "rss_mb": round(get_process_rss_mb(), 2),
        }

    @app.post("/search")
    def search(req: SearchRequest) -> dict[str, Any]:
        hits = store.search(query=req.query, top_k=req.top_k, snippet_chars=req.snippet_chars)
        return {"query": req.query, "hits": [h.to_dict() for h in hits]}

    @app.post("/batch_search")
    def batch_search(req: BatchSearchRequest) -> dict[str, Any]:
        return {
            "results": [
                {
                    "query": q,
                    "hits": [
                        h.to_dict()
                        for h in store.search(
                            query=q, top_k=req.top_k, snippet_chars=req.snippet_chars
                        )
                    ],
                }
                for q in req.queries
            ]
        }

    @app.post("/browse")
    def browse(req: BrowseRequest) -> dict[str, Any]:
        res = store.browse(
            doc_id=req.doc_id,
            page=req.page,
            chunk_chars=req.chunk_chars,
            query=req.query,
        )
        if res.error:
            raise HTTPException(status_code=404, detail=res.error)
        return res.to_dict()

    return app
