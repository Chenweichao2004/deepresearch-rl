"""In-process and HTTP clients for the DeepResearch search + browse retrieval service."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any

from deepresearch_rl.retrieval.index import BM25DocumentStore


class BaseRetrievalClient(ABC):
    @abstractmethod
    def search(self, query: str, top_k: int = 5, snippet_chars: int = 320) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def browse(
        self,
        doc_id: str,
        page: int = 1,
        chunk_chars: int = 1800,
        query: str | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError


class LocalRetrievalClient(BaseRetrievalClient):
    """Zero-overhead in-process client backed directly by BM25DocumentStore."""

    def __init__(self, store: BM25DocumentStore) -> None:
        self.store = store

    def search(self, query: str, top_k: int = 5, snippet_chars: int = 320) -> dict[str, Any]:
        hits = self.store.search(query=query, top_k=top_k, snippet_chars=snippet_chars)
        return {"query": query, "hits": [h.to_dict() for h in hits]}

    def browse(
        self,
        doc_id: str,
        page: int = 1,
        chunk_chars: int = 1800,
        query: str | None = None,
    ) -> dict[str, Any]:
        res = self.store.browse(doc_id=doc_id, page=page, chunk_chars=chunk_chars, query=query)
        return res.to_dict()


class HTTPRetrievalClient(BaseRetrievalClient):
    """Zero-dependency HTTP client using stdlib urllib for rollout workers and eval."""

    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                return json.loads(body)
            except json.JSONDecodeError:
                return {"error": f"HTTP {exc.code}: {body}"}

    def health(self) -> dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}/health", timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def search(self, query: str, top_k: int = 5, snippet_chars: int = 320) -> dict[str, Any]:
        return self._post(
            "/search",
            {"query": query, "top_k": top_k, "snippet_chars": snippet_chars},
        )

    def batch_search(
        self, queries: list[str], top_k: int = 5, snippet_chars: int = 320
    ) -> dict[str, Any]:
        return self._post(
            "/batch_search",
            {"queries": queries, "top_k": top_k, "snippet_chars": snippet_chars},
        )

    def browse(
        self,
        doc_id: str,
        page: int = 1,
        chunk_chars: int = 1800,
        query: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "doc_id": doc_id,
            "page": page,
            "chunk_chars": chunk_chars,
        }
        if query:
            payload["query"] = query
        return self._post("/browse", payload)
