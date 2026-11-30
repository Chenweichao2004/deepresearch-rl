"""In-process, HTTP, and Resilient (Cached + Retrying + Error-Classified) retrieval clients."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Callable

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
            if exc.code >= 500:
                raise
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


def _classify_exception(exc: Exception) -> str:
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, urllib.error.HTTPError):
        return "http_5xx" if exc.code >= 500 else "http_4xx"
    if isinstance(exc, (urllib.error.URLError, ConnectionError)):
        return "connection"
    if isinstance(exc, json.JSONDecodeError):
        return "parse"
    return "unknown"


class ResilientRetrievalClient(BaseRetrievalClient):
    """Production tool-infra wrapper: LRU cache + optional SQLite persistent cache + retries + error telemetry."""

    def __init__(
        self,
        inner: BaseRetrievalClient,
        max_cache_size: int = 4096,
        disk_cache_path: str | Path | None = None,
        max_retries: int = 3,
        backoff_s: float = 0.05,
    ) -> None:
        self.inner = inner
        self.max_cache_size = max(1, int(max_cache_size))
        self.max_retries = max(1, int(max_retries))
        self.backoff_s = float(backoff_s)

        self._lock = threading.Lock()
        self._lru: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._disk_conn: sqlite3.Connection | None = None
        if disk_cache_path is not None:
            p = Path(disk_cache_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._disk_conn = sqlite3.connect(str(p), check_same_thread=False)
            self._disk_conn.execute(
                "CREATE TABLE IF NOT EXISTS tool_cache (cache_key TEXT PRIMARY KEY, value_json TEXT NOT NULL)"
            )
            self._disk_conn.commit()

        self.cache_hits = 0
        self.cache_misses = 0
        self.total_retries = 0
        self.errors_by_category: Counter[str] = Counter()

    def close(self) -> None:
        if self._disk_conn is not None:
            self._disk_conn.close()
            self._disk_conn = None

    def _make_key(self, op: str, params: dict[str, Any]) -> str:
        raw = json.dumps({"op": op, "params": params}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            if key in self._lru:
                self._lru.move_to_end(key)
                self.cache_hits += 1
                return self._lru[key]
            if self._disk_conn is not None:
                row = self._disk_conn.execute(
                    "SELECT value_json FROM tool_cache WHERE cache_key = ?", (key,)
                ).fetchone()
                if row is not None:
                    val = json.loads(row[0])
                    self._lru[key] = val
                    if len(self._lru) > self.max_cache_size:
                        self._lru.popitem(last=False)
                    self.cache_hits += 1
                    return val
            self.cache_misses += 1
            return None

    def _cache_put(self, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._lru[key] = value
            self._lru.move_to_end(key)
            if len(self._lru) > self.max_cache_size:
                self._lru.popitem(last=False)
            if self._disk_conn is not None:
                self._disk_conn.execute(
                    "INSERT OR REPLACE INTO tool_cache(cache_key, value_json) VALUES (?, ?)",
                    (key, json.dumps(value, ensure_ascii=False)),
                )
                self._disk_conn.commit()

    def _execute_with_retry(
        self,
        key: str,
        fn: Callable[[], dict[str, Any]],
        fallback_payload: dict[str, Any],
    ) -> dict[str, Any]:
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        last_err = ""
        for attempt in range(self.max_retries):
            try:
                res = fn()
                if not res.get("error"):
                    self._cache_put(key, res)
                return res
            except Exception as exc:  # noqa: BLE001
                cat = _classify_exception(exc)
                with self._lock:
                    self.errors_by_category[cat] += 1
                last_err = f"[{cat}] {exc}"
                if attempt + 1 < self.max_retries:
                    with self._lock:
                        self.total_retries += 1
                    if self.backoff_s > 0.0:
                        time.sleep(self.backoff_s * (2 ** attempt))

        out = dict(fallback_payload)
        out["error"] = f"tool_failed_after_{self.max_retries}_attempts: {last_err}"
        return out

    def search(self, query: str, top_k: int = 5, snippet_chars: int = 320) -> dict[str, Any]:
        key = self._make_key("search", {"q": query, "k": top_k, "s": snippet_chars})
        return self._execute_with_retry(
            key,
            lambda: self.inner.search(query=query, top_k=top_k, snippet_chars=snippet_chars),
            fallback_payload={"query": query, "hits": []},
        )

    def browse(
        self,
        doc_id: str,
        page: int = 1,
        chunk_chars: int = 1800,
        query: str | None = None,
    ) -> dict[str, Any]:
        key = self._make_key("browse", {"d": doc_id, "p": page, "c": chunk_chars, "q": query})
        return self._execute_with_retry(
            key,
            lambda: self.inner.browse(doc_id=doc_id, page=page, chunk_chars=chunk_chars, query=query),
            fallback_payload={"doc_id": doc_id, "title": "", "page": page, "total_pages": 0, "content": ""},
        )

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self.cache_hits + self.cache_misses
            return {
                "cache_hits": self.cache_hits,
                "cache_misses": self.cache_misses,
                "cache_hit_rate": float(self.cache_hits / total) if total > 0 else 0.0,
                "total_retries": self.total_retries,
                "errors_by_category": dict(self.errors_by_category),
            }
