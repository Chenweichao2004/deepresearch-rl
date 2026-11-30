"""Unit and live HTTP integration tests for the BM25 search + browse retrieval service."""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from deepresearch_rl.retrieval.client import (
    BaseRetrievalClient,
    HTTPRetrievalClient,
    LocalRetrievalClient,
    ResilientRetrievalClient,
)
from deepresearch_rl.retrieval.index import BM25DocumentStore
from deepresearch_rl.retrieval.server import RetrievalServiceRouter, create_http_server

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_CORPUS = REPO_ROOT / "data" / "smoke" / "corpus.jsonl"


class TestRetrievalService(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "smoke.db"
        self.store = BM25DocumentStore(self.db_path, cache_mb=16, mmap_mb=0)
        self.num_indexed = self.store.build_from_jsonl(SMOKE_CORPUS)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_bm25_search_and_or_fallback(self) -> None:
        self.assertEqual(self.num_indexed, 10)
        self.assertEqual(self.store.num_documents(), 10)

        hits = self.store.search("Aurora Photonics Labs Helios", top_k=3)
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0].doc_id, "wiki_aurora_labs")
        self.assertGreater(hits[0].score, 0.0)

        # Punctuation and non-existent extra terms should gracefully trigger OR fallback
        hits_fallback = self.store.search("Elena Vance ??? nonexistenttermxyz", top_k=3)
        self.assertGreaterEqual(len(hits_fallback), 1)
        self.assertEqual(hits_fallback[0].doc_id, "wiki_elena_vance")

    def test_browse_pagination_and_query_window(self) -> None:
        page1 = self.store.browse("wiki_aurora_labs", page=1, chunk_chars=250)
        self.assertIsNone(page1.error)
        self.assertEqual(page1.page, 1)
        self.assertGreaterEqual(page1.total_pages, 2)

        page2 = self.store.browse("wiki_aurora_labs", page=2, chunk_chars=250)
        self.assertEqual(page2.page, 2)
        self.assertNotEqual(page1.content, page2.content)

        # Query-focused window should capture Elena Vance even inside a small chunk
        focused = self.store.browse(
            "wiki_aurora_labs", page=1, chunk_chars=220, query="Elena Vance Helios"
        )
        self.assertTrue(focused.matched_window)
        self.assertIn("Elena Vance", focused.content)

        missing = self.store.browse("non_existent_doc")
        self.assertIsNotNone(missing.error)

    def test_http_router_endpoints_in_memory(self) -> None:
        router = RetrievalServiceRouter(self.store)
        status, health = router.dispatch("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["num_docs"], 10)

        status, s_res = router.dispatch(
            "POST", "/search", {"query": "Kestrel Orbital Launch Vehicle Andoya", "top_k": 2}
        )
        self.assertEqual(status, 200)
        self.assertEqual(s_res["hits"][0]["doc_id"], "wiki_bamboogle_kestrel")

        status, b_res = router.dispatch(
            "POST", "/browse", {"doc_id": "wiki_andoya_spaceport", "page": 1, "query": "Andenes"}
        )
        self.assertEqual(status, 200)
        self.assertIn("Andenes", b_res["content"])

        status, miss = router.dispatch("POST", "/browse", {"doc_id": "does_not_exist"})
        self.assertEqual(status, 404)
        self.assertIn("error", miss)

        status, unk = router.dispatch("GET", "/unknown")
        self.assertEqual(status, 404)
        self.assertIn("error", unk)

    def test_live_http_server_and_client(self) -> None:
        ro_store = BM25DocumentStore(self.db_path, cache_mb=16, mmap_mb=0, read_only=True)
        server = create_http_server(ro_store, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            client = HTTPRetrievalClient(base_url=f"http://127.0.0.1:{port}", timeout=5.0)
            health = client.health()
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["num_docs"], 10)
            self.assertGreater(health["rss_mb"], 0.0)

            s_res = client.search("Kestrel Orbital Launch Vehicle Andoya", top_k=2)
            self.assertEqual(s_res["hits"][0]["doc_id"], "wiki_bamboogle_kestrel")

            batch_res = client.batch_search(["Utrecht Dom Tower", "Istvan Kovacs"], top_k=1)
            self.assertEqual(len(batch_res["results"]), 2)
            self.assertEqual(batch_res["results"][0]["hits"][0]["doc_id"], "wiki_utrecht")
            self.assertEqual(batch_res["results"][1]["hits"][0]["doc_id"], "wiki_istvan_kovacs")

            b_res = client.browse("wiki_andoya_spaceport", page=1, query="Andenes")
            self.assertIn("Andenes", b_res["content"])

            missing_res = client.browse("does_not_exist")
            self.assertIn("error", missing_res)
        finally:
            server.shutdown()
            server.server_close()
            ro_store.close()

    def test_local_client_parity(self) -> None:
        local = LocalRetrievalClient(self.store)
        res = local.search("verl GRPO DAPO GSPO", top_k=1)
        self.assertEqual(res["hits"][0]["doc_id"], "wiki_verl_framework")

    def test_resilient_client_cache_retry_and_error_classification(self) -> None:
        class FlakyClient(BaseRetrievalClient):
            def __init__(self, inner: BaseRetrievalClient) -> None:
                self.inner = inner
                self.calls = 0

            def search(self, query: str, top_k: int = 5, snippet_chars: int = 320) -> dict:
                self.calls += 1
                if self.calls == 1:
                    raise TimeoutError("transient timeout")
                return self.inner.search(query, top_k=top_k, snippet_chars=snippet_chars)

            def browse(self, doc_id: str, page: int = 1, chunk_chars: int = 1800, query: str | None = None) -> dict:
                return self.inner.browse(doc_id, page=page, chunk_chars=chunk_chars, query=query)

        cache_db = Path(self._tmp.name) / "tool_cache.db"
        flaky = FlakyClient(LocalRetrievalClient(self.store))
        client = ResilientRetrievalClient(
            inner=flaky, max_cache_size=64, disk_cache_path=cache_db, max_retries=3, backoff_s=0.0
        )

        # First call hits transient TimeoutError, retries once, succeeds and populates cache
        r1 = client.search("Utrecht Dom Tower", top_k=2)
        self.assertEqual(r1["hits"][0]["doc_id"], "wiki_utrecht")
        # Second identical call hits in-memory LRU cache without touching flaky backend
        r2 = client.search("Utrecht Dom Tower", top_k=2)
        self.assertEqual(r2["hits"][0]["doc_id"], "wiki_utrecht")
        self.assertEqual(flaky.calls, 2)  # 1 fail + 1 success; 2nd search was cached

        stats = client.stats()
        self.assertEqual(stats["cache_hits"], 1)
        self.assertEqual(stats["total_retries"], 1)
        self.assertEqual(stats["errors_by_category"]["timeout"], 1)
        client.close()

        # Re-open a fresh ResilientRetrievalClient pointing at same persistent disk cache
        flaky2 = FlakyClient(LocalRetrievalClient(self.store))
        client2 = ResilientRetrievalClient(inner=flaky2, disk_cache_path=cache_db, backoff_s=0.0)
        r3 = client2.search("Utrecht Dom Tower", top_k=2)
        self.assertEqual(r3["hits"][0]["doc_id"], "wiki_utrecht")
        self.assertEqual(flaky2.calls, 0)  # Served directly from persistent disk cache!
        client2.close()


if __name__ == "__main__":
    unittest.main()
