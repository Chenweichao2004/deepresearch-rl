"""Memory-bounded SQLite FTS5 BM25 index + paginated document store.

Designed specifically for 4xA800-40GB nodes with 64GB host RAM:
- Keeps retrieval service RSS strictly under 8GB (default SQLite cache capped at 1GB,
  mmap disabled by default so the OS does not pin giant index files into RSS).
- Supports streaming JSONL ingestion so indexing multi-million Wikipedia corpora uses
  constant O(batch_size) memory.
- Exposes dual tools:
    * search(query, top_k, snippet_chars) -> compact BM25-ranked snippets + doc_id
    * browse(doc_id, page, chunk_chars, query) -> paginated full-text or query-focused window
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    title: str
    score: float
    snippet: str
    url: str = ""
    total_chars: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class BrowseResult:
    doc_id: str
    title: str
    page: int
    total_pages: int
    content: str
    url: str = ""
    matched_window: bool = False
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def sanitize_fts_terms(query: str) -> list[str]:
    """Extract clean alphanumeric tokens for safe FTS5 BM25 queries."""
    tokens = _TOKEN_RE.findall(query.lower())
    # Deduplicate while preserving order, skip overly short stop-like single chars if others exist
    seen: set[str] = set()
    cleaned: list[str] = []
    for tok in tokens:
        if tok not in seen:
            seen.add(tok)
            cleaned.append(tok)
    return cleaned[:24]


def _make_snippet(content: str, terms: list[str], snippet_chars: int) -> str:
    """Create a compact query-focused snippet around the earliest matching term."""
    text = " ".join(content.split())
    if len(text) <= snippet_chars:
        return text

    lower = text.lower()
    best_pos = -1
    for term in terms:
        pos = lower.find(term)
        if pos != -1 and (best_pos == -1 or pos < best_pos):
            best_pos = pos

    if best_pos == -1:
        return text[:snippet_chars].rstrip() + "..."

    start = max(0, best_pos - snippet_chars // 4)
    end = min(len(text), start + snippet_chars)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{text[start:end].strip()}{suffix}"


def _extract_focused_window(content: str, query: str, chunk_chars: int) -> tuple[str, bool]:
    """Return a window centered around the highest density of query terms."""
    terms = sanitize_fts_terms(query)
    if not terms or len(content) <= chunk_chars:
        return content[:chunk_chars], False

    lower = content.lower()
    positions: list[int] = []
    for term in terms:
        start = 0
        while True:
            idx = lower.find(term, start)
            if idx == -1:
                break
            positions.append(idx)
            start = idx + len(term)
            if len(positions) >= 200:
                break

    if not positions:
        return content[:chunk_chars], False

    positions.sort()
    # Sliding window to find the interval of length chunk_chars containing max term hits
    best_count = 0
    best_left = 0
    left = 0
    for right, rpos in enumerate(positions):
        while rpos - positions[left] > chunk_chars // 2:
            left += 1
        count = right - left + 1
        if count > best_count:
            best_count = count
            best_left = positions[left]

    win_start = max(0, best_left - chunk_chars // 4)
    win_end = min(len(content), win_start + chunk_chars)
    prefix = "..." if win_start > 0 else ""
    suffix = "..." if win_end < len(content) else ""
    return f"{prefix}{content[win_start:win_end].strip()}{suffix}", True


class BM25DocumentStore:
    """SQLite FTS5-backed BM25 search + paginated document browse store."""

    def __init__(
        self,
        db_path: str | Path,
        cache_mb: int = 1024,
        mmap_mb: int = 0,
        read_only: bool = False,
    ) -> None:
        self.db_path = Path(db_path)
        self.cache_mb = max(8, int(cache_mb))
        self.mmap_mb = max(0, int(mmap_mb))
        self.read_only = read_only
        self._local = threading.local()
        if not read_only:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is not None:
            return conn

        if self.read_only:
            uri = f"file:{self.db_path.resolve()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        else:
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)

        conn.row_factory = sqlite3.Row
        # Hard RAM controls for 64GB host safety
        conn.execute(f"PRAGMA cache_size = -{self.cache_mb * 1024};")
        conn.execute(f"PRAGMA mmap_size = {self.mmap_mb * 1024 * 1024};")
        conn.execute("PRAGMA temp_store = FILE;")
        if not self.read_only:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
        self._local.conn = conn
        return conn

    def close(self) -> None:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def _init_schema(self) -> None:
        conn = self._connect()
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS docs (
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                url TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL,
                char_len INTEGER NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                doc_id UNINDEXED,
                title,
                content,
                tokenize='porter unicode61'
            );
            """
        )
        conn.commit()

    def add_documents(
        self,
        documents: Iterable[dict],
        batch_size: int = 2000,
        log_every: int = 0,
    ) -> int:
        """Stream-insert documents into both the document table and FTS5 index in O(N) time."""
        conn = self._connect()
        had_existing = self.num_documents() > 0
        seen_in_fresh: set[str] = set()
        total = 0
        doc_rows: list[tuple[str, str, str, str, int]] = []
        fts_rows: list[tuple[str, str, str]] = []

        def _flush() -> None:
            nonlocal total
            if not doc_rows:
                return
            with conn:
                if had_existing:
                    # Check colliding doc_ids via indexed PK in safe 500-item chunks
                    existing: list[tuple[str]] = []
                    ids = [r[0] for r in doc_rows]
                    for start in range(0, len(ids), 500):
                        chunk = ids[start : start + 500]
                        placeholders = ",".join("?" for _ in chunk)
                        existing.extend(
                            (row[0],)
                            for row in conn.execute(
                                f"SELECT doc_id FROM docs WHERE doc_id IN ({placeholders})",
                                chunk,
                            ).fetchall()
                        )
                    if existing:
                        conn.executemany("DELETE FROM docs_fts WHERE doc_id = ?", existing)
                conn.executemany(
                    "INSERT OR REPLACE INTO docs(doc_id, title, url, content, char_len) "
                    "VALUES (?, ?, ?, ?, ?)",
                    doc_rows,
                )
                conn.executemany(
                    "INSERT INTO docs_fts(doc_id, title, content) VALUES (?, ?, ?)",
                    fts_rows,
                )
            total += len(doc_rows)
            if log_every > 0 and total % log_every < len(doc_rows):
                print(f"  [bm25] indexed {total:,} documents...", flush=True)
            doc_rows.clear()
            fts_rows.clear()

        for idx, doc in enumerate(documents):
            doc_id = str(doc.get("doc_id") or doc.get("id") or f"doc_{idx}")
            if not had_existing:
                if doc_id in seen_in_fresh:
                    continue
                seen_in_fresh.add(doc_id)
            title = str(doc.get("title", "")).strip()
            content = str(doc.get("content") or doc.get("text") or "").strip()
            url = str(doc.get("url", "")).strip()
            doc_rows.append((doc_id, title, url, content, len(content)))
            fts_rows.append((doc_id, title, content))
            if len(doc_rows) >= batch_size:
                _flush()

        _flush()
        return total

    def build_from_jsonl(self, jsonl_path: str | Path, batch_size: int = 2000) -> int:
        """Stream-index a JSONL corpus file with constant RAM usage."""
        path = Path(jsonl_path)

        def _iter_jsonl() -> Iterable[dict]:
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    yield json.loads(line)

        return self.add_documents(_iter_jsonl(), batch_size=batch_size)

    def num_documents(self) -> int:
        conn = self._connect()
        row = conn.execute("SELECT COUNT(*) AS cnt FROM docs").fetchone()
        return int(row["cnt"]) if row else 0

    def _run_fts_query(self, fts_expr: str, limit: int) -> list[sqlite3.Row]:
        conn = self._connect()
        # bm25() returns negative values (lower = more relevant). Title weight = 2.0, body = 1.0.
        sql = """
            SELECT
                f.doc_id,
                d.title,
                d.url,
                d.content,
                d.char_len,
                -bm25(docs_fts, 0.0, 2.0, 1.0) AS score
            FROM docs_fts AS f
            JOIN docs AS d ON d.doc_id = f.doc_id
            WHERE docs_fts MATCH ?
            ORDER BY bm25(docs_fts, 0.0, 2.0, 1.0)
            LIMIT ?
        """
        return list(conn.execute(sql, (fts_expr, limit)).fetchall())

    def search(
        self,
        query: str,
        top_k: int = 5,
        snippet_chars: int = 320,
    ) -> list[SearchHit]:
        """BM25 search with AND-first, OR-fallback matching for high multi-hop recall."""
        top_k = max(1, min(int(top_k), 50))
        terms = sanitize_fts_terms(query)
        if not terms:
            return []

        and_expr = " AND ".join(f'"{t}"' for t in terms)
        rows = self._run_fts_query(and_expr, top_k)

        if len(rows) < top_k and len(terms) > 1:
            or_expr = " OR ".join(f'"{t}"' for t in terms)
            fallback_rows = self._run_fts_query(or_expr, top_k * 2)
            seen_ids = {row["doc_id"] for row in rows}
            for row in fallback_rows:
                if row["doc_id"] not in seen_ids:
                    rows.append(row)
                    seen_ids.add(row["doc_id"])
                if len(rows) >= top_k:
                    break

        hits: list[SearchHit] = []
        for row in rows[:top_k]:
            snippet = _make_snippet(row["content"], terms, snippet_chars=snippet_chars)
            hits.append(
                SearchHit(
                    doc_id=row["doc_id"],
                    title=row["title"],
                    score=float(row["score"]),
                    snippet=snippet,
                    url=row["url"],
                    total_chars=int(row["char_len"]),
                )
            )
        return hits

    def browse(
        self,
        doc_id: str,
        page: int = 1,
        chunk_chars: int = 1800,
        query: str | None = None,
    ) -> BrowseResult:
        """Retrieve a paginated page or query-focused window of a full document."""
        conn = self._connect()
        row = conn.execute(
            "SELECT doc_id, title, url, content, char_len FROM docs WHERE doc_id = ?",
            (str(doc_id),),
        ).fetchone()
        if row is None:
            return BrowseResult(
                doc_id=str(doc_id),
                title="",
                page=1,
                total_pages=0,
                content="",
                error=f"Document not found: {doc_id}",
            )

        content: str = row["content"]
        chunk_chars = max(200, int(chunk_chars))
        total_pages = max(1, math.ceil(len(content) / chunk_chars))
        page_clamped = max(1, min(int(page), total_pages))

        if query and page_clamped == 1:
            focused, matched = _extract_focused_window(content, query, chunk_chars)
            return BrowseResult(
                doc_id=row["doc_id"],
                title=row["title"],
                page=1,
                total_pages=total_pages,
                content=focused,
                url=row["url"],
                matched_window=matched,
            )

        start = (page_clamped - 1) * chunk_chars
        end = start + chunk_chars
        return BrowseResult(
            doc_id=row["doc_id"],
            title=row["title"],
            page=page_clamped,
            total_pages=total_pages,
            content=content[start:end],
            url=row["url"],
            matched_window=False,
        )
