"""Official veRL BaseTool async plugins for DeepResearch multi-turn search + browse.

Designed to plug directly into `volcengine/verl` multi-turn AgentLoop via
`configs/verl/deepresearch_tools.yaml`, while remaining importable and fully
unit-testable locally on macOS without GPU or `verl` installed.
"""

from __future__ import annotations

import asyncio
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any

from deepresearch_rl.protocol import format_tool_response
from deepresearch_rl.retrieval.client import (
    BaseRetrievalClient,
    HTTPRetrievalClient,
    ResilientRetrievalClient,
)
from deepresearch_rl.rewards.qa_reward import normalize_answer

# Import official veRL BaseTool / ToolResponse when running on cloud; fall back cleanly locally.
try:
    from verl.tools.base_tool import BaseTool as _VerlBaseTool
    from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse
except Exception:  # noqa: BLE001
    try:
        from verl.tools.base_tool import BaseTool as _VerlBaseTool, ToolResponse  # type: ignore[no-redef]
        from verl.tools.schemas import OpenAIFunctionToolSchema  # type: ignore[no-redef]
    except Exception:  # noqa: BLE001

        @dataclass
        class ToolResponse:  # type: ignore[no-redef]
            text: str = ""
            image: list[Any] | None = None
            video: list[Any] | None = None

        OpenAIFunctionToolSchema = dict  # type: ignore[misc,assignment]

        class _VerlBaseTool:  # type: ignore[no-redef]
            def __init__(self, config: dict[str, Any], tool_schema: Any) -> None:
                self.config = config
                self.tool_schema = tool_schema

            def get_openai_tool_schema(self) -> Any:
                return self.tool_schema


def _strip_outer_tool_response_tags(text: str) -> str:
    """Return clean inner tool text because Qwen3's Hermes chat template wraps `role=tool` in <tool_response>."""
    s = text.strip()
    if s.startswith("<tool_response>") and s.endswith("</tool_response>"):
        return s[len("<tool_response>") : -len("</tool_response>")].strip()
    return s


def _build_client_from_config(config: dict[str, Any]) -> BaseRetrievalClient:
    injected = config.get("_client")
    if injected is not None:
        return injected
    base_url = str(config.get("retrieval_service_url") or config.get("retrieval_url") or "http://127.0.0.1:8080")
    timeout = float(config.get("timeout", 15.0))
    max_cache = int(config.get("max_cache_size", 8192))
    max_retries = int(config.get("max_retries", 3))
    return ResilientRetrievalClient(
        inner=HTTPRetrievalClient(base_url=base_url, timeout=timeout),
        max_cache_size=max_cache,
        max_retries=max_retries,
        backoff_s=0.1,
    )


@dataclass
class _SessionState:
    calls: int = 0
    duplicates: int = 0
    seen_signatures: set[str] = field(default_factory=set)


class DeepResearchSearchTool(_VerlBaseTool):
    """Official veRL BaseTool implementation for local BM25 coarse retrieval (`search`)."""

    def __init__(self, config: dict[str, Any], tool_schema: Any = None) -> None:
        super().__init__(config, tool_schema)
        self.default_top_k = int(config.get("default_top_k", config.get("topk", 5)))
        self.client = _build_client_from_config(config)
        self._sessions: dict[str, _SessionState] = {}
        self._lock = threading.Lock()

    def get_openai_tool_schema(self) -> Any:
        return self.tool_schema

    async def create(self, instance_id: str | None = None, **kwargs: Any) -> tuple[str, ToolResponse]:
        _ = kwargs
        sid = instance_id or str(uuid.uuid4())
        with self._lock:
            self._sessions[sid] = _SessionState()
        return sid, ToolResponse()

    async def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        **kwargs: Any,
    ) -> tuple[ToolResponse, float, dict[str, Any]]:
        _ = kwargs
        query = str(parameters.get("query", "")).strip()
        try:
            top_k = max(1, min(10, int(parameters.get("top_k", self.default_top_k))))
        except (TypeError, ValueError):
            top_k = self.default_top_k

        if not query:
            msg = format_tool_response("search", {"error": "Empty search query."})
            return ToolResponse(text=msg), 0.0, {"tool": "search", "error": "empty_query", "is_duplicate": False}

        sig = f"search::{normalize_answer(query)}"
        with self._lock:
            state = self._sessions.setdefault(instance_id, _SessionState())
            is_dup = sig in state.seen_signatures
            state.seen_signatures.add(sig)
            state.calls += 1
            if is_dup:
                state.duplicates += 1

        payload = await asyncio.to_thread(self.client.search, query=query, top_k=top_k)
        obs_text = _strip_outer_tool_response_tags(format_tool_response("search", payload))
        if is_dup:
            obs_text = (
                f"{obs_text}\n"
                "[Note: You already ran this exact search query earlier. "
                "Try a different bridge entity/keyword, call `browse` on a relevant doc_id, or output <answer>.]"
            )
        num_hits = (
            len(payload.get("hits", payload.get("results", [])))
            if isinstance(payload, dict)
            else 0
        )
        info = {
            "tool": "search",
            "query": query,
            "num_hits": num_hits,
            "is_duplicate": is_dup,
        }
        return ToolResponse(text=obs_text), 0.0, info

    async def calc_reward(self, instance_id: str, **kwargs: Any) -> float:
        _ = (instance_id, kwargs)
        return 0.0

    async def release(self, instance_id: str, **kwargs: Any) -> None:
        _ = kwargs
        with self._lock:
            self._sessions.pop(instance_id, None)


class DeepResearchBrowseTool(_VerlBaseTool):
    """Official veRL BaseTool implementation for local BM25 paged/focused reading (`browse`)."""

    def __init__(self, config: dict[str, Any], tool_schema: Any = None) -> None:
        super().__init__(config, tool_schema)
        self.default_chunk_chars = int(config.get("default_chunk_chars", 1800))
        self.client = _build_client_from_config(config)
        self._sessions: dict[str, _SessionState] = {}
        self._lock = threading.Lock()

    def get_openai_tool_schema(self) -> Any:
        return self.tool_schema

    async def create(self, instance_id: str | None = None, **kwargs: Any) -> tuple[str, ToolResponse]:
        _ = kwargs
        sid = instance_id or str(uuid.uuid4())
        with self._lock:
            self._sessions[sid] = _SessionState()
        return sid, ToolResponse()

    async def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        **kwargs: Any,
    ) -> tuple[ToolResponse, float, dict[str, Any]]:
        _ = kwargs
        doc_id = str(parameters.get("doc_id", "")).strip()
        try:
            page = max(1, int(parameters.get("page", 1)))
        except (TypeError, ValueError):
            page = 1
        focus_query = parameters.get("query")
        focus_str = str(focus_query).strip() if focus_query is not None and str(focus_query).strip() else None

        if not doc_id:
            msg = format_tool_response("browse", {"error": "Missing required parameter `doc_id`."})
            return ToolResponse(text=msg), 0.0, {"tool": "browse", "error": "missing_doc_id", "is_duplicate": False}

        sig = f"browse::{doc_id.lower()}::p{page}::{normalize_answer(focus_str or '')}"
        with self._lock:
            state = self._sessions.setdefault(instance_id, _SessionState())
            is_dup = sig in state.seen_signatures
            state.seen_signatures.add(sig)
            state.calls += 1
            if is_dup:
                state.duplicates += 1

        payload = await asyncio.to_thread(
            self.client.browse,
            doc_id=doc_id,
            page=page,
            chunk_chars=self.default_chunk_chars,
            query=focus_str,
        )
        obs_text = _strip_outer_tool_response_tags(format_tool_response("browse", payload))
        if is_dup:
            obs_text = (
                f"{obs_text}\n"
                "[Note: You already browsed this exact document page. "
                "Inspect a different page/doc_id, run a new search, or synthesize your final <answer>.]"
            )
        info = {
            "tool": "browse",
            "doc_id": doc_id,
            "page": page,
            "is_duplicate": is_dup,
        }
        return ToolResponse(text=obs_text), 0.0, info

    async def calc_reward(self, instance_id: str, **kwargs: Any) -> float:
        _ = (instance_id, kwargs)
        return 0.0

    async def release(self, instance_id: str, **kwargs: Any) -> None:
        _ = kwargs
        with self._lock:
            self._sessions.pop(instance_id, None)
