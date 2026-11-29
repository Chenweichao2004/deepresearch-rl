"""Drop-in multi-turn search + browse tool environment adapter for verl AgentLoop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from deepresearch_rl.protocol import format_tool_response, parse_model_turn
from deepresearch_rl.retrieval.client import BaseRetrievalClient, HTTPRetrievalClient


@dataclass(frozen=True)
class ToolStepResult:
    observation_text: str
    done: bool
    tool_name: str | None = None
    final_answer: str | None = None
    format_valid: bool = True
    error: str | None = None


class DeepResearchToolEnv:
    """Executes one environment step per assistant turn in a verl multi-turn rollout."""

    def __init__(
        self,
        retrieval_client: BaseRetrievalClient | None = None,
        retrieval_url: str = "http://127.0.0.1:8080",
        default_top_k: int = 5,
        browse_chunk_chars: int = 1800,
    ) -> None:
        self.client = retrieval_client or HTTPRetrievalClient(base_url=retrieval_url)
        self.default_top_k = default_top_k
        self.browse_chunk_chars = browse_chunk_chars

    def step(self, assistant_turn_text: str) -> ToolStepResult:
        parsed = parse_model_turn(assistant_turn_text)
        if parsed.answer is not None:
            return ToolStepResult(
                observation_text="",
                done=True,
                final_answer=parsed.answer,
                format_valid=parsed.format_valid,
                error=parsed.error,
            )

        if parsed.tool_call is None:
            obs = format_tool_response(
                "system",
                {"error": parsed.error or "No valid tool call or <answer> detected."},
            )
            return ToolStepResult(
                observation_text=obs,
                done=False,
                format_valid=False,
                error=parsed.error,
            )

        tc = parsed.tool_call
        if tc.name == "search":
            payload: dict[str, Any] = self.client.search(
                query=str(tc.arguments.get("query", "")),
                top_k=int(tc.arguments.get("top_k", self.default_top_k)),
            )
        elif tc.name == "browse":
            payload = self.client.browse(
                doc_id=str(tc.arguments.get("doc_id", "")),
                page=int(tc.arguments.get("page", 1)),
                chunk_chars=int(tc.arguments.get("chunk_chars", self.browse_chunk_chars)),
                query=tc.arguments.get("query"),
            )
        else:
            payload = {"error": f"Unsupported tool: {tc.name}"}

        return ToolStepResult(
            observation_text=format_tool_response(tc.name, payload),
            done=False,
            tool_name=tc.name,
            format_valid=True,
        )
