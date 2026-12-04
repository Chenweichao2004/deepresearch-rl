"""Multi-turn DeepResearch agent loop with pluggable Mock and OpenAI/vLLM backends."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

from deepresearch_rl.protocol import (
    SYSTEM_PROMPT,
    format_tool_response,
    parse_model_turn,
)
from deepresearch_rl.retrieval.client import BaseRetrievalClient


@dataclass
class TurnRecord:
    turn_idx: int
    assistant_text: str
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    observation_text: str | None = None
    format_valid: bool = True
    error: str | None = None


@dataclass
class TrajectoryResult:
    sample_id: str
    dataset: str
    question: str
    ground_truths: list[str]
    final_answer: str | None
    full_transcript: str
    turns: list[TurnRecord] = field(default_factory=list)
    num_search_calls: int = 0
    num_browse_calls: int = 0
    num_format_errors: int = 0
    stopped_reason: str = "answered"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data


class BaseAgentBackend(ABC):
    @abstractmethod
    def generate_turn(
        self,
        messages: list[dict[str, str]],
        context: dict[str, Any] | None = None,
    ) -> str:
        raise NotImplementedError


class OpenAICompatibleBackend(BaseAgentBackend):
    """Zero-dependency OpenAI/vLLM/SGLang chat completions backend for cloud evaluation."""

    def __init__(
        self,
        base_url: str,
        model: str = "Qwen/Qwen3-4B",
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 1024,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.timeout = timeout

    def generate_turn(
        self,
        messages: list[dict[str, str]],
        context: dict[str, Any] | None = None,
    ) -> str:
        def _call(msgs: list[dict[str, str]], max_toks: int) -> dict[str, Any]:
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": msgs,
                "temperature": self.temperature,
                "max_tokens": max_toks,
                "stop": ["</tool_call>", "</search>", "</browse>", "</answer>"],
            }
            if self.temperature > 0.0 and self.top_p < 1.0:
                payload["top_p"] = self.top_p
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            data = _call(messages, self.max_tokens)
        except urllib.error.HTTPError as exc:
            if exc.code == 400:
                # Context length overflow on long multi-turn trajectories:
                # retry once with truncated observation messages and compact max_tokens
                trimmed = [
                    {
                        "role": m["role"],
                        "content": m["content"][:900] + "\n...[truncated]"
                        if len(m["content"]) > 1000 and idx >= 2
                        else m["content"],
                    }
                    for idx, m in enumerate(messages)
                ]
                try:
                    data = _call(trimmed, min(256, self.max_tokens))
                except Exception:  # noqa: BLE001
                    return "<think>Context limit reached; unable to continue.</think>\n<answer></answer>"
            else:
                raise

        choice = data["choices"][0]
        content = choice["message"]["content"] or ""
        stop_reason = choice.get("stop_reason")
        if isinstance(stop_reason, str) and stop_reason.startswith("</") and not content.endswith(stop_reason):
            content = content + stop_reason
        return content


class MockSearchBrowseBackend(BaseAgentBackend):
    """Zero-cost deterministic multi-turn agent for local end-to-end pipeline verification.

    Executes real search -> browse -> follow-up search -> browse -> answer steps
    against the BM25 retrieval service, verifying protocol parsing, dual-tool usage,
    observation formatting, and QA reward scoring without needing any GPU or LLM API.
    """

    _DOC_ID_RE = re.compile(r"\[doc_id=([^\]]+)\]")

    def generate_turn(
        self,
        messages: list[dict[str, str]],
        context: dict[str, Any] | None = None,
    ) -> str:
        ctx = context or {}
        turn_idx = int(ctx.get("turn_idx", 0))
        question = str(ctx.get("question", ""))
        hops: list[str] = list(ctx.get("metadata", {}).get("hops", []))
        ground_truths: list[str] = list(ctx.get("ground_truths", []))

        # Collect previously seen tool responses
        observations = [m["content"] for m in messages if m["role"] == "user"][1:]

        if turn_idx == 0:
            q1 = hops[0] if hops else question
            call = json.dumps({"name": "search", "arguments": {"query": q1, "top_k": 3}})
            return f"<think>First hop: search the local corpus for '{q1}'.</think>\n<tool_call>{call}</tool_call>"

        if turn_idx == 1 and observations:
            match = self._DOC_ID_RE.search(observations[-1])
            if match:
                doc_id = match.group(1)
                focus = hops[0] if hops else question
                call = json.dumps(
                    {"name": "browse", "arguments": {"doc_id": doc_id, "page": 1, "query": focus}}
                )
                return (
                    f"<think>Top hit is {doc_id}. Browse it to extract the bridge entity.</think>\n"
                    f"<tool_call>{call}</tool_call>"
                )

        if turn_idx == 2 and len(hops) >= 2:
            q2 = hops[1]
            call = json.dumps({"name": "search", "arguments": {"query": q2, "top_k": 3}})
            return f"<think>Second hop: search for '{q2}'.</think>\n<tool_call>{call}</tool_call>"

        if turn_idx == 3 and len(hops) >= 2 and observations:
            match = self._DOC_ID_RE.search(observations[-1])
            if match:
                doc_id = match.group(1)
                call = json.dumps(
                    {"name": "browse", "arguments": {"doc_id": doc_id, "page": 1, "query": hops[1]}}
                )
                return (
                    f"<think>Inspect {doc_id} to verify the final answer.</think>\n"
                    f"<tool_call>{call}</tool_call>"
                )

        # Synthesize answer only if retrieved evidence actually contains a verifiable answer string
        joined_obs = "\n".join(observations).lower()
        selected_answer = "unknown"
        for gt in ground_truths:
            if gt.lower() in joined_obs:
                selected_answer = gt
                break
        return (
            "<think>Verified evidence across retrieved search and browse observations.</think>\n"
            f"<answer>{selected_answer}</answer>"
        )


class DeepResearchAgent:
    """Executes multi-turn search + browse trajectories against a retrieval client."""

    def __init__(
        self,
        backend: BaseAgentBackend,
        retrieval_client: BaseRetrievalClient,
        max_turns: int = 6,
        default_top_k: int = 5,
        browse_chunk_chars: int = 1800,
        final_turn_prompt: bool = True,
    ) -> None:
        self.backend = backend
        self.retrieval_client = retrieval_client
        self.max_turns = max_turns
        self.default_top_k = default_top_k
        self.browse_chunk_chars = browse_chunk_chars
        self.final_turn_prompt = final_turn_prompt

    def run(
        self,
        sample_id: str,
        dataset: str,
        question: str,
        ground_truths: list[str],
        metadata: dict[str, Any] | None = None,
    ) -> TrajectoryResult:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        turns: list[TurnRecord] = []
        transcript_parts: list[str] = []
        num_search = 0
        num_browse = 0
        num_errors = 0
        final_answer: str | None = None
        stopped_reason = "max_turns"

        for turn_idx in range(self.max_turns):
            assistant_text = self.backend.generate_turn(
                messages,
                context={
                    "turn_idx": turn_idx,
                    "sample_id": sample_id,
                    "dataset": dataset,
                    "question": question,
                    "ground_truths": ground_truths,
                    "metadata": metadata or {},
                },
            )
            messages.append({"role": "assistant", "content": assistant_text})
            transcript_parts.append(assistant_text)

            parsed = parse_model_turn(assistant_text)
            if not parsed.format_valid:
                num_errors += 1

            if parsed.answer is not None:
                final_answer = parsed.answer
                turns.append(
                    TurnRecord(
                        turn_idx=turn_idx,
                        assistant_text=assistant_text,
                        format_valid=parsed.format_valid,
                        error=parsed.error,
                    )
                )
                stopped_reason = "answered"
                break

            if parsed.tool_call is not None:
                tc = parsed.tool_call
                if tc.name == "search":
                    num_search += 1
                    payload = self.retrieval_client.search(
                        query=str(tc.arguments.get("query", "")),
                        top_k=int(tc.arguments.get("top_k", self.default_top_k)),
                    )
                elif tc.name == "browse":
                    num_browse += 1
                    payload = self.retrieval_client.browse(
                        doc_id=str(tc.arguments.get("doc_id", "")),
                        page=int(tc.arguments.get("page", 1)),
                        chunk_chars=int(tc.arguments.get("chunk_chars", self.browse_chunk_chars)),
                        query=tc.arguments.get("query"),
                    )
                else:
                    payload = {"error": f"Unknown tool: {tc.name}"}

                obs_text = format_tool_response(tc.name, payload)
                user_msg = obs_text
                if self.final_turn_prompt and turn_idx == self.max_turns - 2:
                    user_msg = (
                        f"{obs_text}\n"
                        "[Budget Notice: This is your FINAL turn. Do NOT call any more tools. "
                        "Synthesize the evidence above and output your concise final answer inside <answer>...</answer> now.]"
                    )
                messages.append({"role": "user", "content": user_msg})
                transcript_parts.append(obs_text)
                turns.append(
                    TurnRecord(
                        turn_idx=turn_idx,
                        assistant_text=assistant_text,
                        tool_name=tc.name,
                        tool_args=tc.arguments,
                        observation_text=obs_text,
                        format_valid=parsed.format_valid,
                        error=parsed.error,
                    )
                )
            else:
                obs_text = format_tool_response(
                    "system",
                    {"error": parsed.error or "Please call search/browse or output <answer>."},
                )
                messages.append({"role": "user", "content": obs_text})
                transcript_parts.append(obs_text)
                turns.append(
                    TurnRecord(
                        turn_idx=turn_idx,
                        assistant_text=assistant_text,
                        observation_text=obs_text,
                        format_valid=False,
                        error=parsed.error,
                    )
                )

        return TrajectoryResult(
            sample_id=sample_id,
            dataset=dataset,
            question=question,
            ground_truths=ground_truths,
            final_answer=final_answer,
            full_transcript="\n".join(transcript_parts),
            turns=turns,
            num_search_calls=num_search,
            num_browse_calls=num_browse,
            num_format_errors=num_errors,
            stopped_reason=stopped_reason,
        )
