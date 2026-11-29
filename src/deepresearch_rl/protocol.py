"""Multi-turn DeepResearch interaction protocol and parser.

Supports both Qwen3 native JSON tool calls:
    <tool_call>{"name": "search", "arguments": {"query": "..."}}</tool_call>
and concise XML tool calls:
    <search>query</search>
    <browse>doc_id | page=1 | query=optional focus</browse>

Environment observations are always wrapped in:
    <tool_response>...</tool_response>
and strictly masked out (obs_mask = 0) during RL / OPD gradient updates.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

TOOL_RESPONSE_OPEN = "<tool_response>"
TOOL_RESPONSE_CLOSE = "</tool_response>"
INFORMATION_OPEN = "<information>"
INFORMATION_CLOSE = "</information>"

SYSTEM_PROMPT = """You are a DeepResearch assistant. Answer complex multi-hop questions accurately by decomposing them and using the local search and browse tools.

Available tools:
1. search: Find relevant documents by keyword query. Returns compact snippets and doc_id values.
   Format: <tool_call>{"name": "search", "arguments": {"query": "<keywords>", "top_k": 5}}</tool_call>
2. browse: Read full paginated content (or a query-focused window) of a specific document by doc_id.
   Format: <tool_call>{"name": "browse", "arguments": {"doc_id": "<doc_id>", "page": 1, "query": "<optional focus>"}}</tool_call>

Instructions:
- Put your step-by-step reasoning inside <think>...</think>.
- Issue at most ONE tool call per turn, then wait for <tool_response>...</tool_response>.
- When you have enough verified evidence, output the final concise answer inside <answer>...</answer>.
"""

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_SEARCH_RE = re.compile(r"<search>(.*?)</search>", re.DOTALL)
_BROWSE_RE = re.compile(r"<browse>(.*?)</browse>", re.DOTALL)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw: str = ""


@dataclass(frozen=True)
class ParsedTurn:
    thought: str | None = None
    tool_call: ToolCall | None = None
    answer: str | None = None
    format_valid: bool = True
    error: str | None = None


def _parse_browse_shorthand(body: str) -> dict[str, Any]:
    """Parse '<browse>doc_id | page=2 | query=birthplace</browse>' shorthand."""
    parts = [p.strip() for p in body.strip().split("|") if p.strip()]
    if not parts:
        return {}
    args: dict[str, Any] = {"doc_id": parts[0]}
    for part in parts[1:]:
        if "=" in part:
            k, v = part.split("=", 1)
            k = k.strip().lower()
            v = v.strip()
            if k == "page":
                try:
                    args["page"] = max(1, int(v))
                except ValueError:
                    args["page"] = 1
            elif k in {"query", "focus"}:
                args["query"] = v
    return args


def parse_model_turn(text: str) -> ParsedTurn:
    """Parse a single assistant turn into thought, tool_call, and/or final answer."""
    think_match = _THINK_RE.search(text)
    thought = think_match.group(1).strip() if think_match else None

    answer_match = _ANSWER_RE.search(text)
    answer = answer_match.group(1).strip() if answer_match else None

    tool_call: ToolCall | None = None
    error: str | None = None

    tc_match = _TOOL_CALL_RE.search(text)
    if tc_match:
        raw_tc = tc_match.group(1).strip()
        try:
            payload = json.loads(raw_tc)
            if not isinstance(payload, dict) or "name" not in payload:
                error = "tool_call JSON must be an object with a 'name' field"
            else:
                name = str(payload["name"]).strip().lower()
                arguments = payload.get("arguments", {})
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                if not isinstance(arguments, dict):
                    error = "tool_call 'arguments' must be a JSON object"
                elif name not in {"search", "browse"}:
                    error = f"unsupported tool name: {name}"
                else:
                    tool_call = ToolCall(name=name, arguments=arguments, raw=raw_tc)
        except json.JSONDecodeError as exc:
            error = f"invalid JSON inside <tool_call>: {exc}"
    else:
        search_match = _SEARCH_RE.search(text)
        browse_match = _BROWSE_RE.search(text)
        if search_match:
            q = search_match.group(1).strip()
            if q:
                tool_call = ToolCall(name="search", arguments={"query": q}, raw=q)
            else:
                error = "empty <search> query"
        elif browse_match:
            raw_b = browse_match.group(1).strip()
            args = _parse_browse_shorthand(raw_b)
            if args.get("doc_id"):
                tool_call = ToolCall(name="browse", arguments=args, raw=raw_b)
            else:
                error = "empty <browse> doc_id"

    has_action = (tool_call is not None) or (answer is not None)
    format_valid = (error is None) and has_action
    if not has_action and error is None:
        error = "turn contains neither a valid tool call nor an <answer>"

    return ParsedTurn(
        thought=thought,
        tool_call=tool_call,
        answer=answer,
        format_valid=format_valid,
        error=error,
    )


def format_tool_response(tool_name: str, payload: dict[str, Any]) -> str:
    """Format tool execution result inside canonical <tool_response> tags."""
    if tool_name == "search":
        hits = payload.get("hits", [])
        if not hits:
            body = f"[search] No results found for query: {payload.get('query', '')}"
        else:
            lines = [f"[search] Query: {payload.get('query', '')} ({len(hits)} hits)"]
            for idx, hit in enumerate(hits, start=1):
                lines.append(
                    f"{idx}. [doc_id={hit['doc_id']}] {hit['title']} "
                    f"(score={hit['score']:.2f}, chars={hit.get('total_chars', 0)})\n"
                    f"   {hit['snippet']}"
                )
            body = "\n".join(lines)
    elif tool_name == "browse":
        if payload.get("error"):
            body = f"[browse] Error: {payload['error']}"
        else:
            header = (
                f"[browse] [doc_id={payload['doc_id']}] {payload['title']} "
                f"(page {payload['page']}/{payload['total_pages']})"
            )
            body = f"{header}\n{payload['content']}"
    else:
        body = json.dumps(payload, ensure_ascii=False)
    return f"{TOOL_RESPONSE_OPEN}\n{body}\n{TOOL_RESPONSE_CLOSE}"


def extract_final_answer(text: str) -> str | None:
    """Extract the last <answer>...</answer> span from a full trajectory."""
    matches = _ANSWER_RE.findall(text)
    if not matches:
        return None
    return matches[-1].strip()
