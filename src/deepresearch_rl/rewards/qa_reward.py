"""SQuAD-style QA metrics & GCA (Grounded Credit Assignment) hierarchical reward.

Prevents two classic Agentic RL failure modes:
1. Under-search (guessing from parametric memory without retrieving evidence):
   Tracks `evidence_covered` (whether retrieved <tool_response> blocks actually
   contain the verified answer) and `grounded_em` (em == 1.0 AND evidence_covered == 1.0),
   awarding exploration/grounding bonus when evidence is retrieved.
2. Reward hacking / redundant loops (repeating identical search or browse calls):
   Tracks `duplicate_tool_calls` and `duplicate_call_rate` and applies a mild
   configurable `duplicate_penalty` per redundant tool call.
"""

from __future__ import annotations

import json
import re
import string
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Sequence

from deepresearch_rl.protocol import extract_final_answer

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)

_OBS_BLOCK_RE = re.compile(
    r"<(?:tool_response|information)>(.*?)</(?:tool_response|information)>",
    re.DOTALL,
)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_SEARCH_TAG_RE = re.compile(r"<search>(.*?)</search>", re.DOTALL)
_BROWSE_TAG_RE = re.compile(r"<browse>(.*?)</browse>", re.DOTALL)


@dataclass(frozen=True)
class TrajectoryBehavior:
    total_tool_calls: int
    unique_tool_calls: int
    duplicate_tool_calls: int
    duplicate_call_rate: float
    num_observations: int


@dataclass(frozen=True)
class RewardBreakdown:
    total_reward: float
    em: float
    f1: float
    cover_em: float
    format_valid: bool
    extracted_answer: str | None
    evidence_covered: float = 0.0
    grounded_em: float = 0.0
    total_tool_calls: int = 0
    duplicate_tool_calls: int = 0
    duplicate_call_rate: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_answer(text: str) -> str:
    """Lowercase, strip punctuation & English articles, and collapse whitespace."""
    s = text.lower().translate(_PUNCT_TABLE)
    s = _ARTICLES_RE.sub(" ", s)
    return _WHITESPACE_RE.sub(" ", s).strip()


def _as_answer_list(gold: str | Sequence[str]) -> list[str]:
    if isinstance(gold, str):
        return [gold]
    return [str(x) for x in gold if str(x).strip()]


def exact_match_score(prediction: str, ground_truths: str | Sequence[str]) -> float:
    norm_pred = normalize_answer(prediction)
    if not norm_pred:
        return 0.0
    for gt in _as_answer_list(ground_truths):
        if norm_pred == normalize_answer(gt):
            return 1.0
    return 0.0


def cover_em_score(prediction: str, ground_truths: str | Sequence[str]) -> float:
    """Return 1.0 if any normalized ground truth appears inside the normalized prediction."""
    norm_pred = normalize_answer(prediction)
    if not norm_pred:
        return 0.0
    for gt in _as_answer_list(ground_truths):
        norm_gt = normalize_answer(gt)
        if norm_gt and norm_gt in norm_pred:
            return 1.0
    return 0.0


def f1_score(prediction: str, ground_truths: str | Sequence[str]) -> float:
    pred_tokens = normalize_answer(prediction).split()
    if not pred_tokens:
        return 0.0

    best_f1 = 0.0
    pred_counter = Counter(pred_tokens)
    for gt in _as_answer_list(ground_truths):
        gt_tokens = normalize_answer(gt).split()
        if not gt_tokens:
            continue
        common = sum((pred_counter & Counter(gt_tokens)).values())
        if common == 0:
            continue
        precision = common / len(pred_tokens)
        recall = common / len(gt_tokens)
        f1 = 2.0 * precision * recall / (precision + recall)
        if f1 > best_f1:
            best_f1 = f1
    return best_f1


def compute_evidence_coverage(solution_text: str, ground_truths: str | Sequence[str]) -> float:
    """Check whether retrieved <tool_response>/<information> blocks contain verified evidence."""
    obs_blocks = _OBS_BLOCK_RE.findall(solution_text)
    if not obs_blocks:
        return 0.0
    joined_obs = normalize_answer(" ".join(obs_blocks))
    if not joined_obs:
        return 0.0
    for gt in _as_answer_list(ground_truths):
        norm_gt = normalize_answer(gt)
        if norm_gt and norm_gt in joined_obs:
            return 1.0
    return 0.0


def _canonical_tool_signature(name: str, args: dict) -> str:
    tool = name.strip().lower()
    if tool == "search":
        q = normalize_answer(str(args.get("query", "")))
        return f"search::{q}"
    if tool == "browse":
        doc_id = str(args.get("doc_id", "")).strip().lower()
        page = int(args.get("page", 1))
        q = normalize_answer(str(args.get("query", "")))
        return f"browse::{doc_id}::p{page}::{q}"
    return f"{tool}::{json.dumps(args, sort_keys=True)}"


def analyze_trajectory_behavior(solution_text: str) -> TrajectoryBehavior:
    """Extract tool-call counts and duplicate call rate across a full multi-turn trajectory."""
    signatures: list[str] = []

    for raw in _TOOL_CALL_RE.findall(solution_text):
        try:
            payload = json.loads(raw.strip())
            if isinstance(payload, dict) and "name" in payload:
                args = payload.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                if isinstance(args, dict):
                    signatures.append(_canonical_tool_signature(str(payload["name"]), args))
        except (json.JSONDecodeError, ValueError, TypeError):
            continue

    for raw_s in _SEARCH_TAG_RE.findall(solution_text):
        signatures.append(_canonical_tool_signature("search", {"query": raw_s}))

    for raw_b in _BROWSE_TAG_RE.findall(solution_text):
        parts = [p.strip() for p in raw_b.split("|") if p.strip()]
        if parts:
            args = {"doc_id": parts[0], "page": 1}
            for p in parts[1:]:
                if "=" in p:
                    k, v = p.split("=", 1)
                    k = k.strip().lower()
                    if k == "page":
                        try:
                            args["page"] = int(v.strip())
                        except ValueError:
                            pass
                    elif k in {"query", "focus"}:
                        args["query"] = v.strip()
            signatures.append(_canonical_tool_signature("browse", args))

    total = len(signatures)
    unique = len(set(signatures))
    dups = max(0, total - unique)
    dup_rate = float(dups / total) if total > 0 else 0.0
    num_obs = len(_OBS_BLOCK_RE.findall(solution_text))
    return TrajectoryBehavior(
        total_tool_calls=total,
        unique_tool_calls=unique,
        duplicate_tool_calls=dups,
        duplicate_call_rate=dup_rate,
        num_observations=num_obs,
    )


def compute_qa_reward(
    solution_text: str,
    ground_truths: str | Sequence[str],
    em_weight: float = 0.5,
    f1_weight: float = 0.5,
    format_bonus: float = 0.1,
    evidence_bonus: float = 0.0,
    duplicate_penalty: float = 0.0,
    under_search_penalty: float = 0.0,
    missing_answer_penalty: float = 0.0,
) -> RewardBreakdown:
    """Compute RLVR verifiable outcome reward + optional GCA v2 evidence & efficiency shaping."""
    behavior = analyze_trajectory_behavior(solution_text)
    evid = compute_evidence_coverage(solution_text, ground_truths)
    extracted = extract_final_answer(solution_text)

    if extracted is None or not extracted.strip():
        # GCA v2 anti-hacking: never reward missing/empty <answer>; penalize timeout & loops negatively
        if missing_answer_penalty > 0.0 or duplicate_penalty > 0.0:
            total_missing = max(
                -0.6,
                -missing_answer_penalty - (duplicate_penalty * behavior.duplicate_tool_calls),
            )
        else:
            total_missing = 0.0
        return RewardBreakdown(
            total_reward=float(total_missing),
            em=0.0,
            f1=0.0,
            cover_em=0.0,
            format_valid=False,
            extracted_answer=None,
            evidence_covered=evid,
            grounded_em=0.0,
            total_tool_calls=behavior.total_tool_calls,
            duplicate_tool_calls=behavior.duplicate_tool_calls,
            duplicate_call_rate=behavior.duplicate_call_rate,
        )

    em = exact_match_score(extracted, ground_truths)
    f1 = f1_score(extracted, ground_truths)
    cov = cover_em_score(extracted, ground_truths)
    grounded = 1.0 if (em >= 1.0 and evid >= 1.0) else 0.0

    accuracy_reward = em_weight * em + f1_weight * f1
    has_think = "<think>" in solution_text and "</think>" in solution_text
    fmt_bonus = format_bonus if has_think else 0.0

    # GCA hierarchical shaping:
    # - Full evidence bonus when grounded answer is correct; 0.5x exploration credit when evidence found
    evid_term = evidence_bonus * (1.0 if grounded >= 1.0 else (0.5 if evid >= 1.0 else 0.0))
    # - Mild penalty for guessing with zero tool usage (anti under-search)
    under_search_term = (
        under_search_penalty if (under_search_penalty > 0.0 and behavior.total_tool_calls == 0) else 0.0
    )
    # - Penalty for redundant duplicate tool calls (anti reward hacking, allowed to go negative!)
    dup_term = duplicate_penalty * behavior.duplicate_tool_calls

    raw_total = accuracy_reward + fmt_bonus + evid_term - under_search_term - dup_term
    floor = -0.5 if (duplicate_penalty > 0.0 or under_search_penalty > 0.0) else 0.0
    total = max(floor, raw_total)
    return RewardBreakdown(
        total_reward=float(total),
        em=float(em),
        f1=float(f1),
        cover_em=float(cov),
        format_valid=True,
        extracted_answer=extracted,
        evidence_covered=float(evid),
        grounded_em=float(grounded),
        total_tool_calls=behavior.total_tool_calls,
        duplicate_tool_calls=behavior.duplicate_tool_calls,
        duplicate_call_rate=behavior.duplicate_call_rate,
    )


def compute_gca_reward(
    solution_text: str,
    ground_truths: str | Sequence[str],
    em_weight: float = 0.5,
    f1_weight: float = 0.5,
    format_bonus: float = 0.1,
    evidence_bonus: float = 0.15,
    duplicate_penalty: float = 0.20,
    under_search_penalty: float = 0.05,
    missing_answer_penalty: float = 0.35,
) -> RewardBreakdown:
    """2026 Frontier GCA v2 (Grounded Credit Assignment) hierarchical reward preset.

    Hardened against V1 over-search / timeout hacking:
      - Missing/empty <answer> incurs -0.35 (plus -0.20 per duplicate call, floor -0.60)
      - Duplicate search/browse calls incur -0.20 each (unclamped below 0 so wrong-answer loops lose to clean attempts)
      - Grounded correct answers earn +0.15 evidence bonus (max 1.25)
    """
    return compute_qa_reward(
        solution_text=solution_text,
        ground_truths=ground_truths,
        em_weight=em_weight,
        f1_weight=f1_weight,
        format_bonus=format_bonus,
        evidence_bonus=evidence_bonus,
        duplicate_penalty=duplicate_penalty,
        under_search_penalty=under_search_penalty,
        missing_answer_penalty=missing_answer_penalty,
    )
