"""SQuAD-style QA metrics and verifiable RLVR reward computation."""

from __future__ import annotations

import re
import string
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Sequence

from deepresearch_rl.protocol import extract_final_answer

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


@dataclass(frozen=True)
class RewardBreakdown:
    total_reward: float
    em: float
    f1: float
    cover_em: float
    format_valid: bool
    extracted_answer: str | None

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


def compute_qa_reward(
    solution_text: str,
    ground_truths: str | Sequence[str],
    em_weight: float = 0.5,
    f1_weight: float = 0.5,
    format_bonus: float = 0.1,
) -> RewardBreakdown:
    """Compute RLVR verifiable outcome reward + format bonus from a full trajectory."""
    extracted = extract_final_answer(solution_text)
    if extracted is None or not extracted.strip():
        return RewardBreakdown(
            total_reward=0.0,
            em=0.0,
            f1=0.0,
            cover_em=0.0,
            format_valid=False,
            extracted_answer=None,
        )

    em = exact_match_score(extracted, ground_truths)
    f1 = f1_score(extracted, ground_truths)
    cov = cover_em_score(extracted, ground_truths)

    accuracy_reward = em_weight * em + f1_weight * f1
    has_think = "<think>" in solution_text and "</think>" in solution_text
    fmt_bonus = format_bonus if has_think else 0.0
    # Cap total reward cleanly at 1.0 if desired, or keep additive bounded <= 1.0 + format_bonus
    total = accuracy_reward + fmt_bonus
    return RewardBreakdown(
        total_reward=float(total),
        em=float(em),
        f1=float(f1),
        cover_em=float(cov),
        format_valid=True,
        extracted_answer=extracted,
    )
