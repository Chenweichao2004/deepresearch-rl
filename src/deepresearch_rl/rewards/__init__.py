"""Verifiable QA rewards (EM / F1 / Cover-EM + format compliance)."""

from deepresearch_rl.rewards.qa_reward import (
    RewardBreakdown,
    compute_qa_reward,
    cover_em_score,
    exact_match_score,
    f1_score,
    normalize_answer,
)

__all__ = [
    "RewardBreakdown",
    "normalize_answer",
    "exact_match_score",
    "f1_score",
    "cover_em_score",
    "compute_qa_reward",
]
