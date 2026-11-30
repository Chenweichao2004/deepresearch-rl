"""Verifiable QA & GCA (Grounded Credit Assignment) hierarchical rewards."""

from deepresearch_rl.rewards.qa_reward import (
    RewardBreakdown,
    analyze_trajectory_behavior,
    compute_evidence_coverage,
    compute_gca_reward,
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
    "compute_evidence_coverage",
    "analyze_trajectory_behavior",
    "compute_qa_reward",
    "compute_gca_reward",
]
