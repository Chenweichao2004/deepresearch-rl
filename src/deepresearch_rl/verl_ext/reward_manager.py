"""verl custom_reward_function entry point for DeepResearch multi-hop QA RLVR."""

from __future__ import annotations

from typing import Any

from deepresearch_rl.rewards.qa_reward import compute_qa_reward


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str | list[str] | dict[str, Any],
    extra_info: dict[str, Any] | None = None,
) -> float:
    """Signature compatible with verl custom_reward_function.path / .name.

    Returns a scalar float reward combining EM, token-F1, and format compliance.
    """
    _ = data_source  # Reserved for dataset-specific weighting if needed
    if isinstance(ground_truth, dict):
        targets = ground_truth.get("answers") or ground_truth.get("target") or ground_truth.get("answer", "")
    else:
        targets = ground_truth

    cfg = extra_info or {}
    breakdown = compute_qa_reward(
        solution_text=solution_str,
        ground_truths=targets,
        em_weight=float(cfg.get("em_weight", 0.5)),
        f1_weight=float(cfg.get("f1_weight", 0.5)),
        format_bonus=float(cfg.get("format_bonus", 0.1)),
    )
    return breakdown.total_reward
