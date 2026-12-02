"""verl custom_reward_function entry point for DeepResearch multi-hop QA RLVR & GCA."""

from __future__ import annotations

from typing import Any

from deepresearch_rl.rewards.qa_reward import compute_gca_reward, compute_qa_reward


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str | list[str] | dict[str, Any],
    extra_info: dict[str, Any] | None = None,
) -> float:
    """Signature compatible with verl custom_reward_function.path / .name.

    Supports both classic QA reward and 2026 GCA hierarchical evidence/efficiency reward
    via `extra_info["reward_mode"] = "gca"` (or explicit bonus/penalty keys).
    """
    _ = data_source
    if isinstance(ground_truth, dict):
        targets = (
            ground_truth.get("answers")
            or ground_truth.get("target")
            or ground_truth.get("answer", "")
        )
    else:
        targets = ground_truth

    cfg = extra_info or {}
    if cfg.get("reward_mode") == "gca":
        breakdown = compute_gca_reward(
            solution_text=solution_str,
            ground_truths=targets,
            em_weight=float(cfg.get("em_weight", 0.5)),
            f1_weight=float(cfg.get("f1_weight", 0.5)),
            format_bonus=float(cfg.get("format_bonus", 0.1)),
            evidence_bonus=float(cfg.get("evidence_bonus", 0.15)),
            duplicate_penalty=float(cfg.get("duplicate_penalty", 0.20)),
            under_search_penalty=float(cfg.get("under_search_penalty", 0.05)),
            missing_answer_penalty=float(cfg.get("missing_answer_penalty", 0.35)),
        )
    else:
        breakdown = compute_qa_reward(
            solution_text=solution_str,
            ground_truths=targets,
            em_weight=float(cfg.get("em_weight", 0.5)),
            f1_weight=float(cfg.get("f1_weight", 0.5)),
            format_bonus=float(cfg.get("format_bonus", 0.1)),
            evidence_bonus=float(cfg.get("evidence_bonus", 0.0)),
            duplicate_penalty=float(cfg.get("duplicate_penalty", 0.0)),
            under_search_penalty=float(cfg.get("under_search_penalty", 0.0)),
            missing_answer_penalty=float(cfg.get("missing_answer_penalty", 0.0)),
        )
    return breakdown.total_reward
