"""verl custom_reward_function entry point for DeepResearch multi-hop QA RLVR & GCA."""

from __future__ import annotations

from typing import Any

from deepresearch_rl.rewards.qa_reward import compute_gca_reward, compute_qa_reward


def _resolve_targets(ground_truth: str | list[str] | dict[str, Any]) -> str | list[str]:
    if isinstance(ground_truth, dict):
        return (
            ground_truth.get("answers")
            or ground_truth.get("target")
            or ground_truth.get("answer", "")
        )
    return ground_truth


def compute_score_with_metrics(
    data_source: str,
    solution_str: str,
    ground_truth: str | list[str] | dict[str, Any],
    extra_info: dict[str, Any] | None = None,
) -> dict[str, float]:
    """veRL-compatible rich reward function returning `score` + full GCA v2 telemetry dict.

    Modern veRL NaiveRewardManager accepts a dict containing `"score"` and automatically logs
    all accompanying numeric keys (`em`, `f1`, `grounded_em`, `evid_cov`, `dup_call_rate`, etc.).
    """
    _ = data_source
    targets = _resolve_targets(ground_truth)
    cfg = extra_info or {}
    # Default to GCA v2 in rich veRL mode unless explicitly overridden to "qa"
    reward_mode = str(cfg.get("reward_mode", "gca"))
    if reward_mode == "gca":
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
    return {
        "score": float(breakdown.total_reward),
        "em": float(breakdown.em),
        "f1": float(breakdown.f1),
        "cover_em": float(breakdown.cover_em),
        "evidence_covered": float(breakdown.evidence_covered),
        "grounded_em": float(breakdown.grounded_em),
        "format_valid": 1.0 if breakdown.format_valid else 0.0,
        "total_tool_calls": float(breakdown.total_tool_calls),
        "duplicate_tool_calls": float(breakdown.duplicate_tool_calls),
        "duplicate_call_rate": float(breakdown.duplicate_call_rate),
    }


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str | list[str] | dict[str, Any],
    extra_info: dict[str, Any] | None = None,
) -> float:
    """Scalar signature compatible with classic verl custom_reward_function.path / .name.

    Supports both classic QA reward (default when `reward_mode` unset) and 2026 GCA v2
    hierarchical evidence/efficiency reward via `extra_info["reward_mode"] = "gca"`.
    """
    cfg = dict(extra_info or {})
    if "reward_mode" not in cfg:
        cfg["reward_mode"] = "qa"
    return compute_score_with_metrics(
        data_source=data_source,
        solution_str=solution_str,
        ground_truth=ground_truth,
        extra_info=cfg,
    )["score"]
