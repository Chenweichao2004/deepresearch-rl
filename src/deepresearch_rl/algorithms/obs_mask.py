"""Multi-turn Observation Masking (Obs Mask) for Agentic RL.

Ensures that environment-injected tokens (e.g. <tool_response>...</tool_response>,
<information>...</information>), prompt tokens, and padding tokens are STRICTLY
masked out (obs_mask = 0) during policy gradient, KL penalty, GSPO ratio, OPD
distillation, and TIS weighting, while remaining visible to self-attention
(attention_mask = 1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

RoleType = Literal["prompt", "assistant", "observation", "pad"]

DEFAULT_OBS_TAG_PAIRS: tuple[tuple[str, str], ...] = (
    ("<tool_response>", "</tool_response>"),
    ("<information>", "</information>"),
)


@dataclass(frozen=True)
class TurnSegment:
    """One contiguous token segment in a multi-turn agent trajectory."""

    role: RoleType
    token_ids: Sequence[int]
    policy_version: int = 0
    logprobs: Sequence[float] | None = None


@dataclass(frozen=True)
class TrajectoryArrays:
    """Aligned 1D arrays representing a full multi-turn trajectory."""

    token_ids: np.ndarray          # int64 [T]
    obs_mask: np.ndarray           # float32 [T], 1.0 iff assistant action token
    attention_mask: np.ndarray     # int64 [T], 1 iff non-pad token
    rollout_logprobs: np.ndarray   # float32 [T], 0.0 on non-assistant tokens
    policy_versions: np.ndarray    # int64 [T], -1 on non-assistant tokens
    prompt_len: int
    truncated: bool


def assemble_multiturn_trajectory(
    segments: Sequence[TurnSegment],
    max_length: int | None = None,
    pad_token_id: int = 0,
    pad_to_max: bool = False,
) -> TrajectoryArrays:
    """Assemble multi-turn segments into aligned trajectory arrays with strict obs_mask.

    Only `role == "assistant"` tokens receive `obs_mask = 1.0`.
    `prompt`, `observation`, and `pad` tokens always receive `obs_mask = 0.0`.
    """
    token_ids: list[int] = []
    obs_mask: list[float] = []
    attention_mask: list[int] = []
    rollout_logprobs: list[float] = []
    policy_versions: list[int] = []
    prompt_len = 0
    seen_non_prompt = False

    for seg in segments:
        ids = list(seg.token_ids)
        n = len(ids)
        if n == 0:
            continue

        if seg.role == "prompt" and not seen_non_prompt:
            prompt_len += n
        else:
            seen_non_prompt = True

        token_ids.extend(ids)
        if seg.role == "assistant":
            obs_mask.extend([1.0] * n)
            attention_mask.extend([1] * n)
            policy_versions.extend([int(seg.policy_version)] * n)
            if seg.logprobs is not None:
                if len(seg.logprobs) != n:
                    raise ValueError(
                        f"assistant segment logprobs length {len(seg.logprobs)} != token count {n}"
                    )
                rollout_logprobs.extend(float(lp) for lp in seg.logprobs)
            else:
                rollout_logprobs.extend([0.0] * n)
        elif seg.role in {"prompt", "observation"}:
            obs_mask.extend([0.0] * n)
            attention_mask.extend([1] * n)
            rollout_logprobs.extend([0.0] * n)
            policy_versions.extend([-1] * n)
        elif seg.role == "pad":
            obs_mask.extend([0.0] * n)
            attention_mask.extend([0] * n)
            rollout_logprobs.extend([0.0] * n)
            policy_versions.extend([-1] * n)
        else:
            raise ValueError(f"Unsupported segment role: {seg.role}")

    truncated = False
    if max_length is not None and len(token_ids) > max_length:
        truncated = True
        token_ids = token_ids[:max_length]
        obs_mask = obs_mask[:max_length]
        attention_mask = attention_mask[:max_length]
        rollout_logprobs = rollout_logprobs[:max_length]
        policy_versions = policy_versions[:max_length]
        prompt_len = min(prompt_len, max_length)

    if pad_to_max and max_length is not None and len(token_ids) < max_length:
        pad_n = max_length - len(token_ids)
        token_ids.extend([pad_token_id] * pad_n)
        obs_mask.extend([0.0] * pad_n)
        attention_mask.extend([0] * pad_n)
        rollout_logprobs.extend([0.0] * pad_n)
        policy_versions.extend([-1] * pad_n)

    arrs = TrajectoryArrays(
        token_ids=np.asarray(token_ids, dtype=np.int64),
        obs_mask=np.asarray(obs_mask, dtype=np.float32),
        attention_mask=np.asarray(attention_mask, dtype=np.int64),
        rollout_logprobs=np.asarray(rollout_logprobs, dtype=np.float32),
        policy_versions=np.asarray(policy_versions, dtype=np.int64),
        prompt_len=prompt_len,
        truncated=truncated,
    )
    validate_obs_mask(arrs.obs_mask, arrs.attention_mask, prompt_len=arrs.prompt_len)
    return arrs


def build_obs_mask_from_spans(
    seq_len: int,
    prompt_len: int,
    obs_spans: Sequence[tuple[int, int]],
    pad_start: int | None = None,
) -> np.ndarray:
    """Build 1D float32 obs_mask from prompt_len and half-open [start, end) observation spans."""
    if seq_len < 0:
        raise ValueError("seq_len must be non-negative")
    mask = np.ones(seq_len, dtype=np.float32)

    p_end = max(0, min(prompt_len, seq_len))
    mask[:p_end] = 0.0

    for start, end in obs_spans:
        s = max(0, min(int(start), seq_len))
        e = max(0, min(int(end), seq_len))
        if e > s:
            mask[s:e] = 0.0

    if pad_start is not None:
        ps = max(0, min(int(pad_start), seq_len))
        mask[ps:] = 0.0

    return mask


def find_observation_char_spans(
    text: str,
    obs_tags: Sequence[tuple[str, str]] = DEFAULT_OBS_TAG_PAIRS,
) -> list[tuple[int, int]]:
    """Find all [start_char, end_char) spans enclosed by observation tags.

    If an opening tag is truncated before its closing tag, masks through len(text)
    so truncated environment observations never leak into policy gradients.
    """
    spans: list[tuple[int, int]] = []
    n = len(text)
    for open_tag, close_tag in obs_tags:
        cursor = 0
        while cursor < n:
            start = text.find(open_tag, cursor)
            if start == -1:
                break
            close_pos = text.find(close_tag, start + len(open_tag))
            if close_pos == -1:
                # Truncated observation block: mask through the end of text conservatively
                spans.append((start, n))
                break
            end = close_pos + len(close_tag)
            spans.append((start, end))
            cursor = end

    if not spans:
        return []

    spans.sort()
    merged: list[tuple[int, int]] = [spans[0]]
    for s, e in spans[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def build_obs_mask_from_tag_offsets(
    text: str,
    token_offsets: Sequence[tuple[int, int]],
    prompt_char_end: int = 0,
    obs_tags: Sequence[tuple[str, str]] = DEFAULT_OBS_TAG_PAIRS,
) -> np.ndarray:
    """Build obs_mask by intersecting tokenizer (char_start, char_end) offsets with obs tags.

    Any token overlapping either the prompt region [0, prompt_char_end) or any
    observation span (or having zero-width special/pad offset (0, 0) at end) gets mask = 0.0.
    """
    char_spans = find_observation_char_spans(text, obs_tags=obs_tags)
    mask = np.ones(len(token_offsets), dtype=np.float32)

    for idx, (tok_s, tok_e) in enumerate(token_offsets):
        if tok_e <= tok_s:
            # Padding or zero-width special token
            mask[idx] = 0.0
            continue
        if tok_s < prompt_char_end:
            mask[idx] = 0.0
            continue
        for obs_s, obs_e in char_spans:
            if tok_s < obs_e and tok_e > obs_s:
                mask[idx] = 0.0
                break
    return mask


def validate_obs_mask(
    obs_mask: np.ndarray,
    attention_mask: np.ndarray | None = None,
    prompt_len: int = 0,
    obs_spans: Sequence[tuple[int, int]] | None = None,
) -> None:
    """Assert strict Observation Mask invariants to prevent environment token gradient leakage."""
    mask = np.asarray(obs_mask, dtype=np.float32)
    if not np.all((mask == 0.0) | (mask == 1.0)):
        raise ValueError("obs_mask must contain strictly binary values in {0.0, 1.0}")

    if prompt_len > 0 and np.any(mask[..., :prompt_len] != 0.0):
        raise ValueError("obs_mask leakage detected inside prompt region")

    if attention_mask is not None:
        attn = np.asarray(attention_mask)
        if attn.shape != mask.shape:
            raise ValueError(f"Shape mismatch: obs_mask {mask.shape} vs attention_mask {attn.shape}")
        if np.any((attn == 0) & (mask != 0.0)):
            raise ValueError("obs_mask leakage detected on padding tokens (attention_mask == 0)")

    if obs_spans:
        for start, end in obs_spans:
            if np.any(mask[..., start:end] != 0.0):
                raise ValueError(f"obs_mask leakage detected inside observation span [{start}, {end})")
