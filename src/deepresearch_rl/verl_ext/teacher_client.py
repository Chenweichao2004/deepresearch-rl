"""OPDVR Teacher Logprob Client for frozen Qwen3-14B FP8 vLLM/SGLang service (GPU 1).

Uses single-pass prefill scoring (`max_tokens=0, echo=True, logprobs=1`) on student
rollout token IDs — zero autoregressive generation, negligible KV-cache footprint,
and strictly masks returned teacher logprobs by `obs_mask`.
"""

from __future__ import annotations

import json
import urllib.request
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

import numpy as np


class BaseTeacherClient(ABC):
    @abstractmethod
    def score_batch(
        self,
        token_id_sequences: Sequence[Sequence[int]],
        obs_mask: np.ndarray,
    ) -> np.ndarray:
        """Return aligned float32 teacher_logprobs [B, T], zeroed where obs_mask == 0."""
        raise NotImplementedError


class MockTeacherClient(BaseTeacherClient):
    """Deterministic zero-cost teacher client for local Mac unit & integration tests."""

    def __init__(self, base_logprob: float = -0.35, token_jitter: float = 0.05) -> None:
        self.base_logprob = float(base_logprob)
        self.token_jitter = float(token_jitter)

    def score_batch(
        self,
        token_id_sequences: Sequence[Sequence[int]],
        obs_mask: np.ndarray,
    ) -> np.ndarray:
        mask = np.asarray(obs_mask, dtype=np.float32)
        batch_size, seq_len = mask.shape
        out = np.zeros((batch_size, seq_len), dtype=np.float32)
        for i, seq in enumerate(token_id_sequences):
            limit = min(len(seq), seq_len)
            for t in range(limit):
                if mask[i, t] > 0.0:
                    # Deterministic pseudo-logprob purely from token id
                    jitter = ((int(seq[t]) % 11) - 5) * self.token_jitter
                    out[i, t] = min(-1e-4, self.base_logprob + jitter)
        return out


class OPDTeacherClient(BaseTeacherClient):
    """HTTP client calling vLLM/SGLang `/v1/completions` (echo=True, max_tokens=0, logprobs=1)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8100/v1",
        model: str = "Qwen/Qwen3-14B",
        api_key: str = "EMPTY",
        timeout: float = 30.0,
        max_workers: int = 8,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_workers = max(1, int(max_workers))

    def _score_one(self, token_ids: Sequence[int]) -> list[float]:
        payload = {
            "model": self.model,
            "prompt": list(token_ids),
            "max_tokens": 0,
            "echo": True,
            "logprobs": 1,
            "temperature": 0.0,
        }
        req = urllib.request.Request(
            f"{self.base_url}/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        lp_info = data["choices"][0].get("logprobs") or {}
        token_lps = lp_info.get("token_logprobs") or []
        return [0.0 if v is None else float(v) for v in token_lps]

    def score_batch(
        self,
        token_id_sequences: Sequence[Sequence[int]],
        obs_mask: np.ndarray,
    ) -> np.ndarray:
        mask = np.asarray(obs_mask, dtype=np.float32)
        batch_size, seq_len = mask.shape
        if len(token_id_sequences) != batch_size:
            raise ValueError(f"Expected {batch_size} sequences, got {len(token_id_sequences)}")

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            raw_results = list(pool.map(self._score_one, token_id_sequences))

        out = np.zeros((batch_size, seq_len), dtype=np.float32)
        for i, lps in enumerate(raw_results):
            limit = min(len(lps), seq_len)
            if limit > 0:
                arr = np.asarray(lps[:limit], dtype=np.float32)
                out[i, :limit] = np.where(mask[i, :limit] > 0.0, arr, 0.0)
        return out
