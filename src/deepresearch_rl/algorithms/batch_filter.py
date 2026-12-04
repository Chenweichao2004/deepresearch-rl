"""Deterministic trajectory filtering and verifiable OPDVR correctness gating helpers.

Separates pure NumPy batch-selection & correctness logic from the PyTorch DDP trainer so
both production cloud runs and local zero-GPU unit tests exercise the exact same code path.
"""

from __future__ import annotations

import numpy as np


def select_kept_indices(
    stale_keep: np.ndarray,
    ds_keep: np.ndarray,
    has_active: np.ndarray,
    world_size: int = 1,
) -> tuple[list[int], bool]:
    """Select trajectory indices for DDP training while strictly enforcing staleness bounds.

    1. Primary mask: `stale_keep & ds_keep & has_active`
    2. Fallback (if Dynamic Sampling leaves fewer than `world_size` trajectories):
       relax ONLY `ds_keep`, keeping `stale_keep & has_active` so stale trajectories are
       NEVER re-admitted into training.
    3. Truncate to an exact multiple of `world_size` for deadlock-free DDP microbatch loops.
       If fewer than `world_size` valid non-stale trajectories remain, return `([], True)` so
       the caller cleanly skips the optimizer step.
    """
    stale_b = np.asarray(stale_keep, dtype=bool)
    ds_b = np.asarray(ds_keep, dtype=bool)
    active_b = np.asarray(has_active, dtype=bool)
    ws = max(1, int(world_size))

    primary_mask = stale_b & ds_b & active_b
    kept = [int(i) for i, ok in enumerate(primary_mask) if ok]
    used_fallback = False

    if len(kept) < ws:
        used_fallback = True
        non_stale_active = stale_b & active_b
        kept = [int(i) for i, ok in enumerate(non_stale_active) if ok]

    usable_n = (len(kept) // ws) * ws
    return kept[:usable_n], used_fallback


def compute_opdvr_correctness_mask(
    ems: np.ndarray,
    f1s: np.ndarray | None = None,
    mode: str = "em",
) -> np.ndarray:
    """Compute strict verifiable trajectory correctness mask for OPDVR ReLU gating.

    Unlike reward-mean heuristics (which can mislabel EM=0 wrong answers as positive when
    batch mean reward is low), this strictly gates on verifiable QA accuracy:
      - `em` (default, aligned with arXiv:2608.24696): `em >= 1.0`
      - `em_or_f1_0.5`: `em >= 1.0` or `f1 >= 0.5`
    """
    em_arr = np.asarray(ems, dtype=np.float64)
    if mode == "em":
        return em_arr >= 1.0
    if mode == "em_or_f1_0.5":
        if f1s is None:
            raise ValueError("f1s must be provided when mode='em_or_f1_0.5'")
        f1_arr = np.asarray(f1s, dtype=np.float64)
        return (em_arr >= 1.0) | (f1_arr >= 0.5)
    raise ValueError(f"Unsupported OPDVR correctness mode: {mode!r}")
