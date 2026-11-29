"""Diagnostic dry-run simulators for D1 (TIS mismatch) and D2 (Staleness trade-off)."""

from deepresearch_rl.diagnostics.sim_d1_d2 import (
    D1VariantResult,
    D2StalenessPoint,
    format_d1_d2_markdown,
    simulate_d1_tis_mismatch,
    simulate_d2_staleness_tradeoff,
)

__all__ = [
    "D1VariantResult",
    "D2StalenessPoint",
    "simulate_d1_tis_mismatch",
    "simulate_d2_staleness_tradeoff",
    "format_d1_d2_markdown",
]
