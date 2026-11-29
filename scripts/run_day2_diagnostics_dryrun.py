#!/usr/bin/env python3
"""Run Day 2 zero-cost numerical dry-run for Diagnostics D1 & D2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from deepresearch_rl.diagnostics.sim_d1_d2 import (
    format_d1_d2_markdown,
    simulate_d1_tis_mismatch,
    simulate_d2_staleness_tradeoff,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run D1 & D2 diagnostic dry-run simulations.")
    parser.add_argument("--output-dir", default="outputs/day2_diagnostics")
    args = parser.parse_args()

    d1 = simulate_d1_tis_mismatch()
    d2 = simulate_d2_staleness_tradeoff()
    md = format_d1_d2_markdown(d1, d2)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "d1_d2_report.md").write_text(md, encoding="utf-8")
    (out / "d1_d2_report.json").write_text(
        json.dumps(
            {"d1": [x.to_dict() for x in d1], "d2": [x.to_dict() for x in d2]},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(md)
    print(f"Saved report to: {out}")


if __name__ == "__main__":
    main()
