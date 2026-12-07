#!/usr/bin/env python3
"""Convert DeepResearch processed JSONL datasets into official veRL multi-turn AgentLoop format.

Adds `agent_name`, `extra_info.need_tools_kwargs=True`, `extra_info.tools_kwargs` for both
`search` and `browse`, and `extra_info.reward_mode="gca"`, then writes JSONL and (when
pyarrow is installed) Parquet files ready for `verl.trainer.main_ppo`.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def enrich_record_for_verl_multiturn(
    row: dict[str, Any],
    *,
    agent_name: str = "tool_agent",
    reward_mode: str = "gca",
    is_minival: bool = False,
) -> dict[str, Any]:
    """Return a deep-enough copy of a DeepResearch verl row with native multi-turn tool kwargs."""
    out = dict(row)
    out["agent_name"] = agent_name

    extra = dict(out.get("extra_info") or {})
    extra["need_tools_kwargs"] = True
    extra["reward_mode"] = reward_mode
    extra["is_minival"] = bool(is_minival)
    sample_id = str(extra.get("id") or out.get("id") or "")
    dataset = str(out.get("data_source") or extra.get("dataset") or "unknown")
    extra["tools_kwargs"] = {
        "search": {"create_kwargs": {"sample_id": sample_id, "dataset": dataset}},
        "browse": {"create_kwargs": {"sample_id": sample_id, "dataset": dataset}},
    }
    out["extra_info"] = extra
    return out


def convert_jsonl_to_verl_multiturn(
    input_jsonl: Path,
    output_dir: Path,
    stem: str,
    *,
    agent_name: str = "tool_agent",
    reward_mode: str = "gca",
    mark_first_n_per_ds_as_minival: int = 0,
    write_parquet: bool = True,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = output_dir / f"{stem}.jsonl"
    out_parquet = output_dir / f"{stem}.parquet"

    rows: list[dict[str, Any]] = []
    ds_counts: dict[str, int] = defaultdict(int)
    minival_count = 0

    with input_jsonl.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            ds = str(raw.get("data_source") or raw.get("extra_info", {}).get("dataset") or "unknown")
            idx_in_ds = ds_counts[ds]
            ds_counts[ds] += 1
            is_mv = mark_first_n_per_ds_as_minival > 0 and idx_in_ds < mark_first_n_per_ds_as_minival
            if is_mv:
                minival_count += 1
            rows.append(
                enrich_record_for_verl_multiturn(
                    raw,
                    agent_name=agent_name,
                    reward_mode=reward_mode,
                    is_minival=is_mv,
                )
            )

    with out_jsonl.open("w", encoding="utf-8") as fout:
        for r in rows:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    wrote_parquet = False
    if write_parquet:
        try:
            import pandas as pd

            df = pd.DataFrame(rows)
            df.to_parquet(out_parquet, index=False)
            wrote_parquet = True
        except ImportError:
            try:
                import pyarrow as pa
                import pyarrow.parquet as pq

                table = pa.Table.from_pylist(rows)
                pq.write_table(table, out_parquet)
                wrote_parquet = True
            except ImportError:
                wrote_parquet = False

    return {
        "input": str(input_jsonl),
        "output_jsonl": str(out_jsonl),
        "output_parquet": str(out_parquet) if wrote_parquet else None,
        "num_rows": len(rows),
        "minival_marked": minival_count,
        "per_dataset": dict(ds_counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare native veRL multi-turn Parquet/JSONL datasets.")
    parser.add_argument("--train-jsonl", default="/data/datasets/processed/train_hotpot_musique.jsonl")
    parser.add_argument("--val-jsonl", default="/data/datasets/processed/val_all_4benchmarks.jsonl")
    parser.add_argument("--output-dir", default="/data/datasets/verl_multiturn")
    parser.add_argument("--agent-name", default="tool_agent")
    parser.add_argument("--reward-mode", choices=["gca", "qa"], default="gca")
    parser.add_argument("--minival-per-ds", type=int, default=50, help="Mark first N val rows/ds as MiniVal")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    train_res = convert_jsonl_to_verl_multiturn(
        Path(args.train_jsonl),
        out_dir,
        "train",
        agent_name=args.agent_name,
        reward_mode=args.reward_mode,
        mark_first_n_per_ds_as_minival=0,
    )
    val_res = convert_jsonl_to_verl_multiturn(
        Path(args.val_jsonl),
        out_dir,
        "val",
        agent_name=args.agent_name,
        reward_mode=args.reward_mode,
        mark_first_n_per_ds_as_minival=args.minival_per_ds,
    )
    summary = {"train": train_res, "val": val_res}
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
