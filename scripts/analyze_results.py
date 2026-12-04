#!/usr/bin/env python3
"""Generate publication-ready Markdown benchmark & training reports from cloud JSON/JSONL logs.

Examples:
  python3 scripts/analyze_results.py \
      --eval "Base Qwen3-4B=/data/outputs/eval_base_qwen3_4b/summary.json" \
      --eval "V1 (80 steps)=/data/outputs/eval_frontier_1_1_2_step80/summary.json" \
      --eval "V2 (250 steps)=/data/outputs/eval_main_frontier_v2_final/summary.json" \
      --train-metrics /data/outputs/main_frontier_v2/metrics.jsonl \
      --val-metrics /data/outputs/main_frontier_v2/val_metrics.jsonl \
      --diag-dir /data/outputs/diagnostics_4xa100 \
      --output docs/results_report.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _macro(rows: list[dict[str, Any]], key: str) -> float:
    return float(np.mean([float(r.get(key, 0.0)) for r in rows])) if rows else 0.0


def build_eval_comparison_md(
    named_evals: list[tuple[str, list[dict[str, Any]], Path]],
) -> str:
    if not named_evals:
        return ""
    lines = ["## 1. Benchmark Evaluation Comparison (4 Benchmarks: ID + OOD)", ""]

    # Provenance table from eval_meta.json (if available)
    meta_rows: list[tuple[str, dict[str, Any]]] = []
    for label, _, eval_dir in named_evals:
        mp = eval_dir / "eval_meta.json"
        if mp.exists():
            try:
                meta_rows.append((label, json.loads(mp.read_text(encoding="utf-8"))))
            except (OSError, json.JSONDecodeError):
                pass
    if meta_rows:
        lines.append("### Evaluation Provenance (Config Alignment Check)")
        lines.append("")
        lines.append("| Label | Model / Checkpoint | Revision | Turns | Final-Turn Prompt | Index Docs | Fingerprint |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
        for label, m in meta_rows:
            lines.append(
                f"| {label} | `{m.get('model_label') or m.get('model', '-')}` | "
                f"`{str(m.get('model_revision', '-'))[:12]}` | {m.get('max_turns', '-')} | "
                f"{m.get('final_turn_prompt', '-')} | {m.get('retrieval_num_docs', '-')} | "
                f"`{str(m.get('config_fingerprint', '-'))[:10]}` |"
            )
        lines.append("")

    # Macro summary table
    lines.append("### Macro Average Across All 4 Benchmarks (1,377 Questions)")
    lines.append("")
    lines.append("| Model | Macro EM | Macro F1 | Evid Cov | Grounded EM | Dup Call% | Format% | Avg Turns |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    base_em = _macro(named_evals[0][1], "em")
    base_gem = _macro(named_evals[0][1], "grounded_em")
    for idx, (label, rows, _) in enumerate(named_evals):
        em = _macro(rows, "em")
        f1 = _macro(rows, "f1")
        evid = _macro(rows, "evidence_coverage")
        gem = _macro(rows, "grounded_em")
        dup = _macro(rows, "duplicate_call_rate") * 100.0
        fmt = _macro(rows, "format_compliance") * 100.0
        turns = _macro(rows, "avg_turns")
        em_str = f"{em:.3f}" if idx == 0 else f"**{em:.3f}** ({(em - base_em) * 100:+.1f}pp)"
        gem_str = f"{gem:.3f}" if idx == 0 else f"**{gem:.3f}** ({(gem - base_gem) * 100:+.1f}pp)"
        lines.append(
            f"| {label} | {em_str} | {f1:.3f} | {evid:.3f} | {gem_str} | {dup:.1f}% | {fmt:.1f}% | {turns:.2f} |"
        )
    lines.append("")

    # Per-dataset breakdown table
    ds_order = ["hotpotqa", "musique", "2wikimultihopqa", "bamboogle"]
    seen_ds = []
    for _, rows, _ in named_evals:
        for r in rows:
            if r["dataset"] not in seen_ds:
                seen_ds.append(r["dataset"])
    datasets = [d for d in ds_order if d in seen_ds] + [d for d in seen_ds if d not in ds_order]

    lines.append("### Per-Dataset Breakdown")
    lines.append("")
    lines.append("| Dataset | Split | Model | EM | F1 | Evid Cov | Grounded EM | Dup Call% | Format% | S / B |")
    lines.append("| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for ds in datasets:
        for label, rows, _ in named_evals:
            match = next((r for r in rows if r["dataset"] == ds), None)
            if match is None:
                continue
            lines.append(
                f"| {ds} | {match.get('split_type', '-')} | {label} | "
                f"{match['em']:.3f} | {match['f1']:.3f} | {match.get('evidence_coverage', 0.0):.3f} | "
                f"{match.get('grounded_em', 0.0):.3f} | {match.get('duplicate_call_rate', 0.0) * 100:.1f}% | "
                f"{match.get('format_compliance', 0.0) * 100:.1f}% | "
                f"{match.get('avg_search_calls', 0.0):.2f} / {match.get('avg_browse_calls', 0.0):.2f} |"
            )
    lines.append("")

    # 2x2 Retrieval vs Synthesis Bottleneck Breakdown (computed from per-dataset trajectory JSONLs)
    diag_rows: list[str] = []
    for ds in datasets:
        for label, _, eval_dir in named_evals:
            traj_p = eval_dir / f"{ds}_trajectories.jsonl"
            trajs = _read_jsonl(traj_p)
            if not trajs:
                continue
            n = len(trajs)
            evid_pos = [t for t in trajs if float(t.get("reward", {}).get("evidence_covered", 0.0)) >= 1.0]
            evid_neg = [t for t in trajs if float(t.get("reward", {}).get("evidence_covered", 0.0)) < 1.0]
            em_given_evid = (
                float(np.mean([float(t["reward"]["em"]) for t in evid_pos])) if evid_pos else 0.0
            )
            em_given_no_evid = (
                float(np.mean([float(t["reward"]["em"]) for t in evid_neg])) if evid_neg else 0.0
            )
            retrieved_but_missed = sum(
                1 for t in evid_pos if float(t.get("reward", {}).get("em", 0.0)) < 1.0
            ) / n
            no_answer_rate = sum(
                1 for t in trajs if not t.get("reward", {}).get("format_valid", False)
            ) / n
            diag_rows.append(
                f"| {ds} | {label} | {len(evid_pos) / n * 100:.1f}% | "
                f"**{em_given_evid * 100:.1f}%** ({len(evid_pos)}) | "
                f"{em_given_no_evid * 100:.1f}% ({len(evid_neg)}) | "
                f"{retrieved_but_missed * 100:.1f}% | {no_answer_rate * 100:.1f}% |"
            )
    if diag_rows:
        lines.append("### 2×2 Bottleneck Breakdown: Retrieval vs. Reading/Synthesis")
        lines.append("")
        lines.append(
            "Separates **Retrieval Recall** (`P(Evid=1)`) from **Reading/Synthesis Accuracy** "
            "(`P(EM=1 | Evid=1)`) and **Parametric Fallback** (`P(EM=1 | Evid=0)`):"
        )
        lines.append("")
        lines.append("| Dataset | Model | P(Evid=1) | P(EM=1 \\| Evid=1) | P(EM=1 \\| Evid=0) | Evid=1 & EM=0 | NoAnswer% |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
        lines.extend(diag_rows)
        lines.append("")

    return "\n".join(lines)


def build_train_metrics_md(train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]]) -> str:
    if not train_rows and not val_rows:
        return ""
    lines = ["## 2. Training Dynamics & System Telemetry", ""]

    if train_rows:
        n = len(train_rows)
        sample_idxs = sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1})
        lines.append("### Training Progression Milestones")
        lines.append("")
        lines.append("| Step | Rew | EM | GEM | Evid | Fmt% | Dup% | ESS | TIM L1 | Grad | OPD Gate | Imb (B->A) | Sync (s) | tok/s |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for i in sample_idxs:
            r = train_rows[i]
            lines.append(
                f"| {r['step']} | {r['reward_mean']:.3f} | {r['em_mean']:.3f} | {r['grounded_em']:.3f} | "
                f"{r['evid_cov']:.3f} | {r.get('format_rate', 0.0) * 100:.0f}% | "
                f"{r['dup_call_rate'] * 100:.1f}% | {r.get('tis/ess_ratio', 0.0):.3f} | "
                f"{r.get('tis/mean_abs_logp_diff', 0.0):.3f} | {r.get('grad_norm', 0.0):.2f} | "
                f"{r.get('opd/opdvr_gated_zero_frac', 0.0):.2f} | "
                f"{r.get('imb_before', 0.0) * 100:.1f}%->{r.get('imb_after', 0.0) * 100:.1f}% | "
                f"{r.get('sys/weight_sync_s', 0.0):.2f} | {r.get('sys/tokens_per_sec', 0.0):.0f} |"
            )
        lines.append("")
        total_wall_min = sum(float(r.get("sys/step_wall_s", 0.0)) for r in train_rows) / 60.0
        mean_sync = float(np.mean([float(r.get("sys/weight_sync_s", 0.0)) for r in train_rows]))
        mean_tps = float(np.mean([float(r.get("sys/tokens_per_sec", 0.0)) for r in train_rows]))
        mean_imb_b = float(np.mean([float(r.get("imb_before", 0.0)) for r in train_rows])) * 100.0
        mean_imb_a = float(np.mean([float(r.get("imb_after", 0.0)) for r in train_rows])) * 100.0
        lines.append(
            f"- **Total steps**: {len(train_rows)} | **Total wall time**: {total_wall_min:.1f} min | "
            f"**Mean throughput**: {mean_tps:.0f} tok/s | **Mean LoRA hot-swap**: {mean_sync:.2f}s | "
            f"**Mean Seq Balancing**: {mean_imb_b:.1f}% -> {mean_imb_a:.1f}%"
        )
        lines.append("")

    if val_rows:
        lines.append("### Online Mini-Validation Curve (Greedy)")
        lines.append("")
        lines.append("| Step | Macro EM | Macro F1 | Macro GEM | Format% | Dup% |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")
        for v in val_rows:
            lines.append(
                f"| {v.get('step', '-')} | {v['macro_em']:.3f} | {v['macro_f1']:.3f} | "
                f"{v['macro_grounded_em']:.3f} | {v['macro_format'] * 100:.1f}% | "
                f"{v['macro_dup_call_rate'] * 100:.1f}% |"
            )
        lines.append("")
    return "\n".join(lines)


def build_diagnostics_md(diag_dir: Path) -> str:
    if not diag_dir.exists():
        return ""
    lines: list[str] = []

    d1_modes = [("Raw IS", "d1_raw"), ("TIS (cap=2.0)", "d1_tis"), ("IcePop [0.5, 2.0]", "d1_icepop")]
    d1_rows = []
    for label, sub in d1_modes:
        rows = _read_jsonl(diag_dir / sub / "metrics.jsonl")
        if rows:
            d1_rows.append((label, rows))
    if d1_rows:
        lines.append("## 3. D1 Diagnostic: Rollout-Train Correction (Raw IS vs TIS vs IcePop)")
        lines.append("")
        lines.append("| Mode | Steps | Mean ESS | Mean TIM L1 | Clip/Mask Frac | Ratio P99 | Max Grad | Final Rew |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for label, rows in d1_rows:
            lines.append(
                f"| {label} | {len(rows)} | "
                f"{np.mean([r.get('tis/ess_ratio', 0.0) for r in rows]):.3f} | "
                f"{np.mean([r.get('tis/mean_abs_logp_diff', 0.0) for r in rows]):.4f} | "
                f"{np.mean([r.get('tis/clip_fraction', 0.0) for r in rows]):.4f} | "
                f"{np.mean([r.get('tis/ratio_p99', 1.0) for r in rows]):.3f} | "
                f"{np.max([r.get('grad_norm', 0.0) for r in rows]):.2f} | "
                f"{rows[-1].get('reward_mean', 0.0):.3f} |"
            )
        lines.append("")

    d2_modes = [("Sync (prefetch=0)", "d2_sync"), ("1+1+2 Async (prefetch=2)", "d2_async_1_1_2")]
    d2_rows = []
    for label, sub in d2_modes:
        rows = _read_jsonl(diag_dir / sub / "metrics.jsonl")
        if rows:
            d2_rows.append((label, rows))
    if d2_rows:
        lines.append("## 4. D2 Diagnostic: Sync vs 1+1+2 Async Pipeline & Dynamic Sequence Balancing")
        lines.append("")
        lines.append("| Pipeline | Steps | Mean Step (s) | Throughput (tok/s) | LoRA Sync (s) | Seq Imbalance (Before -> After) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for label, rows in d2_rows:
            # Skip step 1 warmup if >=3 steps for steady-state async speedup
            steady = rows[1:] if len(rows) >= 3 else rows
            lines.append(
                f"| {label} | {len(rows)} | "
                f"{np.mean([r.get('sys/step_wall_s', 0.0) for r in steady]):.1f} | "
                f"{np.mean([r.get('sys/tokens_per_sec', 0.0) for r in steady]):.0f} | "
                f"{np.mean([r.get('sys/weight_sync_s', 0.0) for r in steady]):.2f} | "
                f"{np.mean([r.get('imb_before', 0.0) for r in rows]) * 100:.1f}% -> "
                f"{np.mean([r.get('imb_after', 0.0) for r in rows]) * 100:.1f}% |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze DeepResearch-RL eval and training logs.")
    parser.add_argument(
        "--eval",
        action="append",
        default=[],
        help="Named summary.json in the form 'Label=/path/to/summary.json' (repeatable)",
    )
    parser.add_argument("--train-metrics", default="", help="Path to train metrics.jsonl")
    parser.add_argument("--val-metrics", default="", help="Path to online val_metrics.jsonl")
    parser.add_argument("--diag-dir", default="", help="Path to D1/D2 diagnostics output root")
    parser.add_argument("--output", default="", help="Optional Markdown output file path")
    args = parser.parse_args()

    named_evals: list[tuple[str, list[dict[str, Any]], Path]] = []
    for spec in args.eval:
        if "=" not in spec:
            raise ValueError(f"--eval must be 'Label=/path/to/summary.json', got: {spec}")
        label, path_str = spec.split("=", 1)
        p = Path(path_str)
        if p.is_dir():
            p = p / "summary.json"
        if p.exists():
            named_evals.append((label.strip(), json.loads(p.read_text(encoding="utf-8")), p.parent))

    train_rows = _read_jsonl(Path(args.train_metrics)) if args.train_metrics else []
    val_rows = _read_jsonl(Path(args.val_metrics)) if args.val_metrics else []
    diag_md = build_diagnostics_md(Path(args.diag_dir)) if args.diag_dir else ""

    sections = [
        "# DeepResearch-RL Experimental Results Report",
        "",
        build_eval_comparison_md(named_evals),
        build_train_metrics_md(train_rows, val_rows),
        diag_md,
    ]
    report = "\n".join(s for s in sections if s is not None).strip() + "\n"

    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(report, encoding="utf-8")
        print(f"Wrote Markdown report -> {out_p}")
    else:
        print(report)


if __name__ == "__main__":
    main()
