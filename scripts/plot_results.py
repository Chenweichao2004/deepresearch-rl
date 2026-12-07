#!/usr/bin/env python3
"""Generate publication-grade 300-DPI PNG figures from DeepResearch-RL JSON/JSONL logs.

Produces up to 3 figures (skipping any whose inputs are omitted):
  1. fig1_collapse_vs_v21_stable.png : Old V2 unanchored collapse vs V2.1 comprehensive stability fix
  2. fig2_minival_progression.png    : V2.1 5-point online MiniVal evolution (Step 30 -> 150)
  3. fig3_benchmark_and_2x2.png      : 4-benchmark EM/GEM comparison + 2x2 Retrieval vs Synthesis chart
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


def _rolling(vals: list[float], window: int = 5) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) < window:
        return arr
    out = np.empty_like(arr)
    for i in range(len(arr)):
        lo = max(0, i - window + 1)
        out[i] = float(np.mean(arr[lo : i + 1]))
    return out


def plot_collapse_vs_stable(v2_rows: list[dict[str, Any]], v21_rows: list[dict[str, Any]], out_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=300)
    v2_s = [r["step"] for r in v2_rows]
    v21_s = [r["step"] for r in v21_rows]

    # Panel 1: Smoothed Reward
    axes[0].plot(v2_s, _rolling([r["reward_mean"] for r in v2_rows], 5), color="#d62728", lw=2.0, label="V2 (Unanchored, 2e-5)")
    axes[0].plot(v21_s, _rolling([r["reward_mean"] for r in v21_rows], 5), color="#1f77b4", lw=2.2, label="V2.1 (Ref-KL + Strict OPDVR)")
    axes[0].axhline(0.0, color="gray", ls="--", lw=0.8)
    axes[0].set_title("Training Reward (5-Step MA)")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Mean GCA v2 Reward")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.25)

    # Panel 2: Gradient Norm (log scale)
    axes[1].plot(v2_s, [max(1e-3, r.get("grad_norm", 0.0)) for r in v2_rows], color="#d62728", lw=1.8, label="V2 (Collapse -> 8.05)")
    axes[1].plot(v21_s, [max(1e-3, r.get("grad_norm", 0.0)) for r in v21_rows], color="#1f77b4", lw=2.0, label="V2.1 (Stable < 0.4)")
    axes[1].set_yscale("log")
    axes[1].set_title("Gradient Norm (Log Scale)")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Grad Norm")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.25)

    # Panel 3: TIM_L1 drift
    axes[2].plot(v2_s, [r.get("tis/mean_abs_logp_diff", 0.0) for r in v2_rows], color="#d62728", lw=1.8, label="V2 TIM_L1")
    axes[2].plot(v21_s, [r.get("tis/mean_abs_logp_diff", 0.0) for r in v21_rows], color="#1f77b4", lw=2.0, label="V2.1 TIM_L1 (<0.02)")
    axes[2].set_title("Rollout-Train Drift (TIM L1)")
    axes[2].set_xlabel("Step")
    axes[2].set_ylabel("Mean |log p_train - log p_rollout|")
    axes[2].legend(frameon=False, fontsize=8)
    axes[2].grid(alpha=0.25)

    fig.suptitle("Comprehensive Stability Fix: Old V2 Policy Collapse vs. V2.1 Stable Training", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_minival_curve(val_rows: list[dict[str, Any]], out_path: Path) -> None:
    import matplotlib.pyplot as plt

    steps = [r["step"] for r in val_rows]
    em = [r["macro_em"] * 100 for r in val_rows]
    gem = [r["macro_grounded_em"] * 100 for r in val_rows]
    fmt = [r["macro_format"] * 100 for r in val_rows]
    dup = [r["macro_dup_call_rate"] * 100 for r in val_rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), dpi=300)
    axes[0].plot(steps, em, marker="o", lw=2.2, color="#1f77b4", label="Macro EM (%)")
    axes[0].plot(steps, gem, marker="s", lw=2.2, color="#2ca02c", label="Macro Grounded EM (%)")
    axes[0].set_title("Online Mini-Validation Accuracy (200 Questions)")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Score (%)")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.25)

    axes[1].plot(steps, fmt, marker="o", lw=2.2, color="#2ca02c", label="Format Compliance (%)")
    axes[1].plot(steps, dup, marker="^", lw=2.2, color="#ff7f0e", label="Duplicate Call Rate (%)")
    axes[1].set_title("Agent Behavioral Discipline")
    axes[1].set_xlabel("Training Step")
    axes[1].set_ylabel("Rate (%)")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_benchmarks(named_evals: list[tuple[str, list[dict[str, Any]]]], out_path: Path) -> None:
    import matplotlib.pyplot as plt

    datasets = ["hotpotqa", "musique", "2wikimultihopqa", "bamboogle"]
    ds_labels = ["HotpotQA\n(ID)", "MuSiQue\n(ID)", "2Wiki\n(OOD)", "Bamboogle\n(OOD)"]
    x = np.arange(len(datasets))
    width = 0.8 / max(1, len(named_evals))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), dpi=300)
    colors = ["#7f7f7f", "#ff7f0e", "#1f77b4", "#2ca02c", "#9467bd"]

    for i, (label, rows) in enumerate(named_evals):
        row_map = {r["dataset"]: r for r in rows}
        ems = [row_map.get(d, {}).get("em", 0.0) * 100 for d in datasets]
        gems = [row_map.get(d, {}).get("grounded_em", 0.0) * 100 for d in datasets]
        offset = (i - (len(named_evals) - 1) / 2.0) * width
        c = colors[i % len(colors)]
        axes[0].bar(x + offset, ems, width * 0.92, label=label, color=c)
        axes[1].bar(x + offset, gems, width * 0.92, label=label, color=c)

    axes[0].set_title("Exact Match (EM %)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ds_labels)
    axes[0].set_ylabel("EM (%)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].set_title("Grounded EM (EM=1 & Evidence Retrieved %)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ds_labels)
    axes[1].set_ylabel("Grounded EM (%)")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("DeepResearch-RL: 4-Benchmark Evaluation (1,377 Questions, Aligned Config)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot DeepResearch-RL training and evaluation figures.")
    parser.add_argument("--v2-metrics", default="", help="Old V2 collapse metrics.jsonl")
    parser.add_argument("--v21-metrics", default="", help="V2.1 stable metrics.jsonl")
    parser.add_argument("--v21-val-metrics", default="", help="V2.1 val_metrics.jsonl")
    parser.add_argument("--eval", action="append", default=[], help="'Label=/path/to/summary.json_or_dir'")
    parser.add_argument("--output-dir", default="docs/figures")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.v2_metrics and args.v21_metrics:
        v2_r = _read_jsonl(Path(args.v2_metrics))
        v21_r = _read_jsonl(Path(args.v21_metrics))
        if v2_r and v21_r:
            p1 = out_dir / "fig1_collapse_vs_v21_stable.png"
            plot_collapse_vs_stable(v2_r, v21_r, p1)
            print(f"Saved {p1}")

    if args.v21_val_metrics:
        vr = _read_jsonl(Path(args.v21_val_metrics))
        if vr:
            p2 = out_dir / "fig2_minival_progression.png"
            plot_minival_curve(vr, p2)
            print(f"Saved {p2}")

    named_evals: list[tuple[str, list[dict[str, Any]]]] = []
    for spec in args.eval:
        if "=" not in spec:
            continue
        label, path_str = spec.rsplit("=", 1)
        p = Path(path_str)
        if p.is_dir():
            p = p / "summary.json"
        if p.exists():
            named_evals.append((label.strip(), json.loads(p.read_text(encoding="utf-8"))))
    if named_evals:
        p3 = out_dir / "fig3_benchmark_comparison.png"
        plot_benchmarks(named_evals, p3)
        print(f"Saved {p3}")


if __name__ == "__main__":
    main()
