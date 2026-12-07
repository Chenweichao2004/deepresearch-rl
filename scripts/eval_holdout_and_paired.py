#!/usr/bin/env python3
"""Holdout verification (excluding 200 MiniVal selection samples), paired McNemar/bootstrap
significance testing, and representative bad-case trajectory sampler.

Runs 100% locally on CPU with zero GPU cost using saved `*_trajectories.jsonl` eval files.

Example:
  python3 scripts/eval_holdout_and_paired.py \
      --val-jsonl /data/datasets/processed/val_all_4benchmarks.jsonl \
      --base-dir results_4xa100/eval_qwen3_4b_initial_t8_T0p6 \
      --cand-dir results_4xa100/eval_main_frontier_v2_1_best_lora_t8_T0p6 \
      --base-label "Qwen3-4B (Initial)" \
      --cand-label "V2.1 best_lora (Step 120)" \
      --minival-per-ds 50 \
      --sample-errors 40 \
      --output-dir docs/analysis_v2_1
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def get_minival_sample_ids(val_jsonl: Path, minival_per_ds: int = 50) -> set[str]:
    """Identify exact sample_ids used in MiniVal (first N samples per dataset in val_jsonl)."""
    if minival_per_ds <= 0:
        return set()
    counts: dict[str, int] = defaultdict(int)
    minival_ids: set[str] = set()
    with val_jsonl.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ds = str(row.get("data_source") or row.get("extra_info", {}).get("dataset") or "unknown")
            extra = row.get("extra_info") or {}
            sid = str(extra.get("id") or f"{ds}_{idx}")
            if counts[ds] < minival_per_ds:
                minival_ids.add(sid)
            counts[ds] += 1
    return minival_ids


def load_eval_trajectories(eval_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Load `{dataset: {sample_id: record}}` from all `*_trajectories.jsonl` files in `eval_dir`."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for p in sorted(eval_dir.glob("*_trajectories.jsonl")):
        ds = p.stem.replace("_trajectories", "")
        ds_map: dict[str, dict[str, Any]] = {}
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                ds_map[str(rec["sample_id"])] = rec
        if ds_map:
            out[ds] = ds_map
    return out


def mcnemar_pvalue(newly_solved: int, regressed: int) -> float:
    """Two-sided exact binomial McNemar p-value (or continuity-corrected chi2 for large n)."""
    n = newly_solved + regressed
    if n == 0:
        return 1.0
    k = min(newly_solved, regressed)
    if n <= 1000:
        # Exact two-sided binomial p-value: 2 * sum_{i=0}^k C(n, i) * 0.5^n
        log_half_n = -n * math.log(2.0)
        cdf = 0.0
        for i in range(k + 1):
            log_term = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
            cdf += math.exp(log_term)
        return min(1.0, 2.0 * cdf)
    chi2 = ((abs(newly_solved - regressed) - 1.0) ** 2) / n
    return math.erfc(math.sqrt(chi2 / 2.0))


def paired_bootstrap_ci(
    base_vals: np.ndarray,
    cand_vals: np.ndarray,
    *,
    num_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean_delta, ci95_low, ci95_high) for paired differences `cand - base`."""
    diffs = np.asarray(cand_vals, dtype=np.float64) - np.asarray(base_vals, dtype=np.float64)
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(num_resamples, n))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi)


def stratified_macro_bootstrap_ci(
    per_ds_pairs: list[tuple[np.ndarray, np.ndarray]],
    *,
    num_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Stratified bootstrap 95% CI for unweighted Macro Average delta across datasets.

    Resamples within each dataset independently and averages the per-dataset mean deltas on
    every bootstrap draw so the Macro Avg point estimate and 95% CI share the exact same estimator.
    """
    valid = [(np.asarray(b, dtype=np.float64), np.asarray(c, dtype=np.float64)) for b, c in per_ds_pairs if len(b) > 0]
    if not valid:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    ds_boot_means = []
    ds_point_deltas = []
    for b_arr, c_arr in valid:
        diffs = c_arr - b_arr
        n = len(diffs)
        idx = rng.integers(0, n, size=(num_resamples, n))
        ds_boot_means.append(diffs[idx].mean(axis=1))
        ds_point_deltas.append(float(diffs.mean()))
    macro_boot = np.mean(np.stack(ds_boot_means, axis=0), axis=0)
    lo, hi = np.percentile(macro_boot, [2.5, 97.5])
    return float(np.mean(ds_point_deltas)), float(lo), float(hi)


def summarize_subset(records: list[dict[str, Any]]) -> dict[str, float]:
    n = max(1, len(records))
    em = sum(float(r["reward"]["em"]) for r in records) / n
    f1 = sum(float(r["reward"]["f1"]) for r in records) / n
    evid = sum(float(r["reward"].get("evidence_covered", 0.0)) for r in records) / n
    gem = sum(float(r["reward"].get("grounded_em", 0.0)) for r in records) / n
    fmt = sum(1.0 if r["reward"].get("format_valid", False) else 0.0 for r in records) / n
    tot_calls = sum(int(r["reward"].get("total_tool_calls", 0)) for r in records)
    dup_calls = sum(int(r["reward"].get("duplicate_tool_calls", 0)) for r in records)
    dup_rate = float(dup_calls / tot_calls) if tot_calls > 0 else 0.0
    return {
        "n": float(len(records)),
        "em": em,
        "f1": f1,
        "evid_cov": evid,
        "grounded_em": gem,
        "format": fmt,
        "dup_call_rate": dup_rate,
    }


def classify_failure(rec: dict[str, Any]) -> str | None:
    rew = rec["reward"]
    if float(rew["em"]) >= 1.0:
        return None
    if not rew.get("format_valid", False):
        return "no_answer_timeout"
    if int(rew.get("duplicate_tool_calls", 0)) > 0:
        return "duplicate_loop"
    if float(rew.get("evidence_covered", 0.0)) >= 1.0:
        return "retrieved_but_wrong"
    return "retrieval_miss"


def run_paired_analysis(
    base_trajs: dict[str, dict[str, dict[str, Any]]],
    cand_trajs: dict[str, dict[str, dict[str, Any]]],
    *,
    minival_ids: set[str],
    base_label: str = "Initial",
    cand_label: str = "Trained",
    sample_errors: int = 40,
    allow_partial: bool = False,
    seed: int = 42,
) -> tuple[str, str, dict[str, Any]]:
    """Produce paired report Markdown, bad-case inspection Markdown, and structured JSON."""
    base_ds_set = set(base_trajs.keys())
    cand_ds_set = set(cand_trajs.keys())
    if not allow_partial and base_ds_set != cand_ds_set:
        raise ValueError(
            f"Dataset mismatch between baseline {sorted(base_ds_set)} and candidate {sorted(cand_ds_set)} "
            "(pass --allow-partial to evaluate intersection only)."
        )
    order = ["hotpotqa", "musique", "2wikimultihopqa", "bamboogle"]
    common_ds = [d for d in order if d in base_trajs and d in cand_trajs] + [
        d for d in base_trajs if d in cand_trajs and d not in order
    ]
    for ds in common_ds:
        b_keys = set(base_trajs[ds].keys())
        c_keys = set(cand_trajs[ds].keys())
        if not allow_partial and b_keys != c_keys:
            only_b = sorted(b_keys - c_keys)[:5]
            only_c = sorted(c_keys - b_keys)[:5]
            raise ValueError(
                f"Sample ID mismatch in dataset '{ds}': {len(b_keys - c_keys)} missing in cand (e.g. {only_b}), "
                f"{len(c_keys - b_keys)} missing in base (e.g. {only_c}). Pass --allow-partial to override."
            )

    report_lines = [
        "# Holdout Verification & Paired Statistical Comparison",
        "",
        f"- **Baseline**: `{base_label}`",
        f"- **Candidate**: `{cand_label}`",
        f"- **MiniVal Selection IDs Excluded in Holdout**: `{len(minival_ids)}` samples",
        "- **Macro Row CI**: Stratified Macro Bootstrap (2,000 resamples within each dataset, unweighted mean across datasets)",
        "",
    ]
    json_out: dict[str, Any] = {"base_label": base_label, "cand_label": cand_label, "splits": {}}

    for split_name, exclude_minival in [
        ("Full Eval Set (All Samples)", False),
        ("Strict Holdout Set (Excluding MiniVal Selection Samples)", True),
    ]:
        if exclude_minival and not minival_ids:
            continue
        report_lines.append(f"## {split_name}")
        report_lines.append("")
        report_lines.append(
            "| Dataset | N | Base EM | Cand EM | Δ EM [95% CI] | Base GEM | Cand GEM | Δ GEM [95% CI] | +New / -Reg | McNemar p |"
        )
        report_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        split_stats: dict[str, Any] = {}
        macro_b_em, macro_c_em, macro_b_gem, macro_c_gem = [], [], [], []
        per_ds_em_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        per_ds_gem_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        tot_n = tot_new = tot_reg = 0

        for ds in common_ds:
            sids = sorted(set(base_trajs[ds].keys()) & set(cand_trajs[ds].keys()))
            if exclude_minival:
                sids = [s for s in sids if s not in minival_ids]
            b_recs = [base_trajs[ds][s] for s in sids]
            c_recs = [cand_trajs[ds][s] for s in sids]
            b_sum = summarize_subset(b_recs)
            c_sum = summarize_subset(c_recs)

            b_em_arr = np.array([float(r["reward"]["em"]) for r in b_recs], dtype=np.float64)
            c_em_arr = np.array([float(r["reward"]["em"]) for r in c_recs], dtype=np.float64)
            b_gem_arr = np.array([float(r["reward"].get("grounded_em", 0.0)) for r in b_recs], dtype=np.float64)
            c_gem_arr = np.array([float(r["reward"].get("grounded_em", 0.0)) for r in c_recs], dtype=np.float64)

            d_em, em_lo, em_hi = paired_bootstrap_ci(b_em_arr, c_em_arr, seed=seed)
            d_gem, gem_lo, gem_hi = paired_bootstrap_ci(b_gem_arr, c_gem_arr, seed=seed + 1)

            newly = int(np.sum((b_em_arr < 1.0) & (c_em_arr >= 1.0)))
            reg = int(np.sum((b_em_arr >= 1.0) & (c_em_arr < 1.0)))
            pval = mcnemar_pvalue(newly, reg)

            macro_b_em.append(b_sum["em"])
            macro_c_em.append(c_sum["em"])
            macro_b_gem.append(b_sum["grounded_em"])
            macro_c_gem.append(c_sum["grounded_em"])
            per_ds_em_pairs.append((b_em_arr, c_em_arr))
            per_ds_gem_pairs.append((b_gem_arr, c_gem_arr))
            tot_n += len(sids)
            tot_new += newly
            tot_reg += reg

            p_str = "<1e-4" if pval < 1e-4 else f"{pval:.4f}"
            report_lines.append(
                f"| {ds} | {len(sids)} | {b_sum['em']:.3f} | **{c_sum['em']:.3f}** | "
                f"{d_em*100:+.1f}pp [{em_lo*100:+.1f}, {em_hi*100:+.1f}] | "
                f"{b_sum['grounded_em']:.3f} | **{c_sum['grounded_em']:.3f}** | "
                f"{d_gem*100:+.1f}pp [{gem_lo*100:+.1f}, {gem_hi*100:+.1f}] | "
                f"+{newly} / -{reg} | {p_str} |"
            )
            split_stats[ds] = {
                "n": len(sids),
                "base": b_sum,
                "cand": c_sum,
                "delta_em": d_em,
                "delta_em_ci95": [em_lo, em_hi],
                "delta_gem": d_gem,
                "delta_gem_ci95": [gem_lo, gem_hi],
                "newly_solved": newly,
                "regressed": reg,
                "mcnemar_p": pval,
            }

        if common_ds:
            md_em, m_em_lo, m_em_hi = stratified_macro_bootstrap_ci(per_ds_em_pairs, seed=seed)
            md_gem, m_gem_lo, m_gem_hi = stratified_macro_bootstrap_ci(per_ds_gem_pairs, seed=seed + 1)
            p_all = mcnemar_pvalue(tot_new, tot_reg)
            p_all_str = "<1e-4" if p_all < 1e-4 else f"{p_all:.4f}"
            report_lines.append(
                f"| **Macro Avg** | {tot_n} | {np.mean(macro_b_em):.3f} | **{np.mean(macro_c_em):.3f}** | "
                f"**{md_em*100:+.1f}pp** [{m_em_lo*100:+.1f}, {m_em_hi*100:+.1f}] | "
                f"{np.mean(macro_b_gem):.3f} | **{np.mean(macro_c_gem):.3f}** | "
                f"**{md_gem*100:+.1f}pp** [{m_gem_lo*100:+.1f}, {m_gem_hi*100:+.1f}] | "
                f"+{tot_new} / -{tot_reg} | {p_all_str} |"
            )
            split_stats["macro"] = {
                "n": int(tot_n),
                "base_macro_em": float(np.mean(macro_b_em)),
                "cand_macro_em": float(np.mean(macro_c_em)),
                "delta_macro_em": md_em,
                "delta_macro_em_ci95": [m_em_lo, m_em_hi],
                "base_macro_gem": float(np.mean(macro_b_gem)),
                "cand_macro_gem": float(np.mean(macro_c_gem)),
                "delta_macro_gem": md_gem,
                "delta_macro_gem_ci95": [m_gem_lo, m_gem_hi],
                "newly_solved": tot_new,
                "regressed": tot_reg,
                "mcnemar_p": p_all,
            }
        report_lines.append("")
        json_out["splits"][split_name] = split_stats

    # Failure-mode taxonomy + representative trajectory export
    buckets: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for ds in common_ds:
        for sid, rec in sorted(cand_trajs[ds].items()):
            cat = classify_failure(rec)
            if cat is not None:
                buckets[cat].append((ds, rec))

    report_lines.append("## Candidate Failure Mode Taxonomy (EM = 0 Trajectories)")
    report_lines.append("")
    report_lines.append("| Failure Category | Count | Share of Errors |")
    report_lines.append("| :--- | :---: | :---: |")
    tot_errs = max(1, sum(len(v) for v in buckets.values()))
    for cat in ["retrieved_but_wrong", "retrieval_miss", "duplicate_loop", "no_answer_timeout"]:
        cnt = len(buckets.get(cat, []))
        report_lines.append(f"| `{cat}` | {cnt} | {cnt / tot_errs * 100:.1f}% |")
    report_lines.append("")

    # Sample up to `sample_errors` balanced across categories for manual qualitative inspection
    rng = np.random.default_rng(seed)
    bad_lines = [
        f"# Representative Failure Trajectories (`{cand_label}`)",
        "",
        "Sampled across failure categories for qualitative error inspection:",
        "",
    ]
    per_cat = max(1, sample_errors // max(1, len([c for c in buckets if buckets[c]])))
    for cat in ["retrieved_but_wrong", "retrieval_miss", "duplicate_loop", "no_answer_timeout"]:
        items = buckets.get(cat, [])
        if not items:
            continue
        k = min(len(items), per_cat)
        chosen_idx = rng.choice(len(items), size=k, replace=False)
        bad_lines.append(f"## Category: `{cat}` (showing {k} of {len(items)})")
        bad_lines.append("")
        for i in sorted(int(x) for x in chosen_idx):
            ds, rec = items[i]
            rew = rec["reward"]
            excerpt = str(rec.get("full_transcript", "")).replace("\n", " ")[:500]
            bad_lines.append(f"### [{ds}] `{rec['sample_id']}`")
            bad_lines.append(f"- **Question**: {rec.get('question', '')}")
            bad_lines.append(f"- **Gold**: {rec.get('ground_truths', [])} | **Pred**: `{rew.get('extracted_answer')}` | **F1**: {rew.get('f1', 0.0):.2f} | **S/B**: {rec.get('num_search_calls', 0)}/{rec.get('num_browse_calls', 0)}")
            bad_lines.append(f"- **Transcript excerpt**: `{excerpt}...`")
            bad_lines.append("")

    return "\n".join(report_lines) + "\n", "\n".join(bad_lines) + "\n", json_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Holdout verification, paired significance, and bad-case sampler.")
    parser.add_argument("--val-jsonl", required=True, help="Path to val_all_4benchmarks.jsonl")
    parser.add_argument("--base-dir", required=True, help="Baseline eval output directory")
    parser.add_argument("--cand-dir", required=True, help="Candidate eval output directory")
    parser.add_argument("--base-label", default="Qwen3-4B (Initial)")
    parser.add_argument("--cand-label", default="V2.1 best_lora (Step 120)")
    parser.add_argument("--minival-per-ds", type=int, default=50, help="First N samples/ds excluded in holdout")
    parser.add_argument("--sample-errors", type=int, default=40, help="Number of failure trajectories to export")
    parser.add_argument("--allow-partial", action="store_true", help="Allow mismatched sample IDs (evaluate intersection)")
    parser.add_argument("--output-dir", required=True, help="Directory for Markdown & JSON outputs")
    args = parser.parse_args()

    minival_ids = get_minival_sample_ids(Path(args.val_jsonl), args.minival_per_ds)
    base_trajs = load_eval_trajectories(Path(args.base_dir))
    cand_trajs = load_eval_trajectories(Path(args.cand_dir))

    report_md, bad_md, stats = run_paired_analysis(
        base_trajs,
        cand_trajs,
        minival_ids=minival_ids,
        base_label=args.base_label,
        cand_label=args.cand_label,
        sample_errors=args.sample_errors,
        allow_partial=args.allow_partial,
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "holdout_paired_report.md").write_text(report_md, encoding="utf-8")
    (out_dir / "bad_cases_sample.md").write_text(bad_md, encoding="utf-8")
    (out_dir / "holdout_paired_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(report_md)
    print(f"Saved holdout report, stats, and bad-case samples to: {out_dir}")


if __name__ == "__main__":
    main()
