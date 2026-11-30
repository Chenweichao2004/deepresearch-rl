"""Evaluation harness for ID (HotpotQA, MuSiQue) & OOD (2Wiki, Bamboogle) benchmarks.

Reports accuracy (EM / F1 / Cover-EM) alongside GCA behavioral diagnostics:
- Evidence Coverage (fraction of trajectories whose retrieved observations contain the answer)
- Grounded EM (fraction of trajectories that are BOTH correct AND evidence-grounded)
- Duplicate Tool Call Rate (fraction of redundant repeated search/browse invocations)
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from deepresearch_rl.eval.agent import DeepResearchAgent
from deepresearch_rl.eval.datasets import QASample
from deepresearch_rl.rewards.qa_reward import compute_gca_reward


@dataclass(frozen=True)
class DatasetEvalReport:
    dataset: str
    split_type: str  # "ID" or "OOD"
    num_samples: int
    em: float
    f1: float
    cover_em: float
    evidence_coverage: float
    grounded_em: float
    duplicate_call_rate: float
    avg_reward: float
    format_compliance: float
    avg_turns: float
    avg_search_calls: float
    avg_browse_calls: float
    elapsed_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvalHarness:
    """Runs DeepResearchAgent over named datasets and saves JSONL logs + Markdown summary."""

    def __init__(self, agent: DeepResearchAgent) -> None:
        self.agent = agent

    def evaluate_dataset(
        self,
        dataset_name: str,
        samples: Sequence[QASample],
        split_type: str = "ID",
        output_jsonl: str | Path | None = None,
    ) -> DatasetEvalReport:
        t0 = time.perf_counter()
        records: list[dict[str, Any]] = []

        em_sum = 0.0
        f1_sum = 0.0
        cov_sum = 0.0
        evid_sum = 0.0
        grounded_sum = 0.0
        total_tool_calls = 0
        total_dup_calls = 0
        rew_sum = 0.0
        fmt_sum = 0.0
        turns_sum = 0
        search_sum = 0
        browse_sum = 0

        for sample in samples:
            traj = self.agent.run(
                sample_id=sample.sample_id,
                dataset=dataset_name,
                question=sample.question,
                ground_truths=sample.answers,
                metadata=sample.metadata,
            )
            reward = compute_gca_reward(traj.full_transcript, sample.answers)

            em_sum += reward.em
            f1_sum += reward.f1
            cov_sum += reward.cover_em
            evid_sum += reward.evidence_covered
            grounded_sum += reward.grounded_em
            total_tool_calls += reward.total_tool_calls
            total_dup_calls += reward.duplicate_tool_calls
            rew_sum += reward.total_reward
            fmt_sum += 1.0 if reward.format_valid else 0.0
            turns_sum += len(traj.turns)
            search_sum += traj.num_search_calls
            browse_sum += traj.num_browse_calls

            rec = traj.to_dict()
            rec["reward"] = reward.to_dict()
            records.append(rec)

        if output_jsonl is not None:
            out_path = Path(output_jsonl)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        n = max(1, len(samples))
        dup_rate = float(total_dup_calls / total_tool_calls) if total_tool_calls > 0 else 0.0
        elapsed = time.perf_counter() - t0
        return DatasetEvalReport(
            dataset=dataset_name,
            split_type=split_type,
            num_samples=len(samples),
            em=em_sum / n,
            f1=f1_sum / n,
            cover_em=cov_sum / n,
            evidence_coverage=evid_sum / n,
            grounded_em=grounded_sum / n,
            duplicate_call_rate=dup_rate,
            avg_reward=rew_sum / n,
            format_compliance=fmt_sum / n,
            avg_turns=turns_sum / n,
            avg_search_calls=search_sum / n,
            avg_browse_calls=browse_sum / n,
            elapsed_s=elapsed,
        )

    def evaluate_suite(
        self,
        datasets: dict[str, tuple[str, Sequence[QASample]]],
        output_dir: str | Path | None = None,
    ) -> list[DatasetEvalReport]:
        """Evaluate a full ID + OOD benchmark suite and persist summary.json / summary.md."""
        reports: list[DatasetEvalReport] = []
        out_root = Path(output_dir) if output_dir is not None else None
        if out_root is not None:
            out_root.mkdir(parents=True, exist_ok=True)

        for ds_name, (split_type, samples) in datasets.items():
            jsonl_path = out_root / f"{ds_name}_trajectories.jsonl" if out_root else None
            rep = self.evaluate_dataset(
                dataset_name=ds_name,
                samples=samples,
                split_type=split_type,
                output_jsonl=jsonl_path,
            )
            reports.append(rep)

        if out_root is not None:
            summary_json = out_root / "summary.json"
            summary_json.write_text(
                json.dumps([r.to_dict() for r in reports], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            summary_md = out_root / "summary.md"
            summary_md.write_text(format_reports_markdown(reports), encoding="utf-8")

        return reports


def format_reports_markdown(reports: Sequence[DatasetEvalReport]) -> str:
    lines = [
        "# DeepResearch Eval Summary",
        "",
        "| Dataset | Split | N | EM | F1 | Evid Cov | Grounded EM | Dup Call% | Format | Turns | Search | Browse |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in reports:
        lines.append(
            f"| {r.dataset} | {r.split_type} | {r.num_samples} | "
            f"{r.em:.3f} | {r.f1:.3f} | {r.evidence_coverage:.3f} | "
            f"{r.grounded_em:.3f} | {r.duplicate_call_rate * 100:.1f}% | "
            f"{r.format_compliance:.3f} | {r.avg_turns:.2f} | "
            f"{r.avg_search_calls:.2f} | {r.avg_browse_calls:.2f} |"
        )
    if reports:
        k = len(reports)
        macro_em = sum(r.em for r in reports) / k
        macro_f1 = sum(r.f1 for r in reports) / k
        macro_evid = sum(r.evidence_coverage for r in reports) / k
        macro_gem = sum(r.grounded_em for r in reports) / k
        macro_dup = sum(r.duplicate_call_rate for r in reports) / k
        lines.append(
            f"| **Macro Avg** | ALL | {sum(r.num_samples for r in reports)} | "
            f"**{macro_em:.3f}** | **{macro_f1:.3f}** | **{macro_evid:.3f}** | "
            f"**{macro_gem:.3f}** | **{macro_dup * 100:.1f}%** | - | - | - | - |"
        )
    lines.append("")
    return "\n".join(lines)
