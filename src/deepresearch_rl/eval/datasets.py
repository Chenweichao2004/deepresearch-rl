"""Unified dataset loader for HotpotQA, MuSiQue, 2WikiMultiHopQA, and Bamboogle."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class QASample:
    sample_id: str
    dataset: str
    question: str
    answers: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)


def _extract_answers(row: dict[str, Any]) -> list[str]:
    if "answers" in row and isinstance(row["answers"], list):
        return [str(a) for a in row["answers"] if str(a).strip()]
    if "answer" in row:
        ans = row["answer"]
        if isinstance(ans, list):
            return [str(a) for a in ans if str(a).strip()]
        if str(ans).strip():
            aliases = row.get("answer_aliases", [])
            out = [str(ans).strip()]
            if isinstance(aliases, list):
                out.extend(str(a).strip() for a in aliases if str(a).strip())
            return list(dict.fromkeys(out))
    return []


def load_qa_dataset(
    path: str | Path,
    dataset_name: str | None = None,
    limit: int | None = None,
) -> list[QASample]:
    """Load QA samples from JSONL or JSON list format."""
    p = Path(path)
    inferred_name = dataset_name or p.stem
    raw_rows: list[dict[str, Any]] = []

    if p.suffix.lower() == ".jsonl":
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw_rows.append(json.loads(line))
    else:
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                raw_rows = data
            elif isinstance(data, dict) and "data" in data and isinstance(data["data"], list):
                raw_rows = data["data"]
            else:
                raise ValueError(f"Unsupported JSON dataset layout in {p}")

    samples: list[QASample] = []
    for idx, row in enumerate(raw_rows):
        if limit is not None and len(samples) >= limit:
            break
        sid = str(row.get("id") or row.get("_id") or f"{inferred_name}_{idx}")
        ds = str(row.get("dataset") or inferred_name)
        q = str(row.get("question", "")).strip()
        answers = _extract_answers(row)
        meta = {k: v for k, v in row.items() if k not in {"id", "_id", "dataset", "question", "answer", "answers"}}
        samples.append(QASample(sample_id=sid, dataset=ds, question=q, answers=answers, metadata=meta))
    return samples
