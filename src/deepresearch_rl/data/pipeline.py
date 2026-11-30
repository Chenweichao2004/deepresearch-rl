"""Production data pipeline for HotpotQA, MuSiQue, 2WikiMultiHopQA, and Bamboogle.

Engineering guarantees (the parts textbooks skip):
1. Heterogeneous raw schema normalization -> one canonical NormalizedQA contract.
2. Unanswerable / empty-answer filtering (critical for MuSiQue where ~half of v1
   splits can be unanswerable, which poisons RLVR reward signal).
3. Cross-split contamination guard: normalizes questions and drops any train sample
   that collides with ID/OOD eval sets.
4. Deterministic seeded mixing & shuffling + reproducible SHA256 data manifest.
5. Exact `verl` RL parquet/JSONL schema validation (`data_source`, `prompt`, `ability`,
   `reward_model.ground_truth`, `extra_info`).
6. Corpus extractor: turns HotpotQA/MuSiQue/2Wiki supporting contexts OR Wikipedia dumps
   into deduplicated JSONL ready for our RAM-bounded SQLite FTS5 BM25 indexer.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from deepresearch_rl.protocol import SYSTEM_PROMPT
from deepresearch_rl.rewards.qa_reward import normalize_answer


@dataclass(frozen=True)
class NormalizedQA:
    sample_id: str
    dataset: str
    split: str  # "train" | "val_id" | "val_ood"
    question: str
    answers: list[str]
    answerable: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clean_answers(candidates: Iterable[Any]) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in candidates:
        s = str(item).strip()
        if not s:
            continue
        key = normalize_answer(s)
        if key and key not in seen:
            seen.add(key)
            cleaned.append(s)
    return cleaned


def normalize_hotpotqa_record(raw: dict[str, Any], split: str = "train", idx: int = 0) -> NormalizedQA | None:
    """Normalize a raw HotpotQA record (supports both official JSON and HF datasets rows)."""
    question = str(raw.get("question", "")).strip()
    ans = raw.get("answer", "")
    aliases = raw.get("answers", [])
    answers = _clean_answers(([ans] if isinstance(ans, str) else list(ans)) + list(aliases or []))
    if not question or not answers:
        return None
    sid = str(raw.get("_id") or raw.get("id") or f"hotpotqa_{split}_{idx}")
    meta = {
        "type": raw.get("type", ""),
        "level": raw.get("level", ""),
    }
    return NormalizedQA(
        sample_id=sid,
        dataset="hotpotqa",
        split=split,
        question=question,
        answers=answers,
        answerable=True,
        metadata=meta,
    )


def normalize_musique_record(raw: dict[str, Any], split: str = "train", idx: int = 0) -> NormalizedQA | None:
    """Normalize a raw MuSiQue record, strictly filtering out unanswerable questions."""
    if raw.get("answerable") is False:
        return None
    question = str(raw.get("question", "")).strip()
    ans = raw.get("answer", "")
    aliases = raw.get("answer_aliases") or raw.get("answers") or []
    answers = _clean_answers(([ans] if isinstance(ans, str) else list(ans)) + list(aliases))
    if not question or not answers:
        return None
    sid = str(raw.get("id") or raw.get("_id") or f"musique_{split}_{idx}")
    decomp = raw.get("question_decomposition") or []
    meta = {"num_hops": len(decomp) if isinstance(decomp, list) else 0}
    return NormalizedQA(
        sample_id=sid,
        dataset="musique",
        split=split,
        question=question,
        answers=answers,
        answerable=True,
        metadata=meta,
    )


def normalize_twowiki_record(raw: dict[str, Any], split: str = "val_ood", idx: int = 0) -> NormalizedQA | None:
    """Normalize a raw 2WikiMultiHopQA record."""
    question = str(raw.get("question", "")).strip()
    ans = raw.get("answer", "")
    aliases = raw.get("answers") or []
    answers = _clean_answers(([ans] if isinstance(ans, str) else list(ans)) + list(aliases))
    if not question or not answers:
        return None
    sid = str(raw.get("_id") or raw.get("id") or f"2wiki_{split}_{idx}")
    meta = {"type": raw.get("type", "")}
    return NormalizedQA(
        sample_id=sid,
        dataset="2wikimultihopqa",
        split=split,
        question=question,
        answers=answers,
        answerable=True,
        metadata=meta,
    )


def normalize_bamboogle_record(raw: dict[str, Any], split: str = "val_ood", idx: int = 0) -> NormalizedQA | None:
    """Normalize a raw Bamboogle record (supports Question/Answer and FlashRAG golden_answers)."""
    question = str(raw.get("question") or raw.get("Question") or "").strip()
    ans = raw.get("answer") if "answer" in raw else raw.get("Answer", "")
    aliases = raw.get("answers") or raw.get("golden_answers") or []
    answers = _clean_answers(([ans] if isinstance(ans, str) else list(ans)) + list(aliases))
    if not question or not answers:
        return None
    sid = str(raw.get("id") or f"bamboogle_{split}_{idx}")
    return NormalizedQA(
        sample_id=sid,
        dataset="bamboogle",
        split=split,
        question=question,
        answers=answers,
        answerable=True,
        metadata={},
    )


def _question_fingerprint(question: str) -> str:
    return normalize_answer(question)


def deduplicate_and_prevent_leakage(
    train_samples: Sequence[NormalizedQA],
    eval_samples: Sequence[NormalizedQA],
) -> tuple[list[NormalizedQA], list[NormalizedQA], dict[str, int]]:
    """Deduplicate within splits and remove any train question colliding with eval splits."""
    eval_seen: set[str] = set()
    clean_eval: list[NormalizedQA] = []
    eval_dups = 0
    for s in eval_samples:
        fp = _question_fingerprint(s.question)
        if not fp or fp in eval_seen:
            eval_dups += 1
            continue
        eval_seen.add(fp)
        clean_eval.append(s)

    train_seen: set[str] = set()
    clean_train: list[NormalizedQA] = []
    train_dups = 0
    train_leaks = 0
    for s in train_samples:
        fp = _question_fingerprint(s.question)
        if not fp:
            train_dups += 1
            continue
        if fp in eval_seen:
            train_leaks += 1
            continue
        if fp in train_seen:
            train_dups += 1
            continue
        train_seen.add(fp)
        clean_train.append(s)

    stats = {
        "train_input": len(train_samples),
        "train_kept": len(clean_train),
        "train_dups_dropped": train_dups,
        "train_eval_leaks_dropped": train_leaks,
        "eval_input": len(eval_samples),
        "eval_kept": len(clean_eval),
        "eval_dups_dropped": eval_dups,
    }
    return clean_train, clean_eval, stats


def mix_and_shuffle(
    samples: Sequence[NormalizedQA],
    seed: int = 42,
    max_samples: int | None = None,
) -> list[NormalizedQA]:
    """Deterministically shuffle (and optionally subsample) a dataset list."""
    items = list(samples)
    rng = random.Random(seed)
    rng.shuffle(items)
    if max_samples is not None:
        items = items[:max_samples]
    return items


def to_verl_record(sample: NormalizedQA, system_prompt: str = SYSTEM_PROMPT) -> dict[str, Any]:
    """Convert NormalizedQA into the exact schema expected by verl's RLHFDataset & reward_manager."""
    record = {
        "data_source": sample.dataset,
        "prompt": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": sample.question},
        ],
        "ability": "deepresearch_multihop_qa",
        "reward_model": {
            "style": "rule",
            "ground_truth": {
                "answers": list(sample.answers),
            },
        },
        "extra_info": {
            "id": sample.sample_id,
            "dataset": sample.dataset,
            "split": sample.split,
            **sample.metadata,
        },
    }
    validate_verl_record(record)
    return record


def validate_verl_record(record: dict[str, Any]) -> None:
    """Assert strict verl schema contract before writing training/validation files."""
    required_top = ("data_source", "prompt", "ability", "reward_model", "extra_info")
    for key in required_top:
        if key not in record:
            raise ValueError(f"Missing required verl field: {key}")

    prompt = record["prompt"]
    if not isinstance(prompt, list) or len(prompt) < 2:
        raise ValueError("verl 'prompt' must be a list of at least [system, user] messages")
    for msg in prompt:
        if "role" not in msg or "content" not in msg or not str(msg["content"]).strip():
            raise ValueError(f"Invalid chat message in prompt: {msg}")

    rm = record["reward_model"]
    gt = rm.get("ground_truth", {}) if isinstance(rm, dict) else {}
    answers = gt.get("answers", []) if isinstance(gt, dict) else []
    if not answers:
        raise ValueError("reward_model.ground_truth.answers must be a non-empty list")


def extract_corpus_from_raw_records(records: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    """Extract deduplicated Wikipedia-style passages from HotpotQA / MuSiQue / 2Wiki raw rows.

    Useful for building a fast, self-contained local benchmark corpus before downloading
    full multi-million Wikipedia dumps on the cloud node.
    """
    docs_by_key: dict[str, dict[str, str]] = {}

    def _add(title: str, text: str) -> None:
        t = title.strip()
        body = " ".join(text.split()).strip()
        if not t or not body:
            return
        digest = hashlib.sha1(f"{t.lower()}::{body[:200].lower()}".encode("utf-8")).hexdigest()[:12]
        doc_id = f"doc_{digest}"
        if doc_id not in docs_by_key or len(body) > len(docs_by_key[doc_id]["content"]):
            docs_by_key[doc_id] = {
                "doc_id": doc_id,
                "title": t,
                "url": f"local://wiki/{doc_id}",
                "content": body,
            }

    for row in records:
        # HotpotQA / 2Wiki official format: context = [[title, [sent1, sent2, ...]], ...]
        ctx = row.get("context")
        if isinstance(ctx, list):
            for entry in ctx:
                if isinstance(entry, (list, tuple)) and len(entry) == 2:
                    title, sents = entry
                    if isinstance(sents, list):
                        _add(str(title), " ".join(str(s) for s in sents))
        elif isinstance(ctx, dict) and "title" in ctx and "sentences" in ctx:
            # HuggingFace HotpotQA columnar format: {"title": [...], "sentences": [[...], ...]}
            for title, sents in zip(ctx["title"], ctx["sentences"]):
                text = " ".join(str(s) for s in sents) if isinstance(sents, list) else str(sents)
                _add(str(title), text)

        # MuSiQue format: paragraphs = [{"title": ..., "paragraph_text": ...}, ...]
        paragraphs = row.get("paragraphs")
        if isinstance(paragraphs, list):
            for para in paragraphs:
                if isinstance(para, dict):
                    _add(
                        str(para.get("title", "")),
                        str(para.get("paragraph_text") or para.get("text") or ""),
                    )

    return list(docs_by_key.values())


def write_verl_dataset(
    records: Sequence[dict[str, Any]],
    output_base: str | Path,
    write_parquet: bool = True,
) -> dict[str, Any]:
    """Write verl records to JSONL (always) and Parquet (if pyarrow/pandas is installed)."""
    out_base = Path(output_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_base.with_suffix(".jsonl")

    hasher = hashlib.sha256()
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in records:
            line = json.dumps(rec, ensure_ascii=False) + "\n"
            f.write(line)
            hasher.update(line.encode("utf-8"))

    result: dict[str, Any] = {
        "jsonl_path": str(jsonl_path),
        "num_records": len(records),
        "sha256": hasher.hexdigest(),
        "parquet_path": None,
    }

    if write_parquet:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            parquet_path = out_base.with_suffix(".parquet")
            table = pa.Table.from_pylist(list(records))
            pq.write_table(table, parquet_path)
            result["parquet_path"] = str(parquet_path)
        except ImportError:
            result["parquet_skipped_reason"] = "pyarrow not installed (JSONL written; install pyarrow on cloud)"

    return result


def build_manifest(
    train_info: dict[str, Any],
    val_info: dict[str, Any],
    dedup_stats: dict[str, int],
    dataset_breakdown: dict[str, int],
    seed: int = 42,
) -> dict[str, Any]:
    """Create a reproducible data manifest for experiment tracking and auditing."""
    return {
        "seed": seed,
        "train": train_info,
        "val": val_info,
        "dedup_and_leakage_guard": dedup_stats,
        "dataset_breakdown": dataset_breakdown,
    }
