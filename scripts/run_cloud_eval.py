#!/usr/bin/env python3
"""High-throughput concurrent Eval Harness for cloud 4xA100 vLLM evaluation.

Reads our verl-formatted `val_all_4benchmarks.jsonl` directly, groups samples by
dataset (`hotpotqa`, `musique`, `2wikimultihopqa`, `bamboogle`), runs multi-turn
search+browse rollouts concurrently across `workers` threads against vLLM + BM25,
and writes summary.md, summary.json, and per-dataset JSONL trajectories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from deepresearch_rl.eval.agent import (
    DeepResearchAgent,
    MockSearchBrowseBackend,
    OpenAICompatibleBackend,
)
from deepresearch_rl.eval.datasets import QASample
from deepresearch_rl.eval.harness import DatasetEvalReport, format_reports_markdown
from deepresearch_rl.protocol import SYSTEM_PROMPT
from deepresearch_rl.retrieval.client import (
    HTTPRetrievalClient,
    LocalRetrievalClient,
    ResilientRetrievalClient,
)
from deepresearch_rl.retrieval.index import BM25DocumentStore
from deepresearch_rl.rewards.qa_reward import compute_gca_reward

OOD_DATASETS = {"2wikimultihopqa", "bamboogle"}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _detect_model_revision(model_ref: str, explicit_revision: str = "") -> str:
    """Inspect local model/adapter directory metadata to produce a reproducible revision fingerprint."""
    if explicit_revision.strip():
        return explicit_revision.strip()
    p = Path(model_ref)
    if p.exists() and p.is_dir():
        parts: list[str] = []
        for fname in ("config.json", "adapter_config.json", "generation_config.json", "tokenizer_config.json"):
            fp = p / fname
            if fp.exists():
                parts.append(f"{fname}:{hashlib.sha256(fp.read_bytes()).hexdigest()[:12]}")
        # Include adapter/model safetensors mtime+size if present to distinguish re-saved weights at same path
        for wf in sorted(p.glob("*.safetensors"))[:4]:
            st = wf.stat()
            parts.append(f"{wf.name}:{st.st_size}:{int(st.st_mtime)}")
        if parts:
            return _sha256_text("|".join(parts))
    return "remote_or_unknown"


def build_eval_metadata(
    *,
    model: str,
    model_label: str,
    model_revision: str,
    backend: str,
    val_jsonl: Path,
    max_per_ds: int | None,
    max_turns: int,
    final_turn_prompt: bool,
    temperature: float,
    max_tokens: int,
    retrieval_url: str | None,
    index_path: str | None,
    retrieval_num_docs: int | None,
    top_p: float = 0.95,
) -> dict[str, Any]:
    """Build canonical evaluation metadata + SHA-256 fingerprint for strict --resume cache binding."""
    val_resolved = str(val_jsonl.resolve()) if val_jsonl.exists() else str(val_jsonl)
    val_size = val_jsonl.stat().st_size if val_jsonl.exists() else -1
    idx_resolved = (
        str(Path(index_path).resolve()) if (index_path and Path(index_path).exists()) else index_path
    )
    meta: dict[str, Any] = {
        "model": model,
        "model_label": model_label or model,
        "model_revision": _detect_model_revision(model, model_revision),
        "backend": backend,
        "val_jsonl": val_resolved,
        "val_jsonl_bytes": val_size,
        "max_per_ds": max_per_ds,
        "max_turns": int(max_turns),
        "final_turn_prompt": bool(final_turn_prompt),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_tokens": int(max_tokens),
        "system_prompt_sha256": _sha256_text(SYSTEM_PROMPT),
        "retrieval_url": retrieval_url,
        "index_path": idx_resolved,
        "retrieval_num_docs": retrieval_num_docs,
    }
    canonical_json = json.dumps(meta, sort_keys=True, ensure_ascii=False)
    meta["config_fingerprint"] = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()[:24]
    return meta


def can_resume_cached_dataset(
    out_dir: Path,
    out_jsonl: Path,
    expected_n: int,
    current_meta: dict[str, Any],
) -> tuple[bool, DatasetEvalReport | None, str]:
    """Verify both eval_meta.json fingerprint AND cached sample count before allowing --resume."""
    if not out_jsonl.exists():
        return False, None, "no_cache_file"
    meta_path = out_dir / "eval_meta.json"
    if not meta_path.exists():
        return False, None, "missing_eval_meta"
    try:
        saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, None, "corrupt_eval_meta"
    if saved_meta.get("config_fingerprint") != current_meta.get("config_fingerprint"):
        return False, None, "config_fingerprint_mismatch"
    cached_rep = _report_from_cached_jsonl(out_jsonl.stem.replace("_trajectories", ""), out_jsonl)
    if cached_rep.num_samples != expected_n:
        return False, None, f"incomplete_count:{cached_rep.num_samples}/{expected_n}"
    return True, cached_rep, "ok"


def load_verl_val_grouped(
    val_jsonl: Path,
    max_per_ds: int | None = None,
) -> dict[str, list[QASample]]:
    grouped: dict[str, list[QASample]] = defaultdict(list)
    with val_jsonl.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ds = str(row.get("data_source") or row.get("extra_info", {}).get("dataset") or "unknown")
            if max_per_ds is not None and len(grouped[ds]) >= max_per_ds:
                continue
            prompt_msgs = row.get("prompt", [])
            question = ""
            for m in reversed(prompt_msgs):
                if m.get("role") == "user":
                    question = str(m.get("content", "")).strip()
                    break
            gt = row.get("reward_model", {}).get("ground_truth", {})
            answers = [str(a) for a in gt.get("answers", []) if str(a).strip()]
            extra = row.get("extra_info", {})
            sid = str(extra.get("id") or f"{ds}_{idx}")
            grouped[ds].append(
                QASample(sample_id=sid, dataset=ds, question=question, answers=answers, metadata=extra)
            )
    return dict(grouped)


def _report_from_cached_jsonl(
    dataset_name: str,
    jsonl_path: Path,
) -> DatasetEvalReport:
    split_type = "OOD" if dataset_name in OOD_DATASETS else "ID"
    em_sum = f1_sum = cov_sum = evid_sum = grounded_sum = rew_sum = fmt_sum = 0.0
    total_tool_calls = total_dup_calls = turns_sum = search_sum = browse_sum = 0
    count = 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            rew = rec["reward"]
            em_sum += float(rew["em"])
            f1_sum += float(rew["f1"])
            cov_sum += float(rew["cover_em"])
            evid_sum += float(rew.get("evidence_covered", 0.0))
            grounded_sum += float(rew.get("grounded_em", 0.0))
            total_tool_calls += int(rew.get("total_tool_calls", 0))
            total_dup_calls += int(rew.get("duplicate_tool_calls", 0))
            rew_sum += float(rew["total_reward"])
            fmt_sum += 1.0 if rew.get("format_valid") else 0.0
            turns_sum += len(rec.get("turns", []))
            search_sum += int(rec.get("num_search_calls", 0))
            browse_sum += int(rec.get("num_browse_calls", 0))
            count += 1
    n = max(1, count)
    dup_rate = float(total_dup_calls / total_tool_calls) if total_tool_calls > 0 else 0.0
    return DatasetEvalReport(
        dataset=dataset_name,
        split_type=split_type,
        num_samples=count,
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
        elapsed_s=0.0,
    )


def evaluate_dataset_concurrent(
    dataset_name: str,
    samples: list[QASample],
    agent: DeepResearchAgent,
    workers: int = 32,
    output_jsonl: Path | None = None,
) -> DatasetEvalReport:
    t0 = time.perf_counter()
    split_type = "OOD" if dataset_name in OOD_DATASETS else "ID"

    def _run_one(sample: QASample) -> tuple[dict[str, Any], Any]:
        traj = agent.run(
            sample_id=sample.sample_id,
            dataset=dataset_name,
            question=sample.question,
            ground_truths=sample.answers,
            metadata=sample.metadata,
        )
        rew = compute_gca_reward(traj.full_transcript, sample.answers)
        rec = traj.to_dict()
        rec["reward"] = rew.to_dict()
        return rec, rew

    records: list[dict[str, Any]] = []
    em_sum = f1_sum = cov_sum = evid_sum = grounded_sum = rew_sum = fmt_sum = 0.0
    total_tool_calls = total_dup_calls = turns_sum = search_sum = browse_sum = 0

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(_run_one, s) for s in samples]
        done = 0
        for fut in as_completed(futures):
            rec, rew = fut.result()
            records.append(rec)
            em_sum += rew.em
            f1_sum += rew.f1
            cov_sum += rew.cover_em
            evid_sum += rew.evidence_covered
            grounded_sum += rew.grounded_em
            total_tool_calls += rew.total_tool_calls
            total_dup_calls += rew.duplicate_tool_calls
            rew_sum += rew.total_reward
            fmt_sum += 1.0 if rew.format_valid else 0.0
            turns_sum += len(rec["turns"])
            search_sum += int(rec["num_search_calls"])
            browse_sum += int(rec["num_browse_calls"])
            done += 1
            if done % 100 == 0 or done == len(samples):
                print(
                    f"  [{dataset_name}] {done}/{len(samples)} | "
                    f"EM={em_sum/done:.3f} F1={f1_sum/done:.3f} "
                    f"GroundedEM={grounded_sum/done:.3f} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    if output_jsonl is not None:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with output_jsonl.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n = max(1, len(samples))
    dup_rate = float(total_dup_calls / total_tool_calls) if total_tool_calls > 0 else 0.0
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
        elapsed_s=time.perf_counter() - t0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Concurrent cloud evaluation on verl val JSONL.")
    parser.add_argument("--val-jsonl", required=True, help="Path to val_all_4benchmarks.jsonl")
    parser.add_argument("--retrieval-url", default=None, help="Live BM25 HTTP server URL")
    parser.add_argument("--index", default=None, help="Local SQLite BM25 index (fallback if no URL)")
    parser.add_argument("--backend", choices=["openai", "mock"], default="openai")
    parser.add_argument("--llm-base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="/data/models/Qwen3-4B")
    parser.add_argument("--model-label", default="", help="Human-readable label (e.g. 'Qwen3-4B (Initial)' or 'V2 merged_final')")
    parser.add_argument("--model-revision", default="", help="Optional explicit model revision / commit / step tag")
    parser.add_argument("--workers", type=int, default=32, help="Concurrent evaluation threads")
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--final-turn-prompt", action="store_true", default=True)
    parser.add_argument("--no-final-turn-prompt", dest="final_turn_prompt", action="store_false")
    parser.add_argument("--max-per-ds", type=int, default=None, help="Optional cap per dataset")
    parser.add_argument("--resume", action="store_true", help="Reuse cached per-dataset JSONL only if eval_meta fingerprint matches")
    parser.add_argument("--output-dir", required=True, help="Output directory for reports/logs")
    args = parser.parse_args()

    store: BM25DocumentStore | None = None
    retrieval_num_docs: int | None = None
    if args.retrieval_url:
        inner = HTTPRetrievalClient(base_url=args.retrieval_url, timeout=15.0)
        try:
            health = inner.health()
            retrieval_num_docs = int(health.get("num_docs", 0)) if isinstance(health, dict) else None
        except Exception:  # noqa: BLE001
            retrieval_num_docs = None
    elif args.index:
        store = BM25DocumentStore(db_path=args.index, cache_mb=512, mmap_mb=0, read_only=True)
        retrieval_num_docs = store.num_documents()
        inner = LocalRetrievalClient(store)
    else:
        raise ValueError("Specify either --retrieval-url or --index")

    client = ResilientRetrievalClient(inner=inner, max_cache_size=16384, max_retries=3, backoff_s=0.1)
    if args.backend == "mock":
        backend = MockSearchBrowseBackend()
    else:
        backend = OpenAICompatibleBackend(
            base_url=args.llm_base_url,
            model=args.model,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            timeout=120.0,
        )

    agent = DeepResearchAgent(
        backend=backend,
        retrieval_client=client,
        max_turns=args.max_turns,
        final_turn_prompt=args.final_turn_prompt,
    )
    val_path = Path(args.val_jsonl)
    grouped = load_verl_val_grouped(val_path, max_per_ds=args.max_per_ds)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_meta = build_eval_metadata(
        model=args.model,
        model_label=args.model_label,
        model_revision=args.model_revision,
        backend=args.backend,
        val_jsonl=val_path,
        max_per_ds=args.max_per_ds,
        max_turns=args.max_turns,
        final_turn_prompt=args.final_turn_prompt,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        retrieval_url=args.retrieval_url,
        index_path=args.index,
        retrieval_num_docs=retrieval_num_docs,
    )
    meta_path = out_dir / "eval_meta.json"
    prev_meta_matches = False
    if args.resume and meta_path.exists():
        try:
            prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            prev_meta_matches = prev_meta.get("config_fingerprint") == eval_meta["config_fingerprint"]
        except (OSError, json.JSONDecodeError):
            prev_meta_matches = False
    if args.resume and not prev_meta_matches and any(out_dir.glob("*_trajectories.jsonl")):
        print(
            f"[WARN] --resume cache invalidated in {out_dir} (config_fingerprint mismatch or missing eval_meta.json); "
            "re-evaluating cleanly.",
            flush=True,
        )
    meta_path.write_text(json.dumps(eval_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    order = ["hotpotqa", "musique", "2wikimultihopqa", "bamboogle"]
    ds_names = [d for d in order if d in grouped] + [d for d in grouped if d not in order]
    reports: list[DatasetEvalReport] = []

    try:
        for ds_name in ds_names:
            out_jsonl = out_dir / f"{ds_name}_trajectories.jsonl"
            expected_n = len(grouped[ds_name])
            if args.resume and prev_meta_matches:
                ok_resume, cached_rep, _reason = can_resume_cached_dataset(
                    out_dir, out_jsonl, expected_n, eval_meta
                )
                if ok_resume and cached_rep is not None:
                    print(
                        f"=== Skipping {ds_name} (resumed {expected_n} verified samples, "
                        f"fp={eval_meta['config_fingerprint'][:8]}: "
                        f"EM={cached_rep.em:.3f}, F1={cached_rep.f1:.3f}, GroundedEM={cached_rep.grounded_em:.3f}) ===",
                        flush=True,
                    )
                    reports.append(cached_rep)
                    continue
            print(f"=== Evaluating {ds_name} ({expected_n} samples, workers={args.workers}) ===", flush=True)
            rep = evaluate_dataset_concurrent(
                dataset_name=ds_name,
                samples=grouped[ds_name],
                agent=agent,
                workers=args.workers,
                output_jsonl=out_jsonl,
            )
            reports.append(rep)

        md = format_reports_markdown(reports)
        (out_dir / "summary.md").write_text(md, encoding="utf-8")
        (out_dir / "summary.json").write_text(
            json.dumps([r.to_dict() for r in reports], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print("\n" + md)
        print("Eval metadata:", json.dumps(eval_meta, indent=2, ensure_ascii=False))
        print("Retrieval client cache/retry stats:", json.dumps(client.stats(), indent=2))
        print(f"Saved results to: {out_dir}")
    finally:
        client.close()
        if store is not None:
            store.close()


if __name__ == "__main__":
    main()
