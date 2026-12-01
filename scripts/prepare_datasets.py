#!/usr/bin/env python3
"""Prepare cleaned, leakage-free HotpotQA/MuSiQue/2Wiki/Bamboogle datasets in verl schema.

Modes:
  --mode smoke : Zero-cost local dry-run on data/smoke/*.jsonl (no network/pyarrow needed)
  --mode local : Process locally downloaded raw JSON/JSONL files
  --mode hf    : Download from HuggingFace `datasets` on cloud GPU server and emit Parquet
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from deepresearch_rl.data.pipeline import (
    NormalizedQA,
    build_manifest,
    deduplicate_and_prevent_leakage,
    extract_corpus_from_raw_records,
    mix_and_shuffle,
    normalize_bamboogle_record,
    normalize_hotpotqa_record,
    normalize_musique_record,
    normalize_twowiki_record,
    to_verl_record,
    write_verl_dataset,
)


def _load_raw_file(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "data" in data:
        return list(data["data"])
    raise ValueError(f"Unsupported JSON layout in {path}")


def _normalize_list(
    rows: list[dict[str, Any]],
    normalizer: Callable[[dict[str, Any], str, int], NormalizedQA | None],
    split: str,
) -> list[NormalizedQA]:
    out: list[NormalizedQA] = []
    for idx, row in enumerate(rows):
        item = normalizer(row, split, idx)
        if item is not None:
            out.append(item)
    return out


def _run_smoke_mode(data_dir: Path) -> tuple[list[NormalizedQA], list[NormalizedQA], list[dict[str, Any]]]:
    hotpot = _normalize_list(_load_raw_file(data_dir / "hotpotqa_smoke.jsonl"), normalize_hotpotqa_record, "train")
    musique = _normalize_list(_load_raw_file(data_dir / "musique_smoke.jsonl"), normalize_musique_record, "train")
    twowiki = _normalize_list(_load_raw_file(data_dir / "twowiki_smoke.jsonl"), normalize_twowiki_record, "val_ood")
    bamboogle = _normalize_list(_load_raw_file(data_dir / "bamboogle_smoke.jsonl"), normalize_bamboogle_record, "val_ood")
    return hotpot + musique, twowiki + bamboogle, []


def _load_with_fallbacks(
    candidates: list[tuple[str, str | None, str, dict[str, str] | None]]
    | list[tuple[str, str | None, str]],
) -> list[dict[str, Any]]:
    from datasets import load_dataset

    errors: list[str] = []
    for item in candidates:
        repo_id, config_name, split_spec = item[0], item[1], item[2]
        data_files = item[3] if len(item) > 3 else None
        try:
            print(
                f"  -> trying {repo_id} (config={config_name}, split={split_spec}, data_files={data_files})...",
                flush=True,
            )
            kwargs: dict[str, Any] = {"split": split_spec}
            if data_files is not None:
                kwargs["data_files"] = data_files
            if config_name is not None:
                ds = load_dataset(repo_id, config_name, **kwargs)
            else:
                ds = load_dataset(repo_id, **kwargs)
            rows = list(ds)
            print(f"     loaded {len(rows)} rows from {repo_id}", flush=True)
            return rows
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{repo_id}({config_name}, {split_spec}): {exc}")
    raise RuntimeError("All HuggingFace dataset candidates failed:\n  " + "\n  ".join(errors))


def _run_hf_mode(
    hotpot_train_cap: int,
    musique_train_cap: int,
    eval_cap_per_ds: int,
) -> tuple[list[NormalizedQA], list[NormalizedQA], list[dict[str, Any]]]:
    raw_for_corpus: list[dict[str, Any]] = []
    train_all: list[NormalizedQA] = []
    val_all: list[NormalizedQA] = []

    # 1. HotpotQA (canonical namespace 'hotpotqa/hotpot_qa' required by huggingface_hub >= 1.x)
    print("[1/4] Loading HotpotQA (ID train + val)...", flush=True)
    hp_train_rows = _load_with_fallbacks(
        [("hotpotqa/hotpot_qa", "distractor", f"train[:{hotpot_train_cap}]")]
    )
    hp_val_rows = _load_with_fallbacks(
        [("hotpotqa/hotpot_qa", "distractor", f"validation[:{eval_cap_per_ds}]")]
    )
    train_all.extend(_normalize_list(hp_train_rows, normalize_hotpotqa_record, "train"))
    val_all.extend(_normalize_list(hp_val_rows, normalize_hotpotqa_record, "val_id"))
    raw_for_corpus.extend(hp_train_rows)
    raw_for_corpus.extend(hp_val_rows)

    # 2. MuSiQue (answerable-only filtering happens automatically in normalize_musique_record)
    print("[2/4] Loading MuSiQue (ID train + val)...", flush=True)
    mq_train_rows = _load_with_fallbacks(
        [
            ("bdsaglam/musique", None, f"train[:{musique_train_cap}]"),
            ("dgslibisey/MuSiQue", None, f"train[:{musique_train_cap}]"),
        ]
    )
    mq_val_rows = _load_with_fallbacks(
        [
            ("bdsaglam/musique", None, f"validation[:{eval_cap_per_ds}]"),
            ("dgslibisey/MuSiQue", None, f"validation[:{eval_cap_per_ds}]"),
        ]
    )
    train_all.extend(_normalize_list(mq_train_rows, normalize_musique_record, "train"))
    val_all.extend(_normalize_list(mq_val_rows, normalize_musique_record, "val_id"))
    raw_for_corpus.extend(mq_train_rows)
    raw_for_corpus.extend(mq_val_rows)

    # 3. OOD: 2WikiMultiHopQA (fetch ONLY the ~29MB validation parquet first to avoid 330MB unused train shards)
    print("[3/4] Loading 2WikiMultiHopQA (OOD val)...", flush=True)
    tw_rows = _load_with_fallbacks(
        [
            (
                "framolfese/2WikiMultihopQA",
                None,
                f"validation[:{eval_cap_per_ds}]",
                {"validation": "data/validation-*.parquet"},
            ),
            ("framolfese/2WikiMultihopQA", None, f"validation[:{eval_cap_per_ds}]", None),
            ("xanhho/2WikiMultihopQA", None, f"validation[:{eval_cap_per_ds}]", None),
        ]
    )
    val_all.extend(_normalize_list(tw_rows, normalize_twowiki_record, "val_ood"))
    raw_for_corpus.extend(tw_rows)

    # 4. OOD: Bamboogle
    print("[4/4] Loading Bamboogle (OOD test)...", flush=True)
    bm_rows = _load_with_fallbacks(
        [
            ("chiayewken/bamboogle", None, "test"),
            ("RUC-NLPIR/FlashRAG_datasets", "bamboogle", "test"),
        ]
    )
    val_all.extend(_normalize_list(bm_rows[:eval_cap_per_ds], normalize_bamboogle_record, "val_ood"))

    return train_all, val_all, raw_for_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare DeepResearch RL datasets in verl schema.")
    parser.add_argument("--mode", choices=["smoke", "local", "hf"], default="smoke")
    parser.add_argument("--smoke-dir", default="data/smoke")
    parser.add_argument("--hotpot-train", default=None)
    parser.add_argument("--musique-train", default=None)
    parser.add_argument("--hotpot-val", default=None)
    parser.add_argument("--musique-val", default=None)
    parser.add_argument("--twowiki-val", default=None)
    parser.add_argument("--bamboogle-val", default=None)
    parser.add_argument("--hotpot-train-cap", type=int, default=8000)
    parser.add_argument("--musique-train-cap", type=int, default=8000)
    parser.add_argument("--eval-cap-per-ds", type=int, default=500)
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--extract-corpus", action="store_true", help="Also write supporting_corpus.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_for_corpus: list[dict[str, Any]] = []
    if args.mode == "smoke":
        train_raw, val_raw, raw_for_corpus = _run_smoke_mode(Path(args.smoke_dir))
    elif args.mode == "hf":
        train_raw, val_raw, raw_for_corpus = _run_hf_mode(
            args.hotpot_train_cap, args.musique_train_cap, args.eval_cap_per_ds
        )
    else:
        train_raw, val_raw = [], []
        spec = [
            (args.hotpot_train, normalize_hotpotqa_record, "train", train_raw),
            (args.musique_train, normalize_musique_record, "train", train_raw),
            (args.hotpot_val, normalize_hotpotqa_record, "val_id", val_raw),
            (args.musique_val, normalize_musique_record, "val_id", val_raw),
            (args.twowiki_val, normalize_twowiki_record, "val_ood", val_raw),
            (args.bamboogle_val, normalize_bamboogle_record, "val_ood", val_raw),
        ]
        for path_str, norm_fn, split, target in spec:
            if path_str:
                rows = _load_raw_file(Path(path_str))
                target.extend(_normalize_list(rows, norm_fn, split))
                raw_for_corpus.extend(rows)

    clean_train, clean_val, dedup_stats = deduplicate_and_prevent_leakage(train_raw, val_raw)
    clean_train = mix_and_shuffle(clean_train, seed=args.seed)

    train_verl = [to_verl_record(s) for s in clean_train]
    val_verl = [to_verl_record(s) for s in clean_val]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_info = write_verl_dataset(train_verl, out_dir / "train_hotpot_musique")
    val_info = write_verl_dataset(val_verl, out_dir / "val_all_4benchmarks")

    breakdown = dict(Counter(f"{s.split}:{s.dataset}" for s in clean_train + clean_val))
    manifest = build_manifest(train_info, val_info, dedup_stats, breakdown, seed=args.seed)

    if args.extract_corpus and raw_for_corpus:
        docs = extract_corpus_from_raw_records(raw_for_corpus)
        corpus_path = out_dir / "supporting_corpus.jsonl"
        with corpus_path.open("w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        manifest["extracted_corpus"] = {"path": str(corpus_path), "num_docs": len(docs)}

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
