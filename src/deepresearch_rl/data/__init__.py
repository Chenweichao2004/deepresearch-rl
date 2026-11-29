"""Data normalization, anti-contamination, corpus extraction, and verl schema formatting."""

from deepresearch_rl.data.pipeline import (
    NormalizedQA,
    build_manifest,
    deduplicate_and_prevent_leakage,
    extract_corpus_from_raw_records,
    normalize_bamboogle_record,
    normalize_hotpotqa_record,
    normalize_musique_record,
    normalize_twowiki_record,
    to_verl_record,
    validate_verl_record,
)

__all__ = [
    "NormalizedQA",
    "normalize_hotpotqa_record",
    "normalize_musique_record",
    "normalize_twowiki_record",
    "normalize_bamboogle_record",
    "deduplicate_and_prevent_leakage",
    "extract_corpus_from_raw_records",
    "to_verl_record",
    "validate_verl_record",
    "build_manifest",
]
