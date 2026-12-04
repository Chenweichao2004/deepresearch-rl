#!/usr/bin/env python3
"""2026 Frontier 1+1+2 Async Agentic RL Trainer for 4xA100-SXM4-40GB (64GB Host RAM).

Hardware pipeline:
  GPU 0 (port 8000) : Qwen3-4B vLLM Async Partial Rollout with 0.2s runtime LoRA hot-swap
  GPU 1 (port 8100) : Qwen3-14B-AWQ Frozen OPDVR Teacher (single-pass prefill logprobs)
  GPU 2-3 (DDP x2)  : Qwen3-4B BF16 + LoRA r=32 Learner (gradient checkpointing, 0 CPU offload)
  CPU   (port 8080) : 137k-doc SQLite FTS5 BM25 search + browse HTTP server (<0.5GB RSS)

Algorithm stack:
  - Strict Multi-turn Observation Masking (obs_mask = 0 on prompt / <tool_response> / pad)
  - GCA (Grounded Credit Assignment) hierarchical evidence reward + anti-duplicate penalty
  - DAPO (Clip-Higher 0.2/0.28 + Dynamic Sampling + Overlong Shaping + Token-Mean) & GSPO
  - OPDVR (arXiv:2608.24696 ReLU correctness-gated on-policy distillation from 14B Teacher)
  - IcePop ([0.5, 2.0] double-sided trust-region masking) / TIS / Raw IS rollout correction
  - Async Partial Rollout staleness filtering + Dynamic Sequence Balancing across GPU 2 & 3
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import math
import os
import queue
import random
import shutil
import threading
import time
import traceback
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from deepresearch_rl.algorithms.batch_filter import (
    compute_opdvr_correctness_mask,
    select_kept_indices,
)
from deepresearch_rl.algorithms.grpo_dapo_gspo import (
    apply_overlong_penalty,
    compute_group_advantages,
    filter_dynamic_sampling,
)
from deepresearch_rl.algorithms.obs_mask import validate_obs_mask
from deepresearch_rl.algorithms.opd_rlvr import OPDConfig, compute_opd_rlvr_advantages
from deepresearch_rl.algorithms.tis import TISConfig, compute_tis_weights, filter_by_staleness
from deepresearch_rl.eval.agent import DeepResearchAgent, OpenAICompatibleBackend
from deepresearch_rl.protocol import SYSTEM_PROMPT, format_tool_response, parse_model_turn
from deepresearch_rl.retrieval.client import HTTPRetrievalClient, ResilientRetrievalClient
from deepresearch_rl.rewards.qa_reward import compute_gca_reward
from deepresearch_rl.verl_ext.teacher_client import OPDTeacherClient


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        if not raw.strip():
            return {}
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # vLLM /v1/load_lora_adapter and /v1/unload_lora_adapter return plain-text "Success: ..."
            return {"raw": raw.strip()}


@dataclass
class RolloutTrajectory:
    prompt_idx: int
    group_id: int
    dataset: str
    token_ids: list[int]
    obs_mask: list[float]
    rollout_logprobs: list[float]
    policy_versions: list[int]
    teacher_logprobs: list[float]
    prompt_len: int
    reward: float
    em: float
    f1: float
    evidence_covered: float
    grounded_em: float
    dup_call_rate: float
    format_valid: bool
    num_turns: int
    num_search: int
    num_browse: int


class PolicyVersionState:
    """Thread-safe active vLLM model/LoRA tracker for true async partial rollout."""

    def __init__(self, base_model: str, vllm_base_url: str) -> None:
        self.base_model = base_model
        self.vllm_root = vllm_base_url.rstrip("/")
        if self.vllm_root.endswith("/v1"):
            self.vllm_root = self.vllm_root[:-3]
        self._lock = threading.Lock()
        self._version = 0
        self._model_name = base_model
        self._run_tag = f"r{int(time.time()) % 100000}"
        self._loaded_adapters: list[str] = []

    def current(self) -> tuple[int, str]:
        with self._lock:
            return self._version, self._model_name

    def publish_lora(self, step: int, lora_dir: str) -> float:
        t0 = time.perf_counter()
        adapter_name = f"{self._run_tag}_v{step}"
        _http_post_json(
            f"{self.vllm_root}/v1/load_lora_adapter",
            {"lora_name": adapter_name, "lora_path": lora_dir},
            timeout=60.0,
        )
        old_to_unload: list[str] = []
        with self._lock:
            self._version = step
            self._model_name = adapter_name
            self._loaded_adapters.append(adapter_name)
            while len(self._loaded_adapters) > 3:
                old_to_unload.append(self._loaded_adapters.pop(0))

        for old_name in old_to_unload:
            try:
                _http_post_json(
                    f"{self.vllm_root}/v1/unload_lora_adapter",
                    {"lora_name": old_name},
                    timeout=15.0,
                )
            except Exception:  # noqa: BLE001
                pass
            old_dir = f"/dev/shm/{old_name}"
            if os.path.isdir(old_dir):
                shutil.rmtree(old_dir, ignore_errors=True)
        return time.perf_counter() - t0


def _parse_vllm_token_ids(tokens: list[str]) -> list[int]:
    ids: list[int] = []
    for tok in tokens:
        if isinstance(tok, str) and tok.startswith("token_id:"):
            ids.append(int(tok.split(":", 1)[1]))
        else:
            raise ValueError(f"Expected 'token_id:<int>' from vLLM, got: {tok!r}")
    return ids


def generate_one_trajectory(
    prompt_item: dict[str, Any],
    group_id: int,
    tokenizer: Any,
    policy_state: PolicyVersionState,
    rollout_vllm_url: str,
    retrieval_client: ResilientRetrievalClient,
    teacher_client: OPDTeacherClient | None,
    max_turns: int,
    max_seq_len: int,
    max_turn_tokens: int,
    temperature: float,
    reward_mode: str,
    final_turn_prompt: bool = True,
) -> RolloutTrajectory:
    """Run one multi-turn search+browse trajectory on GPU 0 + optional GPU 1 teacher scoring."""
    question = prompt_item["question"]
    answers = prompt_item["answers"]
    dataset = prompt_item["dataset"]

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    prompt_out = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    if hasattr(prompt_out, "input_ids"):
        prompt_ids: list[int] = list(prompt_out.input_ids)
    elif isinstance(prompt_out, dict):
        prompt_ids = list(prompt_out["input_ids"])
    else:
        prompt_ids = list(prompt_out)
    prompt_len = len(prompt_ids)

    token_ids = list(prompt_ids)
    obs_mask = [0.0] * prompt_len
    rollout_logprobs = [0.0] * prompt_len
    policy_versions = [-1] * prompt_len

    transcript_parts: list[str] = []
    num_turns = 0
    num_search = 0
    num_browse = 0
    # OpenAI / vLLM /v1/completions caps `stop` at 4 strings (<|im_end|> is already native EOS!)
    stop_strs = ["</tool_call>", "</search>", "</browse>", "</answer>"]

    for _turn in range(max_turns):
        remaining = max_seq_len - len(token_ids)
        if remaining < 32:
            break

        # Partial Rollout: always read latest hot-swapped policy version for each turn!
        ver, model_name = policy_state.current()
        turn_budget = min(max_turn_tokens, remaining)
        try:
            resp = _http_post_json(
                f"{rollout_vllm_url.rstrip('/')}/completions",
                {
                    "model": model_name,
                    "prompt": token_ids,
                    "max_tokens": turn_budget,
                    "temperature": temperature,
                    "top_p": 0.95,
                    "logprobs": 1,
                    "return_tokens_as_token_ids": True,
                    "stop": stop_strs,
                    "include_stop_str_in_output": True,
                },
                timeout=120.0,
            )
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
            print(
                f"  [WARN] vLLM /completions HTTP {exc.code} (len={len(token_ids)}, model={model_name}): {err_body}",
                flush=True,
            )
            break

        choice = resp["choices"][0]
        lp_data = choice.get("logprobs") or {}
        raw_toks = lp_data.get("tokens") or []
        raw_lps = lp_data.get("token_logprobs") or []
        if not raw_toks:
            break

        gen_ids = _parse_vllm_token_ids(raw_toks)
        gen_lps = [0.0 if v is None else float(v) for v in raw_lps[: len(gen_ids)]]

        # Ensure strict length cap
        keep_n = min(len(gen_ids), max_seq_len - len(token_ids))
        gen_ids = gen_ids[:keep_n]
        gen_lps = gen_lps[:keep_n]
        if not gen_ids:
            break

        token_ids.extend(gen_ids)
        obs_mask.extend([1.0] * len(gen_ids))
        rollout_logprobs.extend(gen_lps)
        policy_versions.extend([ver] * len(gen_ids))
        num_turns += 1

        turn_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
        transcript_parts.append(turn_text)
        parsed = parse_model_turn(turn_text)

        if parsed.answer is not None:
            break

        if parsed.tool_call is not None:
            tc = parsed.tool_call
            if tc.name == "search":
                num_search += 1
                payload = retrieval_client.search(
                    query=str(tc.arguments.get("query", "")),
                    top_k=int(tc.arguments.get("top_k", 5)),
                )
            elif tc.name == "browse":
                num_browse += 1
                payload = retrieval_client.browse(
                    doc_id=str(tc.arguments.get("doc_id", "")),
                    page=int(tc.arguments.get("page", 1)),
                    chunk_chars=1600,
                    query=tc.arguments.get("query"),
                )
            else:
                payload = {"error": f"Unknown tool: {tc.name}"}
            obs_text = format_tool_response(tc.name, payload)
        else:
            obs_text = format_tool_response(
                "system",
                {"error": parsed.error or "Output a valid <tool_call> or <answer>...</answer>."},
            )

        transcript_parts.append(obs_text)
        obs_for_model = obs_text
        if final_turn_prompt and _turn == max_turns - 2:
            obs_for_model = (
                f"{obs_text}\n"
                "[Budget Notice: This is your FINAL turn. Do NOT call any more tools. "
                "Synthesize the evidence above and output your concise final answer inside <answer>...</answer> now.]"
            )
        obs_wrapped = f"<|im_end|>\n<|im_start|>user\n{obs_for_model}<|im_end|>\n<|im_start|>assistant\n"
        obs_ids = tokenizer.encode(obs_wrapped, add_special_tokens=False)
        obs_keep = min(len(obs_ids), max_seq_len - len(token_ids))
        if obs_keep <= 0:
            break
        token_ids.extend(obs_ids[:obs_keep])
        obs_mask.extend([0.0] * obs_keep)
        rollout_logprobs.extend([0.0] * obs_keep)
        policy_versions.extend([-1] * obs_keep)

    full_transcript = "\n".join(transcript_parts)
    if reward_mode == "gca":
        rb = compute_gca_reward(full_transcript, answers)
    else:
        rb = compute_gca_reward(
            full_transcript,
            answers,
            evidence_bonus=0.0,
            duplicate_penalty=0.0,
            under_search_penalty=0.0,
            missing_answer_penalty=0.0,
        )

    # Score teacher logprobs asynchronously on GPU 1 while GPU 2-3 trains!
    seq_len = len(token_ids)
    if teacher_client is not None and any(m > 0.0 for m in obs_mask):
        mask_arr = np.asarray([obs_mask], dtype=np.float32)
        t_lps = teacher_client.score_batch([token_ids], mask_arr)[0].tolist()
    else:
        t_lps = [0.0] * seq_len

    validate_obs_mask(np.asarray(obs_mask, dtype=np.float32), prompt_len=prompt_len)

    return RolloutTrajectory(
        prompt_idx=prompt_item["idx"],
        group_id=group_id,
        dataset=dataset,
        token_ids=token_ids,
        obs_mask=obs_mask,
        rollout_logprobs=rollout_logprobs,
        policy_versions=policy_versions,
        teacher_logprobs=t_lps,
        prompt_len=prompt_len,
        reward=rb.total_reward,
        em=rb.em,
        f1=rb.f1,
        evidence_covered=rb.evidence_covered,
        grounded_em=rb.grounded_em,
        dup_call_rate=rb.duplicate_call_rate,
        format_valid=rb.format_valid,
        num_turns=num_turns,
        num_search=num_search,
        num_browse=num_browse,
    )


def load_train_prompts(jsonl_path: Path, seed: int) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            question = ""
            for m in reversed(row.get("prompt", [])):
                if m.get("role") == "user":
                    question = str(m.get("content", "")).strip()
                    break
            answers = list(row.get("reward_model", {}).get("ground_truth", {}).get("answers", []))
            if question and answers:
                items.append(
                    {
                        "idx": idx,
                        "dataset": str(row.get("data_source", "unknown")),
                        "question": question,
                        "answers": answers,
                    }
                )
    rng = random.Random(seed)
    rng.shuffle(items)
    return items


def load_val_subset(jsonl_path: Path, max_per_ds: int = 50) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with jsonl_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            ds = str(row.get("data_source") or row.get("extra_info", {}).get("dataset") or "unknown")
            if max_per_ds > 0 and len(grouped[ds]) >= max_per_ds:
                continue
            question = ""
            for m in reversed(row.get("prompt", [])):
                if m.get("role") == "user":
                    question = str(m.get("content", "")).strip()
                    break
            answers = list(row.get("reward_model", {}).get("ground_truth", {}).get("answers", []))
            if question and answers:
                grouped[ds].append(
                    {
                        "id": str(row.get("extra_info", {}).get("id") or f"{ds}_{idx}"),
                        "dataset": ds,
                        "question": question,
                        "answers": answers,
                    }
                )
    return dict(grouped)


def run_online_mini_eval(
    val_grouped: dict[str, list[dict[str, Any]]],
    rollout_vllm_url: str,
    active_model_name: str,
    retrieval_client: ResilientRetrievalClient,
    max_turns: int,
    final_turn_prompt: bool,
    temperature: float = 0.6,
    top_p: float = 0.95,
    workers: int = 16,
) -> dict[str, Any]:
    """Run fast online mini-validation on GPU 0 using the active hot-swapped LoRA adapter."""
    t0 = time.perf_counter()
    backend = OpenAICompatibleBackend(
        base_url=rollout_vllm_url,
        model=active_model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=1024,
        timeout=120.0,
    )
    agent = DeepResearchAgent(
        backend=backend,
        retrieval_client=retrieval_client,
        max_turns=max_turns,
        final_turn_prompt=final_turn_prompt,
    )
    per_ds: dict[str, dict[str, float]] = {}

    def _eval_one(ds: str, item: dict[str, Any]) -> Any:
        traj = agent.run(
            sample_id=item["id"],
            dataset=ds,
            question=item["question"],
            ground_truths=item["answers"],
        )
        return compute_gca_reward(traj.full_transcript, item["answers"])

    for ds_name, items in val_grouped.items():
        if not items:
            continue
        em_s = f1_s = gem_s = evid_s = fmt_s = 0.0
        tot_calls = dup_calls = 0
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_eval_one, ds_name, it) for it in items]
            for fut in as_completed(futs):
                rb = fut.result()
                em_s += rb.em
                f1_s += rb.f1
                gem_s += rb.grounded_em
                evid_s += rb.evidence_covered
                fmt_s += 1.0 if rb.format_valid else 0.0
                tot_calls += rb.total_tool_calls
                dup_calls += rb.duplicate_tool_calls
        n = len(items)
        per_ds[ds_name] = {
            "n": n,
            "em": em_s / n,
            "f1": f1_s / n,
            "grounded_em": gem_s / n,
            "evid_cov": evid_s / n,
            "format": fmt_s / n,
            "dup_call_rate": float(dup_calls / tot_calls) if tot_calls > 0 else 0.0,
        }

    ds_vals = list(per_ds.values())
    macro_em = float(np.mean([v["em"] for v in ds_vals])) if ds_vals else 0.0
    macro_f1 = float(np.mean([v["f1"] for v in ds_vals])) if ds_vals else 0.0
    macro_gem = float(np.mean([v["grounded_em"] for v in ds_vals])) if ds_vals else 0.0
    macro_fmt = float(np.mean([v["format"] for v in ds_vals])) if ds_vals else 0.0
    macro_dup = float(np.mean([v["dup_call_rate"] for v in ds_vals])) if ds_vals else 0.0
    return {
        "model": active_model_name,
        "macro_em": macro_em,
        "macro_f1": macro_f1,
        "macro_grounded_em": macro_gem,
        "macro_format": macro_fmt,
        "macro_dup_call_rate": macro_dup,
        "elapsed_s": time.perf_counter() - t0,
        "per_dataset": per_ds,
    }


class AsyncRolloutProducer:
    """Background producer generating groups on GPU 0 + scoring OPDVR teacher on GPU 1."""

    def __init__(
        self,
        prompts: list[dict[str, Any]],
        tokenizer: Any,
        policy_state: PolicyVersionState,
        rollout_vllm_url: str,
        retrieval_client: ResilientRetrievalClient,
        teacher_client: OPDTeacherClient | None,
        prompts_per_step: int,
        group_size: int,
        rollout_workers: int,
        max_turns: int,
        max_seq_len: int,
        max_turn_tokens: int,
        temperature: float,
        reward_mode: str,
        final_turn_prompt: bool = True,
        prefetch_batches: int = 2,
    ) -> None:
        self.prompts = prompts
        self.tokenizer = tokenizer
        self.policy_state = policy_state
        self.rollout_vllm_url = rollout_vllm_url
        self.retrieval_client = retrieval_client
        self.teacher_client = teacher_client
        self.prompts_per_step = prompts_per_step
        self.group_size = group_size
        self.rollout_workers = rollout_workers
        self.max_turns = max_turns
        self.max_seq_len = max_seq_len
        self.max_turn_tokens = max_turn_tokens
        self.temperature = temperature
        self.reward_mode = reward_mode
        self.final_turn_prompt = final_turn_prompt

        self.queue: queue.Queue[list[RolloutTrajectory]] = queue.Queue(maxsize=max(1, prefetch_batches))
        self._stop = threading.Event()
        self._cursor = 0
        self._group_counter = 0
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self, join_timeout: float = 5.0) -> None:
        self._stop.set()
        # Drain queue so producer unblocks immediately if waiting on queue.put()
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=join_timeout)

    def _next_batch(self) -> list[RolloutTrajectory]:
        jobs: list[tuple[dict[str, Any], int]] = []
        for _ in range(self.prompts_per_step):
            p = self.prompts[self._cursor % len(self.prompts)]
            self._cursor += 1
            gid = self._group_counter
            self._group_counter += 1
            for _g in range(self.group_size):
                jobs.append((p, gid))

        with ThreadPoolExecutor(max_workers=self.rollout_workers) as pool:
            futs = [
                pool.submit(
                    generate_one_trajectory,
                    p,
                    gid,
                    self.tokenizer,
                    self.policy_state,
                    self.rollout_vllm_url,
                    self.retrieval_client,
                    self.teacher_client,
                    self.max_turns,
                    self.max_seq_len,
                    self.max_turn_tokens,
                    self.temperature,
                    self.reward_mode,
                    self.final_turn_prompt,
                )
                for p, gid in jobs
            ]
            return [f.result() for f in futs]

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                t0 = time.perf_counter()
                batch = self._next_batch()
                if self._stop.is_set():
                    return
                dt = time.perf_counter() - t0
                print(
                    f"  [AsyncRollout] generated {len(batch)} trajectories "
                    f"(mean_rew={np.mean([t.reward for t in batch]):.3f}, {dt:.1f}s)",
                    flush=True,
                )
            except BaseException as exc:  # noqa: BLE001
                if self._stop.is_set():
                    return
                traceback.print_exc()
                self.queue.put(exc)  # type: ignore[arg-type]
                return
            while not self._stop.is_set():
                try:
                    self.queue.put(batch, timeout=1.0)
                    break
                except queue.Full:
                    continue


def compute_token_logprobs(model: Any, input_ids: torch.Tensor) -> torch.Tensor:
    """Compute exact aligned per-token logprobs [1, L] where pos t is log P(x_t | x_{<t})."""
    logits = model(input_ids=input_ids, use_cache=False).logits  # [1, L, V]
    log_probs_vocab = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    targets = input_ids[:, 1:].unsqueeze(-1)
    gathered = torch.gather(log_probs_vocab, dim=-1, index=targets).squeeze(-1)  # [1, L-1]
    pad_first = torch.zeros((input_ids.size(0), 1), device=input_ids.device, dtype=gathered.dtype)
    return torch.cat([pad_first, gathered], dim=1)


def snake_balance_indices(lengths: list[int], world_size: int) -> tuple[list[list[int]], float, float]:
    """Dynamic sequence balancing across ranks; returns per-rank indices and imbalance before/after."""
    n = len(lengths)
    ws = max(1, world_size)
    if n == 0:
        return [[] for _ in range(ws)], 0.0, 0.0
    if ws <= 1:
        return [list(range(n))], 0.0, 0.0

    # Naive contiguous split imbalance
    naive_loads = [sum(lengths[i::world_size]) for i in range(world_size)]
    mean_load = sum(lengths) / world_size
    imb_before = (max(naive_loads) - min(naive_loads)) / max(mean_load, 1.0)

    # Greedy snake/LPT balancing with equal count per rank (required for deadlock-free DDP!)
    order = sorted(range(n), key=lambda i: lengths[i], reverse=True)
    buckets: list[list[int]] = [[] for _ in range(world_size)]
    for pos, idx in enumerate(order):
        block = pos // world_size
        slot = pos % world_size
        rank = slot if block % 2 == 0 else (world_size - 1 - slot)
        buckets[rank].append(idx)

    bal_loads = [sum(lengths[i] for i in b) for b in buckets]
    imb_after = (max(bal_loads) - min(bal_loads)) / max(mean_load, 1.0)
    return buckets, imb_before, imb_after


def pad_2d(rows: list[list[float]], dtype: Any, pad_val: float = 0.0) -> np.ndarray:
    max_len = max(len(r) for r in rows)
    arr = np.full((len(rows), max_len), pad_val, dtype=dtype)
    for i, r in enumerate(rows):
        arr[i, : len(r)] = r
    return arr


def main() -> None:
    parser = argparse.ArgumentParser(description="2026 Frontier 1+1+2 Async Agentic RL Trainer.")
    parser.add_argument("--actor-model", default="/data/models/Qwen3-4B")
    parser.add_argument("--teacher-model", default="/data/models/Qwen3-14B-AWQ")
    parser.add_argument("--train-jsonl", default="/data/datasets/processed/train_hotpot_musique.jsonl")
    parser.add_argument("--val-jsonl", default="", help="Optional val JSONL for periodic online mini-eval")
    parser.add_argument("--eval-every", type=int, default=50, help="Run mini-val every N steps (0=off)")
    parser.add_argument("--eval-samples-per-ds", type=int, default=50, help="Samples per dataset in mini-val")
    parser.add_argument("--eval-temperature", type=float, default=0.6, help="Mini-val sampling temperature (Qwen3 recommends 0.6)")
    parser.add_argument("--rollout-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--teacher-url", default="http://127.0.0.1:8100/v1")
    parser.add_argument("--retrieval-url", default="http://127.0.0.1:8080")
    parser.add_argument("--output-dir", default="/data/outputs/train_frontier_1_1_2")
    parser.add_argument("--ckpt-dir", default="/data/checkpoints/frontier_1_1_2")
    parser.add_argument("--resume-from-lora", default="", help="Optional existing LoRA adapter dir to resume")
    parser.add_argument("--total-steps", type=int, default=120)
    parser.add_argument("--prompts-per-step", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--rollout-workers", type=int, default=24)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=6144)
    parser.add_argument("--max-turn-tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--kl-coef", type=float, default=0.01, help="Zero-VRAM Reference Policy k3 KL anchor weight (0=off)")
    parser.add_argument("--max-grad-skip", type=float, default=5.0, help="Skip optimizer step if grad_norm exceeds this (0=off)")
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--loss-mode", choices=["dapo", "gspo"], default="dapo")
    parser.add_argument("--correction-mode", choices=["icepop", "tis", "raw"], default="icepop")
    parser.add_argument("--icepop-low", type=float, default=0.5)
    parser.add_argument("--tis-cap", type=float, default=2.0)
    parser.add_argument("--max-staleness", type=int, default=2)
    parser.add_argument("--opd-mode", choices=["opdvr_gated", "advantage_shaping", "off"], default="opdvr_gated")
    parser.add_argument(
        "--opd-correctness-mode",
        choices=["em", "em_or_f1_0.5"],
        default="em",
        help="Strict verifiable correctness rule for OPDVR ReLU gating (default: em >= 1.0)",
    )
    parser.add_argument("--opd-weight-init", type=float, default=0.25)
    parser.add_argument("--opd-weight-final", type=float, default=0.05)
    parser.add_argument("--reward-mode", choices=["gca", "qa"], default="gca")
    parser.add_argument("--final-turn-prompt", action="store_true", default=True)
    parser.add_argument("--no-final-turn-prompt", dest="final_turn_prompt", action="store_false")
    parser.add_argument("--dynamic-sampling", action="store_true", default=True)
    parser.add_argument("--no-dynamic-sampling", dest="dynamic_sampling", action="store_false")
    parser.add_argument("--async-prefetch", type=int, default=2, help="0=sync, >=1=async prefetch")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--merge-final", action="store_true", default=True)
    parser.add_argument("--no-merge-final", dest="merge_final", action="store_false")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Initialize DDP on GPU 2 & GPU 3 (passed via CUDA_VISIBLE_DEVICES=2,3)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    is_main = local_rank == 0

    torch.manual_seed(args.seed + local_rank)
    np.random.seed(args.seed + local_rank)

    out_dir = Path(args.output_dir)
    ckpt_dir = Path(args.ckpt_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"=== Starting 2026 Frontier V2 1+1+2 Trainer (world_size={world_size}, "
            f"loss={args.loss_mode}, corr={args.correction_mode}, opd={args.opd_mode}, "
            f"reward={args.reward_mode}, r={args.lora_rank}, turns={args.max_turns}, "
            f"seq={args.max_seq_len}, steps={args.total_steps}, final_turn={args.final_turn_prompt}) ===",
            flush=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(args.actor_model)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.actor_model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    if args.resume_from_lora:
        peft_model = PeftModel.from_pretrained(base_model, args.resume_from_lora, is_trainable=True)
        if is_main:
            print(f"  -> resumed trainable LoRA weights from {args.resume_from_lora}", flush=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        peft_model = get_peft_model(base_model, lora_cfg)
    if is_main:
        peft_model.print_trainable_parameters()

    model: Any = (
        torch.nn.parallel.DistributedDataParallel(peft_model, device_ids=[local_rank])
        if world_size > 1
        else peft_model
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )

    def _lr_lambda(step_idx: int) -> float:
        warmup = max(0, args.warmup_steps)
        min_ratio = max(0.0, min(1.0, args.min_lr / max(args.lr, 1e-12)))
        if warmup > 0 and step_idx < warmup:
            return 0.1 + 0.9 * (step_idx + 1) / warmup
        denom = max(1, args.total_steps - warmup)
        progress = min(1.0, max(0.0, (step_idx - warmup) / denom))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    policy_state: PolicyVersionState | None = None
    producer: AsyncRolloutProducer | None = None
    retrieval_client: ResilientRetrievalClient | None = None
    val_grouped: dict[str, list[dict[str, Any]]] | None = None
    val_metrics_path = out_dir / "val_metrics.jsonl"
    best_val_gem = -1.0
    best_val_em = -1.0
    best_step = 0

    if is_main:
        prompts = load_train_prompts(Path(args.train_jsonl), seed=args.seed)
        policy_state = PolicyVersionState(args.actor_model, args.rollout_url)
        if args.resume_from_lora:
            init_sync = policy_state.publish_lora(0, args.resume_from_lora)
            print(f"  -> published resumed LoRA to GPU 0 vLLM in {init_sync:.2f}s", flush=True)
        if args.val_jsonl and args.eval_every > 0 and Path(args.val_jsonl).exists():
            val_grouped = load_val_subset(Path(args.val_jsonl), max_per_ds=args.eval_samples_per_ds)
            tot_val = sum(len(v) for v in val_grouped.values())
            print(f"  -> loaded {tot_val} online validation samples across {list(val_grouped.keys())}", flush=True)
        retrieval_client = ResilientRetrievalClient(
            inner=HTTPRetrievalClient(args.retrieval_url, timeout=15.0),
            max_cache_size=32768,
            max_retries=3,
            backoff_s=0.1,
        )
        teacher_client = (
            OPDTeacherClient(base_url=args.teacher_url, model=args.teacher_model, max_workers=8)
            if args.opd_mode != "off"
            else None
        )
        producer = AsyncRolloutProducer(
            prompts=prompts,
            tokenizer=tokenizer,
            policy_state=policy_state,
            rollout_vllm_url=args.rollout_url,
            retrieval_client=retrieval_client,
            teacher_client=teacher_client,
            prompts_per_step=args.prompts_per_step,
            group_size=args.group_size,
            rollout_workers=args.rollout_workers,
            max_turns=args.max_turns,
            max_seq_len=args.max_seq_len,
            max_turn_tokens=args.max_turn_tokens,
            temperature=args.temperature,
            reward_mode=args.reward_mode,
            final_turn_prompt=args.final_turn_prompt,
            prefetch_batches=max(1, args.async_prefetch),
        )
        if args.async_prefetch > 0:
            producer.start()

    opd_cfg = OPDConfig(
        mode="opdvr_gated" if args.opd_mode == "opdvr_gated" else "advantage_shaping",
        rlvr_weight=1.0,
        opd_weight_init=args.opd_weight_init,
        opd_weight_final=args.opd_weight_final,
        anneal_schedule="cosine",
        total_steps=max(1, args.total_steps),
        delta_clip=5.0,
    )
    metrics_path = out_dir / "metrics.jsonl"

    try:
        for step in range(1, args.total_steps + 1):
            t_step0 = time.perf_counter()

            # 1. Rank 0 fetches next rollout batch (async queue or sync) and runs CPU-side RL prep
            step_payload: list[Any] = [None]
            if is_main:
                assert producer is not None
                raw_or_exc = (
                    producer.queue.get() if args.async_prefetch > 0 else producer._next_batch()
                )
                if isinstance(raw_or_exc, BaseException):
                    raise RuntimeError(f"AsyncRolloutProducer failed: {raw_or_exc}") from raw_or_exc
                raw_batch = raw_or_exc
                rewards = np.array([t.reward for t in raw_batch], dtype=np.float64)
                resp_lens = np.array([len(t.token_ids) - t.prompt_len for t in raw_batch], dtype=np.float64)
                group_ids = np.array([t.group_id for t in raw_batch], dtype=np.int64)

                shaped_rewards = apply_overlong_penalty(
                    rewards,
                    resp_lens,
                    max_response_length=args.max_seq_len,
                    buffer_tokens=512,
                    penalty_factor=0.3,
                )
                seq_adv, grp_stats = compute_group_advantages(shaped_rewards, group_ids)

                # Dynamic sampling filter + staleness filter
                obs_2d_all = pad_2d([t.obs_mask for t in raw_batch], np.float64, 0.0)
                ver_2d_all = pad_2d([t.policy_versions for t in raw_batch], np.int64, -1)
                stale_rep = filter_by_staleness(
                    ver_2d_all, obs_2d_all, current_train_step=step - 1, max_staleness=args.max_staleness
                )
                if args.dynamic_sampling:
                    ds_keep, ds_stats = filter_dynamic_sampling(shaped_rewards, group_ids, min_std=1e-4)
                else:
                    ds_keep = np.ones(len(raw_batch), dtype=bool)
                    ds_stats = {"kept_group_frac": 1.0}

                has_active = np.array([sum(t.obs_mask) > 0 for t in raw_batch], dtype=bool)
                kept_indices, ds_fallback_used = select_kept_indices(
                    stale_keep=stale_rep.keep_mask,
                    ds_keep=ds_keep,
                    has_active=has_active,
                    world_size=world_size,
                )

                kept_trajs = [raw_batch[i] for i in kept_indices]
                kept_adv = seq_adv[kept_indices]
                kept_correct = compute_opdvr_correctness_mask(
                    ems=np.array([raw_batch[i].em for i in kept_indices], dtype=np.float64),
                    f1s=np.array([raw_batch[i].f1 for i in kept_indices], dtype=np.float64),
                    mode=args.opd_correctness_mode,
                )

                lengths = [len(t.token_ids) for t in kept_trajs]
                buckets, imb_before, imb_after = snake_balance_indices(lengths, world_size)

                step_stats = {
                    "step": step,
                    "batch_raw": len(raw_batch),
                    "batch_kept": len(kept_trajs),
                    "ds_fallback_used": bool(ds_fallback_used),
                    "opd_correct_frac": float(np.mean(kept_correct)) if len(kept_correct) > 0 else 0.0,
                    "reward_mean": float(np.mean(rewards)),
                    "em_mean": float(np.mean([t.em for t in raw_batch])),
                    "f1_mean": float(np.mean([t.f1 for t in raw_batch])),
                    "evid_cov": float(np.mean([t.evidence_covered for t in raw_batch])),
                    "grounded_em": float(np.mean([t.grounded_em for t in raw_batch])),
                    "dup_call_rate": float(np.mean([t.dup_call_rate for t in raw_batch])),
                    "format_rate": float(np.mean([1.0 if t.format_valid else 0.0 for t in raw_batch])),
                    "avg_turns": float(np.mean([t.num_turns for t in raw_batch])),
                    "avg_search": float(np.mean([t.num_search for t in raw_batch])),
                    "avg_browse": float(np.mean([t.num_browse for t in raw_batch])),
                    "zero_var_group_frac": grp_stats["zero_var_group_frac"],
                    "ds_kept_group_frac": ds_stats["kept_group_frac"],
                    "staleness_mean": stale_rep.staleness_mean,
                    "staleness_drop_frac": stale_rep.dropped_fraction,
                    "imb_before": imb_before,
                    "imb_after": imb_after,
                    "total_tokens": int(sum(lengths)),
                }

                # Pack lightweight dicts for broadcast across ranks
                packed_per_rank: list[list[dict[str, Any]]] = []
                for r in range(world_size):
                    r_list = []
                    for bi in buckets[r]:
                        tr = kept_trajs[bi]
                        r_list.append(
                            {
                                "token_ids": tr.token_ids,
                                "obs_mask": tr.obs_mask,
                                "rollout_logprobs": tr.rollout_logprobs,
                                "teacher_logprobs": tr.teacher_logprobs,
                                "seq_adv": float(kept_adv[bi]),
                                "correct": bool(kept_correct[bi]),
                            }
                        )
                    packed_per_rank.append(r_list)
                step_payload[0] = (packed_per_rank, step_stats)

            if is_main:
                print(
                    f"  [Step {step}] broadcasting {step_stats['batch_kept']} kept trajectories to {world_size} GPUs...",
                    flush=True,
                )
            if world_size > 1:
                dist.broadcast_object_list(step_payload, src=0)
            packed_per_rank, step_stats = step_payload[0]
            my_items: list[dict[str, Any]] = packed_per_rank[local_rank]

            if not my_items:
                if is_main:
                    print(f"[WARN] Step {step}: 0 valid active trajectories in batch; skipping update.", flush=True)
                continue

            # 2. Recompute exact old_log_probs (and zero-VRAM frozen ref_log_probs if kl_coef > 0)
            t_old0 = time.perf_counter()
            peft_model.eval()
            old_lps_list: list[np.ndarray] = []
            ref_lps_list: list[np.ndarray] = []
            with torch.no_grad():
                for item in my_items:
                    ids_t = torch.tensor([item["token_ids"]], dtype=torch.long, device=device)
                    lp = compute_token_logprobs(peft_model, ids_t)[0].cpu().numpy()
                    old_lps_list.append(lp)
                if args.kl_coef > 0.0:
                    with peft_model.disable_adapter():
                        for item in my_items:
                            ids_t = torch.tensor([item["token_ids"]], dtype=torch.long, device=device)
                            rlp = compute_token_logprobs(peft_model, ids_t)[0].cpu().numpy()
                            ref_lps_list.append(rlp)
            if is_main and step == 1:
                print(
                    f"  [Step 1] old_log_probs{' + ref_log_probs' if args.kl_coef > 0 else ''} "
                    f"done in {time.perf_counter() - t_old0:.1f}s ({len(my_items)} seqs/rank)",
                    flush=True,
                )

            # Build per-rank 2D arrays for exact IcePop / TIS & OPDVR calculation
            old_2d = pad_2d([x.tolist() for x in old_lps_list], np.float64, 0.0)
            roll_2d = pad_2d([x["rollout_logprobs"] for x in my_items], np.float64, 0.0)
            teach_2d = pad_2d([x["teacher_logprobs"] for x in my_items], np.float64, 0.0)
            mask_2d = pad_2d([x["obs_mask"] for x in my_items], np.float64, 0.0)
            adv_1d = np.array([x["seq_adv"] for x in my_items], dtype=np.float64)
            corr_1d = np.array([x["correct"] for x in my_items], dtype=bool)

            # TIS / IcePop / Raw IS rollout correction
            if args.correction_mode == "icepop":
                tis_cfg = TISConfig(
                    mode="icepop",
                    lower_bound=args.icepop_low,
                    truncation_cap=args.tis_cap,
                    level="sequence_geo" if args.loss_mode == "gspo" else "token",
                )
            elif args.correction_mode == "tis":
                tis_cfg = TISConfig(
                    mode="tis",
                    truncation_cap=args.tis_cap,
                    level="sequence_geo" if args.loss_mode == "gspo" else "token",
                )
            else:
                tis_cfg = TISConfig(
                    mode="tis",
                    truncation_cap=1e6,
                    level="sequence_geo" if args.loss_mode == "gspo" else "token",
                )
            tis_out = compute_tis_weights(old_2d, roll_2d, mask_2d, tis_cfg)

            # OPDVR (ReLU Correctness Gating) or standard OPD or pure RLVR
            if args.opd_mode != "off":
                opd_out = compute_opd_rlvr_advantages(
                    rlvr_advantages=adv_1d,
                    student_old_logprobs=old_2d,
                    teacher_logprobs=teach_2d,
                    obs_mask=mask_2d,
                    step=step - 1,
                    config=opd_cfg,
                    trajectory_correct=corr_1d,
                )
                token_adv_2d = opd_out.combined_advantages
                opd_gate_zero = opd_out.opdvr_gated_zero_frac
                opd_rev_kl = opd_out.mean_reverse_kl
                opd_w = opd_out.current_opd_weight
            else:
                token_adv_2d = np.where(mask_2d > 0.0, adv_1d[:, None], 0.0)
                opd_gate_zero = 0.0
                opd_rev_kl = 0.0
                opd_w = 0.0

            # 3. Micro-batched forward + backward (microbatch=1 -> tiny VRAM footprint!)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            total_active_local = max(1.0, float(np.sum(mask_2d > 0.0)))
            step_loss_val = 0.0
            step_kl_ref_val = 0.0

            for idx_item, item in enumerate(my_items):
                L = len(item["token_ids"])
                ids_t = torch.tensor([item["token_ids"]], dtype=torch.long, device=device)
                mask_t = torch.tensor(item["obs_mask"], dtype=torch.float32, device=device)
                old_lp_t = torch.tensor(old_lps_list[idx_item], dtype=torch.float32, device=device)
                adv_t = torch.tensor(token_adv_2d[idx_item, :L], dtype=torch.float32, device=device)

                sync_ctx = (
                    model.no_sync()
                    if (world_size > 1 and idx_item < len(my_items) - 1)
                    else contextlib.nullcontext()
                )
                with sync_ctx:
                    new_lp_t = compute_token_logprobs(model, ids_t)[0]  # [L]
                    active_t = mask_t > 0.0

                    if args.loss_mode == "gspo":
                        active_cnt = mask_t.sum().clamp(min=1.0)
                        seq_log_r = ((new_lp_t - old_lp_t) * mask_t).sum() / active_cnt
                        seq_log_r = torch.clamp(seq_log_r, -20.0, 20.0)
                        seq_r = torch.exp(seq_log_r)
                        seq_adv = (adv_t * mask_t).sum() / active_cnt
                        clipped_r = torch.clamp(seq_r, 1.0 - 3e-4, 1.0 + 4e-4)
                        seq_loss = -torch.minimum(seq_r * seq_adv, clipped_r * seq_adv)
                        seq_w = float(tis_out.weights[idx_item]) if tis_out.weights.ndim == 1 else 1.0
                        pg_loss_i = (seq_loss * seq_w) / len(my_items)
                    else:
                        # DAPO Clip-Higher (0.2 / 0.28) + Token-Mean + IcePop/TIS token weights
                        log_r = torch.where(active_t, new_lp_t - old_lp_t, torch.zeros_like(new_lp_t))
                        log_r = torch.clamp(log_r, -20.0, 20.0)
                        ratio = torch.where(active_t, torch.exp(log_r), torch.zeros_like(new_lp_t))
                        clipped_r = torch.clamp(ratio, 1.0 - 0.2, 1.0 + 0.28)
                        surr = -torch.minimum(ratio * adv_t, clipped_r * adv_t)
                        w_t = torch.tensor(tis_out.weights[idx_item, :L], dtype=torch.float32, device=device)
                        tok_loss = torch.where(active_t, surr * w_t, torch.zeros_like(surr))
                        pg_loss_i = tok_loss.sum() / total_active_local

                    if args.kl_coef > 0.0 and ref_lps_list:
                        ref_lp_t = torch.tensor(ref_lps_list[idx_item], dtype=torch.float32, device=device)
                        # Schulman k3 unbiased non-negative KL(pi_theta || pi_ref) strictly on obs_mask == 1
                        kl_diff = torch.clamp(ref_lp_t - new_lp_t, -20.0, 20.0)
                        k3_kl = torch.exp(kl_diff) - kl_diff - 1.0
                        kl_loss_i = torch.where(active_t, k3_kl, torch.zeros_like(k3_kl)).sum() / total_active_local
                        loss_i = pg_loss_i + args.kl_coef * kl_loss_i
                        step_kl_ref_val += float(kl_loss_i.detach().item())
                    else:
                        loss_i = pg_loss_i

                    loss_i.backward()
                    step_loss_val += float(loss_i.detach().item())

            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            current_lr = float(optimizer.param_groups[0]["lr"])
            skip_update = args.max_grad_skip > 0.0 and (
                (not math.isfinite(grad_norm)) or (grad_norm > args.max_grad_skip)
            )
            if skip_update:
                optimizer.zero_grad(set_to_none=True)
                if is_main:
                    print(
                        f"  [WARN] Step {step}: grad_norm={grad_norm:.3f} exceeded max_grad_skip={args.max_grad_skip}; "
                        "skipping optimizer.step() to prevent collapse!",
                        flush=True,
                    )
            else:
                optimizer.step()
                scheduler.step()
            if is_main and step == 1:
                print(
                    f"  [Step 1] backward + optimizer.step done (grad_norm={grad_norm:.3f}, kl_ref={step_kl_ref_val:.4f}, lr={current_lr:.2e}); "
                    "syncing LoRA to GPU 0...",
                    flush=True,
                )

            # 4. Publish updated LoRA weights to GPU 0 vLLM (~0.4s hot-swap, zero restart!)
            sync_s = 0.0
            if is_main:
                assert policy_state is not None
                if not skip_update:
                    lora_shm = f"/dev/shm/{policy_state._run_tag}_v{step}"
                    peft_model.save_pretrained(lora_shm)
                    sync_s = policy_state.publish_lora(step, lora_shm)

                wall_s = time.perf_counter() - t_step0
                tok_per_s = step_stats["total_tokens"] / max(wall_s, 1e-6)
                record = {
                    **step_stats,
                    "loss": step_loss_val,
                    "kl_ref": step_kl_ref_val,
                    "grad_norm": grad_norm,
                    "step_skipped_grad": bool(skip_update),
                    "lr": current_lr,
                    "tis/kl_rollout_to_train": tis_out.kl_rollout_to_train,
                    "tis/mean_abs_logp_diff": tis_out.mean_abs_logp_diff,
                    "tis/ess_ratio": tis_out.ess_ratio,
                    "tis/clip_fraction": tis_out.clip_fraction,
                    "tis/masked_low_fraction": tis_out.masked_low_fraction,
                    "tis/masked_high_fraction": tis_out.masked_high_fraction,
                    "tis/ratio_p99": tis_out.ratio_p99,
                    "tis/ratio_max": tis_out.ratio_max,
                    "opd/weight": opd_w,
                    "opd/mean_reverse_kl": opd_rev_kl,
                    "opd/opdvr_gated_zero_frac": opd_gate_zero,
                    "sys/tokens_per_sec": tok_per_s,
                    "sys/weight_sync_s": sync_s,
                    "sys/step_wall_s": wall_s,
                }
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(record, ensure_ascii=False) + "\n")

                print(
                    f"[Step {step:3d}/{args.total_steps}] "
                    f"Rew={record['reward_mean']:.3f} EM={record['em_mean']:.3f} "
                    f"GEM={record['grounded_em']:.3f} Evid={record['evid_cov']:.3f} "
                    f"Fmt={record['format_rate']*100:.0f}% Dup={record['dup_call_rate']*100:.1f}% "
                    f"S/B={record['avg_search']:.2f}/{record['avg_browse']:.2f} | "
                    f"ESS={tis_out.ess_ratio:.3f} TIM_L1={tis_out.mean_abs_logp_diff:.3f} "
                    f"KL={step_kl_ref_val:.3f} Grad={grad_norm:.2f} LR={current_lr:.1e} | "
                    f"OPD_gate={opd_gate_zero:.2f} Imb={step_stats['imb_before']*100:.1f}%->{step_stats['imb_after']*100:.1f}% "
                    f"Sync={sync_s:.2f}s {tok_per_s:.0f}tok/s ({wall_s:.1f}s)",
                    flush=True,
                )

                if step % args.save_every == 0 or step == args.total_steps:
                    save_path = ckpt_dir / f"step_{step:04d}"
                    peft_model.save_pretrained(save_path)
                    print(f"  -> saved LoRA checkpoint to {save_path}", flush=True)

                if (
                    val_grouped is not None
                    and retrieval_client is not None
                    and args.eval_every > 0
                    and (step % args.eval_every == 0 or step == args.total_steps)
                ):
                    _, active_model = policy_state.current()
                    val_res = run_online_mini_eval(
                        val_grouped=val_grouped,
                        rollout_vllm_url=args.rollout_url,
                        active_model_name=active_model,
                        retrieval_client=retrieval_client,
                        max_turns=args.max_turns,
                        final_turn_prompt=args.final_turn_prompt,
                        temperature=args.eval_temperature,
                        top_p=0.95,
                        workers=16,
                    )
                    val_res["step"] = step
                    with val_metrics_path.open("a", encoding="utf-8") as vf:
                        vf.write(json.dumps(val_res, ensure_ascii=False) + "\n")
                    ds_brief = " ".join(
                        f"{d[:4]}={v['em']:.3f}/{v['grounded_em']:.3f}"
                        for d, v in val_res["per_dataset"].items()
                    )
                    print(
                        f"  [MiniVal Step {step:3d}] Macro EM={val_res['macro_em']:.3f} "
                        f"GEM={val_res['macro_grounded_em']:.3f} Fmt={val_res['macro_format']*100:.1f}% "
                        f"Dup={val_res['macro_dup_call_rate']*100:.1f}% ({val_res['elapsed_s']:.1f}s) | {ds_brief}",
                        flush=True,
                    )
                    is_better = (val_res["macro_grounded_em"] > best_val_gem) or (
                        val_res["macro_grounded_em"] == best_val_gem and val_res["macro_em"] > best_val_em
                    )
                    if is_better:
                        best_val_gem = val_res["macro_grounded_em"]
                        best_val_em = val_res["macro_em"]
                        best_step = step
                        best_dir = ckpt_dir / "best_lora"
                        peft_model.save_pretrained(best_dir)
                        print(
                            f"  ⭐ New best validation (step={step}, Macro GEM={best_val_gem:.3f}, EM={best_val_em:.3f}) -> {best_dir}",
                            flush=True,
                        )

            if world_size > 1:
                dist.barrier()

        # Stop background producer BEFORE merging or shutting down process group to prevent daemon tracebacks
        if producer is not None:
            producer.stop(join_timeout=5.0)
            producer = None

        if is_main and args.merge_final:
            merged_dir = ckpt_dir / "merged_final"
            print(f"=== Merging final LoRA adapter into standalone HF model -> {merged_dir} ===", flush=True)
            merged = peft_model.merge_and_unload()
            merged.save_pretrained(merged_dir)
            tokenizer.save_pretrained(merged_dir)
            print(f"✅ Merged model saved at {merged_dir}", flush=True)
            if best_step > 0:
                print(
                    f"ℹ️  Best online mini-val was at step {best_step} "
                    f"(Macro GEM={best_val_gem:.3f}, EM={best_val_em:.3f}; adapter saved at {ckpt_dir / 'best_lora'})",
                    flush=True,
                )

        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()
    finally:
        if producer is not None:
            producer.stop(join_timeout=3.0)
        if retrieval_client is not None:
            retrieval_client.close()


if __name__ == "__main__":
    main()
