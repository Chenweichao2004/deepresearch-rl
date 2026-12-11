#!/usr/bin/env bash
# Merge veRL v0.7.0 unmerged LoRA adapter (hf_final/lora_adapter) into Qwen3-4B,
# verify non-zero weight delta, run aligned 1,377-question eval, and generate
# the true LoRA vs Full-Param report + 1,177-question holdout McNemar/Bootstrap stats.
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
ENV_DIR="${ENV_DIR:-/data/conda_envs/verl}"
PY="${ENV_DIR}/bin/python"
BASE_MODEL="${BASE_MODEL:-/data/models/Qwen3-4B}"
LORA_ALPHA="${LORA_ALPHA:-128}"
ADAPTER_DIR="${ADAPTER_DIR:-/data/checkpoints/verl_ctrl/verl_lora_r64/hf_final/lora_adapter}"
MERGED_DIR="${MERGED_DIR:-/data/checkpoints/verl_ctrl/verl_lora_r64/hf_merged}"
EVAL_DIR="${EVAL_DIR:-/data/outputs/verl_ctrl/eval_verl_lora_r64_merged_t8_T0p6}"
FULL_EVAL_DIR="${FULL_EVAL_DIR:-/data/outputs/verl_ctrl/eval_verl_fullparam_t8_T0p6}"
INIT_EVAL_DIR="${INIT_EVAL_DIR:-/data/outputs/eval_qwen3_4b_initial_t8_T0p6}"
BM25_DB="${BM25_DB:-/data/indexes/wiki_bm25.db}"

# 1. Ensure BM25 server is healthy on port 8080
if ! python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2)" 2>/dev/null; then
    echo "=== Starting local BM25 retrieval service (port 8080) ==="
    nohup env MALLOC_ARENA_MAX=2 PYTHONPATH="${REPO_DIR}/src" python3 "${REPO_DIR}/scripts/start_retrieval_server.py" \
        --index "${BM25_DB}" --host 127.0.0.1 --port 8080 --cache-mb 32 \
        > /data/logs/bm25_server.log 2>&1 &
    for i in $(seq 1 30); do
        if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2)" 2>/dev/null; then
            echo "✅ BM25 server ready on port 8080"
            break
        fi
        sleep 1
    done
fi

# 2. Merge LoRA adapter into Qwen3-4B and assert non-zero delta
if [[ ! -f "${ADAPTER_DIR}/adapter_model.safetensors" ]]; then
    echo "❌ Missing LoRA adapter at ${ADAPTER_DIR}/adapter_model.safetensors" >&2
    exit 1
fi

echo "=== [1/4] Merging LoRA adapter (lora_alpha=${LORA_ALPHA}) -> ${MERGED_DIR} ==="
rm -rf "${MERGED_DIR}"
"${PY}" - "${BASE_MODEL}" "${ADAPTER_DIR}" "${MERGED_DIR}" "${LORA_ALPHA}" << 'PYEOF'
import json
import sys
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_dir, adapter_dir, out_dir, target_alpha = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])

# Fix upstream veRL v0.7.0 model_merger bug where adapter_config.json is saved with lora_alpha=0
cfg_path = Path(adapter_dir) / "adapter_config.json"
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
if not cfg.get("lora_alpha"):
    print(f"⚠️ Patching upstream veRL model_merger bug: adapter_config.json lora_alpha {cfg.get('lora_alpha')} -> {target_alpha}", flush=True)
    cfg["lora_alpha"] = target_alpha
    cfg_path.write_text(json.dumps(cfg, indent=4), encoding="utf-8")

tok = AutoTokenizer.from_pretrained(base_dir)
base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, device_map="cpu")
ref_w = base.model.layers[0].self_attn.q_proj.weight.detach().clone()
merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
diff = (merged.model.layers[0].self_attn.q_proj.weight.detach() - ref_w).float().abs().max().item()
print(f"✅ Verified merged LoRA q_proj max_abs_diff = {diff:.6f} (r={cfg['r']}, alpha={cfg['lora_alpha']})", flush=True)
assert diff > 1e-5, f"Merge failed: weight delta too small ({diff})!"
merged.save_pretrained(out_dir, safe_serialization=True)
tok.save_pretrained(out_dir)
print(f"✅ Saved merged LoRA HF checkpoint -> {out_dir}", flush=True)
PYEOF

# 3. Serve merged LoRA checkpoint on GPU 0 (port 8000)
echo "=== [2/4] Starting vLLM on GPU 0 for merged LoRA ==="
"${ENV_DIR}/bin/ray" stop --force >/dev/null 2>&1 || true
pkill -f "vllm serve.*--port 8000" || true
sleep 2
nohup env CUDA_VISIBLE_DEVICES=0 "${ENV_DIR}/bin/vllm" serve "${MERGED_DIR}" \
    --host 127.0.0.1 --port 8000 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.85 \
    --enable-prefix-caching \
    --disable-log-requests \
    > /data/logs/vllm_eval_verl_lora_r64_merged.log 2>&1 &

READY=0
for i in $(seq 1 90); do
    if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/models', timeout=2)" 2>/dev/null; then
        READY=1
        echo "✅ vLLM serving merged LoRA ready on port 8000!"
        break
    fi
    sleep 2
done
if [[ "${READY}" != "1" ]]; then
    echo "❌ vLLM failed to start! Tail of /data/logs/vllm_eval_verl_lora_r64_merged.log:" >&2
    tail -n 40 /data/logs/vllm_eval_verl_lora_r64_merged.log >&2
    exit 1
fi

# 4. Run aligned 1,377-question evaluation
echo "=== [3/4] Running aligned 1,377-question eval on TRUE merged LoRA ==="
PYTHONPATH="${REPO_DIR}/src" python3 "${REPO_DIR}/scripts/run_cloud_eval.py" \
    --val-jsonl /data/datasets/processed/val_all_4benchmarks.jsonl \
    --retrieval-url http://127.0.0.1:8080 \
    --llm-base-url http://127.0.0.1:8000/v1 \
    --model "${MERGED_DIR}" \
    --model-label "veRL verl_lora_r64 merged (steps=60, seed=42)" \
    --workers 32 --max-turns 8 --temperature 0.6 --top-p 0.95 \
    --final-turn-prompt --resume \
    --output-dir "${EVAL_DIR}"

# 5. Generate true 3-way report + paired McNemar & Bootstrap 95% CI
echo "=== [4/4] Generating TRUE LoRA vs Full-Param Report & Paired Holdout Stats ==="
PYTHONPATH="${REPO_DIR}/src" python3 "${REPO_DIR}/scripts/analyze_results.py" \
    --eval "Qwen3-4B (Initial, t=8, T=0.6)=${INIT_EVAL_DIR}" \
    --eval "veRL FSDP2 LoRA r=64 (60s)=${EVAL_DIR}" \
    --eval "veRL FSDP2 Full-Param (60s)=${FULL_EVAL_DIR}" \
    --output /data/outputs/verl_ctrl/verl_lora_vs_full_report_true.md

PYTHONPATH="${REPO_DIR}/src" python3 "${REPO_DIR}/scripts/eval_holdout_and_paired.py" \
    --val-jsonl /data/datasets/processed/val_all_4benchmarks.jsonl \
    --base-dir "${EVAL_DIR}" \
    --cand-dir "${FULL_EVAL_DIR}" \
    --base-label "veRL FSDP2 LoRA r=64 (60s)" \
    --cand-label "veRL FSDP2 Full-Param (60s)" \
    --minival-per-ds 50 --sample-errors 40 \
    --output-dir /data/outputs/verl_ctrl/paired_lora_vs_full

PYTHONPATH="${REPO_DIR}/src" python3 "${REPO_DIR}/scripts/eval_holdout_and_paired.py" \
    --val-jsonl /data/datasets/processed/val_all_4benchmarks.jsonl \
    --base-dir "${INIT_EVAL_DIR}" \
    --cand-dir "${EVAL_DIR}" \
    --base-label "Qwen3-4B (Initial)" \
    --cand-label "veRL FSDP2 LoRA r=64 (60s)" \
    --minival-per-ds 50 --sample-errors 20 \
    --output-dir /data/outputs/verl_ctrl/paired_init_vs_lora

PYTHONPATH="${REPO_DIR}/src" python3 "${REPO_DIR}/scripts/eval_holdout_and_paired.py" \
    --val-jsonl /data/datasets/processed/val_all_4benchmarks.jsonl \
    --base-dir "${INIT_EVAL_DIR}" \
    --cand-dir "${FULL_EVAL_DIR}" \
    --base-label "Qwen3-4B (Initial)" \
    --cand-label "veRL FSDP2 Full-Param (60s)" \
    --minival-per-ds 50 --sample-errors 20 \
    --output-dir /data/outputs/verl_ctrl/paired_init_vs_full

pkill -f "vllm serve.*--port 8000" || true

echo ""
echo "==================== TRUE 3-WAY REPORT ===================="
cat /data/outputs/verl_ctrl/verl_lora_vs_full_report_true.md
echo ""
echo "==================== PAIRED: LORA vs FULL ===================="
cat /data/outputs/verl_ctrl/paired_lora_vs_full/holdout_paired_report.md
