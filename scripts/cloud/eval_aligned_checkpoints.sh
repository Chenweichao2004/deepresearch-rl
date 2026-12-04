#!/usr/bin/env bash
# Strictly aligned 4-benchmark evaluation (identical max_turns=8, final_turn_prompt=True,
# temperature=0.0, max_tokens=1024, same BM25 index) comparing:
#   1. Initial Qwen/Qwen3-4B (Official Instruct checkpoint, NOT Qwen3-4B-Base)
#   2. V2 merged_final (end-of-training checkpoint)
#   3. V2 best_lora (best online Mini-Val LoRA adapter, loaded directly without extra merge)
# And finally generates a full Markdown report including the 2x2 Retrieval vs Synthesis breakdown!
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
RUN_NAME="${RUN_NAME:-main_frontier_v2_1}"
MAX_TURNS="${MAX_TURNS:-8}"
TEMPERATURE="${TEMPERATURE:-0.6}"
TOP_P="${TOP_P:-0.95}"
WORKERS="${WORKERS:-32}"
BM25_DB="${BM25_DB:-/data/indexes/wiki_bm25.db}"

BASE_MODEL="/data/models/Qwen3-4B"
CKPT_DIR="/data/checkpoints/${RUN_NAME}"
MERGED_DIR="${CKPT_DIR}/merged_final"
BEST_LORA="${CKPT_DIR}/best_lora"

TEMP_TAG="${TEMPERATURE//./p}"
EVAL_INIT="/data/outputs/eval_qwen3_4b_initial_t${MAX_TURNS}_T${TEMP_TAG}"
EVAL_FINAL="/data/outputs/eval_${RUN_NAME}_merged_final_t${MAX_TURNS}_T${TEMP_TAG}"
EVAL_BEST="/data/outputs/eval_${RUN_NAME}_best_lora_t${MAX_TURNS}_T${TEMP_TAG}"
REPORT_OUT="/data/outputs/${RUN_NAME}/aligned_results_T${TEMP_TAG}.md"

mkdir -p /data/logs

_wait_vllm() {
    for i in $(seq 1 90); do
        if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/models', timeout=2)" 2>/dev/null; then
            return 0
        fi
        sleep 2
    done
    echo "❌ GPU 0 vLLM failed to start on port 8000" >&2
    return 1
}

# Ensure BM25 server is healthy on port 8080
if ! python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2)" 2>/dev/null; then
    nohup env PYTHONPATH="${REPO_DIR}/src" python3 "${REPO_DIR}/scripts/start_retrieval_server.py" \
        --index "${BM25_DB}" --host 127.0.0.1 --port 8080 --cache-mb 1024 \
        > /data/logs/bm25_server.log 2>&1 &
    sleep 3
fi

# 1. Serve Initial Qwen3-4B (+ best_lora module if available) on GPU 0
echo "=== [1/3] Serving Initial Qwen/Qwen3-4B (+ best_lora if present) on GPU 0 ==="
pkill -f "vllm serve.*--port 8000" || true
sleep 2

LORA_ARGS=()
if [[ -d "${BEST_LORA}" ]]; then
    LORA_ARGS=(--enable-lora --max-lora-rank 64 --lora-modules "best_lora=${BEST_LORA}")
fi

nohup env CUDA_VISIBLE_DEVICES=0 vllm serve "${BASE_MODEL}" \
    --host 127.0.0.1 --port 8000 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.85 \
    --enable-prefix-caching \
    --disable-log-requests \
    "${LORA_ARGS[@]}" \
    > /data/logs/vllm_aligned_eval.log 2>&1 &
_wait_vllm

echo "=== Evaluating Initial Qwen/Qwen3-4B (max_turns=${MAX_TURNS}, T=${TEMPERATURE}, final_turn_prompt=True) ==="
PYTHONPATH="${REPO_DIR}/src" python3 "${REPO_DIR}/scripts/run_cloud_eval.py" \
    --val-jsonl /data/datasets/processed/val_all_4benchmarks.jsonl \
    --retrieval-url http://127.0.0.1:8080 \
    --llm-base-url http://127.0.0.1:8000/v1 \
    --model "${BASE_MODEL}" \
    --model-label "Qwen3-4B (Official Instruct, Initial)" \
    --workers "${WORKERS}" \
    --max-turns "${MAX_TURNS}" \
    --temperature "${TEMPERATURE}" \
    --top-p "${TOP_P}" \
    --final-turn-prompt \
    --resume \
    --output-dir "${EVAL_INIT}"

if [[ -d "${BEST_LORA}" ]]; then
    echo "=== [2/3] Evaluating ${RUN_NAME} best_lora (max_turns=${MAX_TURNS}, T=${TEMPERATURE}) ==="
    PYTHONPATH="${REPO_DIR}/src" python3 "${REPO_DIR}/scripts/run_cloud_eval.py" \
        --val-jsonl /data/datasets/processed/val_all_4benchmarks.jsonl \
        --retrieval-url http://127.0.0.1:8080 \
        --llm-base-url http://127.0.0.1:8000/v1 \
        --model "best_lora" \
        --model-label "${RUN_NAME} (best_lora)" \
        --model-revision "$(basename "${BEST_LORA}")_$(stat -c %Y "${BEST_LORA}/adapter_model.safetensors" 2>/dev/null || echo 0)" \
        --workers "${WORKERS}" \
        --max-turns "${MAX_TURNS}" \
        --temperature "${TEMPERATURE}" \
        --top-p "${TOP_P}" \
        --final-turn-prompt \
        --resume \
        --output-dir "${EVAL_BEST}"
fi

# 3. Evaluate merged_final (reuse existing if already evaluated with matching config)
if [[ -d "${MERGED_DIR}" ]]; then
    echo "=== [3/3] Serving & Evaluating ${RUN_NAME} merged_final (T=${TEMPERATURE}) ==="
    pkill -f "vllm serve.*--port 8000" || true
    sleep 2
    nohup env CUDA_VISIBLE_DEVICES=0 vllm serve "${MERGED_DIR}" \
        --host 127.0.0.1 --port 8000 \
        --max-model-len 8192 \
        --gpu-memory-utilization 0.85 \
        --enable-prefix-caching \
        --disable-log-requests \
        > /data/logs/vllm_aligned_eval_merged.log 2>&1 &
    _wait_vllm

    PYTHONPATH="${REPO_DIR}/src" python3 "${REPO_DIR}/scripts/run_cloud_eval.py" \
        --val-jsonl /data/datasets/processed/val_all_4benchmarks.jsonl \
        --retrieval-url http://127.0.0.1:8080 \
        --llm-base-url http://127.0.0.1:8000/v1 \
        --model "${MERGED_DIR}" \
        --model-label "${RUN_NAME} (merged_final)" \
        --workers "${WORKERS}" \
        --max-turns "${MAX_TURNS}" \
        --temperature "${TEMPERATURE}" \
        --top-p "${TOP_P}" \
        --final-turn-prompt \
        --resume \
        --output-dir "${EVAL_FINAL}"
fi

echo "=== Generating Aligned Report + 2x2 Retrieval-vs-Synthesis Breakdown ==="
EVAL_ARGS=(--eval "Qwen3-4B (Initial, t=${MAX_TURNS})=${EVAL_INIT}")
[[ -f "/data/outputs/eval_frontier_1_1_2_step80/summary.json" ]] && \
    EVAL_ARGS+=(--eval "V1 (step80, t=6)=/data/outputs/eval_frontier_1_1_2_step80")
[[ -f "${EVAL_BEST}/summary.json" ]] && \
    EVAL_ARGS+=(--eval "V2 best_lora (t=${MAX_TURNS})=${EVAL_BEST}")
[[ -f "${EVAL_FINAL}/summary.json" ]] && \
    EVAL_ARGS+=(--eval "V2 merged_final (t=${MAX_TURNS})=${EVAL_FINAL}")

PYTHONPATH="${REPO_DIR}/src" python3 "${REPO_DIR}/scripts/analyze_results.py" \
    "${EVAL_ARGS[@]}" \
    --train-metrics "/data/outputs/${RUN_NAME}/metrics.jsonl" \
    --val-metrics "/data/outputs/${RUN_NAME}/val_metrics.jsonl" \
    --output "${REPORT_OUT}"

cat "${REPORT_OUT}"
