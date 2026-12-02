#!/usr/bin/env bash
# One-command idempotent startup for all 1+1+2 cloud services on 4xA100-SXM4-40GB:
#   - CPU (port 8080): SQLite FTS5 BM25 search + browse server (< 1.5GB RSS)
#   - GPU 0 (port 8000): Qwen3-4B vLLM Async Rollout (LoRA hot-swap r<=64, len=8192)
#   - GPU 1 (port 8100): Qwen3-14B-AWQ Frozen OPDVR Teacher (len=8192)
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
BM25_DB="${BM25_DB:-/data/indexes/wiki_bm25.db}"
ACTOR_MODEL="${ACTOR_MODEL:-/data/models/Qwen3-4B}"
TEACHER_MODEL="${TEACHER_MODEL:-/data/models/Qwen3-14B-AWQ}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_LORA_RANK="${MAX_LORA_RANK:-64}"

mkdir -p /data/logs

_check_http() {
    python3 -c "import urllib.request; urllib.request.urlopen('$1', timeout=2)" 2>/dev/null
}

echo "=== [1/3] Checking CPU BM25 Retrieval Server (port 8080, db=${BM25_DB}) ==="
if _check_http "http://127.0.0.1:8080/health"; then
    echo "✅ BM25 server already healthy on port 8080"
else
    if [[ ! -f "${BM25_DB}" ]]; then
        echo "❌ BM25 DB not found at ${BM25_DB}" >&2
        exit 1
    fi
    pkill -f "deepresearch_rl.retrieval.server" || true
    sleep 1
    nohup env PYTHONPATH="${REPO_DIR}/src" python3 -m deepresearch_rl.retrieval.server \
        --db "${BM25_DB}" \
        --host 127.0.0.1 --port 8080 \
        --cache-mb 1024 --mmap-mb 0 \
        > /data/logs/bm25_server.log 2>&1 &
    for i in $(seq 1 30); do
        if _check_http "http://127.0.0.1:8080/health"; then
            echo "✅ BM25 server ready on port 8080"
            break
        fi
        sleep 1
    done
    _check_http "http://127.0.0.1:8080/health" || { echo "❌ BM25 failed; see /data/logs/bm25_server.log" >&2; exit 1; }
fi

echo "=== [2/3] Checking GPU 0 Actor vLLM (port 8000, LoRA r<=${MAX_LORA_RANK}, len=${MAX_MODEL_LEN}) ==="
if _check_http "http://127.0.0.1:8000/v1/models"; then
    echo "✅ GPU 0 vLLM already healthy on port 8000 (use restart_vllm_actor_lora.sh to force restart)"
else
    MODEL_PATH="${ACTOR_MODEL}" MAX_MODEL_LEN="${MAX_MODEL_LEN}" MAX_LORA_RANK="${MAX_LORA_RANK}" \
        bash "${REPO_DIR}/scripts/cloud/restart_vllm_actor_lora.sh"
fi

echo "=== [3/3] Checking GPU 1 Teacher vLLM (port 8100, Qwen3-14B-AWQ, len=${MAX_MODEL_LEN}) ==="
if _check_http "http://127.0.0.1:8100/v1/models"; then
    echo "✅ GPU 1 Teacher vLLM already healthy on port 8100"
else
    pkill -f "vllm serve.*--port 8100" || true
    sleep 2
    nohup env CUDA_VISIBLE_DEVICES=1 vllm serve "${TEACHER_MODEL}" \
        --host 127.0.0.1 --port 8100 \
        --quantization awq_marlin \
        --max-model-len "${MAX_MODEL_LEN}" \
        --gpu-memory-utilization 0.85 \
        --enable-prefix-caching \
        --disable-log-requests \
        > /data/logs/vllm_teacher.log 2>&1 &
    for i in $(seq 1 120); do
        if _check_http "http://127.0.0.1:8100/v1/models"; then
            echo "✅ GPU 1 Teacher vLLM ready on port 8100"
            break
        fi
        sleep 2
    done
    _check_http "http://127.0.0.1:8100/v1/models" || { echo "❌ Teacher vLLM failed; see /data/logs/vllm_teacher.log" >&2; exit 1; }
fi

echo ""
echo "=== All 1+1+2 Services Ready! System Snapshot ==="
free -h
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
