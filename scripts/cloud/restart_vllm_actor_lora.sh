#!/usr/bin/env bash
# Restart GPU 0 vLLM with runtime LoRA hot-swapping enabled (supports r=64 & 8k context for V2!).
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/data/models/Qwen3-4B}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_LORA_RANK="${MAX_LORA_RANK:-64}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.82}"
PORT="${PORT:-8000}"

pkill -f "vllm serve.*--port ${PORT}" || pkill -f "vllm serve ${MODEL_PATH}" || true
sleep 2

mkdir -p /data/logs
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=1

nohup vllm serve "${MODEL_PATH}" \
    --host 127.0.0.1 --port "${PORT}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --gpu-memory-utilization "${GPU_MEM_UTIL}" \
    --enable-prefix-caching \
    --enable-lora \
    --max-lora-rank "${MAX_LORA_RANK}" \
    --max-loras 4 \
    --disable-log-requests \
    > /data/logs/vllm_actor_lora.log 2>&1 &

for i in $(seq 1 90); do
    if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/v1/models', timeout=2)" 2>/dev/null; then
        echo "✅ GPU 0 vLLM (LoRA r<=${MAX_LORA_RANK}, len=${MAX_MODEL_LEN}) ready on port ${PORT}!"
        exit 0
    fi
    sleep 2
done
echo "❌ GPU 0 vLLM failed to start; check /data/logs/vllm_actor_lora.log" >&2
exit 1
