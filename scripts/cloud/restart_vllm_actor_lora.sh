#!/usr/bin/env bash
# Restart GPU 0 vLLM with runtime LoRA hot-swapping enabled for 0.2s async weight sync!
set -euo pipefail

pkill -f "vllm serve /data/models/Qwen3-4B" || true
sleep 2

export CUDA_VISIBLE_DEVICES=0
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=1

nohup vllm serve /data/models/Qwen3-4B \
    --host 127.0.0.1 --port 8000 \
    --max-model-len 6144 \
    --gpu-memory-utilization 0.80 \
    --enable-prefix-caching \
    --enable-lora \
    --max-lora-rank 32 \
    --max-loras 4 \
    --disable-log-requests \
    > /data/logs/vllm_actor_lora.log 2>&1 &

for i in $(seq 1 60); do
    if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/models', timeout=2)" 2>/dev/null; then
        echo "✅ GPU 0 vLLM (LoRA hot-swap enabled) ready on port 8000!"
        exit 0
    fi
    sleep 2
done
echo "❌ GPU 0 vLLM failed to start; check /data/logs/vllm_actor_lora.log" >&2
exit 1
