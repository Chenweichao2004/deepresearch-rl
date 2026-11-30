#!/usr/bin/env bash
# Launch Frozen Qwen3-14B FP8 OPDVR Teacher Logprob Service on GPU 1 (40GB A800)
# Single-pass prefill logprob scoring only (~15GB weights, negligible KV cache, zero CPU RAM bloat).
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${TEACHER_GPU:-1}"
MODEL="${TEACHER_MODEL:-Qwen/Qwen3-14B}"
PORT="${TEACHER_PORT:-8100}"

echo "Starting Frozen FP8 OPDVR Teacher ($MODEL) on GPU $CUDA_VISIBLE_DEVICES -> port $PORT"

vllm serve "$MODEL" \
    --quantization fp8 \
    --tensor-parallel-size 1 \
    --host 127.0.0.1 \
    --port "$PORT" \
    --max-model-len 6144 \
    --gpu-memory-utilization 0.85 \
    --enable-prefix-caching \
    --disable-log-requests
