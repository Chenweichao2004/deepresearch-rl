#!/usr/bin/env bash
# Launch Frozen Qwen3-14B OPDVR Teacher Logprob Service on GPU 1 (A100-SXM4-40GB)
#
# IMPORTANT for A100 (Ampere SM80):
#   A100 does NOT have native FP8 Tensor Cores. Use one of two A100-native modes:
#     - MODE=awq  (Default, recommended): Qwen/Qwen3-14B-AWQ (~10GB VRAM, native Marlin kernel, fast & ultra-safe)
#     - MODE=bf16 (Zero quant loss):      Qwen/Qwen3-14B     (~30GB VRAM, fits 40GB because prefill-only, max_num_seqs=4)
#     - MODE=fp8  (Only for H100/H800/4090)
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${TEACHER_GPU:-1}"
MODE="${TEACHER_MODE:-awq}"
PORT="${TEACHER_PORT:-8100}"

if [[ "$MODE" == "awq" ]]; then
    MODEL="${TEACHER_MODEL:-Qwen/Qwen3-14B-AWQ}"
    echo "Starting A100-40GB OPDVR Teacher ($MODEL, AWQ Marlin ~10GB VRAM) on GPU $CUDA_VISIBLE_DEVICES -> port $PORT"
    vllm serve "$MODEL" \
        --quantization awq_marlin \
        --dtype half \
        --tensor-parallel-size 1 \
        --host 127.0.0.1 \
        --port "$PORT" \
        --max-model-len 6144 \
        --max-num-seqs 16 \
        --gpu-memory-utilization 0.75 \
        --enable-prefix-caching \
        --disable-log-requests
elif [[ "$MODE" == "bf16" ]]; then
    MODEL="${TEACHER_MODEL:-Qwen/Qwen3-14B}"
    echo "Starting A100-40GB OPDVR Teacher ($MODEL, native BF16 prefill-only ~35GB VRAM) on GPU $CUDA_VISIBLE_DEVICES -> port $PORT"
    vllm serve "$MODEL" \
        --dtype bfloat16 \
        --tensor-parallel-size 1 \
        --host 127.0.0.1 \
        --port "$PORT" \
        --max-model-len 6144 \
        --max-num-seqs 4 \
        --gpu-memory-utilization 0.90 \
        --enable-prefix-caching \
        --disable-log-requests
elif [[ "$MODE" == "fp8" ]]; then
    MODEL="${TEACHER_MODEL:-Qwen/Qwen3-14B}"
    echo "Starting FP8 OPDVR Teacher ($MODEL, requires H100/H800/4090) on GPU $CUDA_VISIBLE_DEVICES -> port $PORT"
    vllm serve "$MODEL" \
        --quantization fp8 \
        --tensor-parallel-size 1 \
        --host 127.0.0.1 \
        --port "$PORT" \
        --max-model-len 6144 \
        --gpu-memory-utilization 0.85 \
        --enable-prefix-caching \
        --disable-log-requests
else
    echo "Unsupported TEACHER_MODE=$MODE (choose awq | bf16 | fp8)" >&2
    exit 1
fi
