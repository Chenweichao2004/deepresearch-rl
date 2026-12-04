#!/usr/bin/env bash
# One-command V2 SOTA 1+1+2 Async Training + Automatic 1,377-Question 4-Benchmark Eval!
#
# Quick 3-step dry-run verification:
#   TOTAL_STEPS=3 EVAL_EVERY=0 SKIP_FINAL_EVAL=1 RUN_NAME=dryrun_v2 bash scripts/cloud/run_v2_mainline.sh
#
# Full V2 SOTA run (~7-9 hours on 4xA100-SXM4-40GB):
#   bash scripts/cloud/run_v2_mainline.sh
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
RUN_NAME="${RUN_NAME:-main_frontier_v2_1}"
TOTAL_STEPS="${TOTAL_STEPS:-150}"
PROMPTS_PER_STEP="${PROMPTS_PER_STEP:-12}"
GROUP_SIZE="${GROUP_SIZE:-8}"
ROLLOUT_WORKERS="${ROLLOUT_WORKERS:-32}"
MAX_TURNS="${MAX_TURNS:-8}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-6144}"
LORA_RANK="${LORA_RANK:-64}"
LORA_ALPHA="${LORA_ALPHA:-128}"
LR="${LR:-1e-5}"
MIN_LR="${MIN_LR:-1e-6}"
WARMUP_STEPS="${WARMUP_STEPS:-10}"
KL_COEF="${KL_COEF:-0.01}"
MAX_GRAD_SKIP="${MAX_GRAD_SKIP:-5.0}"
OPD_CORRECTNESS_MODE="${OPD_CORRECTNESS_MODE:-em}"
EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-0.6}"
SAVE_EVERY="${SAVE_EVERY:-25}"
EVAL_EVERY="${EVAL_EVERY:-30}"
EVAL_SAMPLES_PER_DS="${EVAL_SAMPLES_PER_DS:-50}"
RESUME_FROM_LORA="${RESUME_FROM_LORA:-}"
SKIP_FINAL_EVAL="${SKIP_FINAL_EVAL:-0}"
BM25_DB="${BM25_DB:-/data/indexes/wiki_bm25.db}"

OUT_DIR="/data/outputs/${RUN_NAME}"
CKPT_DIR="/data/checkpoints/${RUN_NAME}"
EVAL_DIR="/data/outputs/eval_${RUN_NAME}_final"
mkdir -p "${OUT_DIR}" "${CKPT_DIR}" /data/logs

echo "=================================================================="
echo " DeepResearch-RL V2.1 Mainline (${RUN_NAME})"
echo " Steps=${TOTAL_STEPS} | Batch=${PROMPTS_PER_STEP}x${GROUP_SIZE} | LoRA r=${LORA_RANK}/${LORA_ALPHA}"
echo " Turns=${MAX_TURNS} | SeqLen=${MAX_SEQ_LEN} | LR=${LR}->${MIN_LR} (warmup=${WARMUP_STEPS})"
echo " Ref-KL=${KL_COEF} | GradSkip=${MAX_GRAD_SKIP} | OPD=${OPD_CORRECTNESS_MODE} | EvalTemp=${EVAL_TEMPERATURE}"
echo " Online Mini-Val every ${EVAL_EVERY} steps (${EVAL_SAMPLES_PER_DS}/ds) | Save every ${SAVE_EVERY}"
echo "=================================================================="

# 1. Ensure BM25 + GPU 0 Actor (r=64, len=8192) + GPU 1 Teacher (14B-AWQ) are healthy
BM25_DB="${BM25_DB}" MAX_LORA_RANK="${LORA_RANK}" MAX_MODEL_LEN=8192 \
    bash "${REPO_DIR}/scripts/cloud/start_all_services.sh"

# 2. Launch 2xA100 DDP Learner on GPU 2 & GPU 3
EXTRA_ARGS=()
if [[ -n "${RESUME_FROM_LORA}" ]]; then
    EXTRA_ARGS+=(--resume-from-lora "${RESUME_FROM_LORA}")
fi

CUDA_VISIBLE_DEVICES=2,3 PYTHONPATH="${REPO_DIR}/src" \
torchrun --nproc_per_node=2 --master_port=29510 \
    "${REPO_DIR}/scripts/cloud/train_frontier_1_1_2.py" \
    --actor-model /data/models/Qwen3-4B \
    --teacher-model /data/models/Qwen3-14B-AWQ \
    --train-jsonl /data/datasets/processed/train_hotpot_musique.jsonl \
    --val-jsonl /data/datasets/processed/val_all_4benchmarks.jsonl \
    --eval-every "${EVAL_EVERY}" \
    --eval-samples-per-ds "${EVAL_SAMPLES_PER_DS}" \
    --eval-temperature "${EVAL_TEMPERATURE}" \
    --rollout-url http://127.0.0.1:8000/v1 \
    --teacher-url http://127.0.0.1:8100/v1 \
    --retrieval-url http://127.0.0.1:8080 \
    --output-dir "${OUT_DIR}" \
    --ckpt-dir "${CKPT_DIR}" \
    --total-steps "${TOTAL_STEPS}" \
    --prompts-per-step "${PROMPTS_PER_STEP}" \
    --group-size "${GROUP_SIZE}" \
    --rollout-workers "${ROLLOUT_WORKERS}" \
    --max-turns "${MAX_TURNS}" \
    --max-seq-len "${MAX_SEQ_LEN}" \
    --lr "${LR}" \
    --min-lr "${MIN_LR}" \
    --warmup-steps "${WARMUP_STEPS}" \
    --kl-coef "${KL_COEF}" \
    --max-grad-skip "${MAX_GRAD_SKIP}" \
    --lora-rank "${LORA_RANK}" \
    --lora-alpha "${LORA_ALPHA}" \
    --loss-mode dapo \
    --correction-mode icepop \
    --opd-mode opdvr_gated \
    --opd-correctness-mode "${OPD_CORRECTNESS_MODE}" \
    --reward-mode gca \
    --final-turn-prompt \
    --async-prefetch 2 \
    --save-every "${SAVE_EVERY}" \
    "${EXTRA_ARGS[@]}"

if [[ "${SKIP_FINAL_EVAL}" == "1" ]]; then
    echo "✅ Training finished (SKIP_FINAL_EVAL=1)."
    exit 0
fi

# 3. Serve merged_final on GPU 0 and run full 1,377-question 4-benchmark eval!
MERGED_DIR="${CKPT_DIR}/merged_final"
if [[ ! -d "${MERGED_DIR}" ]]; then
    echo "❌ Expected merged model at ${MERGED_DIR} not found!" >&2
    exit 1
fi

echo "=== Serving ${MERGED_DIR} on GPU 0 for Full 1,377-Question Eval ==="
pkill -f "vllm serve.*--port 8000" || true
sleep 2
nohup env CUDA_VISIBLE_DEVICES=0 vllm serve "${MERGED_DIR}" \
    --host 127.0.0.1 --port 8000 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.85 \
    --enable-prefix-caching \
    --disable-log-requests \
    > /data/logs/vllm_eval_v2.log 2>&1 &

for i in $(seq 1 90); do
    if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/models', timeout=2)" 2>/dev/null; then
        echo "✅ Eval vLLM (${MERGED_DIR}) ready on port 8000!"
        break
    fi
    sleep 2
done

PYTHONPATH="${REPO_DIR}/src" python3 "${REPO_DIR}/scripts/run_cloud_eval.py" \
    --val-jsonl /data/datasets/processed/val_all_4benchmarks.jsonl \
    --retrieval-url http://127.0.0.1:8080 \
    --llm-base-url http://127.0.0.1:8000/v1 \
    --model "${MERGED_DIR}" \
    --model-label "${RUN_NAME} (merged_final, step=${TOTAL_STEPS})" \
    --workers 32 \
    --max-turns "${MAX_TURNS}" \
    --temperature "${EVAL_TEMPERATURE}" \
    --top-p 0.95 \
    --final-turn-prompt \
    --resume \
    --output-dir "${EVAL_DIR}"

echo "✅ V2 Mainline Training + Full 4-Benchmark Eval Complete!"
echo "   Train metrics : ${OUT_DIR}/metrics.jsonl"
echo "   Online val    : ${OUT_DIR}/val_metrics.jsonl"
echo "   Final eval    : ${EVAL_DIR}/summary.md"
