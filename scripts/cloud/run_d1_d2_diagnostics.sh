#!/usr/bin/env bash
# Short Controlled GPU Diagnostics (~15-20 min total on 4xA100-SXM4-40GB):
#   D1 (12 steps each, opd=off): Raw IS vs TIS vs IcePop stability & ESS/TIM comparison
#   D2 ( 5 steps each, opd=on ): Sync (prefetch=0) vs 1+1+2 Async (prefetch=2) throughput & Seq Balancing
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
D1_STEPS="${D1_STEPS:-12}"
D2_STEPS="${D2_STEPS:-5}"
OUT_ROOT="${OUT_ROOT:-/data/outputs/diagnostics_4xa100}"
CKPT_ROOT="${CKPT_ROOT:-/data/checkpoints/diagnostics_4xa100}"

mkdir -p "${OUT_ROOT}" "${CKPT_ROOT}"

# Always ensure GPU 0 is serving base Qwen3-4B WITH LoRA hot-swap (in case a prior eval left merged_final on port 8000)
bash "${REPO_DIR}/scripts/cloud/restart_vllm_actor_lora.sh"
bash "${REPO_DIR}/scripts/cloud/start_all_services.sh"

echo "=== [D1] Rollout-Train Correction Ablation: raw vs tis vs icepop (${D1_STEPS} steps each) ==="
for MODE in raw tis icepop; do
    echo "--- Running D1/${MODE} ---"
    CUDA_VISIBLE_DEVICES=2,3 PYTHONPATH="${REPO_DIR}/src" \
    torchrun --nproc_per_node=2 --master_port=29521 \
        "${REPO_DIR}/scripts/cloud/train_frontier_1_1_2.py" \
        --output-dir "${OUT_ROOT}/d1_${MODE}" \
        --ckpt-dir "${CKPT_ROOT}/d1_${MODE}" \
        --total-steps "${D1_STEPS}" \
        --prompts-per-step 8 \
        --group-size 6 \
        --max-turns 6 \
        --max-seq-len 4096 \
        --lora-rank 32 --lora-alpha 64 \
        --lr 2e-5 --min-lr 2e-5 --warmup-steps 0 \
        --correction-mode "${MODE}" \
        --opd-mode off \
        --reward-mode gca \
        --eval-every 0 \
        --save-every 999 \
        --no-merge-final \
        --async-prefetch 2 \
        --seed 42
done

echo "=== [D2] Async Pipeline Throughput & Sequence Balancing: sync vs async (${D2_STEPS} steps each) ==="
for PREFETCH in 0 2; do
    TAG="sync"
    [[ "${PREFETCH}" -gt 0 ]] && TAG="async_1_1_2"
    echo "--- Running D2/${TAG} (async_prefetch=${PREFETCH}) ---"
    CUDA_VISIBLE_DEVICES=2,3 PYTHONPATH="${REPO_DIR}/src" \
    torchrun --nproc_per_node=2 --master_port=29522 \
        "${REPO_DIR}/scripts/cloud/train_frontier_1_1_2.py" \
        --output-dir "${OUT_ROOT}/d2_${TAG}" \
        --ckpt-dir "${CKPT_ROOT}/d2_${TAG}" \
        --total-steps "${D2_STEPS}" \
        --prompts-per-step 8 \
        --group-size 6 \
        --max-turns 6 \
        --max-seq-len 4096 \
        --lora-rank 32 --lora-alpha 64 \
        --lr 2e-5 --min-lr 2e-5 --warmup-steps 0 \
        --correction-mode icepop \
        --opd-mode opdvr_gated \
        --reward-mode gca \
        --eval-every 0 \
        --save-every 999 \
        --no-merge-final \
        --async-prefetch "${PREFETCH}" \
        --seed 42
done

echo "=== Generating D1 & D2 Summary Tables ==="
PYTHONPATH="${REPO_DIR}/src" python3 "${REPO_DIR}/scripts/analyze_results.py" \
    --diag-dir "${OUT_ROOT}" \
    --output "${OUT_ROOT}/diagnostics_report.md"
cat "${OUT_ROOT}/diagnostics_report.md"
