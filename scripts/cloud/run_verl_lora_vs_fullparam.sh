#!/usr/bin/env bash
# Controlled Same-Backend veRL FSDP2 Experiment Runner on 4xA100-SXM4-40GB (64GB Host RAM Safe):
#   Compares ALL-LINEAR LoRA (r=64) vs Full-Parameter Training inside the EXACT SAME
#   official veRL FSDP2 + vLLM HybridEngine multi-turn backend, fixed initial Qwen/Qwen3-4B,
#   fixed data & seed, fixed GCA v2 reward + k3 Ref-KL, and identical GPU budget!
#
# Usage:
#   MODE=dryrun bash scripts/cloud/run_verl_lora_vs_fullparam.sh   # 5-step FSDP2 full-param smoke & cost check
#   MODE=lora   TOTAL_STEPS=60 bash scripts/cloud/run_verl_lora_vs_fullparam.sh
#   MODE=full   TOTAL_STEPS=60 bash scripts/cloud/run_verl_lora_vs_fullparam.sh
#   MODE=both   TOTAL_STEPS=60 bash scripts/cloud/run_verl_lora_vs_fullparam.sh  # Full controlled A/B + 1,377-q eval
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
ENV_DIR="${ENV_DIR:-/data/conda_envs/verl}"
PY="${ENV_DIR}/bin/python"
RAY_BIN="${ENV_DIR}/bin/ray"

MODE="${MODE:-dryrun}"
TOTAL_STEPS="${TOTAL_STEPS:-60}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-16}"
ROLLOUT_N="${ROLLOUT_N:-6}"
MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-1024}"
MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-4096}"
MAX_ASSISTANT_TURNS="${MAX_ASSISTANT_TURNS:-8}"
KL_COEF="${KL_COEF:-0.01}"
LORA_LR="${LORA_LR:-1e-5}"
FULL_LR="${FULL_LR:-1e-6}"
LORA_RANK="${LORA_RANK:-64}"
LORA_ALPHA="${LORA_ALPHA:-128}"
SEED="${SEED:-42}"
BM25_DB="${BM25_DB:-/data/indexes/wiki_bm25.db}"
BASE_MODEL="${BASE_MODEL:-/data/models/Qwen3-4B}"
TRAIN_PARQUET="${TRAIN_PARQUET:-/data/datasets/verl_multiturn/train.parquet}"
VAL_PARQUET="${VAL_PARQUET:-/data/datasets/verl_multiturn/val.parquet}"
TOOL_CONFIG="${TOOL_CONFIG:-${REPO_DIR}/configs/verl/deepresearch_tools.yaml}"
EVAL_WORKERS="${EVAL_WORKERS:-32}"
EVAL_TEMP="${EVAL_TEMP:-0.6}"

if [[ ! -x "${PY}" ]]; then
    echo "❌ veRL env not found at ${ENV_DIR}; run bash scripts/cloud/setup_verl_env.sh first." >&2
    exit 1
fi

mkdir -p /data/logs /data/checkpoints/verl_ctrl /data/outputs/verl_ctrl

# 1. Stop any lingering standalone vLLM servers so all 4xA100 are clean for veRL HybridEngine
pkill -f "vllm serve" || true
sleep 2

# 2. Ensure local BM25 server is healthy on port 8080 (<0.5GB RSS)
if ! python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2)" 2>/dev/null; then
    echo "=== Starting local BM25 retrieval service (port 8080) ==="
    nohup env PYTHONPATH="${REPO_DIR}/src" python3 "${REPO_DIR}/scripts/start_retrieval_server.py" \
        --index "${BM25_DB}" --host 127.0.0.1 --port 8080 --cache-mb 1024 \
        > /data/logs/bm25_server.log 2>&1 &
    for i in $(seq 1 30); do
        if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2)" 2>/dev/null; then
            echo "✅ BM25 server ready on port 8080"
            break
        fi
        sleep 1
    done
fi

# 3. Ensure Ray is started with strict 8GB Plasma cap (critical for 64GB Host RAM safety!)
"${RAY_BIN}" stop --force >/dev/null 2>&1 || true
sleep 2
"${RAY_BIN}" start --head --num-gpus=4 --object-store-memory=8589934592

_run_one_verl_arm() {
    local arm_name="$1"     # dryrun_full | verl_lora_r64 | verl_fullparam
    local lora_rank="$2"    # 0 for full-param, 64 for LoRA
    local lr="$3"
    local steps="$4"
    local ckpt_dir="/data/checkpoints/verl_ctrl/${arm_name}"
    local log_file="/data/logs/verl_${arm_name}.log"
    mkdir -p "${ckpt_dir}"

    local lora_args=()
    if [[ "${lora_rank}" -gt 0 ]]; then
        lora_args=(
            "actor_rollout_ref.model.lora_rank=${lora_rank}"
            "actor_rollout_ref.model.lora_alpha=${LORA_ALPHA}"
            "actor_rollout_ref.model.target_modules=all-linear"
            "actor_rollout_ref.rollout.layered_summon=True"
        )
    else
        lora_args=(
            "actor_rollout_ref.model.lora_rank=0"
        )
    fi

    echo "=================================================================="
    echo " Launching veRL FSDP2 Arm: ${arm_name}"
    echo " lora_rank=${lora_rank} | lr=${lr} | steps=${steps} | seed=${SEED}"
    echo " 4xA100-40GB colocated FSDP2 + vLLM HybridEngine (0 CPU offload)"
    echo "=================================================================="

    local t0
    t0=$(date +%s)

    PYTHONPATH="${REPO_DIR}/src" "${PY}" -m verl.trainer.main_ppo \
        algorithm.adv_estimator=grpo \
        algorithm.use_kl_in_reward=False \
        data.train_files="${TRAIN_PARQUET}" \
        data.val_files="${VAL_PARQUET}" \
        data.train_batch_size="${TRAIN_BATCH_SIZE}" \
        data.max_prompt_length="${MAX_PROMPT_LEN}" \
        data.max_response_length="${MAX_RESPONSE_LEN}" \
        data.filter_overlong_prompts=True \
        data.truncation=error \
        data.return_raw_chat=True \
        actor_rollout_ref.model.path="${BASE_MODEL}" \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.actor.strategy=fsdp2 \
        actor_rollout_ref.ref.strategy=fsdp2 \
        actor_rollout_ref.actor.optim.lr="${lr}" \
        actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
        actor_rollout_ref.actor.use_dynamic_bsz=True \
        actor_rollout_ref.actor.ppo_max_token_len_per_gpu=12288 \
        actor_rollout_ref.actor.clip_ratio_low=0.2 \
        actor_rollout_ref.actor.clip_ratio_high=0.28 \
        actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_coef="${KL_COEF}" \
        actor_rollout_ref.actor.kl_loss_type=low_var_kl \
        actor_rollout_ref.actor.fsdp_config.param_offload=False \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
        actor_rollout_ref.ref.fsdp_config.param_offload=False \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.load_format=safetensors \
        actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.55 \
        actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
        actor_rollout_ref.rollout.temperature=0.8 \
        actor_rollout_ref.rollout.top_p=0.95 \
        actor_rollout_ref.rollout.multi_turn.enable=True \
        actor_rollout_ref.rollout.multi_turn.max_assistant_turns="${MAX_ASSISTANT_TURNS}" \
        actor_rollout_ref.rollout.multi_turn.tool_config_path="${TOOL_CONFIG}" \
        custom_reward_function.path="${REPO_DIR}/src/deepresearch_rl/verl_ext/reward_manager.py" \
        custom_reward_function.name=compute_score_with_metrics \
        trainer.critic_warmup=0 \
        trainer.logger='["console"]' \
        trainer.project_name=deepresearch_verl_ctrl \
        trainer.experiment_name="${arm_name}" \
        trainer.n_gpus_per_node=4 \
        trainer.nnodes=1 \
        trainer.save_freq="${steps}" \
        trainer.test_freq=-1 \
        trainer.val_before_train=False \
        trainer.total_training_steps="${steps}" \
        trainer.default_local_dir="${ckpt_dir}" \
        "${lora_args[@]}" \
        2>&1 | tee "${log_file}"

    local t1
    t1=$(date +%s)
    local elapsed=$((t1 - t0))
    echo "✅ Finished ${arm_name} (${steps} steps) in ${elapsed}s ($((elapsed / steps))s/step avg)"

    # Snapshot memory & GPU state right after training
    free -h
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader

    # Export FSDP2 checkpoint to standard HF weights for unified run_cloud_eval.py evaluation
    local latest_step_dir="${ckpt_dir}/global_step_${steps}/actor"
    local hf_export_dir="${ckpt_dir}/hf_final"
    if [[ -d "${latest_step_dir}" ]]; then
        echo "=== Merging veRL FSDP2 checkpoint -> ${hf_export_dir} ==="
        "${PY}" -m verl.model_merger merge \
            --backend fsdp \
            --local_dir "${latest_step_dir}" \
            --target_dir "${hf_export_dir}"
        echo "✅ Exported HF checkpoint at ${hf_export_dir}"
    else
        echo "[WARN] Expected checkpoint dir ${latest_step_dir} not found; check ${ckpt_dir}"
    fi
}

_eval_exported_arm() {
    local arm_name="$1"
    local hf_dir="/data/checkpoints/verl_ctrl/${arm_name}/hf_final"
    local eval_dir="/data/outputs/verl_ctrl/eval_${arm_name}_t${MAX_ASSISTANT_TURNS}_T${EVAL_TEMP//./p}"
    if [[ ! -d "${hf_dir}" ]]; then
        echo "❌ Missing exported HF dir ${hf_dir}; skipping eval for ${arm_name}" >&2
        return 1
    fi
    "${RAY_BIN}" stop --force >/dev/null 2>&1 || true
    pkill -f "vllm serve.*--port 8000" || true
    sleep 2
    nohup env CUDA_VISIBLE_DEVICES=0 "${ENV_DIR}/bin/vllm" serve "${hf_dir}" \
        --host 127.0.0.1 --port 8000 \
        --max-model-len 8192 \
        --gpu-memory-utilization 0.85 \
        --enable-prefix-caching \
        --disable-log-requests \
        > "/data/logs/vllm_eval_${arm_name}.log" 2>&1 &

    for i in $(seq 1 90); do
        if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/models', timeout=2)" 2>/dev/null; then
            break
        fi
        sleep 2
    done

    PYTHONPATH="${REPO_DIR}/src" python3 "${REPO_DIR}/scripts/run_cloud_eval.py" \
        --val-jsonl /data/datasets/processed/val_all_4benchmarks.jsonl \
        --retrieval-url http://127.0.0.1:8080 \
        --llm-base-url http://127.0.0.1:8000/v1 \
        --model "${hf_dir}" \
        --model-label "veRL ${arm_name} (step=${TOTAL_STEPS})" \
        --workers "${EVAL_WORKERS}" \
        --max-turns "${MAX_ASSISTANT_TURNS}" \
        --temperature "${EVAL_TEMP}" \
        --top-p 0.95 \
        --final-turn-prompt \
        --resume \
        --output-dir "${eval_dir}"
}

case "${MODE}" in
    dryrun)
        _run_one_verl_arm "dryrun_full" 0 "${FULL_LR}" 5
        ;;
    lora)
        _run_one_verl_arm "verl_lora_r${LORA_RANK}" "${LORA_RANK}" "${LORA_LR}" "${TOTAL_STEPS}"
        ;;
    full)
        _run_one_verl_arm "verl_fullparam" 0 "${FULL_LR}" "${TOTAL_STEPS}"
        ;;
    both)
        _run_one_verl_arm "verl_lora_r${LORA_RANK}" "${LORA_RANK}" "${LORA_LR}" "${TOTAL_STEPS}"
        _run_one_verl_arm "verl_fullparam" 0 "${FULL_LR}" "${TOTAL_STEPS}"
        _eval_exported_arm "verl_lora_r${LORA_RANK}"
        _eval_exported_arm "verl_fullparam"
        echo "=== Generating Same-Backend veRL LoRA vs Full-Param Report ==="
        PYTHONPATH="${REPO_DIR}/src" python3 "${REPO_DIR}/scripts/analyze_results.py" \
            --eval "Qwen3-4B (Initial, t=8, T=0.6)=/data/outputs/eval_qwen3_4b_initial_t8_T0p6" \
            --eval "veRL FSDP2 LoRA r=${LORA_RANK}=/data/outputs/verl_ctrl/eval_verl_lora_r${LORA_RANK}_t${MAX_ASSISTANT_TURNS}_T${EVAL_TEMP//./p}" \
            --eval "veRL FSDP2 Full-Param=/data/outputs/verl_ctrl/eval_verl_fullparam_t${MAX_ASSISTANT_TURNS}_T${EVAL_TEMP//./p}" \
            --output /data/outputs/verl_ctrl/verl_lora_vs_full_report.md
        cat /data/outputs/verl_ctrl/verl_lora_vs_full_report.md
        ;;
    *)
        echo "Unknown MODE=${MODE} (expected: dryrun | lora | full | both)" >&2
        exit 1
        ;;
esac
