#!/usr/bin/env bash
# Controlled Same-Backend veRL FSDP2 Experiment Runner on 4xA100-SXM4-40GB (64GB Host RAM Safe):
#   Compares ALL-LINEAR LoRA (r=64) vs Full-Parameter Training inside the EXACT SAME
#   official veRL FSDP2 + vLLM HybridEngine multi-turn backend.
#
#   IMPORTANT ALGORITHM SCOPE NOTE:
#     This 4-GPU colocated veRL control study runs GRPO + DAPO Clip-Higher (0.2/0.28) +
#     GCA v2 reward + k3 Ref-KL (low_var_kl). It does NOT run the 14B OPDVR Teacher or
#     explicit IcePop (which are specific to our Phase 1 1+1+2 async trainer), so it is a
#     controlled parameter-capacity comparison inside veRL rather than a V2.1 migration.
#
#   Supports BOTH step-matched (`TOTAL_STEPS=60`) AND wall-clock GPU-hour-matched comparisons
#   (run `MODE=dryrun` first to measure sec/step for LoRA & Full-Param, then set `LORA_STEPS`
#   and `FULL_STEPS` to equalize total node-hours!).
#
# Usage:
#   MODE=dryrun bash scripts/cloud/run_verl_lora_vs_fullparam.sh
#   MODE=both LORA_STEPS=60 FULL_STEPS=50 bash scripts/cloud/run_verl_lora_vs_fullparam.sh
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
ENV_DIR="${ENV_DIR:-/data/conda_envs/verl}"
PY="${ENV_DIR}/bin/python"
RAY_BIN="${ENV_DIR}/bin/ray"

MODE="${MODE:-dryrun}"
TOTAL_STEPS="${TOTAL_STEPS:-60}"
LORA_STEPS="${LORA_STEPS:-${TOTAL_STEPS}}"
FULL_STEPS="${FULL_STEPS:-${TOTAL_STEPS}}"
DRYRUN_STEPS="${DRYRUN_STEPS:-3}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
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
ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-1}"
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.45}"
ACTOR_FSDP_SIZE="${ACTOR_FSDP_SIZE:--1}"
REF_FSDP_SIZE="${REF_FSDP_SIZE:-1}"
AGENT_NUM_WORKERS="${AGENT_NUM_WORKERS:-2}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-2}"
RAY_OBJECT_STORE_BYTES="${RAY_OBJECT_STORE_BYTES:-2147483648}"
export RAY_memory_monitor_refresh_ms="${RAY_memory_monitor_refresh_ms:-0}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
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

# 3. Clean any stale Ray cluster & orphaned vLLM workers before arm execution
"${RAY_BIN}" stop --force >/dev/null 2>&1 || true
pkill -9 -f "VLLM::" >/dev/null 2>&1 || true
sleep 2

_run_one_verl_arm() {
    local arm_name="$1"     # dryrun_full | verl_lora_r64 | verl_fullparam
    local lora_rank="$2"    # 0 for full-param, 64 for LoRA
    local lr="$3"
    local steps="$4"
    local ckpt_dir="/data/checkpoints/verl_ctrl/${arm_name}"
    local log_file="/data/logs/verl_${arm_name}_s${steps}.log"
    local save_freq="${SAVE_FREQ:-${steps}}"
    mkdir -p "${ckpt_dir}"

    # Restart Ray cleanly per arm and purge any orphaned vLLM workers
    "${RAY_BIN}" stop --force >/dev/null 2>&1 || true
    pkill -9 -f "VLLM::" >/dev/null 2>&1 || true
    sleep 2
    MALLOC_ARENA_MAX=2 "${RAY_BIN}" start --head --num-gpus=4 --object-store-memory="${RAY_OBJECT_STORE_BYTES}"

    local lora_args=()
    if [[ "${lora_rank}" -gt 0 ]]; then
        lora_args=(
            "actor_rollout_ref.model.lora_rank=${lora_rank}"
            "actor_rollout_ref.model.lora_alpha=${LORA_ALPHA}"
            "actor_rollout_ref.model.target_modules=all-linear"
            "actor_rollout_ref.rollout.layered_summon=True"
            "actor_rollout_ref.rollout.load_format=safetensors"
            "actor_rollout_ref.rollout.free_cache_engine=False"
        )
    else
        lora_args=(
            "actor_rollout_ref.model.lora_rank=0"
            "actor_rollout_ref.rollout.load_format=dummy"
            "actor_rollout_ref.rollout.free_cache_engine=True"
        )
    fi

    echo "=================================================================="
    echo " Launching veRL FSDP2 Arm: ${arm_name}"
    echo " lora_rank=${lora_rank} | lr=${lr} | steps=${steps} | seed=${SEED}"
    echo " 4xA100-40GB colocated FSDP2 + vLLM HybridEngine (0 CPU offload)"
    echo "=================================================================="

    local t0
    t0=$(date +%s)

    MALLOC_ARENA_MAX=2 PYTHONPATH="${REPO_DIR}/src" "${PY}" -m verl.trainer.main_ppo \
        algorithm.adv_estimator=grpo \
        algorithm.use_kl_in_reward=False \
        data.train_files="${TRAIN_PARQUET}" \
        data.val_files="${VAL_PARQUET}" \
        data.seed="${SEED}" \
        data.train_batch_size="${TRAIN_BATCH_SIZE}" \
        data.dataloader_num_workers="${DATALOADER_NUM_WORKERS}" \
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
        actor_rollout_ref.actor.ppo_max_token_len_per_gpu=6144 \
        actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
        actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=8192 \
        actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
        actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=8192 \
        actor_rollout_ref.actor.clip_ratio_low=0.2 \
        actor_rollout_ref.actor.clip_ratio_high=0.28 \
        actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_coef="${KL_COEF}" \
        actor_rollout_ref.actor.kl_loss_type=low_var_kl \
        actor_rollout_ref.actor.fsdp_config.param_offload=False \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
        actor_rollout_ref.actor.fsdp_config.fsdp_size="${ACTOR_FSDP_SIZE}" \
        actor_rollout_ref.actor.fsdp_config.reshard_after_forward=False \
        actor_rollout_ref.actor.fsdp_config.forward_prefetch=True \
        actor_rollout_ref.ref.fsdp_config.param_offload=False \
        actor_rollout_ref.ref.fsdp_config.model_dtype=bf16 \
        actor_rollout_ref.ref.fsdp_config.fsdp_size="${REF_FSDP_SIZE}" \
        actor_rollout_ref.ref.fsdp_config.forward_prefetch=True \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.mode=async \
        actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP_SIZE}" \
        actor_rollout_ref.rollout.max_model_len=8192 \
        +actor_rollout_ref.rollout.engine_kwargs.vllm.max_model_len=8192 \
        +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_custom_all_reduce=True \
        actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
        actor_rollout_ref.rollout.gpu_memory_utilization="${VLLM_GPU_MEM_UTIL}" \
        actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
        actor_rollout_ref.rollout.temperature=0.8 \
        actor_rollout_ref.rollout.top_p=0.95 \
        actor_rollout_ref.rollout.agent.num_workers="${AGENT_NUM_WORKERS}" \
        actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
        actor_rollout_ref.rollout.multi_turn.enable=True \
        actor_rollout_ref.rollout.multi_turn.format=hermes \
        actor_rollout_ref.rollout.multi_turn.max_assistant_turns="${MAX_ASSISTANT_TURNS}" \
        actor_rollout_ref.rollout.multi_turn.max_user_turns="${MAX_ASSISTANT_TURNS}" \
        actor_rollout_ref.rollout.multi_turn.max_tool_response_length=2500 \
        actor_rollout_ref.rollout.multi_turn.tool_config_path="${TOOL_CONFIG}" \
        custom_reward_function.path="${REPO_DIR}/src/deepresearch_rl/verl_ext/reward_manager.py" \
        custom_reward_function.name=compute_score_with_metrics \
        trainer.critic_warmup=0 \
        trainer.logger='["console"]' \
        trainer.project_name=deepresearch_verl_ctrl \
        trainer.experiment_name="${arm_name}" \
        trainer.n_gpus_per_node=4 \
        trainer.nnodes=1 \
        trainer.save_freq="${save_freq}" \
        trainer.test_freq=-1 \
        trainer.val_before_train=False \
        trainer.total_training_steps="${steps}" \
        trainer.default_local_dir="${ckpt_dir}" \
        "${lora_args[@]}" \
        2>&1 | tee "${log_file}"

    local t1
    t1=$(date +%s)
    local elapsed=$((t1 - t0))
    local sec_per_step=$((elapsed / (steps > 0 ? steps : 1)))
    echo "✅ Finished ${arm_name} (${steps} steps) in ${elapsed}s (~${sec_per_step}s/step)"
    printf '{"arm":"%s","lora_rank":%d,"lr":"%s","steps":%d,"seed":%d,"wall_s":%d,"sec_per_step":%.2f}\n' \
        "${arm_name}" "${lora_rank}" "${lr}" "${steps}" "${SEED}" "${elapsed}" "$(python3 -c "print(${elapsed}/max(1,${steps}))")" \
        >> /data/outputs/verl_ctrl/timing_summary.jsonl

    # Snapshot memory & GPU state right after training, then stop Ray & purge vLLM before model_merger
    free -h
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
    "${RAY_BIN}" stop --force >/dev/null 2>&1 || true
    pkill -9 -f "VLLM::" >/dev/null 2>&1 || true
    sleep 2

    # Export FSDP2 checkpoint to standard HF weights for unified run_cloud_eval.py evaluation
    local latest_step_dir="${ckpt_dir}/global_step_${steps}/actor"
    local hf_export_dir="${ckpt_dir}/hf_final_s${steps}"
    if [[ -d "${latest_step_dir}" ]]; then
        rm -rf "${hf_export_dir}"
        echo "=== Merging veRL FSDP2 checkpoint -> ${hf_export_dir} ==="
        "${PY}" -m verl.model_merger merge \
            --backend fsdp \
            --local_dir "${latest_step_dir}" \
            --target_dir "${hf_export_dir}"
        # veRL v0.7.0 model_merger writes unmerged base weights + separate lora_adapter/;
        # explicitly merge LoRA weights into hf_final so vllm serve evaluates the trained policy!
        if [[ -f "${hf_export_dir}/lora_adapter/adapter_model.safetensors" ]]; then
            local tmp_merged="${ckpt_dir}/hf_final_merged_tmp"
            rm -rf "${tmp_merged}"
            echo "=== Detected unmerged lora_adapter/; running PEFT merge_and_unload() -> ${hf_export_dir} ==="
            "${PY}" - "${BASE_MODEL}" "${hf_export_dir}/lora_adapter" "${tmp_merged}" "${LORA_ALPHA}" << 'PYEOF'
import json
import sys
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_dir, adapter_dir, out_dir, target_alpha = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
cfg_path = Path(adapter_dir) / "adapter_config.json"
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
if not cfg.get("lora_alpha"):
    print(f"⚠️ Patching veRL model_merger bug: lora_alpha {cfg.get('lora_alpha')} -> {target_alpha}", flush=True)
    cfg["lora_alpha"] = target_alpha
    cfg_path.write_text(json.dumps(cfg, indent=4), encoding="utf-8")

tok = AutoTokenizer.from_pretrained(base_dir)
base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, device_map="cpu")
ref_w = base.model.layers[0].self_attn.q_proj.weight.detach().clone()
merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
diff = (merged.model.layers[0].self_attn.q_proj.weight.detach() - ref_w).float().abs().max().item()
print(f"Verified merged LoRA q_proj max_abs_diff = {diff:.6f} (r={cfg['r']}, alpha={cfg['lora_alpha']})")
assert diff > 1e-5, f"LoRA merge produced near-zero weight delta ({diff})!"
merged.save_pretrained(out_dir, safe_serialization=True)
tok.save_pretrained(out_dir)
PYEOF
            mv "${hf_export_dir}/lora_adapter" "${ckpt_dir}/lora_adapter_backup"
            rm -rf "${hf_export_dir}"
            mv "${tmp_merged}" "${hf_export_dir}"
            mv "${ckpt_dir}/lora_adapter_backup" "${hf_export_dir}/lora_adapter"
        fi
        echo "✅ Exported HF checkpoint at ${hf_export_dir}"
    else
        echo "[WARN] Expected checkpoint dir ${latest_step_dir} not found; check ${ckpt_dir}"
    fi
}

_eval_exported_arm() {
    local arm_name="$1"
    local arm_steps="$2"
    local hf_dir="/data/checkpoints/verl_ctrl/${arm_name}/hf_final_s${arm_steps}"
    local eval_dir="/data/outputs/verl_ctrl/eval_${arm_name}_s${arm_steps}_t${MAX_ASSISTANT_TURNS}_T${EVAL_TEMP//./p}"
    if [[ ! -d "${hf_dir}" ]]; then
        echo "❌ Missing exported HF dir ${hf_dir}; skipping eval for ${arm_name}" >&2
        return 1
    fi
    "${RAY_BIN}" stop --force >/dev/null 2>&1 || true
    pkill -9 -f "VLLM::" >/dev/null 2>&1 || true
    pkill -f "vllm serve.*--port 8000" || true
    sleep 2
    nohup env CUDA_VISIBLE_DEVICES=0 "${ENV_DIR}/bin/vllm" serve "${hf_dir}" \
        --host 127.0.0.1 --port 8000 \
        --max-model-len 8192 \
        --gpu-memory-utilization 0.85 \
        --enable-prefix-caching \
        --disable-log-requests \
        > "/data/logs/vllm_eval_${arm_name}_s${arm_steps}.log" 2>&1 &

    local ready=0
    for i in $(seq 1 90); do
        if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/models', timeout=2)" 2>/dev/null; then
            ready=1
            break
        fi
        sleep 2
    done
    if [[ "${ready}" != "1" ]]; then
        echo "❌ vLLM failed to start for ${arm_name} (s${arm_steps})" >&2
        tail -n 30 "/data/logs/vllm_eval_${arm_name}_s${arm_steps}.log" >&2
        return 1
    fi

    PYTHONPATH="${REPO_DIR}/src" python3 "${REPO_DIR}/scripts/run_cloud_eval.py" \
        --val-jsonl /data/datasets/processed/val_all_4benchmarks.jsonl \
        --retrieval-url http://127.0.0.1:8080 \
        --llm-base-url http://127.0.0.1:8000/v1 \
        --model "${hf_dir}" \
        --model-label "veRL ${arm_name} (steps=${arm_steps}, seed=${SEED})" \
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
        _run_one_verl_arm "dryrun_lora" "${LORA_RANK}" "${LORA_LR}" "${DRYRUN_STEPS}"
        _run_one_verl_arm "dryrun_full" 0 "${FULL_LR}" "${DRYRUN_STEPS}"
        echo "=== Dryrun timing summary (use this to equalize LORA_STEPS & FULL_STEPS for same wall-clock budget) ==="
        cat /data/outputs/verl_ctrl/timing_summary.jsonl
        ;;
    lora)
        _run_one_verl_arm "verl_lora_r${LORA_RANK}" "${LORA_RANK}" "${LORA_LR}" "${LORA_STEPS}"
        ;;
    full)
        _run_one_verl_arm "verl_fullparam" 0 "${FULL_LR}" "${FULL_STEPS}"
        ;;
    both)
        _run_one_verl_arm "verl_lora_r${LORA_RANK}" "${LORA_RANK}" "${LORA_LR}" "${LORA_STEPS}"
        _run_one_verl_arm "verl_fullparam" 0 "${FULL_LR}" "${FULL_STEPS}"
        _eval_exported_arm "verl_lora_r${LORA_RANK}" "${LORA_STEPS}"
        _eval_exported_arm "verl_fullparam" "${FULL_STEPS}"
        pkill -f "vllm serve.*--port 8000" || true
        LORA_EVAL_DIR="/data/outputs/verl_ctrl/eval_verl_lora_r${LORA_RANK}_s${LORA_STEPS}_t${MAX_ASSISTANT_TURNS}_T${EVAL_TEMP//./p}"
        FULL_EVAL_DIR="/data/outputs/verl_ctrl/eval_verl_fullparam_s${FULL_STEPS}_t${MAX_ASSISTANT_TURNS}_T${EVAL_TEMP//./p}"
        REPORT_MD="/data/outputs/verl_ctrl/verl_lora_vs_full_report_s${FULL_STEPS}.md"
        echo "=== Generating Same-Backend veRL LoRA vs Full-Param Report (${LORA_STEPS}s / ${FULL_STEPS}s) ==="
        PYTHONPATH="${REPO_DIR}/src" python3 "${REPO_DIR}/scripts/analyze_results.py" \
            --eval "Qwen3-4B (Initial, t=8, T=0.6)=/data/outputs/eval_qwen3_4b_initial_t8_T0p6" \
            --eval "veRL FSDP2 LoRA r=${LORA_RANK} (${LORA_STEPS}s)=${LORA_EVAL_DIR}" \
            --eval "veRL FSDP2 Full-Param (${FULL_STEPS}s)=${FULL_EVAL_DIR}" \
            --output "${REPORT_MD}"
        PYTHONPATH="${REPO_DIR}/src" python3 "${REPO_DIR}/scripts/eval_holdout_and_paired.py" \
            --val-jsonl /data/datasets/processed/val_all_4benchmarks.jsonl \
            --base-dir "${LORA_EVAL_DIR}" \
            --cand-dir "${FULL_EVAL_DIR}" \
            --base-label "veRL FSDP2 LoRA r=${LORA_RANK} (${LORA_STEPS}s)" \
            --cand-label "veRL FSDP2 Full-Param (${FULL_STEPS}s)" \
            --minival-per-ds 50 --sample-errors 40 \
            --output-dir "/data/outputs/verl_ctrl/paired_lora_vs_full_s${FULL_STEPS}"
        cat "${REPORT_MD}"
        echo "=== Paired Holdout Stats (LoRA vs Full-Param, s${FULL_STEPS}) ==="
        cat "/data/outputs/verl_ctrl/paired_lora_vs_full_s${FULL_STEPS}/holdout_paired_report.md"
        ;;
    *)
        echo "Unknown MODE=${MODE} (expected: dryrun | lora | full | both)" >&2
        exit 1
        ;;
esac
