#!/usr/bin/env bash
# 2026 Frontier Single-Mainline Launch Script (1+1+2 on 4xA100-SXM4-40GB, 64GB/96GB Host RAM)
#
# GPU Allocation:
#   GPU 0     : Qwen3-4B Async Partial Rollout (vLLM/SGLang)
#   GPU 1     : Qwen3-14B OPDVR Teacher (start via scripts/cloud/start_teacher_14b_a100.sh; AWQ or BF16)
#   GPU 2, 3  : Qwen3-4B FSDP2 Full-Param Trainer (zero CPU offload)
#
# Pre-launch checklist:
#   1. Start local BM25 server (<6GB RSS): python3 scripts/start_retrieval_server.py --index data/indexes/wiki_bm25.db
#   2. Start GPU 1 Teacher (A100 AWQ/BF16): TEACHER_MODE=awq bash scripts/cloud/start_teacher_14b_a100.sh
#   3. Start Ray with 8GB Plasma cap:      ray start --head --num-gpus=3 --object-store-memory=8589934592
#   4. Run pre-flight check:               PYTHONPATH=src python3 scripts/cloud/preflight_check.py --strict-cloud
set -euo pipefail

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${TRAIN_AND_ROLLOUT_GPUS:-0,2,3}"
export RAY_DEDUP_LOGS=1

python3 -m verl.experimental.fully_async_policy.fully_async_main \
    algorithm.adv_estimator=grpo \
    +algorithm.dynamic_sampling=True \
    +algorithm.dynamic_sampling_min_std=1e-4 \
    +algorithm.opdvr.enabled=True \
    +algorithm.opdvr.mode=opdvr_gated \
    +algorithm.opdvr.teacher_url=http://127.0.0.1:8100/v1 \
    +algorithm.opdvr.teacher_model=Qwen/Qwen3-14B \
    +algorithm.opdvr.opd_weight_init=0.25 \
    +algorithm.opdvr.opd_weight_final=0.05 \
    +algorithm.opdvr.anneal_schedule=cosine \
    +algorithm.partial_rollout=True \
    +algorithm.max_staleness=2 \
    +actor_rollout_ref.actor.rollout_is_threshold=0.5_2.0 \
    +actor_rollout_ref.actor.policy_loss_mode=gspo \
    +actor_rollout_ref.actor.gspo_clip_low=0.0003 \
    +actor_rollout_ref.actor.gspo_clip_high=0.0004 \
    data.train_files=data/processed/train_hotpot_musique.parquet \
    data.val_files=data/processed/val_all_4benchmarks.parquet \
    data.train_batch_size=64 \
    data.max_prompt_length=2048 \
    data.max_response_length=4096 \
    actor_rollout_ref.model.path=Qwen/Qwen3-4B \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.75 \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    custom_reward_function.path=src/deepresearch_rl/verl_ext/reward_manager.py \
    custom_reward_function.name=compute_score \
    trainer.balance_batch=True \
    trainer.n_gpus_per_node=2 \
    rollout.n_gpus_per_node=1 \
    trainer.project_name=deepresearch-rl \
    trainer.experiment_name=Main_Frontier_1_1_2 \
    "$@"
