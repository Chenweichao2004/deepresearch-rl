#!/usr/bin/env bash
# E2: DAPO (Clip-Higher + Dynamic Sampling + Token-Mean) + GSPO on 4xA800-40GB
set -euo pipefail

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
export RAY_DEDUP_LOGS=1

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    +algorithm.dynamic_sampling=True \
    +algorithm.dynamic_sampling_min_std=1e-4 \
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
    +actor_rollout_ref.actor.policy_loss_mode=gspo \
    +actor_rollout_ref.actor.gspo_clip_low=0.0003 \
    +actor_rollout_ref.actor.gspo_clip_high=0.0004 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.55 \
    custom_reward_function.path=src/deepresearch_rl/verl_ext/reward_manager.py \
    custom_reward_function.name=compute_score \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.project_name=deepresearch-rl \
    trainer.experiment_name=E2_dapo_gspo \
    "$@"
