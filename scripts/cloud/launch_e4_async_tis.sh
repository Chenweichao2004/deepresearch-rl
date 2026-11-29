#!/usr/bin/env bash
# E4: 2+2 Async Partial Rollout + TIS (GPU 0-1 Rollout, GPU 2-3 FSDP2 Train)
set -euo pipefail

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
export RAY_DEDUP_LOGS=1

python3 -m verl.experimental.fully_async_policy.fully_async_main \
    algorithm.adv_estimator=grpo \
    +algorithm.tis.enabled=True \
    +algorithm.tis.truncation_cap=2.0 \
    +algorithm.tis.max_staleness=2 \
    +algorithm.partial_rollout=True \
    data.train_files=data/processed/train_hotpot_musique.parquet \
    data.val_files=data/processed/val_all_4benchmarks.parquet \
    data.train_batch_size=64 \
    data.max_prompt_length=2048 \
    data.max_response_length=4096 \
    actor_rollout_ref.model.path=Qwen/Qwen3-4B \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    custom_reward_function.path=src/deepresearch_rl/verl_ext/reward_manager.py \
    custom_reward_function.name=compute_score \
    trainer.n_gpus_per_node=2 \
    rollout.n_gpus_per_node=2 \
    trainer.project_name=deepresearch-rl \
    trainer.experiment_name=E4_async_partial_tis \
    "$@"
