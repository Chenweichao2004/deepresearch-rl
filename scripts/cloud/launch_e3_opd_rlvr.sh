#!/usr/bin/env bash
# E3: OPD-RLVR — GPU 0-1 Actor Qwen3-4B + GPU 2-3 Frozen Teacher Qwen3-14B (TP=2)
# NOTE: Start frozen teacher logprob service on CUDA_VISIBLE_DEVICES=2,3 first:
#   CUDA_VISIBLE_DEVICES=2,3 vllm serve Qwen/Qwen3-14B --tensor-parallel-size 2 \
#     --port 8100 --gpu-memory-utilization 0.80 --max-model-len 6144
set -euo pipefail

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0,1

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    +algorithm.opd.enabled=True \
    +algorithm.opd.teacher_url=http://127.0.0.1:8100/v1 \
    +algorithm.opd.teacher_model=Qwen/Qwen3-14B \
    +algorithm.opd.opd_weight_init=0.25 \
    +algorithm.opd.opd_weight_final=0.05 \
    +algorithm.opd.anneal_schedule=cosine \
    +algorithm.opd.delta_clip=5.0 \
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
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.55 \
    custom_reward_function.path=src/deepresearch_rl/verl_ext/reward_manager.py \
    custom_reward_function.name=compute_score \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.project_name=deepresearch-rl \
    trainer.experiment_name=E3_opd_rlvr \
    "$@"
