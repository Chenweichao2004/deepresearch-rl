# `verl` 最小侵入改造与接入指南

本项目的核心算法逻辑（`obs_mask`、`grpo_dapo_gspo`、`opd_rlvr`、`tis`、`qa_reward`）和工具环境（`retrieval`）全部沉淀在 `src/deepresearch_rl/` 中并具备独立单元测试，**避免在 `verl` 主仓内写大量难以维护的硬编码**。在云端 4×A800 节点上，仅需通过配置挂载 + 4 处最小侵入 Hook 即可将本项目接入 `verl`。

## 1. 无需改 `verl` 源码的插件式接入（零 Diff）

### 1.1 自定义 Reward Function（E1–E4 通用）
直接通过 `verl` 的 `custom_reward_function` 配置指向本仓库函数：

```bash
custom_reward_function.path=src/deepresearch_rl/verl_ext/reward_manager.py \
custom_reward_function.name=compute_score
```

该入口会调用 `deepresearch_rl.rewards.qa_reward.compute_qa_reward`，返回标准标量奖励（EM/F1 混合 + 格式合规奖励），并自动记录诊断指标。

### 1.2 多轮工具环境（`search + browse`）
使用 `verl` 的 Multi-turn `AgentLoop` / `ToolEnv` 机制（`verl/experimental/agent_loop/` 或 `sglang_rollout` multi-turn），注册 `src/deepresearch_rl/verl_ext/tool_env.py` 中的 `DeepResearchToolEnv`：
- 每次模型生成停止于 `</tool_call>`、`</search>` 或 `</browse>` 时，调用本地 `http://127.0.0.1:8080` 的 `/search` 或 `/browse`；
- 将工具返回包装为 `<tool_response>...</tool_response>` 追加至上下文，同时将对应 token 区间在 `response_mask`（即 `obs_mask`）中置 `0`。

## 2. 4 处最小侵入 `verl` 源码改动点

> 建议在云端拉取固定版本的 `verl`（如 `v0.4+` / main 稳定 commit）后，在独立分支 `feat/deepresearch-rl` 上应用以下 4 处局部改动（每处 < 30 行）。

### 改动点 1：透传多轮 `obs_mask`（`loss_mask`）与 `rollout_log_probs`
- **涉及位置**：
  - `verl/workers/rollout/vllm_rollout/` 或 `verl/experimental/agent_loop/`
  - `verl/trainer/ppo/ray_trainer.py`
- **改动要点**：
  1. 多轮交互结束组装 `DataProto` 时，将 `obs_mask`（模型生成 token 为 `1`，`<tool_response>` 与 padding 为 `0`）写入 `batch["response_mask"]`（注意区别于用于 attention 的 `attention_mask`，attention 仍需看见观测 token！）。
  2. Rollout 采样时强制开启 `logprobs=1`，收集每个采样 token 的 `rollout_log_probs` 存入 `batch["rollout_log_probs"]`（观测 token 位置填 `0.0`），供 D1 / E4 的 TIS 使用。
  3. 同步记录每个 token 或轨迹的 `policy_version` 存入 `non_tensor_batch["policy_versions"]`（E4 / D2 异步场景）。

### 改动点 2：接入 DAPO Dynamic Sampling 与 GSPO 序列级 Loss（E2）
- **涉及位置**：
  - `verl/trainer/ppo/core_algos.py`（`compute_policy_loss`）
  - `verl/trainer/ppo/ray_trainer.py`（`compute_advantage` 后过滤零方差组）
- **改动要点**：
  1. 在 `ray_trainer.py` 中开启 `algorithm.dynamic_sampling=True` 时，调用 `deepresearch_rl.verl_ext.torch_ops.filter_dynamic_sampling_groups` 剔除组内奖励标准差 `< 1e-4` 的 prompt 组，持续补采直至凑满有效 batch。
  2. 在 `core_algos.py` 中新增 `loss_mode == "gspo"` 分支，直接委托给 `deepresearch_rl.verl_ext.torch_ops.compute_gspo_policy_loss_torch`：
     - **关键细节**：序列级几何平均 log-ratio 的分母与求范围必须是 `response_mask`（即 `obs_mask`），绝不能包含 `<tool_response>` token！

### 改动点 3：接入 OPD-RLVR（`Qwen3-14B` Teacher Logprob 融合，E3）
- **涉及位置**：
  - `verl/trainer/ppo/ray_trainer.py`（`compute_advantage` 之前）
- **改动要点**：
  1. 将当前 batch 的 `(prompt_ids + response_ids)` 发送到运行在 GPU 2–3 的冻结 `Qwen3-14B` 服务（vLLM/SGLang `prompt_logprobs=1, max_tokens=0` 或独立 Ray TeacherWorker）获取 `teacher_log_probs`。
  2. 调用 `deepresearch_rl.verl_ext.torch_ops.compute_opd_rlvr_advantages_torch(rlvr_advantages, old_log_probs, teacher_log_probs, obs_mask, step=global_steps, ...)`：
     - 严格将 `obs_mask == 0` 处的蒸馏信号归零；
     - 按余弦退火系数 `opd_weight(step)` 将稠密 reverse-KL 信号融入 token 级优势；
     - 上报 `opd/mean_reverse_kl`、`opd/delta_clip_frac`、`opd/current_weight` 到 WandB。

### 改动点 4：接入 2+2 异步 Partial Rollout 与 TIS 纠偏（E4 / D1 / D2）
- **涉及位置**：
  - `verl/trainer/ppo/core_algos.py`（TIS 权重乘入 PPO/GSPO 梯度）
  - `verl/experimental/fully_async_policy/`（或独立 2+2 Async Coordinator）
- **改动要点**：
  1. **Partial Rollout 断点续采**：当 Trainer 完成一次参数更新并触发 NCCL 广播前，Rollout Worker 暂停尚未输出 `</answer>` 的长尾多轮轨迹，保存已生成 token IDs、已产生的 `rollout_log_probs`、`obs_mask` 与各段 `policy_version`；权重热更新完成后从断点继续生成剩余轮次。
  2. **Staleness 过滤**：Trainer 消费轨迹前检查 `staleness = current_train_step - min_token_policy_version`，超过 `max_staleness`（如 2）则丢弃并计入 `staleness/dropped_fraction`。
  3. **TIS 权重应用**：在 `compute_policy_loss` 中调用 `deepresearch_rl.verl_ext.torch_ops.compute_tis_weights_torch(old_log_probs, rollout_log_probs, obs_mask, truncation_cap=2.0)`，将截断权重 $w_t^{\text{TIS}}$ 乘到每个 action token 的 surrogate loss 上（梯度不回传至 `w_tis`，即 `.detach()`），并记录 `tis/ess_ratio`、`tis/kl_rollout_to_train`、`tis/clip_fraction`。

## 3. 云端 4×A800 启动前防 OOM 检查清单

- [ ] 启动 Ray 前设置：`ray start --head --num-gpus=4 --object-store-memory=8589934592`
- [ ] 确认本地 BM25 服务已启动且 RSS < 6GB：`ps -o rss,comm -p <retrieval_pid>`
- [ ] 确认 `actor_rollout_ref.actor.fsdp_config.param_offload=False` 且 `optimizer_offload=False`
- [ ] 确认 `actor_rollout_ref.model.enable_gradient_checkpointing=True`
- [ ] E3 启动前确认 `CUDA_VISIBLE_DEVICES=2,3` 上的 `Qwen3-14B` 服务已就绪，Actor 仅使用 `CUDA_VISIBLE_DEVICES=0,1`
- [ ] 先运行 5 step dry-run（`trainer.total_training_steps=5`）观测峰值主机内存与显存，确认无 OOM 风险后再跑全量实验。
