# Phase 2 实验与工程推进方案：`veRL` 官方源码扩展 + 同后端 FSDP2 全参对照

> **工作原则**：**先在 Mac 本地（¥0/小时）完成全部 Phase 2 代码、配置、单测与画图脚本并推上 GitHub → 再租一次 4×A100-40GB（约 7 小时）100% 满载一口气跑完全部数据 → 关机生成最终图表与技术报告。**
>
> 前置已完成的 Phase 1 详细实测数据见：[results_report.md](results_report.md)。

---

## 1. Phase 2 核心目标与科学假设

在 Phase 1 中，我们的自研 `1+1+2` 异步引擎 + 全 7 层 LoRA（`r=64`）已在 1,377 题 4 榜单上将 `Qwen/Qwen3-4B` 的 Macro EM 从 `13.4% → 29.4%`（`2.19×`）、Grounded EM 从 `9.0% → 24.7%`（`2.74×`）、OOD 2Wiki 提升至 `40.8%`（`3.85×`，GEM `5.05×`），且 2×2 瓶颈拆解显示：
* HotpotQA（`31.2%`）和 2Wiki（`30.2%`）仍有约三成样本属于 **`Evid=1 & EM=0`（已搜到答案但未综合答对）**。

**Phase 2 要回答两个核心问题（同时补齐简历的 `veRL` 源码魔改与 FSDP2 全参硬实力）**：
1. **工程目标**：基于 **`volcengine/verl` 官方源码**完成原生多轮 `search + browse` 工具插件、GCA v2 奖励与 IcePop 算子扩展，并导出可复现的源码补丁 `patches/verl_deepresearch.patch`。
2. **核心受控实验（零混杂变量 + 算法边界明确声明！）**：
   * 绝不拿“自研异步 LoRA”硬比“同步 `veRL` 全参”（会混入框架、同步/异步与采样差异）；
   * **明确算法组成边界**：Phase 2 在 4 卡共置 `veRL` 同步多轮 FSDP2 + vLLM HybridEngine 下运行 **`GRPO + DAPO Clip-Higher (0.2/0.28) + GCA v2 + k3 Ref-KL`**，**不含 Phase 1 `1+1+2` 异步线独有的 14B OPDVR 教师与显式 IcePop**——因此它是一组纯粹、干净的 **`veRL` 同后端 LoRA vs 全参容量对照**，绝不混称为“完整 V2.1 的等价迁移”；
   * **同时支持「同更新步数」与「同墙钟整机时间预算」**：先跑 `MODE=dryrun`（各 5 步）实测 LoRA 与全参各自的秒/步，写入 `timing_summary.jsonl`，再用 `LORA_STEPS` / `FULL_STEPS` 精确配平相同的整机时间预算（并固定 `data.seed`）：
     * **Group A（`veRL` FSDP2 + 全 7 层 LoRA）**：`lora_rank=64, lora_alpha=128, target_modules=all-linear, lr=1e-5`
     * **Group B（`veRL` FSDP2 + 全参数训练）**：`lora_rank=0, lr=1e-6`
   * **核心检验指标**：同配置（`max_turns=8, T=0.6, top_p=0.95`）1,377 题 4 榜单上的 **ID / OOD Grounded EM**、**`P(EM=1 | Evid=1)`（阅读综合准确率）**、**格式合规率**、**每题工具调用量** 与 **显存 / 吞吐效率**。

---

## 2. 硬件显存与内存安全账（4×A100-40GB + 64GB Host RAM）

| 项目 | 4 卡共置 `veRL` FSDP2 全参估算 | 防 OOM 强制配置 |
| :--- | :--- | :--- |
| 4B 模型参数分片（4 卡） | `1B/卡` → BF16 权重 `2GB` + 梯度 `2GB` + FP32 AdamW 状态 `8GB` ≈ **`12GB/卡`** | `actor_rollout_ref.actor.strategy=fsdp2` |
| 前向激活与长序列缓冲 | 开启变长打包与重计算后峰值约 `10–14GB/卡`（总计 `< 28GB / 40GB`） | `use_remove_padding=True`, `use_dynamic_bsz=True`, `enable_gradient_checkpointing=True` |
| 64GB 主机内存倒挂防线 | **严禁 CPU Offload**，限制 Ray Plasma 共享内存 | `param_offload=False`, `optimizer_offload=False`, `ray start --head --num-gpus=4 --object-store-memory=8589934592` |
| 本地 BM25 服务 | `< 0.5GB` RSS | `cache_mb=1024`, `mmap_mb=0`（复用现有 `/data/indexes/wiki_bm25.db`） |
| 独立 Python 环境 | 不破坏系统 Python 3.14 | 独立建 `/data/conda_envs/verl`（Python 3.11 + 兼容 `torch` + `vllm` + `flash-attn` + `pip install -e /data/verl`） |

---

## 3. 本地零成本开发清单（Milestone 1 — 已全部完成并跑绿单测 ✅）

> **实现状态**：以下 5 个模块均已在本地零 GPU 完成开发并通过全套单元测试（见 `tests/test_verl_tools_and_holdout.py`）：
> - `src/deepresearch_rl/verl_ext/verl_tools.py` + `configs/verl/deepresearch_tools.yaml`（原生 `veRL` `BaseTool` 异步双工具插件）
> - `src/deepresearch_rl/verl_ext/reward_manager.py`（新增 `compute_score_with_metrics` 字典返回）
> - `scripts/prepare_verl_multiturn_data.py`（原生 `veRL` 多轮 Parquet/JSONL 数据转换器）
> - `scripts/cloud/setup_verl_env.sh`（独立 Python 3.11 + 官方 `volcengine/verl` 源码环境 + 原生能力自检，不写多余补丁）
> - `scripts/cloud/run_verl_lora_vs_fullparam.sh`（`dryrun / lora / full / both` 四模式同后端 FSDP2 受控对照）
> - `scripts/eval_holdout_and_paired.py`（1,177 题纯净留出集 + 逐题 McNemar / Bootstrap 95% CI + 错题抽样）与 `scripts/plot_results.py`（高清论文图）。

### 模块 1：官方 `veRL` `BaseTool` 原生双工具插件
* **新建 `src/deepresearch_rl/verl_ext/verl_tools.py`**：
  * 兼容导入 `verl.tools.base_tool.BaseTool` / `ToolResponse`（本地无 `verl` 时提供轻量 Protocol/Fallback 以便零 GPU 单测）；
  * 实现 **`DeepResearchSearchTool`**（POST `http://127.0.0.1:8080/search`）与 **`DeepResearchBrowseTool`**（POST `http://127.0.0.1:8080/browse`），完整实现 `create / execute / calc_reward / release` 异步生命周期；
  * 按 `instance_id` 追踪会话内工具调用历史与重复调用检测，支持并发安全与自动清理。
* **新建 `configs/verl/deepresearch_tools.yaml`**：标准 `verl` multi-turn `tools:` YAML 配置，注册 `search` 与 `browse` 的 OpenAI Function Schema。

### 模块 2：`veRL` 多轮原生数据集转换器 & GCA v2 RewardManager 升级
* **新建 `scripts/prepare_verl_multiturn_data.py`**：
  * 读取 `/data/datasets/processed/train_hotpot_musique.jsonl` 与 `val_all_4benchmarks.jsonl`，补齐 `verl` multi-turn AgentLoop 所需的 `extra_info.tools_kwargs`（`search` + `browse` 的初始化参数）和 `agent_name`，导出至 `/data/datasets/verl_multiturn/{train,val}.parquet`。
* **升级 `src/deepresearch_rl/verl_ext/reward_manager.py`**：
  * 新增 `compute_score_with_metrics(...)`（或通过 `extra_info["return_dict"] = True` 返回 `{"score": total_reward, "em": ..., "f1": ..., "grounded_em": ..., "evid_cov": ..., "dup_call_rate": ..., "format_valid": ...}`），让 `veRL` 原生 logger 直接记录全套 GCA v2 行为指标。

### 模块 3：官方 `veRL` 源码安装与定制补丁脚本
* **新建 `scripts/cloud/setup_verl_env.sh`**：
  * 创建 `/data/conda_envs/verl`（Python 3.11），用 `uv` 安装匹配版本的 `torch`、`vllm`、`flash-attn`、`peft`、`pyarrow`、`ray`；
  * `git clone https://github.com/volcengine/verl.git /data/verl` 并固定 commit，创建独立分支 `feat/deepresearch-rl`，`pip install --no-deps -e /data/verl`；
  * 应用我们自定义的最小侵入补丁脚本 `scripts/cloud/patch_verl_source.py`（在 `verl/trainer/ppo/core_algos.py` 中注入 **IcePop `[0.5, 2.0]` 双边信任域屏蔽** + DAPO Clip-Higher，并核验多轮工具响应 `response_mask == 0` 零泄露），自动导出 `patches/verl_deepresearch.patch` 供仓库归档与面试展示！

### 模块 4：同后端 `veRL` LoRA vs FSDP2 全参受控对照启动脚本
* **新建 `scripts/cloud/run_verl_lora_vs_fullparam.sh`**：
  * 固定同一套 `verl.trainer.main_ppo` 参数：
    * `algorithm.adv_estimator=grpo`、`algorithm.use_kl_in_reward=False`、`actor_rollout_ref.actor.use_kl_loss=True`、`actor_rollout_ref.actor.kl_loss_coef=0.01`、`actor_rollout_ref.actor.kl_loss_type=low_var_kl`（即 Schulman k3 KL）
    * `actor_rollout_ref.actor.clip_ratio_low=0.2`、`actor_rollout_ref.actor.clip_ratio_high=0.28`（DAPO Clip-Higher）
    * `actor_rollout_ref.actor.strategy=fsdp2`、`actor_rollout_ref.ref.strategy=fsdp2`
    * `actor_rollout_ref.model.enable_gradient_checkpointing=True`、`actor_rollout_ref.actor.use_remove_padding=True`、`actor_rollout_ref.actor.use_dynamic_bsz=True`
    * `actor_rollout_ref.actor.fsdp_config.param_offload=False`、`optimizer_offload=False`
    * `actor_rollout_ref.rollout.name=vllm`、`actor_rollout_ref.rollout.load_format=safetensors`、`multi_turn.enable=True`、`tool_config_path=configs/verl/deepresearch_tools.yaml`
    * `custom_reward_function.path=src/deepresearch_rl/verl_ext/reward_manager.py`、`custom_reward_function.name=compute_score`
  * 支持三种模式：
    1. `MODE=dryrun`（5 步 FSDP2 全参冒烟，验证显存/64GB 内存/多轮工具/`response_mask`）
    2. `MODE=lora`（`lora_rank=64, lora_alpha=128, target_modules=all-linear, lr=1e-5`，跑 ~2.5 小时固定步数/时间预算）
    3. `MODE=full`（`lora_rank=0, lr=1e-6`，完全相同预算）
    4. `MODE=both`（自动依次跑完 `lora` → `full` → 导出权重 → 调 `run_cloud_eval.py` 同配置 `max_turns=8, T=0.6` 跑 1,377 题评测 → 调 `analyze_results.py` 输出对比与 2×2 拆解表！）

### 模块 5：论文级高清画图脚本 & 单元测试
* **新建 `scripts/plot_results.py`**：读取备份回 Mac 的 JSON/JSONL 日志，一键生成高清 PNG（300 DPI）放入 `docs/figures/`：
  1. `fig1_collapse_vs_refkl.png`：旧 V2（无 KL，Step 65 崩盘 `Grad 8.05`）vs V2.1（Ref-KL + 严格 OPDVR，150 步平稳登顶）双轴曲线；
  2. `fig2_minival_progression.png`：V2.1 `Step 30 → 60 → 90 → 120(Peak) → 150` 4 榜单 + Format/Dup 演化；
  3. `fig3_benchmark_and_2x2.png`：1,377 题 4 榜单 Before/After 柱状图 + `P(Evid=1)` vs `P(EM=1|Evid=1)` 2×2 瓶颈拆解图；
  4. `fig4_verl_lora_vs_full.png`：Phase 2 同后端 `veRL` LoRA vs FSDP2 全参对照图（跑完 Phase 2 后一键出图）。
* **新建 `tests/test_verl_tools_and_data.py`**：本地零 GPU 异步测试 `DeepResearchSearchTool` / `DeepResearchBrowseTool`（对接本地临时 BM25）、`prepare_verl_multiturn_data.py` 与 `compute_score_with_metrics`。

---

## 4. 下次租 4×A100 上云的一条龙时间表（总计 ~7 小时，100% 满载）

| 阶段 | 执行内容 | 预计耗时 |
| :---: | :--- | :---: |
| **Stage 0** | 从云端 `scp` 备份现有 `/data/outputs/{main_frontier_v2,main_frontier_v2_1,eval_*}` 到本地 Mac `results_4xa100/`（保底防丢） | ~2 分钟 |
| **Stage 1** | 补跑 **D2（5 步 Sync vs 5 步 Async）** 拿到自研 `1+1+2` 引擎真实吞吐加速比（`D1_STEPS=0` 或直接跑 D2 子命令） | ~10 分钟 |
| **Stage 2** | `git pull` 并运行 `bash scripts/cloud/setup_verl_env.sh` 装 `/data/conda_envs/verl` + `/data/verl` + 生成多轮 Parquet + 打上源码补丁导出 `patches/verl_deepresearch.patch` | ~30 分钟 |
| **Stage 3** | 运行 `MODE=dryrun bash scripts/cloud/run_verl_lora_vs_fullparam.sh`（5 步 FSDP2 全参冒烟，确认显存 `<32GB/卡`、RAM `<45GB`、多轮工具与 `response_mask` 零泄露） | ~15 分钟 |
| **Stage 4** | 进 `tmux new -s verl_ctrl` 运行 `MODE=both bash scripts/cloud/run_verl_lora_vs_fullparam.sh`（`veRL` LoRA `r=64` ~2.5h → `veRL` FSDP2 全参 ~2.5h → 1,377 题对齐评测 ~35m） | ~5.5–6 小时 |
| **Stage 5** | `scp` 拉回 Phase 2 结果 + `patches/verl_deepresearch.patch`，**立刻关机省钱**；在 Mac 本地跑 `plot_results.py` 出高清图 + 更新 `README.md` 与简历定稿！ | 本地 ¥0 |

---

## 5. 新开对话无缝接管指令（直接复制发给新对话即可）

如果你之后新开了一个对话继续推进，把下面这段话直接发给 AI 就能 100% 零成本接管：

> 请先阅读本仓库的 `README.md`、`docs/results_report.md` 和 `docs/phase2_verl_plan.md`。我们已完成 Phase 1（4×A100 V2.1 150 步训练及 1,377 题对齐评测，Macro EM 13.4% → 29.4%，OOD 2Wiki 40.8%，Format 99.8%）。现在请按照 `docs/phase2_verl_plan.md` 第 3 节的本地开发清单，在本地零成本逐步实现 `veRL` 官方 `BaseTool` 双工具插件、多轮数据转换器、`setup_verl_env.sh` & 补丁脚本、同后端 `veRL` FSDP2 LoRA vs 全参对照脚本、`plot_results.py` 与单元测试，全部测绿后我再租 4×A100 一次性上云跑完。
