# DeepResearch RL (Agentic Post-Training on `verl`)

> **AI / 协作者快速接管入口**：本文档完整记录了本项目的技术路线、硬件约束、数据结构、云端目录约定、已完成进度与下一步执行清单。换新对话时，直接阅读本 README 即可 100% 接管上下文，无需重复沟通背景。

---

## 1. 项目定位与核心目标

本项目是面向复杂多跳检索问答（Multi-Hop DeepResearch）的 **Agentic RL 后训练工程框架**，基于 `verl` 训练 `Qwen3-4B` 掌握自主拆解问题、多轮调用 `search`（粗检摘要）+ `browse`（分页/关键词聚焦精读）双工具并综合证据作答的能力。

* **远端代码仓库**：`git@github.com:Chenweichao2004/deepresearch-rl.git`（分支 `main`）
* **本机开发环境**：macOS + Python 3.12（零 GPU / 零 API 成本跑通全部 35 项单测、本地 BM25 检索服务、Eval Harness 与 D1/D2 数值干跑）
* **云端目标硬件**：**4×NVIDIA A100-SXM4-40GB（160GB VRAM）** + **64GB/96GB 主机内存** + **250GB 持久化数据盘（挂载于 `/data`）**

---

## 2. 2026 最前沿单主线技术栈（`1+1+2` 架构）

为最大化个人租卡性价比，本项目采用 **1 条全栈 2026 最前沿主线训练（直接对标官方 `Qwen3-4B Base`）+ 2 项总耗时 < 30 分钟的极低成本工程短测**（详见 [docs/experiment_matrix.md](docs/experiment_matrix.md)）：

### 2.1 `1+1+2` 4×A100-40GB 流水线编排

```text
GPU 0 (40GB) ──▶ Qwen3-4B Async Partial Rollout (vLLM/SGLang，~8GB权重 + ~26GB KV Cache)
                     │  (trajectories + obs_mask + rollout_logprobs + policy_versions)
                     ▼
GPU 1 (40GB) ──▶ Qwen3-14B-AWQ Frozen OPDVR Teacher (A100 原生 Marlin ~10GB，单次 prefill 算 logprobs)
                     │  (teacher_logprobs，严格按 obs_mask 屏蔽检索观测 token)
                     ▼
GPU 2–3 (80GB) ─▶ Qwen3-4B FSDP2 全参 Trainer (每卡 ~16GB，关闭 CPU offload，开启动态 sequence balancing)
                     │  (NCCL GPU-to-GPU 热同步权重 -> GPU 0)
                     └─────────────────────────────────────────────────────────▲
```

> **⚠️ 两个不可违背的硬件约束**：
> 1. **A100（Ampere SM80）无原生 FP8 Tensor Core**：因此 GPU 1 上的 `Qwen3-14B` Teacher 默认使用 **`Qwen3-14B-AWQ`**（`--quantization awq_marlin`，~10GB VRAM，见 [scripts/cloud/start_teacher_14b_a100.sh](scripts/cloud/start_teacher_14b_a100.sh)），也支持 `TEACHER_MODE=bf16`（~35GB prefill-only）。
> 2. **64GB 主机内存倒挂防 OOM（160GB VRAM > 64GB RAM）**：
>    * 启动 Ray 必加 `--object-store-memory=8589934592`（Plasma 硬顶 8GB）；
>    * FSDP2 必设 `param_offload=False`、`optimizer_offload=False`、`enable_gradient_checkpointing=True`；
>    * 本地 BM25 服务基于 SQLite FTS5，设置 `PRAGMA cache_size=-1048576`（1GB 硬顶）+ `PRAGMA mmap_size=0`，RSS 严格 `< 6GB`。

### 2.2 核心算法与行为优化清单

| 模块 | 实现文件 | 核心机制与论文/工程对齐 |
| :--- | :--- | :--- |
| **Observation Mask** | `src/deepresearch_rl/algorithms/obs_mask.py` | 严格屏蔽 Prompt、Padding 与 `<tool_response>`/`<information>` 观测 token（`obs_mask=0`），处理截断未闭合标签，提供零泄露不变量校验 |
| **GRPO / DAPO / GSPO** | `src/deepresearch_rl/algorithms/grpo_dapo_gspo.py` | DAPO Clip-Higher (`0.2/0.28`)、Dynamic Sampling（剔除零方差组）、Overlong 软惩罚、Token-mean 聚合；**GSPO** 仅在 `obs_mask==1` 上计算序列级几何平均重要性比率 |
| **OPDVR (2026.08)** | `src/deepresearch_rl/algorithms/opd_rlvr.py` | 对齐 **arXiv:2608.24696**：ReLU 正确性门控在线蒸馏（答对轨迹仅保留 `max(0, Δ)`，答错轨迹仅保留 `min(0, Δ)`），兼容余弦退火与严格 obs_mask 屏蔽 |
| **IcePop / TIS + 异步 Staleness** | `src/deepresearch_rl/algorithms/tis.py` | 对齐 2026 `verl` `rollout_corr_helper.py`：支持单边 TIS 与 **IcePop 双边信任域屏蔽 `[0.5, 2.0]`**（双向极端离群 token 置零），含 `PartialRolloutState` 与 `filter_by_staleness` |
| **GCA 证据分层奖励** | `src/deepresearch_rl/rewards/qa_reward.py` | **Grounded Credit Assignment**：联合优化 EM/F1、格式合规、证据覆盖（`<tool_response>` 命中答案，防 `under-search`）与防重复工具调用惩罚（防 `reward hacking`） |
| **本地 BM25 双工具服务** | `src/deepresearch_rl/retrieval/` | SQLite FTS5 BM25（`search` 摘要 + `browse` 分页/关键词窗口），支持零依赖 HTTP 服务、FastAPI 工厂与 `ResilientRetrievalClient`（LRU + SQLite 持久缓存 + 自动重试 + 异常分类） |
| **Eval Harness 行为面板** | `src/deepresearch_rl/eval/` | 统一评测 ID/OOD 4 榜单，自动输出 `EM` / `F1` / **`Evid Cov`** / **`Grounded EM`** / **`Dup Call%`** / `Format` / `Turns` / `Search` / `Browse` |
| **`verl` 桥接扩展** | `src/deepresearch_rl/verl_ext/` | `reward_manager.py`（`compute_score`）、`tool_env.py`（`DeepResearchToolEnv`）、`teacher_client.py`（`OPDTeacherClient`）、`torch_ops.py`（PyTorch 可微算子） |

---

## 3. 数据集与检索库契约

* **ID 训练集**（`/data/datasets/processed/train_hotpot_musique.parquet`，1:1 均衡混合，防泄露去重后 **15,971 条**）：
  * `HotpotQA`（`hotpotqa/hotpot_qa`, `distractor`, 8,000 条）
  * `MuSiQue`（`dgslibisey/MuSiQue` / `bdsaglam/musique`, 8,000 条，自动滤除 `answerable=False`）
* **ID + OOD 评测集**（`/data/datasets/processed/val_all_4benchmarks.parquet`，**1,624 条**）：
  * ID：`HotpotQA Dev`（500）、`MuSiQue Dev`（499）
  * OOD：`2WikiMultiHopQA`（`framolfese/2WikiMultihopQA`, 500）、`Bamboogle`（`RUC-NLPIR/FlashRAG_datasets` `bamboogle` 兼容 `golden_answers`, 125）
* **检索知识库**：
  * 快速全闭环库：由 `prepare_datasets.py --extract-corpus` 抽取的 **134,502 篇**去重支撑语料 $\rightarrow$ `/data/indexes/wiki_bm25.db`；
  * 扩展全量库：支持用 `scripts/prepare_wiki_corpus.py --format dpr_tsv` 流式导入 DPR `wiki18` 全量维基快照。

---

## 4. 仓库目录结构

```text
deepresearch-rl/
├── README.md                                  # 项目总览与 AI 接管上下文手册（本文件）
├── Makefile                                   # 本地一键命令：test / smoke-eval / day2-all
├── pyproject.toml                             # 项目元数据与可选依赖分组
├── configs/
│   ├── hardware_4xa800_64g.yaml               # 40GBx4 + 64GB RAM 防 OOM 预算模板
│   ├── retrieval.yaml                         # BM25 服务参数配置
│   └── experiments/
│       ├── main_frontier_1_1_2.yaml           # ★ 2026 最前沿 1+1+2 单主线核心配置
│       └── e1~e4 / d1~d2 *.yaml               # 模块化对照实验与诊断参考配置
├── docs/
│   ├── architecture.md                        # 系统架构与 64GB 内存倒挂预算
│   ├── verl_patch_guide.md                    # verl 零 Diff 插件挂载 + 4 处最小改动清单
│   ├── experiment_matrix.md                   # 主线实验 + 2 项 <30min 短测验收标准
│   └── cloud_runbook_4xa100.md                # 无卡准备 -> 4xA100 开训逐行命令手册
├── data/smoke/                                # 本地零成本演习语料（10 篇）与 4 数据集样例
├── scripts/
│   ├── prepare_datasets.py                    # 清洗/防泄露/导出 verl Parquet + 抽取语料
│   ├── prepare_wiki_corpus.py                 # 流式构建 SQLite FTS5 BM25 索引
│   ├── build_bm25_index.py                    # 轻量 JSONL 建库 CLI
│   ├── start_retrieval_server.py              # 启动本地 search + browse HTTP 服务
│   ├── benchmark_retrieval.py                 # 多线程并发 QPS / P99 / RSS 压测
│   ├── run_smoke_eval.py                      # Eval Harness 运行入口（Mock / OpenAI vLLM）
│   ├── run_day2_diagnostics_dryrun.py         # D1 (Raw IS vs TIS vs IcePop) & D2 数值干跑
│   └── cloud/
│       ├── preflight_check.py                 # 起训前 1 秒全项体检与防 OOM 检查
│       ├── start_teacher_14b_a100.sh          # ★ GPU 1 启动 A100 兼容 Qwen3-14B-AWQ/BF16 老师
│       ├── launch_main_frontier_1_1_2.sh      # ★ 1+1+2 主线启动脚本（含 dynamic_bsz & balance_batch）
│       └── launch_e1~e4*.sh                   # 单项对照实验参考脚本
├── src/deepresearch_rl/                       # 核心源码包（零重依赖，本地 Mac 可直接运行）
└── tests/                                     # 35 项单元与集成测试（全部通过）
```

---

## 5. 本地零成本验证命令（macOS / 无 GPU）

```bash
make test        # 运行全部 35 项单元测试（Obs Mask / GRPO+DAPO+GSPO / OPDVR / IcePop+TIS / GCA / BM25 / Data）
make smoke-eval  # 建迷你 BM25 库并在 4 榜单上跑通端到端 Eval Harness（输出 outputs/smoke_eval/summary.md）
make day2-all    # 一键跑完数据准备演习 + Pre-Flight 体检 + 8 线程并发压测 + D1/D2 数值干跑
```

---

## 6. 当前云端落地进度与下一对话接管清单（Handoff Checklist）

### 已完成 ✅
1. **Day 1–Day 3 代码与单测全部完成并推至 GitHub**（35/35 tests pass）：包含全部核心算法（Obs Mask / DAPO+GSPO / OPDVR / IcePop+TIS）、GCA 证据分层奖励、Eval 行为面板、缓存重试检索客户端、数据清洗管道与 `verl` 桥接层。
2. **云端统一镜像无卡机已建好**：挂载 250GB 持久化数据盘至 `/data`（目录结构 `/data/{models,datasets,indexes,checkpoints,hf_cache,logs}`），已拉取代码至 `/data/deepresearch-rl`。
3. **后台全自动准备脚本 `/data/resume_all.sh` 正在执行中**（日志位于 `/data/logs/resume_all.log`），依次完成：
   * `[1/6]` `uv` 安装 `vllm` + `torch` + `transformers` + `datasets` + `pyarrow` + `modelscope` + `ray` + `wandb`
   * `[2/6]` 安装 `verl`（PyPI 或源码 fallback 至 `/data/verl`）
   * `[3/6]` 清理 pip/uv 缓存
   * `[4/6]` ModelScope 下载 `Qwen3-4B` $\rightarrow$ `/data/models/Qwen3-4B`、`Qwen3-14B-AWQ` $\rightarrow$ `/data/models/Qwen3-14B-AWQ`
   * `[5/6]` 生成 4 榜单 `verl` Parquet $\rightarrow$ `/data/datasets/processed/`
   * `[6/6]` 构建 134,502 篇 BM25 索引 $\rightarrow$ `/data/indexes/wiki_bm25.db`

### 下一步待执行（接管 AI 从这里继续）⏭️
1. **验收无卡准备产物**：检查 `/data/logs/resume_all.log` 确认出现 `=== ALL DONE! ===`，核对 `du -sh /data/models/* /data/datasets/processed/* /data/indexes/*`，确认无卡机 `verl` + `vllm` 均能正常 `import`（注意默认环境为 Python 3.14，若 `verl` 存在 3.14 兼容性问题则切 `conda` 建 Python 3.11 环境于 `/data/conda_envs/verl`）。
2. **切换至 4×A100-40GB 节点**（挂载同一 `/data` 数据盘，建议主机内存 96GB 或按 64GB 防 OOM 配置）：
   * 起本地 BM25 服务（`127.0.0.1:8080`）+ 启动 Ray（`--object-store-memory=8589934592`）+ 跑 `scripts/cloud/preflight_check.py --strict-cloud`；
   * 评测官方 **`Qwen3-4B Base`** 拿到 4 榜单（ID + OOD）基线 `EM / F1 / Evid Cov / Grounded EM / Dup Call%`；
   * 应用 [docs/verl_patch_guide.md](docs/verl_patch_guide.md) 的 4 处最小 `verl` Hook，起 GPU 1 `Qwen3-14B-AWQ` 老师服务；
   * 跑 **5-step Dry-run**（验证显存、内存、OPDVR、IcePop、BM25 延迟全健康）；
   * 跑 **30-step D1 短测**（`Raw IS vs TIS vs IcePop`）+ **5-step D2 系统测速**（同步 vs 异步吞吐、`balance_batch` 负载不均率）；
   * 跑 **1+1+2 主线正式训练（300–400 steps）** 并评测最终模型对比 Base 涨点！
