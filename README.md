# DeepResearch RL (Agentic Post-Training Framework)

> **AI / 协作者快速接管入口**：本文档完整记录了本项目的技术路线、硬件约束、数据结构、云端目录约定、已完成进度与下一步执行清单。换新对话时，直接阅读本 README 即可 100% 接管上下文，无需重复沟通背景。

---

## 1. 项目定位与核心目标

本项目是面向复杂多跳检索问答（Multi-Hop DeepResearch）的 **Agentic RL 后训练工程框架**，从官方 **`Qwen/Qwen3-4B`**（指令/思考权重，非 `Qwen3-4B-Base` 预训练底座）出发，训练模型掌握自主拆解问题、多轮调用 `search`（粗检摘要）+ `browse`（分页/关键词聚焦精读）双工具并综合证据作答的能力。

* **远端代码仓库**：`git@github.com:Chenweichao2004/deepresearch-rl.git`（分支 `main`）
* **本机开发环境**：macOS + Python 3.12（零 GPU / 零 API 成本跑通全部单测、本地 BM25 检索服务、Eval Harness 与 D1/D2 数值干跑）
* **云端目标硬件**：**4×NVIDIA A100-SXM4-40GB（160GB VRAM）** + **64GB/96GB 主机内存** + **250GB 持久化数据盘（挂载于 `/data`）**

---

## 2. 2026 最前沿单主线技术栈（`1+1+2` 异步架构）

为最大化个人 4×A100-40GB / 64GB RAM 性价比，本项目保持 **数据契约与插件接口 100% 兼容 `verl`**，执行层采用自研全白盒轻量 **`1+1+2` 异步引擎**（[scripts/cloud/train_frontier_1_1_2.py](scripts/cloud/train_frontier_1_1_2.py)），直接对标同配置初始 `Qwen/Qwen3-4B`；如需验证参数容量上限，可在同一 `verl` 后端下再做 `LoRA vs FSDP2 全参` 的同 GPU 小时公平对照（详见 [docs/experiment_matrix.md](docs/experiment_matrix.md)）：

### 2.1 `1+1+2` 4×A100-40GB 流水线编排

```text
GPU 0 (40GB) ──▶ Qwen/Qwen3-4B vLLM Async Partial Rollout（支持 Runtime LoRA Hot-Swap，~0.5s 零重启切权重）
                     │  (trajectories + obs_mask + rollout_logprobs + policy_versions)
                     ▼
GPU 1 (40GB) ──▶ Qwen3-14B-AWQ Frozen OPDVR Teacher (A100 原生 awq_marlin ~10GB，单次 prefill 算 logprobs)
                     │  (teacher_logprobs，严格按 obs_mask 屏蔽检索观测 token)
                     ▼
GPU 2–3 (80GB) ─▶ 2×A100 PyTorch DDP BF16 + 全 7 层 LoRA (r=64, 1.32 亿参数，0 CPU offload，Snake 动态序列均衡)
                     │  (写内存盘 /dev/shm -> HTTP 动态热加载 LoRA 到 GPU 0)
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

## 6. 云端 4×A100 实验进展与新对话接管入口

> * **完整 Phase 1 实验数据与故障复盘详录**：[docs/results_report.md](docs/results_report.md)
> * **Phase 2（`veRL` 官方源码扩展 + 同后端 FSDP2 全参对照）执行方案与接管指令**：[docs/phase2_verl_plan.md](docs/phase2_verl_plan.md)

### Phase 1 已完成 ✅（4×A100-SXM4-40GB，1,377 题 100% 同配置对齐）
1. **端到端云端基础设施与持久化资产**：250GB `/data` 盘已保存 `Qwen/Qwen3-4B`、`Qwen/Qwen3-14B-AWQ`、4 榜单数据（12,001 train / 1,377 val）、137,432 篇 BM25 索引（`491 MB` RSS，`Search P50=33.8ms`，`Browse P50=0.05ms`）及 V1 / 旧 V2 / V2.1 全部权重与日志。
2. **V2.1（150 步，仅 3.8 小时，`2,147 tok/s`，`Sync=0.23s`，`Imb 4.8%→0.7%`）同配置对齐结果（`max_turns=8, T=0.6, top_p=0.95, final_turn_prompt=True`）**：

| Dataset | Split | Initial `Qwen3-4B`<br>EM / F1 / GEM | V1 `step80`<br>*(旧配置)* | **V2.1 `best_lora` (Step 120) ⭐**<br>EM / F1 / GEM | 净涨点 & 行为演化 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| HotpotQA (500) | ID | 0.178 / 0.274 / 0.156 | 0.332 / 0.436 / 0.302 | **0.388 / 0.512 / 0.356** | **+21.0pp EM (2.2×)**，Browse 11× |
| MuSiQue (252) | ID | 0.075 / 0.138 / 0.056 | 0.139 / 0.193 / 0.131 | **0.171 / 0.253 / 0.151** | **+9.6pp EM (2.3×)**，GEM **2.7×** |
| 2WikiMultiHopQA (500) | **OOD** | 0.106 / 0.189 / 0.076 | 0.370 / 0.433 / 0.338 | **0.408 / 0.489 / 0.384** | **+30.2pp EM (3.85×)**，GEM **5.05×** |
| Bamboogle (125) | **OOD** | 0.176 / 0.279 / 0.072 | 0.144 / 0.158 / 0.080 | **0.208 / 0.309 / 0.096** | **+3.2pp EM**，逆转 V1 倒退，全 4 榜正收益 |
| **Macro Avg** | **ALL** | **0.134 / 0.220 / 0.090** | 0.246 / 0.305 / 0.213 | **0.294 / 0.391 / 0.247** | **+16.0pp EM (2.19×)**，**Format 99.8%**，**Dup 3.3%** |

3. **三大真实故障闭环根治**：① V1 Over-Search / 复读 Hacking → **GCA v2 + 末轮收口**；② Greedy `T=0` 复读吸引子 → **Qwen3 `T=0.6` 采样**；③ 旧 V2 Step 65 策略崩盘（`Grad=8.05`）→ **零显存 `disable_adapter()` Reference k3 KL 锚点 + 严格 `em>=1.0` OPDVR 门控 + 非过期回退**，实现 150 步全程 `ESS=0.999`、`TIM_L1<0.02`、`Grad<0.36` 零崩盘（40/40 单元测试通过）。

### Phase 2 待推进（详见 [docs/phase2_verl_plan.md](docs/phase2_verl_plan.md)）⏭️
1. **本地零成本开发（租卡前在 Mac 完成）**：实现官方 `veRL` `BaseTool` 双工具插件、多轮数据转换器、`setup_verl_env.sh` 与源码补丁脚本、同后端 `veRL` FSDP2 LoRA vs 全参对照脚本、`plot_results.py` 论文级画图脚本与单元测试；
2. **下次租 4×A100 一条龙（~7 小时）**：`scp` 备份现有结果 → 10 分钟补跑 D2 异步加速比 → 装独立 `veRL` Python 3.11 源码环境并导出 `patches/verl_deepresearch.patch` → 5 步 FSDP2 全参冒烟 → 同后端受控对比 **`veRL` LoRA `r=64` vs `veRL` FSDP2 全参**（各 ~2.5h + 1,377 题对齐评测）。
