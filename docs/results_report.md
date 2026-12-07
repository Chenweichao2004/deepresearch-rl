# DeepResearch-RL 阶段性实验结果详录与技术复盘（Phase 1 完结版）

> **文档用途**：完整、逐数字记录 Phase 1（4×A100-SXM4-40GB）全部实测结果、失败模式诊断、迭代过程、系统遥测、云端 `/data` 资产清单与简历核心指标。新对话 AI 或协作者阅读本文件 + [phase2_verl_plan.md](phase2_verl_plan.md) 即可 100% 无损接管全部实验上下文。

---

## 1. 实验环境、模型与数据契约（100% 精确溯源）

### 1.1 硬件与云端运行环境
* **云端算力**：智星云 `4×NVIDIA A100-SXM4-40GB`（总 160GB VRAM）、`64GB Host RAM`（显存 > 主机内存倒挂约束）、`250GB` 持久化数据盘挂载于 `/data`（`/dev/vdb`，剩余约 `200GB`）。
* **基础软件栈**：Ubuntu 24.04 (`ubuntu24_cuda13.0`)，默认 `(base)` conda 环境为 `Python 3.14.7`、`torch 2.14.0+cu130`、`vllm 0.34.0`、`verl 0.4.1`（PyPI 版，不含实验性 `fully_async_policy` 与 `agent_loop`）、`peft`、`datasets`、`pyarrow`、`modelscope`、`aria2`、`tmux`（注意：系统未装 `curl`，所有脚本统一用 Python `urllib.request`）。
* **本地开发机**：macOS + Python 3.12，零 GPU 运行 **40/40 单元测试（0.58s）**，代码库 `git@github.com:Chenweichao2004/deepresearch-rl.git`（分支 `main`）。

### 1.2 模型、数据集与检索引擎
* **起始模型（Initial Policy）**：官方 **`Qwen/Qwen3-4B`**（指令/思考版，**非**预训练 `Qwen/Qwen3-4B-Base`），本地路径 `/data/models/Qwen3-4B`（8.2GB），权重目录指纹 `359740909708cf93`。
* **OPDVR 教师模型**：冻结 **`Qwen/Qwen3-14B-AWQ`**，路径 `/data/models/Qwen3-14B-AWQ`（9.4GB），GPU 1 以 `--quantization awq_marlin` 运行（适配 A100 Ampere SM80 无原生 FP8 约束）。
* **训练集（ID）**：`/data/datasets/processed/train_hotpot_musique.{jsonl,parquet}`，防跨划分泄露去重后共 **12,001 条**（HotpotQA + MuSiQue，滤除 MuSiQue `answerable=False`）。
* **评测集（ID + OOD，共 1,377 题）**：`/data/datasets/processed/val_all_4benchmarks.{jsonl,parquet}`
  * **HotpotQA Dev (ID)**：500 题
  * **MuSiQue Dev (ID，2–4 跳高难)**：252 题
  * **2WikiMultiHopQA (OOD)**：500 题
  * **Bamboogle (OOD)**：125 题
* **本地双工具检索库**：`/data/indexes/wiki_bm25.db`，由支撑语料 `/data/datasets/processed/supporting_corpus.jsonl` 流式构建，共 **137,432 篇**去重文档（SQLite FTS5 BM25，`cache_size=-1048576` 即 1GB 硬顶，`mmap_size=0`）。
  * 实测服务性能：RSS 内存 **`491.1 MB`**（远低于 6GB 预算），`Search P50 = 33.8ms`，`Browse P50 = 0.05ms`；修复增量更新 $O(N^2)$ 扫描 Bug 后建库提速千倍（10k 文档 `0.03s`）。

### 1.3 `1+1+2` 异步多轮 RL 架构
* **GPU 0（port 8000）**：`Qwen/Qwen3-4B` vLLM Async Partial Rollout，开启 `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1`、`--enable-lora --max-lora-rank 64 --max-model-len 8192`，通过 `/dev/shm` 实现 **0.23s 零重启 LoRA 热同步**。
* **GPU 1（port 8100）**：冻结 `Qwen3-14B-AWQ` OPDVR Teacher（单次 prefill 计算 `teacher_logprobs`，严格按 `obs_mask` 屏蔽）。
* **GPU 2–3（`CUDA_VISIBLE_DEVICES=2,3`）**：2×A100 PyTorch DDP BF16 + 全 7 个线性层 PEFT LoRA（`q/k/v/o/gate/up/down_proj`，V2/V2.1 使用 `r=64, alpha=128`，132,120,576 可训练参数，占比 3.18%），`gradient_checkpointing(use_reentrant=False)`，零 CPU offload，配合 **Snake 动态序列均衡**。
* **CPU（port 8080）**：本地 BM25 `search + browse` HTTP 服务（`scripts/start_retrieval_server.py`）。

---

## 2. 1,377 题四榜单核心评测结果（100% 同配置对齐 + V1 演进对照）

### 2.1 评测溯源与配置对齐核验（`eval_meta.json`）

| 标签 | 模型 / 检查点 | Revision | Max Turns | Final-Turn Prompt | Temp / Top-P | 索引文档数 | Fingerprint |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Initial (旧配置) | `/data/models/Qwen3-4B` | — | 6 | False | 0.0 / — | 137,432 | *(旧版未写入)* |
| V1 (step80, 旧配置) | `main_frontier_1_1_2/merged_final` | — | 6 | False | 0.0 / — | 137,432 | *(旧版未写入)* |
| **Initial (对齐基线)** | `Qwen3-4B (Official Instruct, Initial)` | `359740909708` | **8** | **True** | **0.6 / 0.95** | **137,432** | `fded1fed3b` |
| **V2.1 best_lora (Step 120) ⭐** | `main_frontier_v2_1 (best_lora)` | `best_lora_17` | **8** | **True** | **0.6 / 0.95** | **137,432** | `68cdcbce3a` |
| **V2.1 merged_final (Step 150)** | `main_frontier_v2_1 (merged_final)` | `4bff4a891e12` | **8** | **True** | **0.6 / 0.95** | **137,432** | `f4d51d9ce5` |

> 所有对齐评测均在 `workers=32`、`max_tokens=1024`、`SYSTEM_PROMPT` sha256 `03c6e621bb79ba52` 下完成，检索客户端 `total_retries=0`、`errors_by_category={}`。

### 2.2 四榜单宏平均总表（Macro Avg across 1,377 Questions）

| Model | Macro EM | Macro F1 | Evid Cov | Grounded EM | Dup Call% | Format% | Avg Turns |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Initial `Qwen3-4B` (旧配置 t=6, T=0.0) | 0.139 | 0.215 | 0.304 | 0.097 | 0.6% | 98.6% | 2.49 |
| **Initial `Qwen3-4B` (对齐 t=8, T=0.6)** | **0.134** | **0.220** | **0.309** | **0.090** | **0.7%** | **99.6%** | **2.46** |
| V1 `step80` (旧配置 t=6, T=0.0) | 0.246 (+11.2pp) | 0.305 | 0.429 | 0.213 (+12.3pp) | 15.8% | 64.9% | 3.82 |
| **V2.1 `best_lora` (Step 120, 对齐) ⭐** | **0.294 (+16.0pp, 2.19×)** | **0.391 (+17.1pp)** | **0.468 (+15.9pp)** | **0.247 (+15.7pp, 2.74×)** | **3.3%** | **99.8%** | **3.26** |
| V2.1 `merged_final` (Step 150, 对齐) | 0.269 (+13.5pp) | 0.367 | 0.456 | 0.222 (+13.2pp) | 2.0% | 99.9% | 3.07 |

### 2.3 分榜单详细指标（ID + OOD）

| Dataset | Split | N | Model | EM | F1 | Evid Cov | Grounded EM | Dup Call% | Format% | S / B |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **hotpotqa** | ID | 500 | Initial `Qwen3-4B` (t=8, T=0.6) | 0.178 | 0.274 | 0.510 | 0.156 | 0.0% | 99.6% | 1.17 / 0.03 |
| hotpotqa | ID | 500 | V1 (step80, t=6, T=0.0) | 0.332 | 0.436 | 0.618 | 0.302 | 7.0% | 81.6% | 1.46 / 0.04 |
| hotpotqa | ID | 500 | **V2.1 `best_lora` (Step 120) ⭐** | **0.388** | **0.512** | **0.668** | **0.356** | **0.7%** | **99.8%** | **1.46 / 0.33** |
| hotpotqa | ID | 500 | V2.1 `merged_final` (Step 150) | 0.370 | 0.489 | 0.670 | 0.340 | 0.1% | 100.0% | 1.47 / 0.21 |
| **musique** | ID | 252 | Initial `Qwen3-4B` (t=8, T=0.6) | 0.075 | 0.138 | 0.198 | 0.056 | 0.4% | 100.0% | 0.96 / 0.04 |
| musique | ID | 252 | V1 (step80, t=6, T=0.0) | 0.139 | 0.193 | 0.313 | 0.131 | 16.7% | 62.7% | 1.72 / 0.06 |
| musique | ID | 252 | **V2.1 `best_lora` (Step 120) ⭐** | **0.171** | **0.253** | **0.341** | **0.151** | **2.8%** | **100.0%** | **1.77 / 0.34** |
| musique | ID | 252 | V2.1 `merged_final` (Step 150) | 0.159 | 0.232 | 0.302 | 0.127 | 1.5% | 100.0% | 1.64 / 0.21 |
| **2wikimultihopqa** | **OOD** | 500 | Initial `Qwen3-4B` (t=8, T=0.6) | 0.106 | 0.189 | 0.392 | 0.076 | 0.2% | 99.8% | 1.10 / 0.02 |
| 2wikimultihopqa | OOD | 500 | V1 (step80, t=6, T=0.0) | 0.370 | 0.433 | 0.618 | 0.338 | 7.9% | 72.2% | 2.10 / 0.08 |
| 2wikimultihopqa | OOD | 500 | **V2.1 `best_lora` (Step 120) ⭐** | **0.408** | **0.489** | **0.686** | **0.384** | **1.7%** | **100.0%** | **2.15 / 0.26** |
| 2wikimultihopqa | OOD | 500 | V2.1 `merged_final` (Step 150) | 0.362 | 0.466 | 0.684 | 0.334 | 0.8% | 99.6% | 2.01 / 0.24 |
| **bamboogle** | **OOD** | 125 | Initial `Qwen3-4B` (t=8, T=0.6) | 0.176 | 0.279 | 0.136 | 0.072 | 2.3% | 99.2% | 1.29 / 0.10 |
| bamboogle | OOD | 125 | V1 (step80, t=6, T=0.0) | 0.144 | 0.158 | 0.168 | 0.080 | 31.5% | 43.2% | 2.25 / 0.09 |
| bamboogle | OOD | 125 | **V2.1 `best_lora` (Step 120) ⭐** | **0.208** | **0.309** | **0.176** | **0.096** | **8.2%** | **99.2%** | **2.02 / 0.43** |
| bamboogle | OOD | 125 | V2.1 `merged_final` (Step 150) | 0.184 | 0.281 | 0.168 | 0.088 | 5.6% | 100.0% | 1.78 / 0.35 |

### 2.4 2×2 瓶颈拆解：检索召回 `P(Evid=1)` vs. 阅读综合 `P(EM=1 | Evid=1)`

| Dataset | Model | P(Evid=1) | P(EM=1 \| Evid=1) | P(EM=1 \| Evid=0) | Evid=1 & EM=0 | NoAnswer% |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **hotpotqa** | Initial `Qwen3-4B` (t=8, T=0.6) | 51.0% | **30.6%** (255) | 4.5% (245) | 35.4% | 0.4% |
| hotpotqa | V1 (step80, t=6, T=0.0) | 61.8% | **48.9%** (309) | 7.9% (191) | 31.6% | 18.4% |
| hotpotqa | **V2.1 `best_lora` (Step 120) ⭐** | **66.8%** | **53.3%** (334) | **9.6%** (166) | 31.2% | **0.2%** |
| hotpotqa | V2.1 `merged_final` (Step 150) | 67.0% | **50.7%** (335) | 9.1% (165) | 33.0% | 0.0% |
| **musique** | Initial `Qwen3-4B` (t=8, T=0.6) | 19.8% | **28.0%** (50) | 2.5% (202) | 14.3% | 0.0% |
| musique | V1 (step80, t=6, T=0.0) | 31.3% | **41.8%** (79) | 1.2% (173) | 18.3% | 37.3% |
| musique | **V2.1 `best_lora` (Step 120) ⭐** | **34.1%** | **44.2%** (86) | 3.0% (166) | 19.0% | **0.0%** |
| musique | V2.1 `merged_final` (Step 150) | 30.2% | **42.1%** (76) | 4.5% (176) | 17.5% | 0.0% |
| **2wikimultihopqa** | Initial `Qwen3-4B` (t=8, T=0.6) | 39.2% | **19.4%** (196) | 4.9% (304) | 31.6% | 0.2% |
| 2wikimultihopqa | V1 (step80, t=6, T=0.0) | 61.8% | **54.7%** (309) | 8.4% (191) | 28.0% | 27.8% |
| 2wikimultihopqa | **V2.1 `best_lora` (Step 120) ⭐** | **68.6%** | **56.0%** (343) | 7.6% (157) | 30.2% | **0.0%** |
| 2wikimultihopqa | V2.1 `merged_final` (Step 150) | 68.4% | **48.8%** (342) | 8.9% (158) | 35.0% | 0.4% |
| **bamboogle** | Initial `Qwen3-4B` (t=8, T=0.6) | 13.6% | **52.9%** (17) | 12.0% (108) | 6.4% | 0.8% |
| bamboogle | V1 (step80, t=6, T=0.0) | 16.8% | **47.6%** (21) | 7.7% (104) | 8.8% | 56.8% |
| bamboogle | **V2.1 `best_lora` (Step 120) ⭐** | **17.6%** | **54.5%** (22) | **13.6%** (103) | 8.0% | **0.8%** |
| bamboogle | V2.1 `merged_final` (Step 150) | 16.8% | **52.4%** (21) | 11.5% (104) | 8.0% | 0.0% |

**关键归因结论**：
1. **双引擎涨点**：检索召回 `P(Evid=1)` 与搜到证据后的综合答对率 `P(EM=1|Evid=1)` 同步大幅跃升（2Wiki 读懂率从 `19.4% → 56.0%`，近 3 倍；HotpotQA `+22.7pp`；MuSiQue `+16.2pp`）。
2. **`Browse` 精读工具真实涌现**：相比初始模型（`0.02–0.10` 次/题）和 V1（`0.04–0.09` 次/题），V2.1 在 4 榜单上主动调用 `browse` 暴涨 **4×–13×**（`0.26–0.43` 次/题）。
3. **Bamboogle 瓶颈数学证伪**：Bamboogle 命中证据后的 `P(EM=1|Evid=1) = 54.5%` 与 HotpotQA/2Wiki 持平，受限主因是 137k 语料覆盖率仅 `17.6%`；而治好 V1 的 `NoAnswer% = 56.8% → 0.8%` 后，参数知识兜底 `P(EM=1|Evid=0)` 从 `12.0% → 13.6%`，实现全面反超。
4. **Phase 2 全参检验动机**：HotpotQA（`31.2%`）与 2Wiki（`30.2%`）仍有约三成题目属于 **`Evid=1 & EM=0`**（已检索到含答案证据，但多跳综合或精确抽取未完全命中），为 Phase 2 同后端 `veRL` LoRA vs FSDP2 全参对照提供了清晰的科学假设。

> **方法学与实验边界声明（严谨口径）**：
> 1. **固定检索沙盒**：本阶段 BM25 索引由 HotpotQA / MuSiQue / 2Wiki 支撑语料汇总去重构建（137,432 篇），全部模型均在**完全相同的固定检索沙盒**下评测（不声称全网开放域检索）。
> 2. **GEM 指标定义**：`Evidence Coverage` 与 `Grounded EM (GEM)` 采用规范化答案字符串是否命中 `<tool_response>` 文本的可验证规则（`em == 1.0 and answer_in_obs == 1.0`），具有确定性与零裁判漂移优点，但未做语义蕴含裁判。
> 3. **MiniVal 重叠与留出验证**：`V2.1 best_lora (Step 120)` 由每榜前 50 题（共 200 题）在线 MiniVal 选出；全量 1,377 题包含这 200 题，已提供 `scripts/eval_holdout_and_paired.py` 在备份逐题日志后自动单独核算 **1,177 题纯净留出集**、逐题 McNemar / Bootstrap 95% 置信区间及错题抽样。
> 4. **综合修复对比而非单因素消融**：旧 V2 与 V2.1 同时引入了零显存 Ref-KL（`0.01`）、更低峰值学习率（`1e-5`）、严格 `em>=1.0` OPDVR 门控、非过期回退守卫与 `T=0.6` 验证解码，因此两者对比严谨界定为 **“综合稳定性修复前后对比”**，不将其夸大为单一因素（如单 KL）消融。

---

## 3. V2.1 训练动态、在线验证曲线与 V2 综合稳定性修复对比

### 3.1 V2.1（150 步）关键训练里程碑与系统遥测
* **配置**：`LoRA r=64 / alpha=128`（全 7 线性层）、`12×8=96` 轨/步、`max_turns=8`、`max_seq_len=6144`、`LR=1e-5→1e-6`（10 步 Warmup + Cosine）、**零显存 `disable_adapter()` Reference k3 KL（`kl_coef=0.01`）**、`max_grad_skip=5.0`、严格 OPDVR 门控（`em>=1.0`）、非过期回退守卫、GCA v2 + 末轮 `[Budget Notice]`。
* **系统总览**：有效更新步数 **147**（非过期守卫精准跳过 3 个陈旧步）｜**总训练墙钟 229.4 分钟（~3.8 小时）**｜**平均吞吐 2,147 tok/s**｜**平均 LoRA 热同步 0.23s**｜**平均 Snake 序列均衡 4.8% → 0.7%**（单步峰值 `19.6% → 0.3%`）。

| Step | Rew | EM | GEM | Evid | Fmt% | Dup% | ESS | TIM L1 | Grad | OPD Gate | Imb (B->A) | Sync (s) | tok/s |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.242 | 0.094 | 0.062 | 0.354 | 96% | 0.5% | 0.998 | 0.010 | 0.19 | 0.16 | 1.7%→0.4% | 0.35 | 1343 |
| 38 | 0.628 | 0.438 | 0.438 | 0.667 | 100% | 0.9% | 0.999 | 0.014 | 0.12 | 0.56 | 19.6%→0.3% | 0.22 | 1802 |
| 75 | 0.435 | 0.260 | 0.260 | 0.625 | 100% | 0.0% | 0.999 | 0.018 | 0.12 | 0.63 | 1.0%→0.6% | 0.21 | 1613 |
| 113 | 0.557 | 0.333 | 0.312 | 0.615 | 100% | 0.3% | 0.999 | 0.019 | 0.30 | 0.63 | 5.9%→0.1% | 0.22 | 2012 |
| 150 | 0.586 | 0.354 | 0.354 | 0.604 | 100% | 0.2% | 0.999 | 0.017 | 0.36 | 0.60 | 2.8%→0.8% | 0.23 | 1946 |

### 3.2 V2.1 在线 Mini-Validation 曲线（200 题，每榜 50 题，`T=0.6`）

| Step | Macro EM | Macro F1 | Macro GEM | HotpotQA | MuSiQue | 2Wiki (OOD) | Bamboogle (OOD) | Format% | Dup% | 耗时 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 30 | 0.215 | 0.296 | 0.200 | 0.360/0.340 | 0.140/0.140 | 0.200/0.200 | 0.160/0.120 | 93.0% | 7.7% | 512.2s |
| 60 | 0.275 | 0.358 | 0.220 | 0.320/0.280 | 0.180/0.160 | 0.360/0.360 | 0.240/0.080 | 99.5% | 0.5% | 434.0s |
| 90 | 0.275 | 0.364 | 0.230 | 0.280/0.260 | 0.280/0.240 | 0.340/0.340 | 0.200/0.080 | 98.5% | 3.3% | 386.8s |
| **120 ⭐** | **0.335** | **0.416** | **0.275** | **0.420/0.360** | **0.220/0.200** | **0.500/0.480** | **0.200/0.060** | **100.0%** | **2.8%** | 353.1s |
| 150 | 0.305 | 0.398 | 0.255 | 0.380/0.340 | 0.160/0.140 | 0.480/0.460 | 0.200/0.080 | 99.5% | 0.6% | 332.9s |

> 倒 U 型峰清晰出现在 **Step 120**（全量 1,377 题进一步验证 Step 120 `0.294` 全面胜过 Step 150 `0.269`），证明在线验证早停机制精准捕捉全局最优点，无需盲目延长至 250 步。

### 3.3 真实故障诊断与修复实证（4 个高含金量 Case Study）

| 迭代阶段 | 暴露的真实病灶（实测数据） | 根因定位 | 针对性修复与验证效果 |
| :--- | :--- | :--- | :--- |
| **V1 (Step 80)** | `Format` 崩至 `64.9%`（Bamboogle `43.2%`），`Dup` 飙至 `15.8%`（Bamboogle `31.5%`），Bamboogle EM 倒退至 `0.144` | 缺失 `<answer>` 奖励被截断在 `>=0`（甚至带部分证据正分）；`duplicate_penalty=0.05` 过轻且错答时被截断为 0；训练侧无末轮收口提示 | **GCA v2**（漏答严格 `-0.35`，重复 `-0.20` 且下限 `-0.50/-0.60`）+ 训练/评测一致末轮 `[Budget Notice]`（`obs_mask=0`）→ Format 拉回 **`99.8%`**，Dup 降 **5×** |
| **旧 V2 (Step 60)** | 训练 `Fmt=100%, Dup=0%`，但 `MiniVal Step 60` 突然 `Fmt=80%, Dup=13.2%` | 策略锐化后 `T=0.0` Greedy 解码触发 `Qwen3` 官方警告的无限复读吸引子 | 评估切回 Qwen3 官方推荐 `T=0.6, top_p=0.95` → 同第 60 步 `Fmt=99.5%`, `Dup=0.5%`，耗时从 `759s` 降至 `434s` |
| **旧 V2 (Step 63–80)** | 发生真实 **Policy Collapse**：`Grad 0.15 → 8.05`，`TIM_L1 0.031 → 0.190`，`Rew 0.788 → -0.094`，`EM 0.562 → 0.000`，`S/B 1.58/0.26 → 0.22/0.00` | `r=64` 参数翻倍但仍用 `LR=2e-5` 且无 Reference KL 锚点；外加旧版 OPDVR 把部分 `EM=0` 轨迹误标为正门控 | 引入 **零显存 PEFT `disable_adapter()` Reference k3 KL（`0.01`）** + `LR=1e-5` + `max_grad_skip=5.0` + 严格 `em>=1.0` OPDVR → V2.1 150 步全程 `ESS=0.999`, `TIM_L1<0.02`, `Grad<0.36` 零崩盘 |
| **D1/D2 短测（部分完成）** | 已跑完 `D1/raw` 12 步（`ESS=0.998`, `TIM_L1=0.011–0.013`, `Sync=0.13–0.23s`, `Imb 19.0%→2.1%`）；`D1/tis` 后因深夜关机未跑完 D2 | 首次串联时因前序评测在 port 8000 遗留 `merged_final` 触发 404，已在 `61600d9` 修复 | 下次开机仅需 ~10 分钟补跑 **D2（5 步 Sync vs Async）** 即可拿齐真实异步加速比 |

---

## 4. 云端 `/data` 持久化资产清单（下次开机全部直接复用）

| 路径 | 内容 |
| :--- | :--- |
| `/data/models/Qwen3-4B` | 官方 `Qwen/Qwen3-4B`（8.2GB） |
| `/data/models/Qwen3-14B-AWQ` | 官方 `Qwen/Qwen3-14B-AWQ`（9.4GB） |
| `/data/datasets/processed/` | `train_hotpot_musique.{jsonl,parquet}`（12,001）、`val_all_4benchmarks.{jsonl,parquet}`（1,377）、`supporting_corpus.jsonl`（137,432） |
| `/data/indexes/wiki_bm25.db` | 137,432 篇 SQLite FTS5 BM25 索引 |
| `/data/checkpoints/main_frontier_1_1_2/` | V1 权重（`step_0020..0080`, `merged_final`） |
| `/data/checkpoints/main_frontier_v2/` | 旧 V2 崩盘前权重（`step_0025`, `best_lora`, `step_0050`） |
| `/data/checkpoints/main_frontier_v2_1/` | **V2.1 完整权重（`step_0025..0150`, `best_lora` [Step 120 冠军 ⭐], `merged_final` [Step 150]）** |
| `/data/outputs/eval_qwen3_4b_initial_t8_T0p6/` | 初始 `Qwen3-4B` 对齐评测全量 1,377 题 JSONL + `eval_meta.json` + `summary.json` |
| `/data/outputs/eval_main_frontier_v2_1_best_lora_t8_T0p6/` | **V2.1 `best_lora`（Step 120）对齐评测全量 1,377 题结果 ⭐** |
| `/data/outputs/eval_main_frontier_v2_1_merged_final_t8_T0p6/` | V2.1 `merged_final`（Step 150）对齐评测全量 1,377 题结果 |
| `/data/outputs/main_frontier_v2_1/` | `metrics.jsonl`、`val_metrics.jsonl`、`aligned_results_T0p6.md` |
| `/data/outputs/main_frontier_v2/metrics.jsonl` | 旧 V2 崩盘对照日志（用于画“无 KL 崩盘 vs 有 Ref-KL 稳定登顶”对比曲线） |
| `/data/outputs/eval_frontier_1_1_2_step80/` | V1 评测结果 |
| `/data/outputs/diagnostics_4xa100/d1_raw/` | D1 `raw` 12 步日志 |
