# 系统架构与 64GB 主机内存防 OOM 设计

## 1. 总体架构

```mermaid
flowchart LR
    subgraph Env["Local Retrieval Service (Host CPU, < 8GB RAM)"]
        IDX["SQLite FTS5 BM25 Index + Doc Store"]
        SRV["HTTP / FastAPI Server\nPOST /search, POST /browse"]
        IDX <--> SRV
    end

    subgraph Rollout["Multi-turn Rollout Workers (vLLM / SGLang)"]
        ACT["Qwen3-4B Actor Policy"]
        LOOP["AgentLoop (max_turns=6)\nObs Mask Builder + Rollout Logprob Logger"]
        ACT <--> LOOP
        LOOP <-->|"search / browse"| SRV
    end

    subgraph Teacher["OPD Teacher Service (E3 only, GPU 2-3)"]
        T14["Frozen Qwen3-14B (TP=2)\nSingle-pass Prefill Logprobs"]
    end

    subgraph Train["FSDP2 Actor Learner (verl)"]
        REW["QA Reward (EM/F1 + Format)"]
        ALG["Algorithm Core\nObs Mask | GRPO/DAPO/GSPO | OPD-RLVR | TIS"]
        OPT["Qwen3-4B FSDP2 Update"]
        REW --> ALG --> OPT
    end

    LOOP -->|"Trajectories + obs_mask + rollout_logprobs + policy_ver"| REW
    LOOP -.->|"E3: token ids"| T14
    T14 -.->|"teacher_logprobs"| ALG
    OPT -->|"NCCL Weight Sync"| ACT
```

## 2. 核心硬件约束：4×A800-40GB + 64GB 主机内存倒挂

本项目的云端目标节点具有典型的 **VRAM > Host RAM（160GB > 64GB）** 倒挂特征。如果沿用 `verl` / Ray 默认配置（默认开启 30% RAM 作为 Plasma 共享内存 + FSDP CPU Offload + 全内存加载 Wikipedia 倒排表），极易在第一个 Rollout Step 触发 Linux OOM Killer。

### 2.1 64GB 主机内存硬预算表

| 子系统 | 预算上限 | 关键防 OOM 措施 |
| :--- | :---: | :--- |
| Linux OS + Python/CUDA Runtime | 8 GB | 关闭无关守护进程，减少多进程 fork 复制 |
| Ray Plasma Object Store | **8 GB** | 显式 `ray start --object-store-memory=8589934592`（禁止默认 19GB+） |
| 本地 BM25 检索服务 (`search + browse`) | **< 6 GB**（红线 8 GB） | SQLite FTS5 磁盘索引 + `PRAGMA cache_size=-1048576`（1GB 硬顶）+ `PRAGMA mmap_size=0`（避免虚拟内存页常驻挤爆 RSS） |
| Actor + Rollout Python 进程（4 workers） | 24 GB | `fsdp_config.param_offload=False`、`optimizer_offload=False`、`low_cpu_mem_usage=True` |
| 安全余量（Page Cache / 瞬时峰值） | 18 GB | 保持 > 25% 内存余量，避免 Checkpoint 保存时 OOM |
| **合计** | **64 GB** | |

### 2.2 四类实验的 4×A800 GPU 编排方案

1. **E1（GRPO） & E2（DAPO+GSPO）— 4 卡 Colocated 同步模式**：
   - GPU 0–3 共同承载 `Qwen3-4B`：Rollout 阶段 `TP=1` × 4 副本高吞吐并行采样；Train 阶段切换为 FSDP2 `sharding_size=4` 更新（利用 vLLM/SGLang sleep mode 释放 KV cache，避免 CPU offload）。
   - 单卡 40GB VRAM 绰绰有余：`Qwen3-4B` BF16 权重仅 ~8GB，分片后每卡权重+梯度+AdamW 状态仅 ~8GB，剩余 ~30GB 用于长上下文激活与 KV cache。

2. **E3（OPD-RLVR）— 2 卡 Actor + 2 卡 Frozen Teacher 模式**：
   - **GPU 0–1**：`Qwen3-4B` Actor（Colocated Rollout + FSDP2 Train，每卡显存占用约 24–28GB）。
   - **GPU 2–3**：`Qwen3-14B` Teacher（`TP=2` 常驻 GPU，每卡权重 ~14GB；仅做 **单次 Prefill Forward 计算 student rollout 序列的 logprobs**，不做自回归解码，几乎无 KV cache 膨胀，且 **不占用主机 CPU 内存**）。

3. **E4（2+2 异步 Partial Rollout + TIS）— 2+2 训推分离异步模式**：
   - **GPU 0–1**：2 个独立的 `Qwen3-4B` Rollout Worker（DP=2，持续执行多轮 `search/browse` 采样，长尾未完成轨迹在权重同步点暂停并保留前缀状态，下一版本继续生成即 **Partial Rollout**）。
   - **GPU 2–3**：`Qwen3-4B` FSDP2 Trainer（消费队列中已完成的轨迹，使用 TIS 纠正跨版本与训推引擎差异）。
   - 权重同步走 **NCCL GPU-to-GPU 广播**，避免将完整 state_dict 汇聚到 64GB Host RAM。

## 3. 多轮交互协议与工具接口

模型使用统一的结构化多轮协议（兼容 Qwen3 原生 `<think>` 与工具调用格式）：

- 思考：`<think>...</think>`（参与 RL/OPD 梯度更新，`obs_mask = 1`）
- 工具调用（双工具）：
  - `<search>query</search>` 或 `<tool_call>{"name": "search", "arguments": {"query": "...", "top_k": 5}}</tool_call>`
  - `<browse>doc_id | page=1</browse>` 或 `<tool_call>{"name": "browse", "arguments": {"doc_id": "...", "page": 1, "query": "..."}}</tool_call>`
- 环境观测返回：`<tool_response>...</tool_response>`（**严格屏蔽梯度与蒸馏，`obs_mask = 0`**）
- 最终答案：`<answer>...</answer>`（参与 RL/OPD 梯度更新，`obs_mask = 1`）

### 为什么设计 `search + browse` 双工具？

- 仅靠 `search` 返回 top-5 长文本极易在 3–4 轮内把上下文撑爆超过 `4096` tokens；
- `search` 只返回 `doc_id`、标题、BM25 分数和 ~320 字符精简摘要，引导模型先粗定位；
- `browse(doc_id, page, query)` 允许模型对高价值文档做分页精读或围绕关键词抽取局部窗口（约 1800 字符），既还原真实 DeepResearch 行为，又显著控制多轮上下文长度与显存开销。

## 4. 核心算法模块设计

1. **Observation Mask (`src/deepresearch_rl/algorithms/obs_mask.py`)**：
   - 支持基于 Token Span、基于 Turn Segment 列表以及基于 XML/ChatML 标签三种构造方式；
   - 提供硬不变量检查（`validate_obs_mask`）：确保任何 Prompt Token 和 `<tool_response>` 观测 Token 的 mask 严格为 `0`，且每条有效训练轨迹至少包含 1 个有效 Action Token。
2. **GRPO / DAPO / GSPO (`src/deepresearch_rl/algorithms/grpo_dapo_gspo.py`)**：
   - **GRPO**：组内奖励标准化 $A_i = (r_i - \mu_g) / (\sigma_g + \epsilon)$，token 级对称裁剪。
   - **DAPO**：非对称 Clip-Higher（`eps_low=0.2, eps_high=0.28`）、Dynamic Sampling 过滤零方差组、Token-level 全局均值聚合、Overlong 软惩罚。
   - **GSPO**：仅在 `obs_mask == 1` 的 Action Token 上计算序列级几何平均重要性比率：
     $$s_i(\theta) = \exp\left(\frac{1}{\sum_t m_{i,t}} \sum_t m_{i,t} (\log \pi_\theta(y_{i,t}) - \log \pi_{\text{old}}(y_{i,t}))\right)$$
     消除多轮长轨迹中个别 token 比率爆炸导致的方差灾难。
3. **OPD-RLVR (`src/deepresearch_rl/algorithms/opd_rlvr.py`)**：
   - 将稀疏可验证结果奖励优势 $A_i^{\text{RLVR}}$ 与来自 `Qwen3-14B` 的稠密 on-policy reverse-KL 信号 $\Delta_t = \text{clip}(\log \pi_{\text{teacher}}(y_t) - \log \pi_{\text{student}}(y_t), -c, c)$ 融合；
   - 支持 **Advantage Shaping** 与 **Hybrid Loss** 两种模式，内置余弦/线性权重退火（前期加速探索与格式收敛，后期交由 RLVR 突破 Teacher 上限），并强制 `obs_mask` 归零屏蔽观测 token。
4. **TIS 与异步 Partial Rollout (`src/deepresearch_rl/algorithms/tis.py`)**：
   - 对训推引擎不一致（vLLM/SGLang `logp_rollout` vs FSDP `logp_train_old`）及异步版本滞后（staleness $s = v_{\text{train}} - v_{\text{rollout}}$），引入截断重要性采样权重：
     $$w_t^{\text{TIS}} = \min\left(\exp(\log \pi_{\text{train\_old}}(y_t) - \log \pi_{\text{rollout}}(y_t)), C\right)$$
   - 对跨策略版本生成的 Partial Rollout 轨迹，按 Token 记录其诞生时的 `policy_version` 与 `rollout_logprob`，支持按最大 staleness 阈值过滤过期轨迹或片段，并持续输出 ESS、KL、Clip Fraction、P99 Ratio 等健康指标。
