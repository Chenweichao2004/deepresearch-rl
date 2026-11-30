# 实验战略：2026 最前沿单主线（`1+1+2`）+ 低成本工程短诊断

面向个人算力（**4×A800-SXM4-40GB / 64GB 主机内存**）与最高投入产出比，本项目聚焦 **1 条全栈 2026 最前沿主线训练**（直接对标官方 `Qwen3-4B Base`），并辅以 **2 项总耗时 < 30 分钟的极低成本工程短测**（无需跑 4 组完整长消融）。

> 注：`configs/experiments/e1~e4*.yaml` 仍作为模块化参考配置保留，随时可按需拆开复现单项消融。

---

## 1. 主实验：2026 Frontier Single-Mainline（`Main_Frontier_1_1_2`）

* **配置文件**：[main_frontier_1_1_2.yaml](../configs/experiments/main_frontier_1_1_2.yaml)
* **启动脚本**：
  1. GPU 1 老师服务：[start_teacher_14b_fp8.sh](../scripts/cloud/start_teacher_14b_fp8.sh)
  2. GPU 0/2/3 主训练：[launch_main_frontier_1_1_2.sh](../scripts/cloud/launch_main_frontier_1_1_2.sh)

### 1.1 `1+1+2` GPU 流水线编排

| GPU 分配 | 角色 | 显存估算 (40GB/卡) | 关键工程策略 |
| :--- | :--- | :---: | :--- |
| **GPU 0** | `Qwen3-4B` Async Partial Rollout | ~8GB 权重 + ~26GB KV Cache | 持续多轮 `search + browse` 采样，长尾断点续采 |
| **GPU 1** | `Qwen3-14B` FP8 Frozen Teacher | ~15GB 权重（单次 Prefill） | 只做前向算 `teacher_logprobs`，零自回归 KV 膨胀 |
| **GPU 2–3** | `Qwen3-4B` FSDP2 全参 Trainer | ~16GB/卡（开 GC，无 CPU offload） | 开启 `use_dynamic_bsz=True` + `balance_batch=True` |

### 1.2 集成的 2026 最前沿算法与行为优化

1. **OPDVR（arXiv:2608.24696，2026.08）**：ReLU 正确性门控在线蒸馏——答对轨迹仅保留非负蒸馏增益 $\max(0, \Delta_t)$，答错轨迹仅保留非正抑制 $\min(0, \Delta_t)$，消除传统 OPD 与 RLVR 的方向冲突，且严格 `obs_mask` 屏蔽检索观测 token。
2. **IcePop 双边信任域屏蔽（2026 `verl` 原生 `rollout_is_threshold="0.5_2.0"`）**：相比单边 TIS，将双向离群比率（$\rho_t < 0.5$ 或 $\rho_t > 2.0$）直接置零屏蔽，稳住异步 Partial Rollout 与 vLLM/FSDP 训推偏差。
3. **DAPO + GSPO**：Clip-Higher (`0.2/0.28`) + Dynamic Sampling（丢弃零方差组）+ Overlong 软惩罚 + GSPO 序列级几何平均重要性比率（仅聚合 `obs_mask == 1`）。
4. **GCA（Grounded Credit Assignment）证据分层奖励 + 防重复惩罚**：同时优化答案 EM/F1、证据充分度（`<tool_response>` 是否命中答案，抑制 `under-search`）与工具效率（惩罚重复 `search/browse`，抑制 `reward hacking`）。

---

## 2. 评测基准与核心汇报指标（Base vs Main_Frontier_1_1_2）

* **ID 基准**：`HotpotQA Dev`（500 题）、`MuSiQue Dev`（500 题）
* **OOD 基准**：`2WikiMultiHopQA`（500 题）、`Bamboogle`（全量 125 题）
* **统一指标面板**（由 [harness.py](../src/deepresearch_rl/eval/harness.py) 自动输出）：
  * **效果**：`EM`、`F1`、`Cover-EM`
  * **证据与防作弊行为**：`Evidence Coverage`（证据覆盖率）、**`Grounded EM`（答对且有检索证据支撑的占比）**、**`Dup Call%`（重复工具调用率）**、`Avg Search / Browse Turns`、`Format Compliance`

---

## 3. 两项极低成本工程短测（合计 < 30 分钟 GPU）

| 短测 ID | 步数 / 耗时 | 对比变量 | 核心产出数字（直接写入简历/技术报告） |
| :--- | :---: | :--- | :--- |
| **D1-Short** | 30 步（~20 分钟） | `Raw IS` vs `TIS (C=2.0)` vs **`IcePop ([0.5, 2.0])`** | `KL(roll->train)`、`ESS Ratio`、`Low/High Mask Frac`、`Grad Norm` 对比 |
| **D2-Sys** | 5 步（~3 分钟） | ① 同步 vs `1+1+2` 异步；② `balance_batch` 关 vs 开 | 端到端 `tokens/s` 加速比、多卡 token 负载不均率下降幅、64GB Host RAM 峰值 & BM25 RSS |
