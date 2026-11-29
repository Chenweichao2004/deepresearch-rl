# 实验矩阵与诊断设计（4 主实验 + 2 短诊断）

## 1. 数据集与评测协议

- **训练域（In-Domain）**：`HotpotQA` + `MuSiQue`（多跳复合问答，强制模型学会拆解子问题、`search` 粗检 + `browse` 精读）
- **评测域**：
  - **ID 评测**：`HotpotQA Dev`、`MuSiQue Dev`
  - **OOD 评测**：`2WikiMultiHopQA`、`Bamboogle`（验证多步研究泛化能力，而非记忆训练分布）
- **统一评测指标**：`Exact Match (EM)`、`Token F1`、`Cover-EM (Substring)`、`Format Compliance`、`Avg Search/Browse Turns`、`Effective Context Length`。

## 2. 四组主实验（Main Experiments）

| 实验 ID | 名称 | 核心机制 | GPU 布局 (4×A800-40G) | 预期科学结论 / 验收目标 |
| :--- | :--- | :--- | :--- | :--- |
| **E1** | GRPO Baseline | 多轮 `search+browse` + 严格 `Obs Mask` + 标准 GRPO | 4 卡 Colocated | 建立可复现基线：相比未训 Qwen3-4B，ID & OOD EM/F1 显著提升；验证无 Obs Mask 泄露 |
| **E2** | DAPO + GSPO | Clip-Higher (`0.2/0.28`) + Dynamic Sampling + Overlong 软惩罚 + **GSPO 序列级比率** | 4 卡 Colocated | 熵坍缩明显减缓、长轨迹训练波动下降；ID/OOD 平均分优于 E1 |
| **E3** | OPD-RLVR | `Qwen3-14B` Frozen Teacher 在线 Logprob 蒸馏 + RLVR 混合优势 + 余弦退火（严禁蒸馏观测 token） | 2 卡 Actor + 2 卡 Teacher (`TP=2`) | 早期收敛速度显著快于 E1/E2；在 MuSiQue/Bamboogle 复杂多跳题上获得更高上限 |
| **E4** | 2+2 Async Partial Rollout + TIS | 2 卡异步 Rollout + 2 卡 FSDP2 训练 + 长尾断点续采（Partial Rollout）+ TIS (`C=2.0`, `max_staleness=2`) | 2 卡 Rollout + 2 卡 Train | 消除多轮长尾气泡，端到端吞吐（tokens/s）较同步提升明显，且最终精度与同步基线持平 |

## 3. 两组短诊断（Short Diagnostics）

| 诊断 ID | 名称 | 步数 / 变量 | 核心观测指标 | 预期结论 |
| :--- | :--- | :--- | :--- | :--- |
| **D1** | TIS 训推一致性修复 | 50 steps；对比 `TIS off` vs `TIS C=2.0` vs `TIS C=5.0` | `tis/kl_rollout_to_train`、`tis/ratio_p99`、`tis/clip_fraction`、`tis/ess_ratio`、`train/grad_norm`、`train/entropy` | 量化 vLLM/SGLang 与 FSDP 数值偏差；验证 TIS 显著压低梯度尖峰并阻止策略崩溃 |
| **D2** | Staleness 权衡曲线 | 60 steps；扫描 `max_staleness` $\in \{0, 1, 2, 4\}$（2+2 异步 + Partial Rollout + TIS） | `system/tokens_per_sec`、`system/gpu_idle_ratio`、`staleness/dropped_fraction`、`tis/ess_ratio`、`eval/hotpot_em` | 绘制 **Throughput vs Reward/ESS** 帕累托前沿，确定 E4 最优 staleness 甜点（预期 `s=1~2`） |

## 4. 固定控制变量（保证公平对比）

- 同一基座权重：`Qwen/Qwen3-4B`
- 同一多轮协议与最大轮次：`max_turns=6`, `max_prompt_tokens=2048`, `max_response_tokens=4096`
- 同一 BM25 索引快照与检索参数：`search top_k=5`, `browse chunk_chars=1800`
- 同一 Eval Harness 评测脚本与解码参数（评测期 `temperature=0.0` greedy）
- 同一随机种子集合与训练数据混洗顺序
