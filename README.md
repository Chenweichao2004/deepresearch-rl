# DeepResearch RL (Agentic Post-Training on `verl`)

DeepResearch Agentic RL 后训练工程框架：基于 `verl` + `Qwen3-4B`（主战 Actor）& `Qwen3-14B`（OPD Teacher），结合本地轻量 BM25 `search + browse` 双工具检索环境，面向 **4×A800-SXM4-40GB（160GB VRAM / 64GB 主机内存）** 硬件约束设计，并支持在本地 Mac（Python 3.12）**零 GPU / 零 API 成本**跑通检索服务、Eval Harness 与全部核心算法单测。

## 核心亮点

1. **严格 64GB 主机内存防 OOM 设计**：全链路针对 `160GB VRAM > 64GB Host RAM` 倒挂场景约束 Ray Plasma、SQLite FTS5 BM25 缓存与 FSDP offload 策略（详见 [docs/architecture.md](docs/architecture.md)）。
2. **本地轻量 BM25 双工具检索服务（RAM < 8GB）**：基于 SQLite FTS5 + 分页正文存储，提供 `search`（摘要检索）与 `browse`（按页/按查询窗口精读）双工具，本地零依赖即可启动并支持云端 FastAPI/Uvicorn 高并发部署。
3. **4 主实验 + 2 短诊断的精简实验矩阵**（详见 [docs/experiment_matrix.md](docs/experiment_matrix.md)）：
   - **E1**: GRPO Baseline（多轮 Observation Masking）
   - **E2**: DAPO + GSPO（Clip-Higher + Dynamic Sampling + Overlong Shaping + Sequence-level Ratio）
   - **E3**: OPD-RLVR（`Qwen3-14B` Teacher 在线 Logprob 蒸馏 + RLVR，严格屏蔽 Observation token）
   - **E4**: 2+2 Async Partial Rollout + TIS（2 卡异步 Rollout + 2 卡 FSDP2 训练 + 截断重要性采样纠偏）
   - **D1**: TIS 训推一致性修复短诊断（vLLM/SGLang vs FSDP logprob 偏差对比）
   - **D2**: 异步 Staleness 权衡短诊断（吞吐 vs ESS/稳定性）
4. **低侵入 `verl` 改造指南**：提供清晰的插件化接入点与最小 Diff 清单（详见 [docs/verl_patch_guide.md](docs/verl_patch_guide.md)）。

## 快速开始（本地零成本验证）

无需 GPU、无需额外安装第三方依赖（仅需本机 Python 3.12 + NumPy）：

```bash
# 1. 运行全部核心算法、检索服务与 Eval Harness 单元测试
make test

# 2. 构建本地 smoke BM25 索引并跑通 4 数据集端到端评测（HotpotQA / MuSiQue / 2Wiki / Bamboogle）
make smoke-eval

# 3. 启动本地 BM25 search + browse HTTP 服务（默认 127.0.0.1:8080）
make serve-retrieval
```

## 目录结构

```text
deepresearch-rl/
├── configs/
│   ├── hardware_4xa800_64g.yaml      # 4xA800-40GB + 64GB RAM 硬件与内存预算
│   ├── retrieval.yaml                # BM25 检索服务配置
│   └── experiments/                  # E1~E4 与 D1~D2 实验配置
├── docs/
│   ├── architecture.md               # 系统架构与 64GB 主机内存防 OOM 设计
│   ├── verl_patch_guide.md           # verl 最小侵入改造与接入指南
│   └── experiment_matrix.md          # 4 主实验 + 2 短诊断详细指标与验收标准
├── data/smoke/                       # 本地零成本 smoke 语料与 4 数据集样例
├── scripts/                          # 建索引、启服务、smoke eval 与云端 4xA800 启动脚本
├── src/deepresearch_rl/
│   ├── protocol.py                   # 多轮工具调用协议（search / browse / answer 解析）
│   ├── retrieval/                    # SQLite FTS5 BM25 索引 + HTTP 服务 + 客户端
│   ├── algorithms/                   # Obs Mask / GRPO+DAPO+GSPO / OPD-RLVR / TIS
│   ├── rewards/                      # EM / F1 / Cover-EM + 格式奖励
│   ├── eval/                         # 统一数据加载器 + 多轮 Agent + Eval Harness
│   └── verl_ext/                     # verl RewardManager / ToolEnv / PyTorch 算子桥接
└── tests/                            # 覆盖全部核心模块与端到端闭环的单元测试
```
