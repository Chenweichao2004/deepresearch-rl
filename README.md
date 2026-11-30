# DeepResearch RL (Agentic Post-Training on `verl`)

DeepResearch Agentic RL 后训练工程框架：基于 `verl` + `Qwen3-4B`（主战 Actor）& `Qwen3-14B`（OPD Teacher），结合本地轻量 BM25 `search + browse` 双工具检索环境，面向 **4×A800-SXM4-40GB（160GB VRAM / 64GB 主机内存）** 硬件约束设计，并支持在本地 Mac（Python 3.12）**零 GPU / 零 API 成本**跑通检索服务、Eval Harness 与全部核心算法单测。

## 核心亮点

1. **严格 64GB 主机内存防 OOM 设计**：全链路针对 `160GB VRAM > 64GB Host RAM` 倒挂场景约束 Ray Plasma、SQLite FTS5 BM25 缓存与 FSDP offload 策略（详见 [docs/architecture.md](docs/architecture.md)）。
2. **本地轻量 BM25 双工具检索服务（RAM < 8GB）**：基于 SQLite FTS5 + 分页正文存储，提供 `search`（摘要检索）与 `browse`（按页/按查询窗口精读）双工具，本地零依赖即可启动并支持云端 FastAPI/Uvicorn 高并发部署。
3. **2026 最前沿单主线架构（`1+1+2` on 4×A800-40GB）**（详见 [docs/experiment_matrix.md](docs/experiment_matrix.md)）：
   - **主训练（对标官方 `Qwen3-4B Base`）**：`GPU 0` Async Partial Rollout + `GPU 1` FP8 `Qwen3-14B` Frozen Teacher + `GPU 2–3` FSDP2 Trainer（开启 `use_dynamic_bsz` + `balance_batch`）；
   - **前沿算法栈**：`Obs Mask` + `DAPO` + `GSPO` + **`OPDVR`（arXiv:2608.24696 ReLU 正确性门控在线蒸馏）** + **`IcePop`（双边信任域屏蔽 `[0.5, 2.0]`）** + **`GCA`（证据充分度分层奖励 & 防重复工具调用惩罚）**；
   - **极低成本工程短测（< 30 分钟 GPU）**：D1（`Raw IS vs TIS vs IcePop` 30 步训推一致性对比）+ D2（同步 vs 异步吞吐与 `sequence balancing` 负载均衡实测）。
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
