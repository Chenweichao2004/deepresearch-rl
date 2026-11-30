# 云端 4×A100-40GB 零踩坑逐行开训手册（先无卡省钱准备 $\rightarrow$ 再 4 卡开训）

本手册专为第一次操作云端多卡 GPU 节点设计，核心原则：**在无卡模式（几毛钱/小时）下完模型、清洗数据、建完 BM25 索引；切到 4×A100 后只做 GPU 推理与训练，绝不拿 4 张 A100 等进度条。**

---

## Phase 0：云平台选镜像与硬盘配置

* **推荐镜像（照着这 4 个指标选）**：
  * **系统**：`Ubuntu 22.04`
  * **Python**：`3.10` 或 `3.11`（预编译 `flash-attn` / `vllm` wheel 最全，其次 `3.12`）
  * **PyTorch**：`2.5.x` 或 `2.6.x`
  * **CUDA**：`12.4`（次选 `12.6` / `12.1`；**千万别选 CUDA 11.8 或 PyTorch 2.0–2.2**）
* **硬盘配置**：
  * 系统盘 `200G` + **额外挂载 `150G–200G` 数据盘**（假设挂载点为 `/data`，具体以你平台实际路径如 `/root/autodl-tmp` 为准），并勾选 **`使用结束后保留全部磁盘`**。
* **无卡准备配置**：
  * 选 **`8核/16G`**（至少 `4核/8G`，不要选 `2核/2G`），确认数据盘与后续 4×A100 在同一可用区可挂载（或直接对 4×A100 实例使用“无卡模式开机”）。

---

## Phase 1：无卡模式（纯 CPU，花 ~¥1–2 做完全部准备）

SSH 登录无卡实例后，依次复制执行：

```bash
# 1. 指定你的持久化数据盘根目录（根据平台实际挂载点修改，例如 /root/autodl-tmp 或 /data）
export DATA_ROOT=/data
mkdir -p $DATA_ROOT/{models,datasets,indexes,checkpoints,hf_cache}
export HF_HOME=$DATA_ROOT/hf_cache
export HF_ENDPOINT=https://hf-mirror.com   # 国内镜像加速 HuggingFace

# 2. 拉取你的代码仓库到数据盘
cd $DATA_ROOT
git clone <你的GitHub仓库SSH或HTTPS地址> deepresearch-rl
cd deepresearch-rl

# 3. 安装纯 CPU 阶段的数据与下载工具
pip install -U datasets pyarrow modelscope huggingface_hub pyyaml

# 4. 用 ModelScope 国内极速下载 Qwen3-4B 和 A100 专用的 Qwen3-14B-AWQ（比公网快 10 倍）
modelscope download --model Qwen/Qwen3-4B --local_dir $DATA_ROOT/models/Qwen3-4B
modelscope download --model Qwen/Qwen3-14B-AWQ --local_dir $DATA_ROOT/models/Qwen3-14B-AWQ
# （如果想用零量化 BF16 老师，改下 Qwen/Qwen3-14B，约 29GB）

# 5. 下载、清洗、防泄露去重并生成 verl 标准 Parquet（同时抽取支撑语料库用于快速建库）
PYTHONPATH=src python3 scripts/prepare_datasets.py \
    --mode hf \
    --hotpot-train-cap 8000 \
    --musique-train-cap 8000 \
    --eval-cap-per-ds 500 \
    --extract-corpus \
    --output-dir data/processed

# 6. 流式构建 SQLite FTS5 BM25 索引（内存严格 < 2GB）
# 方式 A：先用刚才抽取的支撑语料 2 分钟建好快速库
PYTHONPATH=src python3 scripts/prepare_wiki_corpus.py \
    --input data/processed/supporting_corpus.jsonl \
    --format jsonl \
    --output $DATA_ROOT/indexes/wiki_bm25.db \
    --overwrite
# 方式 B（正式全量）：若已下载 DPR wiki18 psgs_w100.tsv，用 --format dpr_tsv 替换输入即可

# 7. 本地无卡先跑一遍单测和检索并发压测，确认全绿后关机准备切 4xA100
make test
PYTHONPATH=src python3 scripts/benchmark_retrieval.py --index $DATA_ROOT/indexes/wiki_bm25.db --threads 8 --requests 200
```

确认以上全部无报错后，**关机** $\rightarrow$ 挂载同一块数据盘启动 **4×A100-40GB**（内存优先选 `96G`，`64G` 也能跑）。

---

## Phase 2：切到 4×A100-40GB 后 5 分钟环境校验

```bash
export DATA_ROOT=/data
cd $DATA_ROOT/deepresearch-rl

# 1. 确认 4 张 A100-40GB 与主机内存正常
nvidia-smi
free -h

# 2. 安装 GPU 推理与训练依赖（基于预装 PyTorch 2.5/2.6 + CUDA 12.4 镜像）
pip install -U vllm "transformers>=4.51.0" ray wandb fastapi uvicorn httpx
pip install -U verl   # 或 git clone https://github.com/volcengine/verl && pip install -e verl

# 3. 起本地 BM25 双工具检索服务（后台常驻，RSS < 6GB）
nohup env PYTHONPATH=src python3 scripts/start_retrieval_server.py \
    --index $DATA_ROOT/indexes/wiki_bm25.db \
    --host 127.0.0.1 --port 8080 --cache-mb 1024 \
    > logs_retrieval.txt 2>&1 &
sleep 2 && curl -s http://127.0.0.1:8080/health

# 4. 启动 Ray（64GB/96GB 主机内存防 OOM 关键：Plasma 硬顶 8GB！）
ray start --head --num-gpus=3 --object-store-memory=8589934592

# 5. 运行起训前 1 秒全项体检
PYTHONPATH=src python3 scripts/cloud/preflight_check.py \
    --train-file data/processed/train_hotpot_musique.jsonl \
    --val-file data/processed/val_all_4benchmarks.jsonl \
    --retrieval-url http://127.0.0.1:8080 \
    --strict-cloud
```

---

## Phase 3：评测官方 `Qwen3-4B Base`（拿基线分数，约 10 分钟）

在正式 RL 训练前，先用 GPU 0 启 `Qwen3-4B Base`，跑出 4 个榜单（HotpotQA / MuSiQue / 2Wiki / Bamboogle）的 `EM` / `F1` / `Evid Cov` / `Grounded EM` / `Dup Call%` 基线表：

```bash
# 临时在 GPU 0 启 Base Qwen3-4B（评测完 Ctrl+C 停掉）
CUDA_VISIBLE_DEVICES=0 vllm serve $DATA_ROOT/models/Qwen3-4B --port 8000 --max-model-len 6144 &

# 运行统一 Eval Harness（替换 --data-dir 为实际 val jsonl 目录）
PYTHONPATH=src python3 scripts/run_smoke_eval.py \
    --backend openai \
    --llm-base-url http://127.0.0.1:8000/v1 \
    --model $DATA_ROOT/models/Qwen3-4B \
    --retrieval-url http://127.0.0.1:8080 \
    --output-dir $DATA_ROOT/outputs/eval_base_qwen3_4b
```

---

## Phase 4：1+1+2 主线正式开训（先 5 步干跑 $\rightarrow$ 再 30 步 D1 $\rightarrow$ 再全量）

```bash
# 1. 在 GPU 1 启动冻结的 Qwen3-14B-AWQ OPDVR Teacher（A100 原生 Marlin，仅占 ~10GB 显存）
TEACHER_GPU=1 TEACHER_MODE=awq TEACHER_MODEL=$DATA_ROOT/models/Qwen3-14B-AWQ \
    nohup bash scripts/cloud/start_teacher_14b_a100.sh > logs_teacher.txt 2>&1 &

# 等 30 秒确认 Teacher 就绪
curl -s http://127.0.0.1:8100/v1/models

# 2. 先跑 5-step Dry-run（盯紧另一个终端的 watch -n 2 nvidia-smi 与 free -h，确保绝无 OOM！）
bash scripts/cloud/launch_main_frontier_1_1_2.sh \
    actor_rollout_ref.model.path=$DATA_ROOT/models/Qwen3-4B \
    +algorithm.opdvr.teacher_model=$DATA_ROOT/models/Qwen3-14B-AWQ \
    trainer.default_local_dir=$DATA_ROOT/checkpoints/dryrun_5step \
    trainer.total_training_steps=5

# 3. Dry-run 稳如老狗后，正式启动全量训练（如 300-400 steps，每 50 step 存一次盘并自动评测）
bash scripts/cloud/launch_main_frontier_1_1_2.sh \
    actor_rollout_ref.model.path=$DATA_ROOT/models/Qwen3-4B \
    +algorithm.opdvr.teacher_model=$DATA_ROOT/models/Qwen3-14B-AWQ \
    trainer.default_local_dir=$DATA_ROOT/checkpoints/main_frontier_1_1_2 \
    trainer.total_training_steps=300
```
