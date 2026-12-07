#!/usr/bin/env bash
# Set up an isolated Python 3.11 + official volcengine/verl source environment at /data/conda_envs/verl
# without touching the cloud image's default Python 3.14 (base) environment or Phase 1 assets.
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
ENV_DIR="${ENV_DIR:-/data/conda_envs/verl}"
VERL_DIR="${VERL_DIR:-/data/verl}"
VERL_REPO="${VERL_REPO:-https://github.com/volcengine/verl.git}"
VERL_REF="${VERL_REF:-main}"

echo "=================================================================="
echo " Setting up isolated official veRL environment"
echo " ENV_DIR  = ${ENV_DIR}"
echo " VERL_DIR = ${VERL_DIR} (ref=${VERL_REF})"
echo "=================================================================="

# 1. Create Python 3.11 conda environment if missing
if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
    echo "=== [1/5] Creating Python 3.11 conda env at ${ENV_DIR} ==="
    conda create -y -p "${ENV_DIR}" python=3.11 pip
else
    echo "=== [1/5] Reusing existing conda env at ${ENV_DIR} ==="
fi

PY="${ENV_DIR}/bin/python"
PIP="${ENV_DIR}/bin/pip"

# 2. Install uv + core PyTorch / vLLM / Ray / PEFT stack compatible with official veRL
echo "=== [2/5] Installing veRL runtime dependencies (CUDA 12.x/13.x compatible wheels) ==="
"${PIP}" install -U uv
"${ENV_DIR}/bin/uv" pip install --python "${PY}" \
    "torch>=2.5.1" "vllm>=0.8.2" "transformers>=4.51.0" "peft>=0.14.0" \
    "accelerate>=1.2.0" "ray[default]>=2.40.0" "hydra-core>=1.3.2" \
    "omegaconf>=2.3.0" "datasets>=3.0.0" "pyarrow>=18.0.0" "pandas>=2.2.0" \
    "tensordict>=0.6.0" "codetiming" "wandb" "matplotlib"

# 3. Clone official volcengine/verl source (editable install for clean inspection & extension)
echo "=== [3/5] Cloning official volcengine/verl -> ${VERL_DIR} ==="
if [[ ! -d "${VERL_DIR}/.git" ]]; then
    git clone "${VERL_REPO}" "${VERL_DIR}"
fi
git -C "${VERL_DIR}" fetch origin
git -C "${VERL_DIR}" checkout "${VERL_REF}"
VERL_COMMIT="$(git -C "${VERL_DIR}" rev-parse HEAD)"
echo "${VERL_COMMIT}" > "${VERL_DIR}/VERL_COMMIT.txt"
echo "Pinned veRL commit: ${VERL_COMMIT}"

"${ENV_DIR}/bin/uv" pip install --python "${PY}" --no-deps -e "${VERL_DIR}"
"${ENV_DIR}/bin/uv" pip install --python "${PY}" --no-deps -e "${REPO_DIR}"

# 4. Prepare native veRL multi-turn Parquet datasets (adding tools_kwargs & agent_name)
echo "=== [4/5] Preparing veRL multi-turn Parquet datasets ==="
PYTHONPATH="${REPO_DIR}/src" "${PY}" "${REPO_DIR}/scripts/prepare_verl_multiturn_data.py" \
    --train-jsonl /data/datasets/processed/train_hotpot_musique.jsonl \
    --val-jsonl /data/datasets/processed/val_all_4benchmarks.jsonl \
    --output-dir /data/datasets/verl_multiturn \
    --reward-mode gca \
    --minival-per-ds 50

# 5. Audit native veRL capabilities (so we NEVER write redundant patches!)
echo "=== [5/5] Auditing native veRL capabilities at commit ${VERL_COMMIT:0:12} ==="
PYTHONPATH="${REPO_DIR}/src" "${PY}" - << 'PYEOF'
import importlib
import inspect
import json

checks = {}
for mod_name in [
    "verl",
    "verl.trainer.main_ppo",
    "verl.tools.base_tool",
    "verl.workers.fsdp_workers",
    "verl.trainer.ppo.core_algos",
    "deepresearch_rl.verl_ext.verl_tools",
    "deepresearch_rl.verl_ext.reward_manager",
]:
    try:
        importlib.import_module(mod_name)
        checks[mod_name] = "OK"
    except Exception as exc:  # noqa: BLE001
        checks[mod_name] = f"ERR: {exc}"

# Check native rollout correction / IcePop & clip_ratio_high presence in core_algos
try:
    import verl.trainer.ppo.core_algos as ca
    src = inspect.getsource(ca)
    checks["native_clip_ratio_high"] = "clip_ratio_high" in src
    checks["native_low_var_kl"] = "low_var_kl" in src
    checks["native_icepop_or_rollout_corr"] = ("icepop" in src.lower()) or ("rollout_is" in src.lower())
except Exception as exc:  # noqa: BLE001
    checks["core_algos_audit"] = f"ERR: {exc}"

print(json.dumps(checks, indent=2))
PYEOF

echo "✅ Isolated veRL environment ready! Python: ${PY} | veRL commit: ${VERL_COMMIT}"
