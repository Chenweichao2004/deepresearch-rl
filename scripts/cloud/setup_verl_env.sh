#!/usr/bin/env bash
# Set up an isolated Python 3.11 + official volcengine/verl source environment at /data/conda_envs/verl
# without touching the cloud image's default Python 3.14 (base) environment or Phase 1 assets.
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
ENV_DIR="${ENV_DIR:-/data/conda_envs/verl}"
VERL_DIR="${VERL_DIR:-/data/verl}"
VERL_REPO="${VERL_REPO:-https://github.com/verl-project/verl.git}"
VERL_REF="${VERL_REF:-v0.7.0}"

echo "=================================================================="
echo " Setting up isolated official veRL environment (pinned)"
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

# 2. Install uv + bounded core stack compatible with pinned veRL release
#    Install vllm first so it resolves its exact ABI-matched PyTorch build, then flash-attn for use_remove_padding.
echo "=== [2/5] Installing bounded veRL runtime dependencies + flash-attn ==="
"${PIP}" install -U "uv>=0.6,<1.0"
"${ENV_DIR}/bin/uv" pip install --python "${PY}" \
    "vllm>=0.8.5,<0.12.0" "transformers>=4.51.0,<4.58.0" \
    "peft>=0.14.0,<0.18.0" "accelerate>=1.2.0,<1.12.0" "ray[default]>=2.40.0,<2.52.0" \
    "hydra-core>=1.3.2,<1.4.0" "omegaconf>=2.3.0,<2.4.0" "datasets>=3.0.0,<4.5.0" \
    "pyarrow>=18.0.0,<22.0.0" "pandas>=2.2.0,<2.4.0" "tensordict>=0.6.0,<0.11.0" \
    "codetiming" "wandb" "matplotlib" "packaging" "ninja" "wheel" "setuptools"
"${PIP}" install --no-build-isolation "flash-attn>=2.7.0,<2.9.0"

# 3. Clone official verl-project/verl source at pinned tag/commit
echo "=== [3/5] Cloning official veRL -> ${VERL_DIR} (ref=${VERL_REF}) ==="
if [[ ! -d "${VERL_DIR}/.git" ]]; then
    git clone "${VERL_REPO}" "${VERL_DIR}"
fi
git -C "${VERL_DIR}" fetch --tags origin
git -C "${VERL_DIR}" checkout "${VERL_REF}"
VERL_COMMIT="$(git -C "${VERL_DIR}" rev-parse HEAD)"
echo "${VERL_COMMIT}" > "${VERL_DIR}/VERL_COMMIT.txt"
echo "Pinned veRL commit: ${VERL_COMMIT}"

"${ENV_DIR}/bin/uv" pip install --python "${PY}" --no-deps -e "${VERL_DIR}"
"${ENV_DIR}/bin/uv" pip install --python "${PY}" --no-deps -e "${REPO_DIR}"
"${PIP}" freeze > "${ENV_DIR}/requirements.lock.txt"

# 4. Prepare native veRL multi-turn Parquet datasets (adding tools_kwargs & agent_name)
echo "=== [4/5] Preparing veRL multi-turn Parquet datasets ==="
PYTHONPATH="${REPO_DIR}/src" "${PY}" "${REPO_DIR}/scripts/prepare_verl_multiturn_data.py" \
    --train-jsonl /data/datasets/processed/train_hotpot_musique.jsonl \
    --val-jsonl /data/datasets/processed/val_all_4benchmarks.jsonl \
    --output-dir /data/datasets/verl_multiturn \
    --reward-mode gca \
    --minival-per-ds 50

# 5. Fail-fast audit of required veRL modules & native capabilities
echo "=== [5/5] Fail-fast auditing veRL capabilities at commit ${VERL_COMMIT:0:12} ==="
PYTHONPATH="${REPO_DIR}/src" "${PY}" - << 'PYEOF'
import importlib
import inspect
import json
import sys

required_mods = [
    "torch",
    "vllm",
    "flash_attn",
    "verl",
    "verl.trainer.main_ppo",
    "verl.tools.base_tool",
    "verl.workers.fsdp_workers",
    "verl.trainer.ppo.core_algos",
    "deepresearch_rl.verl_ext.verl_tools",
    "deepresearch_rl.verl_ext.reward_manager",
]
checks = {}
failures = []
for mod_name in required_mods:
    try:
        importlib.import_module(mod_name)
        checks[mod_name] = "OK"
    except Exception as exc:  # noqa: BLE001
        checks[mod_name] = f"ERR: {exc}"
        failures.append(f"{mod_name}: {exc}")

try:
    import verl.trainer.ppo.core_algos as ca
    src = inspect.getsource(ca)
    checks["native_clip_ratio_high"] = "clip_ratio_high" in src
    checks["native_low_var_kl"] = "low_var_kl" in src
    checks["native_icepop_or_rollout_corr"] = ("icepop" in src.lower()) or ("rollout_is" in src.lower())
except Exception as exc:  # noqa: BLE001
    checks["core_algos_audit"] = f"ERR: {exc}"
    failures.append(f"core_algos_audit: {exc}")

print(json.dumps(checks, indent=2))
if failures:
    print("❌ veRL environment audit FAILED:", file=sys.stderr)
    for f in failures:
        print(f"  - {f}", file=sys.stderr)
    sys.exit(1)
PYEOF

echo "✅ Isolated veRL environment verified & locked! Python: ${PY} | veRL: ${VERL_REF} (${VERL_COMMIT:0:12})"
echo "   Lockfile: ${ENV_DIR}/requirements.lock.txt"
