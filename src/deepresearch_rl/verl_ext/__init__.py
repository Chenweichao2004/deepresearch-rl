"""Drop-in verl extension adapters (reward function, tool env, OPDVR teacher client, PyTorch ops)."""

from deepresearch_rl.verl_ext.reward_manager import compute_score
from deepresearch_rl.verl_ext.teacher_client import (
    BaseTeacherClient,
    MockTeacherClient,
    OPDTeacherClient,
)
from deepresearch_rl.verl_ext.tool_env import DeepResearchToolEnv

__all__ = [
    "compute_score",
    "DeepResearchToolEnv",
    "BaseTeacherClient",
    "MockTeacherClient",
    "OPDTeacherClient",
]
