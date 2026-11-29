"""Multi-turn DeepResearch Eval Harness for HotpotQA, MuSiQue, 2Wiki, and Bamboogle."""

from deepresearch_rl.eval.agent import (
    BaseAgentBackend,
    DeepResearchAgent,
    MockSearchBrowseBackend,
    OpenAICompatibleBackend,
    TrajectoryResult,
)
from deepresearch_rl.eval.datasets import QASample, load_qa_dataset
from deepresearch_rl.eval.harness import DatasetEvalReport, EvalHarness

__all__ = [
    "QASample",
    "load_qa_dataset",
    "BaseAgentBackend",
    "MockSearchBrowseBackend",
    "OpenAICompatibleBackend",
    "DeepResearchAgent",
    "TrajectoryResult",
    "DatasetEvalReport",
    "EvalHarness",
]
