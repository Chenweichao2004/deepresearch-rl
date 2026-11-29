"""Core RL algorithm modules for DeepResearch Agentic RL."""

from deepresearch_rl.algorithms.grpo_dapo_gspo import (
    PolicyLossOutput,
    apply_overlong_penalty,
    compute_group_advantages,
    compute_grpo_dapo_loss,
    compute_gspo_loss,
    filter_dynamic_sampling,
)
from deepresearch_rl.algorithms.obs_mask import (
    TrajectoryArrays,
    TurnSegment,
    assemble_multiturn_trajectory,
    build_obs_mask_from_spans,
    build_obs_mask_from_tag_offsets,
    validate_obs_mask,
)
from deepresearch_rl.algorithms.opd_rlvr import (
    OPDConfig,
    OPDOutput,
    compute_opd_rlvr_advantages,
    compute_opd_rlvr_loss,
    compute_reverse_kl_signal,
    get_opd_weight,
)
from deepresearch_rl.algorithms.tis import (
    PartialRolloutState,
    StalenessReport,
    TISConfig,
    TISOutput,
    compute_tis_weights,
    filter_by_staleness,
)

__all__ = [
    "TurnSegment",
    "TrajectoryArrays",
    "assemble_multiturn_trajectory",
    "build_obs_mask_from_spans",
    "build_obs_mask_from_tag_offsets",
    "validate_obs_mask",
    "PolicyLossOutput",
    "compute_group_advantages",
    "apply_overlong_penalty",
    "filter_dynamic_sampling",
    "compute_grpo_dapo_loss",
    "compute_gspo_loss",
    "OPDConfig",
    "OPDOutput",
    "get_opd_weight",
    "compute_reverse_kl_signal",
    "compute_opd_rlvr_advantages",
    "compute_opd_rlvr_loss",
    "TISConfig",
    "TISOutput",
    "PartialRolloutState",
    "StalenessReport",
    "compute_tis_weights",
    "filter_by_staleness",
]
