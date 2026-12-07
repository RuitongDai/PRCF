"""Configuration for PPO, the three discriminators, and the matching Router."""

from dataclasses import dataclass, field

from mjlab.rl import RslRlPpoAlgorithmCfg

from ..baseline.rl_cfg import baseline_rl_cfg
from .rl.algorithm import CmAmpPPO


@dataclass
class CmAmpPpoCfg(RslRlPpoAlgorithmCfg):
    cm_amp: dict = field(default_factory=dict)
    symmetry_cfg: dict | None = None


def cm_amp_rl_cfg(*, play=False, expert_data=None, seed=42, alignment="future"):
    cfg = baseline_rl_cfg(play=play, names=("long_high_box",), seed=seed)
    cfg.experiment_name = "cm_amp"
    cfg.algorithm = CmAmpPpoCfg(
        class_name=f"{CmAmpPPO.__module__}:CmAmpPPO",
        learning_rate=cfg.algorithm.learning_rate,
        symmetry_cfg=cfg.algorithm.symmetry_cfg,
        cm_amp={
            "inference": play,
            "expert_data": expert_data,
            "seed": seed,
            "alignment": alignment,
            "motion_frames": 8,
            "motion_hz": 20.0,
            "contrastive_temperature": 0.1,
            "routing_temperature": 0.2,
            "prototype_batch_size": 256,
            "router_batch_size": 256,
            "router_updates": 2,
            "router_lr": 3e-4,
            "amp_batch_size": 256,
            "discriminator_updates": 4,
            "discriminator_lr": 1e-4,
            "gradient_penalty": 10.0,
            "min_policy_weight": 0.01,
            "policy_sample_capacity": 8192,
            "task_coefficient": 0.9,
            "amp_coefficient": 0.1,
            "warmup_iterations": 500,
        },
    )
    return cfg
