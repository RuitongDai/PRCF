"""E1 single-box course built from the Baseline's robot and perceptual observations."""

from copy import deepcopy
from dataclasses import replace

from mjlab.envs import mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from ..baseline.env_cfgs import baseline_env_cfg
from .mdp.box_traversal import (
    ContinuousBoxTraversal, course_success, course_value, illegal_torso_contact, reset_course,
    torso_contact_count,
)


def cm_amp_env_cfg(*, play=False, seed=42, box_height=None, box_length=2.40):
    if not 0.80 <= box_length <= 3.0 or (box_height is not None and not 0 < box_height <= 1.0):
        raise ValueError("Use a box length in [0.80, 3.0] m and a positive height up to 1.0 m.")
    cfg = baseline_env_cfg(play=play, names=("long_high_box",), seed=seed)
    terrain = cfg.scene.terrain.terrain_generator
    terrain.size = (9.0, 8.0)
    height_range = (0.61, 0.65) if box_height is None else (box_height, box_height)
    terrain.sub_terrains["long_high_box"] = replace(
        terrain.sub_terrains["long_high_box"], box_length=box_length, box_height_range=height_range,
    )
    cfg.scene.terrain.max_init_terrain_level = 0 if play else terrain.num_rows - 1
    cfg.episode_length_s = 20.0
    cfg.scene.num_envs = 1 if play else 1024
    cfg.curriculum = {}
    cfg.commands["base_velocity"].fixed_command = (0.50, 0.0, 0.0)
    cfg.commands["base_velocity"].rel_standing_envs = 0.0
    cfg.events["reset_box_pose"] = EventTermCfg(
        func=reset_course, mode="reset", params={"multi_start": not play},
    )
    for name in ("camera_position", "camera_orientation", "camera_fovy"):
        cfg.events.pop(name, None)
    unused_scans = {
        "foot_edge_scan", "left_foot_forward_scan", "right_foot_forward_scan",
        "left_foot_hold_scan", "right_foot_hold_scan",
    }
    cfg.scene.sensors = tuple(sensor for sensor in cfg.scene.sensors if sensor.name not in unused_scans)
    torso_contacts = next(sensor for sensor in cfg.scene.sensors if sensor.name == "undesired_contact")
    torso_contacts.primary = replace(torso_contacts.primary, pattern=r"^(pelvis|torso_link|waist_yaw_link)$")
    cfg.observations["depth"].terms["frames"].params["enable_noise"] = False
    cfg.observations.pop("amp_route")
    if not play:
        actor_terms = cfg.observations["actor"].terms
        terms = {
            name: deepcopy(actor_terms[name])
            for name in ("joint_pos", "joint_vel", "base_ang_vel", "projected_gravity")
        }
        for term in terms.values():
            term.noise = None
        cfg.observations["router_proprio"] = ObservationGroupCfg(terms=terms, concatenate_terms=True)

    # Keep common task and regularization rewards, then add full-course milestones.
    cfg.rewards = {name: cfg.rewards[name] for name in (
        "track_lin_vel_xy", "track_ang_vel_z", "alive", "joint_vel", "joint_acc",
        "action_rate", "joint_limits", "energy", "feet_slide", "foot_impact_velocity",
        "termination",
    )}
    cfg.rewards.update({
        name: RewardTermCfg(func=course_value, weight=weight, params={"field": field})
        for name, field, weight in (
            ("box_progress", "progress", 2.0),
            ("box_lift", "lift", 3.0),
            ("box_mount", "mount_bonus", 20.0),
            ("box_landing", "landing_bonus", 30.0),
            ("box_exit", "succeeded", 30.0),
        )
    })
    cfg.rewards["undesired_contacts"] = RewardTermCfg(func=torso_contact_count, weight=-1.0)
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "nan": cfg.terminations["nan"],
        "illegal_contact": TerminationTermCfg(func=illegal_torso_contact),
        "bad_orientation": TerminationTermCfg(func=mdp.bad_orientation, params={"limit_angle": 1.77}),
        "unstable_velocity": cfg.terminations["unstable_velocity"],
        "box_bypass": TerminationTermCfg(func=ContinuousBoxTraversal),
        "box_success": TerminationTermCfg(func=course_success),
    }
    cfg.metrics.update({
        f"box_{field}": MetricsTermCfg(func=course_value, params={"field": field}, reduce="last")
        for field in ("approached", "mounted", "crossed_top", "landed", "succeeded")
    })
    return cfg
