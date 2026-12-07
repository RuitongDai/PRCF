"""Measure a complete approach, mount, top traversal, landing and exit."""

import math

import torch
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.manager_base import ManagerTermBase


def traversal(env):
    return env.termination_manager.get_term_cfg("box_bypass").func


def reset_course(env, env_ids, *, multi_start):
    ids = resolve_env_ids(env, env_ids)
    term = traversal(env)
    course = term.course
    front, rear, _ = course.bounds(ids).unbind(dim=1)
    mode = torch.zeros_like(ids)
    if multi_start:
        draw = torch.rand(len(ids), device=env.device)
        mode = (draw >= 0.30).long() + (draw >= 0.60).long() + (draw >= 0.80).long()
    choices = torch.stack((front - 1.20, front - 0.45, (front + rear) / 2, rear - 0.40), dim=1)
    start_x = choices.gather(1, mode[:, None]).squeeze(1)
    top = course.height(ids)
    robot = term.robot
    root = robot.data.default_root_state[ids].clone()
    root[:, :3] += env.scene.env_origins[ids]
    root[:, 0] += start_x
    root[:, 2] += top * (mode >= 2)
    root[:, 7:] = 0
    robot.write_root_state_to_sim(root, env_ids=ids)
    joints = robot.data.default_joint_pos[ids]
    robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=ids)
    term.start_mode[ids] = mode
    term.start_x[ids] = start_x
    term.start_z[ids] = root[:, 2] - env.scene.env_origins[ids, 2]


class ContinuousBoxTraversal(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(env)
        command = env.command_manager.get_term("base_velocity")
        self.course = command.box_course
        self.robot = command.robot
        self.start_mode = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.start_x = torch.zeros(self.num_envs, device=self.device)
        self.start_z = torch.zeros_like(self.start_x)
        self.best_x = self.start_x.clone()
        self.best_z = self.start_z.clone()
        self.progress = torch.zeros_like(self.start_x)
        self.lift = torch.zeros_like(self.start_x)
        self.approached = torch.zeros_like(self.start_mode, dtype=torch.bool)
        self.mounted = torch.zeros_like(self.approached)
        self.crossed_top = torch.zeros_like(self.approached)
        self.landed = torch.zeros_like(self.approached)
        self.succeeded = torch.zeros_like(self.approached)
        self.mount_bonus = torch.zeros_like(self.approached)
        self.landing_bonus = torch.zeros_like(self.approached)
        self.top_steps = torch.zeros_like(self.start_mode)
        self.landing_steps = torch.zeros_like(self.start_mode)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for state in (
            self.approached, self.crossed_top, self.landed, self.succeeded, self.mount_bonus,
            self.landing_bonus, self.top_steps, self.landing_steps, self.progress, self.lift,
        ):
            state[ids] = 0
        self.mounted[ids] = self.start_mode[ids] >= 2
        self.best_x[ids] = self.start_x[ids]
        self.best_z[ids] = self.start_z[ids]

    def __call__(self, env):
        front, rear, half_width = self.course.bounds().unbind(dim=1)
        top = self.course.height()
        robot = self.robot.data
        x, y, z = (robot.root_link_pos_w - env.scene.env_origins).unbind(dim=1)
        in_lane = y.abs() <= half_width + 0.12
        active = ~env.termination_manager.terminated & ~env.termination_manager.time_outs
        valid = active & in_lane
        stable = (-robot.projected_gravity_b[:, 2] > 0.8) & (robot.root_link_lin_vel_w[:, 2].abs() < 0.5)
        self.approached |= valid & (x >= front - 0.40)

        contacts = env.scene["box_foot_contacts"].data
        px, py, pz = (contacts.pos - env.scene.env_origins[:, None, :]).unbind(dim=-1)
        force = torch.where(
            (contacts.found > 0) & (contacts.normal[..., 2].abs() >= 0.7),
            contacts.force[..., 0].abs(), 0.0,
        )
        on_top = (
            (px >= front[:, None]) & (px <= rear[:, None]) & (py.abs() <= half_width[:, None])
            & ((pz - top[:, None]).abs() <= 0.04)
        )
        both_supported = self._supported_feet(force, on_top).all(dim=1)
        mounts = valid & ~self.mounted & both_supported & (z >= top + 0.36)
        self.top_steps.copy_(torch.where(mounts, self.top_steps + 1, 0))
        self.mount_bonus.copy_(self.top_steps >= math.ceil(0.06 / env.step_dt))
        self.mounted |= self.mount_bonus
        self.crossed_top |= valid & self.mounted & (x >= rear - 0.36) & (z >= top + 0.32)

        exit_ground = (px >= rear[:, None]) & (py.abs() <= half_width[:, None] + 0.12) & (pz.abs() <= 0.04)
        ground_supported = self._supported_feet(force, exit_ground).any(dim=1)
        landing = valid & self.crossed_top & ~self.landed & (x >= rear + 0.12) & ground_supported & stable
        self.landing_steps.copy_(torch.where(landing, self.landing_steps + 1, 0))
        self.landing_bonus.copy_(self.landing_steps >= math.ceil(0.20 / env.step_dt))
        self.landed |= self.landing_bonus
        self.succeeded |= valid & self.landed & (x >= rear + 0.65) & ground_supported & stable

        bypass = active & (((x >= front - 0.20) & ~in_lane) | ((x >= rear + 0.15) & ~self.crossed_top))
        progress = torch.minimum(x, rear + 0.65)
        self.progress.copy_(torch.where(valid & ~bypass, (progress - self.best_x).clamp_min(0), 0) / env.step_dt)
        self.best_x.copy_(torch.where(valid & ~bypass, torch.maximum(self.best_x, progress), self.best_x))
        climbing = valid & ~self.mounted & self.approached & (x <= front + 0.45)
        lift = torch.minimum(z, top + 0.50)
        self.lift.copy_(torch.where(climbing, (lift - self.best_z).clamp_min(0), 0) / env.step_dt)
        self.best_z.copy_(torch.where(climbing, torch.maximum(self.best_z, lift), self.best_z))
        return bypass

    def _supported_feet(self, force, region):
        per_foot = torch.where(region, force, 0).reshape(self.num_envs, 2, -1).sum(dim=-1)
        return per_foot >= 15.0


def course_value(env, field):
    return getattr(traversal(env), field).float()


def course_success(env):
    return traversal(env).succeeded


def torso_contact_count(env):
    forces = env.scene["undesired_contact"].data.force_history
    return (torch.linalg.vector_norm(forces, dim=-1).amax(dim=2) > 1.0).sum(dim=1).float()


def illegal_torso_contact(env):
    return torso_contact_count(env) > 0
