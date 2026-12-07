"""RSL-RL PPO with perception-routed AMP and joint expert matching."""

import torch
from torch import nn
from torch.nn import functional as F
from rsl_rl.algorithms import PPO

from ..motion_loader import AMP_DIM, AMP_WINDOW, SKILL_IDS, ExpertDataset
from .discriminator import IndependentDiscriminators
from .router import MotionPriorRouter


class CmAmpPPO(PPO):
    """Keep the PPO actor independent of the reward-only Router."""

    def __init__(self, *args, cm_amp, **kwargs):
        super().__init__(*args, **kwargs)
        self.router = None
        if cm_amp["inference"]:
            return
        if self.is_multi_gpu:
            raise ValueError("CM-AMP training currently requires one training process.")
        if not cm_amp["expert_data"]:
            raise ValueError("CM-AMP training requires paired expert data.")
        self.cm_cfg = cm_amp
        self.dataset = ExpertDataset(
            cm_amp["expert_data"], motion_frames=cm_amp["motion_frames"], motion_hz=cm_amp["motion_hz"],
            alignment=cm_amp["alignment"], seed=cm_amp["seed"],
        )
        self.prototype_reference = self.dataset.prototype_windows(cm_amp["prototype_batch_size"], self.device)
        self.router = MotionPriorRouter(
            self.prototype_reference.shape[-2:], cm_amp["contrastive_temperature"], cm_amp["routing_temperature"],
        ).to(self.device)
        self.router.refresh_prototypes(self.prototype_reference)
        self.discriminators = IndependentDiscriminators(cm_amp["gradient_penalty"]).to(self.device)
        self.router_optimizer = torch.optim.Adam(self.router.parameters(), lr=cm_amp["router_lr"])
        self.discriminator_optimizer = torch.optim.Adam(
            self.discriminators.parameters(), lr=cm_amp["discriminator_lr"],
        )
        self.update_count = 0
        self.history = torch.zeros(self.storage.num_envs, AMP_WINDOW, AMP_DIM, device=self.device)
        self.length = torch.zeros(self.storage.num_envs, dtype=torch.long, device=self.device)
        # Keep a bounded subset of the current rollout and the exact weights used to score it.
        capacity = cm_amp["policy_sample_capacity"]
        self.samples_per_step = capacity // self.storage.num_transitions_per_env
        if self.samples_per_step < 1:
            raise ValueError("The policy sample capacity must cover at least one sample per rollout step.")
        self.policy_windows = torch.empty(capacity, AMP_WINDOW, AMP_DIM, device=self.device)
        self.policy_weights = torch.empty(capacity, len(SKILL_IDS), device=self.device)
        self.sample_count = 0
        self.statistics = torch.zeros(2 + len(SKILL_IDS), device=self.device)
        self.vdwl_observations = None
        self.vdwl_targets = None
        self.step_weights = None

    def act(self, obs):
        if self.router is not None:
            with torch.no_grad():
                self.step_weights = self.router(obs["depth"], obs["router_proprio"]).detach()
            self.vdwl_observations = {name: obs[name].detach().clone() for name in ("actor", "depth")}
            self.vdwl_targets = obs["pie_targets"].detach().clone()
        return super().act(obs)

    @property
    def amp_coefficient(self):
        ramp = self.cm_cfg["warmup_iterations"]
        progress = min(self.update_count / ramp, 1.0) if ramp else 1.0
        return self.cm_cfg["amp_coefficient"] * (0.05 + 0.95 * progress)

    @torch.no_grad()
    def _collect_amp(self, obs, dones):
        done = dones.reshape(-1).bool()
        self.history[:, :-1].copy_(self.history[:, 1:].clone())
        self.history[:, -1].copy_(obs["amp"])
        # The obs returned on a done step belongs to the next episode.
        self.length.copy_(torch.where(done, 0, (self.length + 1).clamp_max(AMP_WINDOW)))
        ready = self.length == AMP_WINDOW
        style = torch.zeros_like(self.length, dtype=self.history.dtype)
        ids = ready.nonzero(as_tuple=True)[0]
        if ids.numel():
            windows = self.history[ids]
            weights = self.step_weights[ids]
            style[ids] = (self.discriminators.style_rewards(windows) * weights).sum(dim=-1)
            if ids.numel() > self.samples_per_step:
                indices = torch.randperm(ids.numel(), device=self.device)[:self.samples_per_step]
                windows, weights = windows[indices], weights[indices]
            count = windows.shape[0]
            end = self.sample_count + count
            self.policy_windows[self.sample_count:end].copy_(windows)
            self.policy_weights[self.sample_count:end].copy_(weights)
            self.sample_count = end
        self.statistics[0] += style.mean()
        self.statistics[1] += ready.float().mean()
        self.statistics[2:] += self.step_weights.mean(dim=0)
        self.step_weights = None
        return style

    def process_env_step(self, obs, rewards, dones, extras):
        if self.router is not None:
            style = self._collect_amp(obs, dones)
            rewards.mul_(self.cm_cfg["task_coefficient"]).add_(
                style.reshape_as(rewards), alpha=self.amp_coefficient,
            )
        super().process_env_step(obs, rewards, dones, extras)

    def _update_discriminators(self):
        count = self.cm_cfg["amp_batch_size"]
        mass = self.policy_weights[:self.sample_count].mean(dim=0).tolist()
        metrics = {f"amp_policy_weight_{skill}": mean for skill, mean in zip(SKILL_IDS, mass)}
        active = [
            (index, skill, model)
            for index, (skill, model) in enumerate(self.discriminators.items())
            if mass[index] >= self.cm_cfg["min_policy_weight"]
        ]
        if not active:
            return metrics
        totals = []
        for _ in range(self.cm_cfg["discriminator_updates"]):
            ids = torch.randint(self.sample_count, (count,), device=self.device)
            policy, weights = self.policy_windows[ids], self.policy_weights[ids]
            losses = torch.stack([
                model.loss(self.dataset.sample_amp(skill, count, self.device), policy, weights[:, index])
                for index, skill, model in active
            ])
            self.discriminator_optimizer.zero_grad()
            losses.sum().backward()
            for _, _, model in active:
                nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
            self.discriminator_optimizer.step()
            totals.append(losses.detach())
        metrics.update(zip(
            (f"amp_discriminator_{skill}" for _, skill, _ in active), torch.stack(totals).mean(dim=0).tolist(),
        ))
        return metrics

    def _update_router(self):
        losses = []
        for _ in range(self.cm_cfg["router_updates"]):
            batch = self.dataset.sample_context_motion(self.cm_cfg["router_batch_size"], self.device)
            loss = self.router.contrastive_loss(*batch)
            self.router_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.router.parameters(), self.max_grad_norm)
            self.router_optimizer.step()
            losses.append(loss.detach())
        self.router.refresh_prototypes(self.prototype_reference)
        return torch.stack(losses).mean().item()

    def _update_vdwl(self):
        observations = {name: value.clone() for name, value in self.vdwl_observations.items()}
        targets = self.vdwl_targets.clone()
        self.actor(observations, stochastic_output=False)
        estimates = self.actor.last_estimates
        current = self.actor.extract_current_proprio(observations["actor"])
        losses = {
            "vdwl_velocity": F.mse_loss(estimates["velocity"], targets[:, :3]),
            "vdwl_height_map": F.mse_loss(estimates["height_map"], targets[:, 3:]),
            "vdwl_observation": F.mse_loss(estimates["observation"], current),
        }
        self.optimizer.zero_grad()
        sum(losses.values()).backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.optimizer.step()
        return {name: value.item() for name, value in losses.items()}

    def update(self):
        losses = super().update()
        if self.router is None:
            return losses
        if self.vdwl_observations is not None:
            losses.update(self._update_vdwl())
        if self.sample_count:
            losses.update(self._update_discriminators())
        losses["router_contrastive"] = self._update_router()
        stats = (self.statistics / self.storage.num_transitions_per_env).tolist()
        losses.update(amp_style=stats[0], amp_window_ready=stats[1], amp_coefficient=self.amp_coefficient)
        losses.update({f"router_weight_{name}": stats[2 + index] for name, index in SKILL_IDS.items()})
        with torch.no_grad():
            self.actor.distribution.std_param.clamp_(min=0.05)
        self.statistics.zero_()
        self.sample_count = 0
        self.update_count += 1
        return losses

    def save(self):
        state = super().save()
        if self.router is not None:
            state["cm_amp"] = {
                "skills": tuple(SKILL_IDS),
                "window_options": self.dataset.window_options,
                "router": self.router.state_dict(),
                "discriminators": self.discriminators.state_dict(),
                "router_optimizer": self.router_optimizer.state_dict(),
                "discriminator_optimizer": self.discriminator_optimizer.state_dict(),
                "update_count": self.update_count,
                "expert_rng": self.dataset.rng.bit_generator.state,
            }
        return state

    def load(self, loaded_dict, load_cfg, strict):
        resume = self.router is not None and load_cfg is None
        if resume:
            state = loaded_dict.get("cm_amp", {})
            if state.get("skills") != tuple(SKILL_IDS) or state.get("window_options") != self.dataset.window_options:
                raise ValueError("Resume requires a CM-AMP checkpoint with matching skills and motion window options.")
        result = super().load(loaded_dict, load_cfg, strict)
        if resume:
            self.router.load_state_dict(state["router"], strict=strict)
            self.discriminators.load_state_dict(state["discriminators"], strict=strict)
            self.router_optimizer.load_state_dict(state["router_optimizer"])
            self.discriminator_optimizer.load_state_dict(state["discriminator_optimizer"])
            self.update_count = state["update_count"]
            self.dataset.rng.bit_generator.state = state["expert_rng"]
            # The environment starts a new rollout after checkpoint loading.
            self.length.zero_()
            self.statistics.zero_()
            self.sample_count = 0
            self.step_weights = None
        return result
