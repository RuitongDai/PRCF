"""Independent least-squares AMP discriminators for the three motion skills."""

import torch
from torch import nn
from rsl_rl.modules import EmpiricalNormalization

from ..motion_loader import AMP_DIM, AMP_WINDOW, SKILL_IDS


class MotionDiscriminator(nn.Module):
    def __init__(self, gradient_penalty=10.0):
        super().__init__()
        self.normalizer = EmpiricalNormalization(AMP_DIM)
        self.model = nn.Sequential(
            nn.Linear(AMP_WINDOW * AMP_DIM, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 64), nn.ELU(),
            nn.Linear(64, 1),
        )
        self.gradient_penalty = gradient_penalty

    def forward(self, windows):
        return self.model(windows.flatten(1)).squeeze(-1)

    def normalized(self, windows):
        return self.normalizer(windows).clamp(-10, 10)

    def style_reward(self, windows):
        score = self(self.normalized(windows))
        return (1 - 0.25 * (score - 1).square()).clamp_min(0)

    def loss(self, expert, policy, weights):
        with torch.no_grad():
            self.normalizer.update(expert.flatten(0, 1))
            self.normalizer.update(policy.flatten(0, 1))
        expert = self.normalized(expert).detach().requires_grad_()
        expert_score = self(expert)
        policy_score = self(self.normalized(policy).detach())
        weight = weights.detach()
        negative = (weight * (policy_score + 1).square()).sum() / weight.sum().clamp_min(1e-6)
        gradient, = torch.autograd.grad(expert_score.sum(), expert, create_graph=True)
        penalty = gradient.flatten(1).square().sum(-1).mean()
        return 0.5 * ((expert_score - 1).square().mean() + negative) + self.gradient_penalty * penalty


class IndependentDiscriminators(nn.ModuleDict):
    def __init__(self, gradient_penalty=10.0):
        super().__init__({skill: MotionDiscriminator(gradient_penalty) for skill in SKILL_IDS})

    @torch.no_grad()
    def style_rewards(self, windows):
        return torch.stack([model.style_reward(windows) for model in self.values()], dim=-1)
