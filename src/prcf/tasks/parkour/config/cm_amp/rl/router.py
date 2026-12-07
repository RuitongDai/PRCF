"""Context-motion matching with a live prototype per motion skill."""

import torch
from torch import nn
from torch.nn import functional as F

from ..motion_loader import SKILL_IDS


class ContextEncoder(nn.Module):
    """Encode two camera frames and the current 56-dimensional E1 proprioception."""

    def __init__(self):
        super().__init__()
        self.depth = nn.Sequential(
            nn.Conv2d(2, 16, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),
            nn.AdaptiveAvgPool2d((2, 3)), nn.Flatten(),
            nn.Linear(32 * 2 * 3, 64), nn.ELU(),
        )
        self.proprio = nn.Sequential(nn.Linear(56, 128), nn.ELU(), nn.Linear(128, 64))
        self.fusion = nn.Sequential(nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 64))

    def forward(self, depth, proprio):
        value = self.fusion(torch.cat((self.depth(depth), self.proprio(proprio)), dim=-1))
        return F.normalize(value, dim=-1)


class MotionEncoder(nn.Sequential):
    def __init__(self, window_shape):
        frames, features = window_shape
        super().__init__(
            nn.Flatten(),
            nn.Linear(frames * features, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 64),
        )

    def forward(self, motion):
        return F.normalize(super().forward(motion), dim=-1)


class MotionPriorRouter(nn.Module):
    def __init__(self, window_shape, contrastive_temperature=0.1, routing_temperature=0.2):
        super().__init__()
        if not (contrastive_temperature > 0 and routing_temperature > 0):
            raise ValueError("Contrastive and routing temperatures must be positive.")
        self.context = ContextEncoder()
        self.motion = MotionEncoder(window_shape)
        self.contrastive_temperature = contrastive_temperature
        self.routing_temperature = routing_temperature
        self.register_buffer("prototypes", torch.zeros(len(SKILL_IDS), 64))

    def forward(self, depth, proprio):
        similarity = self.context(depth, proprio) @ self.prototypes.T
        return torch.softmax(similarity / self.routing_temperature, dim=-1)

    def contrastive_loss(self, depth, proprio, motion, membership):
        scores = self.context(depth, proprio) @ self.motion(motion).T
        scores = scores / self.contrastive_temperature
        # Pure windows use same-skill positives. Mixed windows contribute by skill overlap.
        positive = membership @ membership.T
        target = positive / positive.sum(dim=1, keepdim=True).clamp_min(1e-6)
        context_to_motion = -(target * F.log_softmax(scores, dim=1)).sum(dim=1).mean()
        motion_to_context = -(target * F.log_softmax(scores.T, dim=1)).sum(dim=1).mean()
        return 0.5 * (context_to_motion + motion_to_context)

    @torch.no_grad()
    def refresh_prototypes(self, windows):
        count, samples = windows.shape[:2]
        embeddings = self.motion(windows.flatten(0, 1)).reshape(count, samples, -1)
        self.prototypes.copy_(F.normalize(embeddings.mean(dim=1), dim=-1))
