from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class MLPBehaviorCloningPolicy(nn.Module):
    """Deterministic MLP baseline: observation -> continuous action."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        action_limit: float = 1.0,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.action_limit = float(action_limit)
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, obs: Tensor) -> Tensor:
        return torch.tanh(self.net(obs)) * self.action_limit

    def training_loss(self, obs: Tensor, target_action: Tensor) -> Tensor:
        return F.mse_loss(self(obs), target_action)
