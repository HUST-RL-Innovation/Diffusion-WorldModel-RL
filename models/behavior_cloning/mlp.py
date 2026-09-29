from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _action_bounds(
    action_dim: int,
    action_low: Sequence[float] | np.ndarray | Tensor | None,
    action_high: Sequence[float] | np.ndarray | Tensor | None,
    action_limit: float | None,
) -> tuple[Tensor, Tensor]:
    if action_low is None or action_high is None:
        limit = 1.0 if action_limit is None else float(action_limit)
        low = torch.full((action_dim,), -limit, dtype=torch.float32)
        high = torch.full((action_dim,), limit, dtype=torch.float32)
    else:
        low = torch.as_tensor(action_low, dtype=torch.float32).reshape(action_dim)
        high = torch.as_tensor(action_high, dtype=torch.float32).reshape(action_dim)
    if not torch.all(high > low):
        raise ValueError("Every action upper bound must be greater than its lower bound.")
    return low, high


class MLPBehaviorCloningPolicy(nn.Module):
    """Deterministic MLP baseline: observation -> bounded continuous action."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        action_limit: float | None = 1.0,
        action_low: Sequence[float] | np.ndarray | Tensor | None = None,
        action_high: Sequence[float] | np.ndarray | Tensor | None = None,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        low, high = _action_bounds(action_dim, action_low, action_high, action_limit)
        # persistent=False keeps old Stage 2 state_dicts compatible.
        self.register_buffer("action_low", low, persistent=False)
        self.register_buffer("action_high", high, persistent=False)
        self.register_buffer("action_scale", (high - low) / 2.0, persistent=False)
        self.register_buffer("action_bias", (high + low) / 2.0, persistent=False)
        self.action_limit = float(torch.max(torch.maximum(low.abs(), high.abs())).item())

        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, obs: Tensor) -> Tensor:
        normalized_action = torch.tanh(self.net(obs))
        return normalized_action * self.action_scale + self.action_bias

    def training_loss(self, obs: Tensor, target_action: Tensor) -> Tensor:
        return F.mse_loss(self(obs), target_action)
