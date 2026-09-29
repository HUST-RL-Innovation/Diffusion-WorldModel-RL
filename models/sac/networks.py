from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Normal

LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0


def _mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
    )


class SquashedGaussianActor(nn.Module):
    """Gaussian SAC actor with tanh squashing and environment action scaling."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int,
        action_low: Sequence[float] | np.ndarray,
        action_high: Sequence[float] | np.ndarray,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)

        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)

        low = torch.as_tensor(action_low, dtype=torch.float32).reshape(action_dim)
        high = torch.as_tensor(action_high, dtype=torch.float32).reshape(action_dim)
        if not torch.all(high > low):
            raise ValueError("Invalid action bounds for SAC actor.")
        self.register_buffer("action_low", low)
        self.register_buffer("action_high", high)
        self.register_buffer("action_scale", (high - low) / 2.0)
        self.register_buffer("action_bias", (high + low) / 2.0)

    def forward(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        hidden = self.backbone(obs)
        mean = self.mean(hidden)
        log_std = torch.clamp(self.log_std(hidden), LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(
        self,
        obs: Tensor,
        deterministic: bool = False,
        with_logprob: bool = True,
    ) -> tuple[Tensor, Tensor | None]:
        mean, log_std = self(obs)
        std = log_std.exp()
        normal = Normal(mean, std)
        pre_tanh = mean if deterministic else normal.rsample()
        squashed = torch.tanh(pre_tanh)
        action = squashed * self.action_scale + self.action_bias

        log_prob: Tensor | None = None
        if with_logprob:
            # Change of variables for tanh and action scaling.
            log_prob = normal.log_prob(pre_tanh)
            correction = torch.log(
                self.action_scale * (1.0 - squashed.pow(2)) + 1e-6
            )
            log_prob = (log_prob - correction).sum(dim=-1)
        return action, log_prob


class QNetwork(nn.Module):
    """State-action value network Q(s, a)."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = _mlp(obs_dim + action_dim, hidden_dim, 1)

    def forward(self, obs: Tensor, action: Tensor) -> Tensor:
        return self.net(torch.cat([obs, action], dim=-1)).squeeze(-1)
