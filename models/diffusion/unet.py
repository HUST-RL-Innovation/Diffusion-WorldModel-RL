from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class SinusoidalTimeEmbedding(nn.Module):
    """Classic transformer/DDPM timestep embedding."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: Tensor) -> Tensor:
        device = timesteps.device
        half_dim = self.dim // 2
        if half_dim <= 1:
            return timesteps.float().unsqueeze(-1)

        scale = math.log(10000) / (half_dim - 1)
        frequencies = torch.exp(torch.arange(half_dim, device=device) * -scale)
        args = timesteps.float().unsqueeze(-1) * frequencies.unsqueeze(0)
        embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            embedding = torch.nn.functional.pad(embedding, (0, 1))
        return embedding


class ConditionalMLPDenoiser(nn.Module):
    """A small conditional denoiser for low-dimensional continuous actions.

    A real 1D U-Net is useful for long action sequences. For the first version,
    this MLP keeps the idea visible: noisy action + timestep + condition -> noise.
    """

    def __init__(
        self,
        action_dim: int,
        condition_dim: int,
        time_dim: int = 64,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.condition_dim = condition_dim
        self.time_embedding = SinusoidalTimeEmbedding(time_dim)
        self.net = nn.Sequential(
            nn.Linear(action_dim + condition_dim + time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, noisy_action: Tensor, timesteps: Tensor, condition: Tensor) -> Tensor:
        time = self.time_embedding(timesteps)
        x = torch.cat([noisy_action, condition, time], dim=-1)
        return self.net(x)
