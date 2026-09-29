from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
    )


@dataclass
class WorldModelOutput:
    latent: Tensor
    next_latent: Tensor
    reward: Tensor
    reconstruction: Tensor
    next_obs: Tensor


class Encoder(nn.Module):
    """Encode raw observations into a compact latent state."""

    def __init__(self, obs_dim: int, latent_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = mlp(obs_dim, hidden_dim, latent_dim)

    def forward(self, obs: Tensor) -> Tensor:
        return self.net(obs)


class DeterministicDynamics(nn.Module):
    """Predict the next latent state from current latent state and action."""

    def __init__(
        self, latent_dim: int, action_dim: int, hidden_dim: int = 128
    ) -> None:
        super().__init__()
        self.net = mlp(latent_dim + action_dim, hidden_dim, latent_dim)

    def forward(self, latent: Tensor, action: Tensor) -> Tensor:
        return self.net(torch.cat([latent, action], dim=-1))


class RewardModel(nn.Module):
    """Predict reward from latent state."""

    def __init__(self, latent_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = mlp(latent_dim, hidden_dim, 1)

    def forward(self, latent: Tensor) -> Tensor:
        return self.net(latent).squeeze(-1)


class Decoder(nn.Module):
    """Decode latent state back to observation space for an auxiliary loss."""

    def __init__(self, latent_dim: int, obs_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = mlp(latent_dim, hidden_dim, obs_dim)

    def forward(self, latent: Tensor) -> Tensor:
        return self.net(latent)


class WorldModel(nn.Module):
    """Starter world model.

    This is RSSM-like in project structure, but intentionally deterministic for
    the first learning milestone. Later you can add stochastic states and KL loss.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        latent_dim: int = 32,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        self.encoder = Encoder(obs_dim, latent_dim, hidden_dim)
        self.dynamics = DeterministicDynamics(latent_dim, action_dim, hidden_dim)
        self.reward_model = RewardModel(latent_dim, hidden_dim)
        self.decoder = Decoder(latent_dim, obs_dim, hidden_dim)

    def encode(self, obs: Tensor) -> Tensor:
        return self.encoder(obs)

    def imagine_step(self, latent: Tensor, action: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        next_latent = self.dynamics(latent, action)
        reward = self.reward_model(next_latent)
        next_obs = self.decoder(next_latent)
        return next_latent, reward, next_obs

    def forward(self, obs: Tensor, action: Tensor) -> WorldModelOutput:
        latent = self.encode(obs)
        next_latent, reward, next_obs = self.imagine_step(latent, action)
        reconstruction = self.decoder(latent)
        return WorldModelOutput(
            latent=latent,
            next_latent=next_latent,
            reward=reward,
            reconstruction=reconstruction,
            next_obs=next_obs,
        )


def world_model_loss(
    model: WorldModel,
    batch: dict[str, Tensor],
    reward_weight: float = 1.0,
    dynamics_weight: float = 1.0,
    reconstruction_weight: float = 0.2,
    next_obs_weight: float = 0.5,
) -> tuple[Tensor, dict[str, Tensor]]:
    obs = batch["obs"]
    actions = batch["actions"]
    rewards = batch["rewards"]
    next_obs = batch["next_obs"]

    output = model(obs, actions)
    with torch.no_grad():
        target_next_latent = model.encode(next_obs)

    dynamics_loss = F.mse_loss(output.next_latent, target_next_latent)
    reward_loss = F.mse_loss(output.reward, rewards)
    reconstruction_loss = F.mse_loss(output.reconstruction, obs)
    next_obs_loss = F.mse_loss(output.next_obs, next_obs)

    total = (
        dynamics_weight * dynamics_loss
        + reward_weight * reward_loss
        + reconstruction_weight * reconstruction_loss
        + next_obs_weight * next_obs_loss
    )

    metrics = {
        "loss": total.detach(),
        "dynamics_loss": dynamics_loss.detach(),
        "reward_loss": reward_loss.detach(),
        "reconstruction_loss": reconstruction_loss.detach(),
        "next_obs_loss": next_obs_loss.detach(),
    }
    return total, metrics
