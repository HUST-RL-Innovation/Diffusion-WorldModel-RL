from __future__ import annotations

import torch
from torch import Tensor

from .rssm import WorldModel


@torch.no_grad()
def imagine_rollout(
    model: WorldModel,
    initial_obs: Tensor,
    action_sequence: Tensor,
) -> dict[str, Tensor]:
    """Roll a trained world model forward in latent space.

    Args:
        model: Trained world model.
        initial_obs: Tensor with shape [batch, obs_dim].
        action_sequence: Tensor with shape [batch, horizon, action_dim].
    """

    latent = model.encode(initial_obs)
    latents = [latent]
    rewards = []
    decoded_obs = []

    horizon = action_sequence.shape[1]
    for t in range(horizon):
        latent, reward, obs = model.imagine_step(latent, action_sequence[:, t])
        latents.append(latent)
        rewards.append(reward)
        decoded_obs.append(obs)

    return {
        "latents": torch.stack(latents, dim=1),
        "rewards": torch.stack(rewards, dim=1),
        "decoded_obs": torch.stack(decoded_obs, dim=1),
    }
