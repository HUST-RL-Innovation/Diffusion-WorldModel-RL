"""DreamerV1-lite actor-critic on top of the Stage6.5 RSSM.

Why V1-lite:
  * continuous Gaussian latent (already implemented in Stage6.5),
  * latent imagination with lambda-returns and a value baseline,
  * no discrete latents / symlog / two-hot from V2/V3.

The world model is frozen during actor-critic updates.  Actor gradients use a
REINFORCE term with a learned value baseline, which is stable for a small
Pendulum experiment and avoids differentiating through long latent rollouts.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.distributions import Normal


def mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.SiLU(),
        nn.Linear(hidden, hidden), nn.SiLU(),
        nn.Linear(hidden, out_dim),
    )


class LatentActorCritic(nn.Module):
    def __init__(self, latent_dim: int, action_dim: int, hidden: int = 256,
                 action_low=(-2.0,), action_high=(2.0,), log_std_min: float = -5.0,
                 log_std_max: float = 1.0):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.actor = mlp(latent_dim, hidden, 2 * action_dim)
        self.critic = mlp(latent_dim, hidden, 1)
        self.register_buffer("low", torch.tensor(action_low, dtype=torch.float32))
        self.register_buffer("high", torch.tensor(action_high, dtype=torch.float32))
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

    def distribution(self, z: Tensor) -> Normal:
        mean, log_std = self.actor(z).chunk(2, dim=-1)
        log_std = log_std.clamp(self.log_std_min, self.log_std_max)
        return Normal(mean, log_std.exp())

    def act(self, z: Tensor, deterministic: bool = False) -> tuple[Tensor, Tensor]:
        dist = self.distribution(z)
        u = dist.mean if deterministic else dist.rsample()
        action = torch.tanh(u) * (self.high - self.low) / 2 + (self.high + self.low) / 2
        log_prob = dist.log_prob(u).sum(dim=-1)
        return action, log_prob

    def value(self, z: Tensor) -> Tensor:
        return self.critic(z).squeeze(-1)


def lambda_returns(rewards: Tensor, values: Tensor, gamma: float, lam: float) -> Tensor:
    """rewards [B,H], values [B,H+1] (values[t] before action t, values[H] final)."""
    returns = []
    ret = values[:, -1]
    for t in reversed(range(rewards.shape[1])):
        ret = rewards[:, t] + gamma * ((1.0 - lam) * values[:, t + 1] + lam * ret)
        returns.append(ret)
    return torch.stack(list(reversed(returns)), dim=1)


def imagine_rollout(world, actor: LatentActorCritic, h: Tensor, z: Tensor,
                    horizon: int, gamma: float = 0.99, lam: float = 0.95,
                    mode: str = "reinforce"):
    """Latent imagination with frozen world model; returns actor/critic losses.

    mode="reinforce" is DreamerV1-style high-variance policy gradient.
    mode="pathwise" is DreamerV2-style differentiable actor objective; it is
    useful when the value baseline is still inaccurate early in training.
    """
    if mode not in {"reinforce", "pathwise"}:
        raise ValueError(mode)
    h = h.detach(); z = z.detach()
    rewards, values, log_probs, entropies = [], [], [], []
    for _ in range(horizon):
        feat = torch.cat([h, z], dim=-1)
        dist = actor.distribution(feat)
        u = dist.rsample()
        action = torch.tanh(u) * (actor.high - actor.low) / 2 + (actor.high + actor.low) / 2
        log_prob = dist.log_prob(u).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        if mode == "reinforce":
            # Critic must keep its graph; detach only the actor's baseline.
            value = actor.value(feat)
            with torch.no_grad():
                h_next, z_next, _, _, reward = world.imagine_step(h, z, action.detach())
            h, z = h_next.detach(), z_next.detach()
        else:
            value = actor.value(feat)
            h_next, z_next, _, _, reward = world.imagine_step(h, z, action)
            h, z = h_next, z_next
        rewards.append(reward)
        values.append(value)
        log_probs.append(log_prob)
        entropies.append(entropy)
    feat = torch.cat([h, z], dim=-1)
    final_value = actor.value(feat)
    rewards = torch.stack(rewards, dim=1)
    values = torch.stack(values, dim=1)
    values_all = torch.cat([values, final_value[:, None]], dim=1)
    returns = lambda_returns(rewards, values_all, gamma, lam)
    entropies = torch.stack(entropies, dim=1)
    if mode == "reinforce":
        advantage = (returns - values).detach()
        log_probs = torch.stack(log_probs, dim=1)
        actor_loss = -(advantage * log_probs).mean() - 1e-3 * entropies.mean()
    else:
        actor_loss = -returns.mean() - 1e-3 * entropies.mean()
    critic_loss = ((returns.detach() - values) ** 2).mean()
    return actor_loss, critic_loss, {
        "return_mean": float(returns.detach().mean()),
        "value_mean": float(values.detach().mean()),
        "reward_mean": float(rewards.detach().mean()),
        "entropy": float(entropies.detach().mean()),
    }
