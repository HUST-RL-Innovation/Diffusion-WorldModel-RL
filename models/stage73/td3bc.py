"""A compact TD3+BC offline baseline."""
from __future__ import annotations

import copy

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def mlp(in_dim: int, out_dim: int, hidden: int = 256) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, out_dim),
    )


class TD3BCAgent(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, action_low, action_high,
                 hidden: int = 256, gamma: float = 0.99, tau: float = 0.005,
                 policy_noise: float = 0.2, noise_clip: float = 0.5,
                 bc_coef: float = 1.0, prior_coef: float = 0.0, lr: float = 3e-4, device="cpu"):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden = int(hidden)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.policy_noise = float(policy_noise)
        self.noise_clip = float(noise_clip)
        self.bc_coef = float(bc_coef)
        self.prior_coef = float(prior_coef)
        self.device = torch.device(device)
        self.register_buffer("low", torch.tensor(action_low, dtype=torch.float32))
        self.register_buffer("high", torch.tensor(action_high, dtype=torch.float32))
        self.actor = mlp(obs_dim, action_dim, hidden)
        self.q1 = mlp(obs_dim + action_dim, 1, hidden)
        self.q2 = mlp(obs_dim + action_dim, 1, hidden)
        self.target_actor = copy.deepcopy(self.actor)
        self.target_q1 = copy.deepcopy(self.q1)
        self.target_q2 = copy.deepcopy(self.q2)
        for p in list(self.target_actor.parameters()) + list(self.target_q1.parameters()) + list(self.target_q2.parameters()):
            p.requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        self.to(self.device)

    def _scale(self, x: Tensor) -> Tensor:
        return torch.tanh(x) * (self.high - self.low) / 2 + (self.high + self.low) / 2

    def act(self, obs, deterministic: bool = True):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, -1)
        with torch.no_grad():
            a = self._scale(self.actor(o))[0].cpu().numpy()
        return a

    def update(self, batch: dict) -> dict:
        obs = batch["obs"].to(self.device)
        act = batch["actions"].to(self.device)
        rew = batch["rewards"].to(self.device).reshape(-1)
        nobs = batch["next_obs"].to(self.device)
        done = batch["terminals"].to(self.device).float().reshape(-1)
        with torch.no_grad():
            noise = (torch.randn_like(act) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_a = (self._scale(self.target_actor(nobs)) + noise).clamp(self.low, self.high)
            target_q = torch.minimum(
                self.target_q1(torch.cat([nobs, next_a], dim=-1)),
                self.target_q2(torch.cat([nobs, next_a], dim=-1)),
            ).squeeze(-1)
            y = rew + self.gamma * (1.0 - done) * target_q
        q1 = self.q1(torch.cat([obs, act], dim=-1)).squeeze(-1)
        q2 = self.q2(torch.cat([obs, act], dim=-1)).squeeze(-1)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.critic_opt.zero_grad(set_to_none=True); critic_loss.backward(); self.critic_opt.step()

        pi = self._scale(self.actor(obs))
        q_pi = self.q1(torch.cat([obs, pi], dim=-1)).mean()
        bc = F.mse_loss(pi, act)
        q_scale = q_pi.abs().detach().clamp_min(1e-6)
        actor_loss = -q_pi / q_scale + self.bc_coef * bc
        if self.prior_coef > 0 and "prior_actions" in batch:
            prior = batch["prior_actions"].to(self.device)
            actor_loss = actor_loss + self.prior_coef * F.mse_loss(pi, prior)
        self.actor_opt.zero_grad(set_to_none=True); actor_loss.backward(); self.actor_opt.step()
        with torch.no_grad():
            for src, dst in ((self.actor, self.target_actor), (self.q1, self.target_q1), (self.q2, self.target_q2)):
                for p, tp in zip(src.parameters(), dst.parameters()):
                    tp.mul_(1.0 - self.tau).add_(p, alpha=self.tau)
        return {"critic": float(critic_loss), "actor": float(actor_loss), "bc": float(bc), "q": float(q_pi)}

    def checkpoint(self) -> dict:
        return {"actor": self.actor.state_dict(), "q1": self.q1.state_dict(), "q2": self.q2.state_dict(),
                "actor_target": self.target_actor.state_dict(), "q1_target": self.target_q1.state_dict(),
                "q2_target": self.target_q2.state_dict(), "obs_dim": self.obs_dim,
                "action_dim": self.action_dim, "hidden": self.hidden,
                "action_low": self.low.cpu().numpy(), "action_high": self.high.cpu().numpy()}
