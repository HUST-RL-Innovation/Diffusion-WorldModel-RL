from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .networks import QNetwork, SquashedGaussianActor


class SACAgent(nn.Module):
    """Educational but complete Soft Actor-Critic implementation."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        action_low: Sequence[float] | np.ndarray,
        action_high: Sequence[float] | np.ndarray,
        hidden_dim: int = 256,
        gamma: float = 0.99,
        tau: float = 0.005,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        alpha_lr: float = 3e-4,
        init_alpha: float = 0.2,
        autotune_alpha: bool = True,
        target_entropy: float | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.autotune_alpha = bool(autotune_alpha)
        self.device = torch.device(device)

        self.actor = SquashedGaussianActor(
            obs_dim,
            action_dim,
            hidden_dim,
            action_low=action_low,
            action_high=action_high,
        ).to(self.device)
        self.q1 = QNetwork(obs_dim, action_dim, hidden_dim).to(self.device)
        self.q2 = QNetwork(obs_dim, action_dim, hidden_dim).to(self.device)
        self.target_q1 = deepcopy(self.q1).to(self.device)
        self.target_q2 = deepcopy(self.q2).to(self.device)
        for parameter in self.target_q1.parameters():
            parameter.requires_grad_(False)
        for parameter in self.target_q2.parameters():
            parameter.requires_grad_(False)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.q_optimizer = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()), lr=critic_lr
        )

        self.target_entropy = (
            -float(action_dim) if target_entropy is None else float(target_entropy)
        )
        self.log_alpha = torch.tensor(
            np.log(init_alpha), dtype=torch.float32, device=self.device
        )
        self.log_alpha.requires_grad_(self.autotune_alpha)
        self.alpha_optimizer = (
            torch.optim.Adam([self.log_alpha], lr=alpha_lr)
            if self.autotune_alpha
            else None
        )

    @property
    def alpha(self) -> Tensor:
        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs_tensor = torch.as_tensor(
            np.asarray(obs, dtype=np.float32)[None], device=self.device
        )
        action, _ = self.actor.sample(
            obs_tensor, deterministic=deterministic, with_logprob=False
        )
        return action[0].cpu().numpy().astype(np.float32)

    def update(self, batch: dict[str, Tensor]) -> dict[str, float]:
        obs = batch["obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        next_obs = batch["next_obs"]
        terminals = batch["terminals"]

        with torch.no_grad():
            next_actions, next_log_prob = self.actor.sample(next_obs)
            assert next_log_prob is not None
            next_q = torch.minimum(
                self.target_q1(next_obs, next_actions),
                self.target_q2(next_obs, next_actions),
            )
            target = rewards + self.gamma * (1.0 - terminals) * (
                next_q - self.alpha.detach() * next_log_prob
            )

        q1_values = self.q1(obs, actions)
        q2_values = self.q2(obs, actions)
        q1_loss = F.mse_loss(q1_values, target)
        q2_loss = F.mse_loss(q2_values, target)
        q_loss = q1_loss + q2_loss

        self.q_optimizer.zero_grad(set_to_none=True)
        q_loss.backward()
        self.q_optimizer.step()

        # Freeze critic parameters during the actor update. Gradients still flow
        # through Q(s, a) with respect to the sampled action, but we avoid
        # accumulating useless gradients in critic weights.
        for parameter in list(self.q1.parameters()) + list(self.q2.parameters()):
            parameter.requires_grad_(False)

        sampled_actions, log_prob = self.actor.sample(obs)
        assert log_prob is not None
        min_q = torch.minimum(
            self.q1(obs, sampled_actions), self.q2(obs, sampled_actions)
        )
        actor_loss = (self.alpha.detach() * log_prob - min_q).mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()

        for parameter in list(self.q1.parameters()) + list(self.q2.parameters()):
            parameter.requires_grad_(True)

        alpha_loss = torch.zeros((), device=self.device)
        if self.autotune_alpha:
            assert self.alpha_optimizer is not None
            alpha_loss = -(
                self.log_alpha * (log_prob.detach() + self.target_entropy)
            ).mean()
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optimizer.step()

        self.soft_update_targets()
        return {
            "q1_loss": float(q1_loss.item()),
            "q2_loss": float(q2_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha_loss": float(alpha_loss.item()),
            "alpha": float(self.alpha.detach().item()),
            "q_mean": float(min_q.detach().mean().item()),
            "target_q_mean": float(target.detach().mean().item()),
        }

    @torch.no_grad()
    def soft_update_targets(self) -> None:
        for target_param, param in zip(self.target_q1.parameters(), self.q1.parameters()):
            target_param.mul_(1.0 - self.tau).add_(param, alpha=self.tau)
        for target_param, param in zip(self.target_q2.parameters(), self.q2.parameters()):
            target_param.mul_(1.0 - self.tau).add_(param, alpha=self.tau)

    def checkpoint_state(self) -> dict:
        return {
            "actor_state_dict": self.actor.state_dict(),
            "q1_state_dict": self.q1.state_dict(),
            "q2_state_dict": self.q2.state_dict(),
            "target_q1_state_dict": self.target_q1.state_dict(),
            "target_q2_state_dict": self.target_q2.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
        }

    def load_checkpoint_state(self, payload: dict, load_critics: bool = True) -> None:
        self.actor.load_state_dict(payload["actor_state_dict"])
        if load_critics:
            self.q1.load_state_dict(payload["q1_state_dict"])
            self.q2.load_state_dict(payload["q2_state_dict"])
            self.target_q1.load_state_dict(payload["target_q1_state_dict"])
            self.target_q2.load_state_dict(payload["target_q2_state_dict"])
        if "log_alpha" in payload:
            with torch.no_grad():
                self.log_alpha.copy_(
                    torch.as_tensor(payload["log_alpha"], device=self.device)
                )
