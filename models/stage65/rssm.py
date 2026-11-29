"""Lightweight recurrent state-space model (RSSM) for Stage6.5.

This is deliberately small enough to train on CPU for Pendulum, but it has the
key Dreamer-style pieces the project proposal asks for:

  deterministic recurrent state h_t,
  stochastic latent z_t with posterior q(z_t | h_t, obs_t) and prior p(z_t | h_t),
  decoder, reward head, KL balancing/free bits,
  prior-only latent rollout for multi-step prediction.

It is not a full DreamerV3 implementation (no symlog/two-hot/critic), and the
downstream policy is a separate module.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.distributions import Normal, kl_divergence


def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.SiLU(),
        nn.Linear(hidden, out_dim),
    )


class LatentRSSM(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        deter_dim: int = 128,
        latent_dim: int = 16,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.deter_dim = int(deter_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)

        self.gru = nn.GRUCell(self.latent_dim + self.action_dim, self.deter_dim)
        self.prior_net = _mlp(self.deter_dim, self.hidden_dim, 2 * self.latent_dim)
        self.post_net = _mlp(self.deter_dim + self.obs_dim, self.hidden_dim, 2 * self.latent_dim)
        self.decoder = _mlp(self.deter_dim + self.latent_dim, self.hidden_dim, self.obs_dim)
        self.reward_head = _mlp(
            self.deter_dim + self.latent_dim + self.action_dim, self.hidden_dim, 1
        )

        for name, size in (
            ("obs_mean", self.obs_dim),
            ("obs_std", self.obs_dim),
            ("act_mean", self.action_dim),
            ("act_std", self.action_dim),
            ("reward_mean", 1),
            ("reward_std", 1),
        ):
            self.register_buffer(name, torch.zeros(size) if "mean" in name else torch.ones(size))

    @torch.no_grad()
    def fit_statistics(self, obs: Tensor, act: Tensor, reward: Tensor) -> None:
        self.obs_mean.copy_(obs.mean(dim=0))
        self.obs_std.copy_(obs.std(dim=0, unbiased=False).clamp_min(0.05))
        self.act_mean.copy_(act.mean(dim=0))
        self.act_std.copy_(act.std(dim=0, unbiased=False).clamp_min(0.05))
        self.reward_mean.copy_(reward.reshape(-1, 1).mean(dim=0))
        self.reward_std.copy_(reward.reshape(-1, 1).std(dim=0, unbiased=False).clamp_min(0.05))

    def init_state(self, batch: int, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
        h = torch.zeros(batch, self.deter_dim, device=device)
        z = torch.zeros(batch, self.latent_dim, device=device)
        a = torch.zeros(batch, self.action_dim, device=device)
        return h, z, a

    def _normalize_obs(self, obs: Tensor) -> Tensor:
        return (obs - self.obs_mean) / self.obs_std

    def _normalize_act(self, act: Tensor) -> Tensor:
        return (act - self.act_mean) / self.act_std

    def _posterior(self, h: Tensor, obs: Tensor) -> Normal:
        stats = self.post_net(torch.cat([h, self._normalize_obs(obs)], dim=-1))
        mean, logvar = stats.chunk(2, dim=-1)
        return Normal(mean, torch.exp(0.5 * logvar.clamp(-6.0, 4.0)))

    def _prior(self, h: Tensor) -> Normal:
        stats = self.prior_net(h)
        mean, logvar = stats.chunk(2, dim=-1)
        return Normal(mean, torch.exp(0.5 * logvar.clamp(-6.0, 4.0)))

    def _decode(self, h: Tensor, z: Tensor) -> Tensor:
        return self.decoder(torch.cat([h, z], dim=-1)) * self.obs_std + self.obs_mean

    def _reward(self, h: Tensor, z: Tensor, act: Tensor) -> Tensor:
        value = self.reward_head(
            torch.cat([h, z, self._normalize_act(act)], dim=-1)
        ) * self.reward_std + self.reward_mean
        return value.squeeze(-1)

    def observe_step(
        self,
        h: Tensor,
        z_prev: Tensor,
        a_prev: Tensor,
        obs: Tensor,
        a_cur: Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, Normal, Normal, Tensor, Tensor]:
        h = self.gru(torch.cat([z_prev, self._normalize_act(a_prev)], dim=-1), h)
        post = self._posterior(h, obs)
        prior = self._prior(h)
        z = post.rsample() if generator is None else post.rsample()
        obs_hat = self._decode(h, z)
        reward_hat = self._reward(h, z, a_cur)
        return h, z, post, prior, obs_hat, reward_hat

    def imagine_step(
        self, h: Tensor, z_prev: Tensor, act: Tensor
    ) -> tuple[Tensor, Tensor, Normal, Tensor, Tensor]:
        h = self.gru(torch.cat([z_prev, self._normalize_act(act)], dim=-1), h)
        prior = self._prior(h)
        z = prior.rsample()
        obs_hat = self._decode(h, z)
        reward_hat = self._reward(h, z, act)
        return h, z, prior, obs_hat, reward_hat

    def sequence_loss(
        self,
        obs: Tensor,
        act: Tensor,
        reward: Tensor,
        *,
        beta: float = 0.1,
        free_bits: float = 0.05,
    ) -> tuple[Tensor, dict[str, float]]:
        """obs/act/reward are [B,T,...]; reward[t] is the transition reward at t."""
        batch, steps, _ = obs.shape
        h, z, a_prev = self.init_state(batch, obs.device)
        recon_terms, reward_terms, kl_terms = [], [], []
        for t in range(steps):
            h, z, post, prior, obs_hat, reward_hat = self.observe_step(
                h, z, a_prev, obs[:, t], act[:, t]
            )
            obs_norm = self._normalize_obs(obs[:, t])
            recon_terms.append(((self._normalize_obs(obs_hat) - obs_norm) ** 2).mean(dim=-1))
            reward_terms.append(
                ((reward_hat - reward[:, t]) / self.reward_std.squeeze()) ** 2
            )
            kl = kl_divergence(post, prior).sum(dim=-1)
            kl_terms.append(torch.clamp(kl, min=free_bits))
            a_prev = act[:, t]
        recon = torch.stack(recon_terms, dim=1).mean()
        reward_loss = torch.stack(reward_terms, dim=1).mean()
        kl_loss = torch.stack(kl_terms, dim=1).mean()
        loss = recon + reward_loss + beta * kl_loss
        return loss, {
            "loss": float(loss.detach()),
            "recon": float(recon.detach()),
            "reward": float(reward_loss.detach()),
            "kl": float(kl_loss.detach()),
        }

    @torch.no_grad()
    def encode_sequence_state(self, obs: Tensor, act: Tensor) -> tuple[Tensor, Tensor]:
        """Return deterministic h and posterior-mean z sequences [B,T,D]/[B,T,L]."""
        batch, steps, _ = obs.shape
        h, z, a_prev = self.init_state(batch, obs.device)
        hs, zs = [], []
        for t in range(steps):
            h, z, post, _, _, _ = self.observe_step(h, z, a_prev, obs[:, t], act[:, t])
            hs.append(h)
            zs.append(post.mean)
            a_prev = act[:, t]
        return torch.stack(hs, dim=1), torch.stack(zs, dim=1)

    def encode_sequence_state_grad(self, obs: Tensor, act: Tensor) -> tuple[Tensor, Tensor]:
        """Gradient-enabled version for joint world-model/policy training."""
        batch, steps, _ = obs.shape
        h, z, a_prev = self.init_state(batch, obs.device)
        hs, zs = [], []
        for t in range(steps):
            h, z, post, _, _, _ = self.observe_step(h, z, a_prev, obs[:, t], act[:, t])
            hs.append(h)
            zs.append(post.mean)
            a_prev = act[:, t]
        return torch.stack(hs, dim=1), torch.stack(zs, dim=1)

    @torch.no_grad()
    def encode_sequence(self, obs: Tensor, act: Tensor) -> Tensor:
        """Posterior means [B,T,L] (the stochastic component only)."""
        _, z = self.encode_sequence_state(obs, act)
        return z

    @torch.no_grad()
    def rollout_prior(self, obs0: Tensor, actions: Tensor) -> tuple[Tensor, Tensor]:
        """Prior-only latent rollout.

        obs0: [B,obs_dim]; actions: [B,H,action_dim].
        Returns predicted observations [B,H,obs_dim] and rewards [B,H].
        """
        batch, horizon, _ = actions.shape
        h, z, a_prev = self.init_state(batch, obs0.device)
        h, z, _, _, _, _ = self.observe_step(h, z, a_prev, obs0, actions[:, 0])
        obs_pred, reward_pred = [], []
        for t in range(horizon):
            h, z, _, obs_hat, reward_hat = self.imagine_step(h, z, actions[:, t])
            obs_pred.append(obs_hat)
            reward_pred.append(reward_hat)
        return torch.stack(obs_pred, dim=1), torch.stack(reward_pred, dim=1)

    def payload(self, step: int = 0, val_metrics: dict | None = None) -> dict:
        return {
            "model_state_dict": self.state_dict(),
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "deter_dim": self.deter_dim,
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "step": int(step),
            "val_metrics": val_metrics or {},
        }

    @classmethod
    def from_checkpoint(cls, path: str, device: str | torch.device = "cpu") -> "LatentRSSM":
        payload = torch.load(path, map_location=device, weights_only=False)
        model = cls(
            int(payload["obs_dim"]),
            int(payload["action_dim"]),
            deter_dim=int(payload["deter_dim"]),
            latent_dim=int(payload["latent_dim"]),
            hidden_dim=int(payload["hidden_dim"]),
        ).to(device)
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model
