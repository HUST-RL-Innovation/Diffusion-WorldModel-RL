"""Bootstrapped residual dynamics ensemble for short-horizon model-based RL.

The ensemble is trained on *real offline transitions*, not the outputs of the
previous deterministic world model. This gives a measurable disagreement proxy;
it is not calibrated epistemic uncertainty or a Dreamer RSSM.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _net(in_dim: int, out_dim: int, hidden: int) -> nn.Module:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(),
                         nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, out_dim))


class ResidualWorldModelEnsemble(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, members: int = 5,
                 hidden_dim: int = 256, pendulum_projection: bool = False):
        super().__init__()
        if members < 2:
            raise ValueError("Ensemble requires >= 2 members to estimate disagreement")
        self.obs_dim, self.action_dim = int(obs_dim), int(action_dim)
        self.members, self.hidden_dim = int(members), int(hidden_dim)
        self.pendulum_projection = bool(pendulum_projection)
        if self.pendulum_projection and obs_dim != 3:
            raise ValueError("Pendulum projection requires 3D [cos, sin, omega] observations")
        self.nets = nn.ModuleList([
            _net(obs_dim + action_dim, obs_dim + 1, hidden_dim)
            for _ in range(members)
        ])
        for key, size in [(k, n) for k, n in [
            ("obs_mean", obs_dim), ("obs_std", obs_dim),
            ("act_mean", action_dim), ("act_std", action_dim),
            ("delta_mean", obs_dim), ("delta_std", obs_dim),
            ("reward_mean", 1), ("reward_std", 1),
        ]]:
            self.register_buffer(key, torch.zeros(size) if "mean" in key else torch.ones(size))

    @torch.no_grad()
    def fit_statistics(self, obs: Tensor, act: Tensor, next_obs: Tensor, reward: Tensor) -> None:
        stats = {
            "obs": obs,
            "act": act,
            "delta": next_obs - obs,
            "reward": reward.reshape(-1, 1),
        }
        for prefix, values in stats.items():
            getattr(self, f"{prefix}_mean").copy_(values.mean(dim=0))
            getattr(self, f"{prefix}_std").copy_(values.std(dim=0, unbiased=False).clamp_min(0.05))

    def _unpack(self, prediction: Tensor, obs: Tensor) -> tuple[Tensor, Tensor]:
        delta = prediction[..., :self.obs_dim] * self.delta_std + self.delta_mean
        reward = prediction[..., self.obs_dim:] * self.reward_std + self.reward_mean
        next_obs = obs + delta
        if self.pendulum_projection:
            xy = next_obs[..., :2]
            xy = xy / xy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            next_obs = torch.cat([xy, next_obs[..., 2:]], dim=-1)
        return next_obs, reward.squeeze(-1)

    def predict_members(self, obs: Tensor, act: Tensor) -> tuple[Tensor, Tensor]:
        if obs.shape[:-1] != act.shape[:-1] or obs.shape[-1] != self.obs_dim or act.shape[-1] != self.action_dim:
            raise ValueError("Obs/action shapes mismatch")
        features = torch.cat([(obs - self.obs_mean) / self.obs_std,
                              (act - self.act_mean) / self.act_std], dim=-1)
        obs_list, reward_list = [], []
        for net in self.nets:
            next_obs, reward = self._unpack(net(features), obs)
            obs_list.append(next_obs)
            reward_list.append(reward)
        return torch.stack(obs_list, dim=0), torch.stack(reward_list, dim=0)

    def predict(self, obs: Tensor, act: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        next_all, reward_all = self.predict_members(obs, act)
        next_mean = next_all.mean(dim=0)
        reward_mean = reward_all.mean(dim=0)
        # Normalize disagreement to the empirical training-data scales.
        spread = ((next_all - next_mean).pow(2) / self.obs_std.square()).mean(dim=-1)
        spread = spread.mean(dim=0).sqrt()
        reward_spread = reward_all.std(dim=0, unbiased=False) / self.reward_std.squeeze()
        return next_mean, reward_mean, spread + 0.25 * reward_spread

    def bootstrap_loss(self, obs: Tensor, act: Tensor, next_obs: Tensor,
                       reward: Tensor, indices: Tensor) -> Tensor:
        """Independent index resampling per ensemble member, shape [M,B]."""
        loss = torch.zeros((), device=obs.device)
        for m, net in enumerate(self.nets):
            ids = indices[m]
            features = torch.cat([(obs[ids] - self.obs_mean) / self.obs_std,
                                  (act[ids] - self.act_mean) / self.act_std], dim=-1)
            predicted = net(features)
            true_delta = (next_obs[ids] - obs[ids] - self.delta_mean) / self.delta_std
            true_reward = (reward[ids].reshape(-1, 1) - self.reward_mean) / self.reward_std
            loss = loss + F.mse_loss(predicted[..., :self.obs_dim], true_delta) + \
                F.mse_loss(predicted[..., self.obs_dim:], true_reward)
        return loss / self.members

    @torch.no_grad()
    def validation_metrics(self, obs: Tensor, act: Tensor, next_obs: Tensor,
                           reward: Tensor, chunk: int = 2048) -> dict[str, float]:
        total, next_error, reward_error, disagreement = 0, 0.0, 0.0, 0.0
        for i in range(0, obs.shape[0], chunk):
            o, a, no, r = obs[i:i+chunk], act[i:i+chunk], next_obs[i:i+chunk], reward[i:i+chunk]
            pred, pred_r, unc = self.predict(o, a)
            n = o.shape[0]
            total += n
            next_error += (pred - no).square().mean(dim=-1).sum().item()
            reward_error += (pred_r - r).square().sum().item()
            disagreement += unc.sum().item()
        return {"next_obs_mse": next_error / total,
                "reward_mse": reward_error / total,
                "disagreement": disagreement / total}

    def payload(self, step: int = 0, val_metrics: dict | None = None) -> dict:
        return {"model_state_dict": self.state_dict(), "obs_dim": self.obs_dim,
                "action_dim": self.action_dim, "members": self.members,
                "hidden_dim": self.hidden_dim,
                "pendulum_projection": self.pendulum_projection,
                "step": int(step), "val_metrics": val_metrics or {}}

    @classmethod
    def from_checkpoint(cls, path: str, device: str | torch.device = "cpu") -> "ResidualWorldModelEnsemble":
        # Trusted local project's checkpoint only.
        from utils.checkpoint import load_torch_checkpoint
        ckpt = load_torch_checkpoint(path, map_location=device)
        model = cls(ckpt["obs_dim"], ckpt["action_dim"], ckpt["members"],
                    ckpt["hidden_dim"], ckpt.get("pendulum_projection", False)).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model
