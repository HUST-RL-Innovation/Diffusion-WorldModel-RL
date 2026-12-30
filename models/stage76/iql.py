"""A compact IQL-style offline RL baseline (expectile V + AWR actor)."""
from __future__ import annotations

import copy

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def mlp(in_dim: int, out_dim: int, hidden: int = 256) -> nn.Module:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, out_dim))


class IQLAgent(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, action_low, action_high,
                 hidden: int = 256, gamma: float = 0.99, tau: float = 0.7,
                 beta: float = 3.0, lr: float = 3e-4, device="cpu", ref_actor: bool = False,
                 kostrikov: bool = False, steps: int = 200000,
                 gaussian_actor: bool = False):
        super().__init__()
        self.obs_dim = int(obs_dim); self.action_dim = int(action_dim)
        self.hidden = int(hidden); self.gamma = float(gamma)
        self.tau = float(tau); self.beta = float(beta)
        self.kostrikov = bool(kostrikov)
        self.ref_actor = bool(ref_actor or kostrikov)
        self.gaussian_actor = bool(gaussian_actor)
        self.device = torch.device(device)
        self.register_buffer("low", torch.tensor(action_low, dtype=torch.float32))
        self.register_buffer("high", torch.tensor(action_high, dtype=torch.float32))
        self.q1 = mlp(obs_dim + action_dim, 1, hidden)
        self.q2 = mlp(obs_dim + action_dim, 1, hidden)
        self.v = mlp(obs_dim, 1, hidden)
        self.v_target = copy.deepcopy(self.v)
        for p in self.v_target.parameters():
            p.requires_grad_(False)
        self.q1_target = copy.deepcopy(self.q1) if self.kostrikov else None
        self.q2_target = copy.deepcopy(self.q2) if self.kostrikov else None
        if self.kostrikov:
            for p in list(self.q1_target.parameters()) + list(self.q2_target.parameters()):
                p.requires_grad_(False)
        self.actor = mlp(obs_dim, action_dim, hidden)
        self.log_std = nn.Parameter(torch.zeros(action_dim)) if self.gaussian_actor else None
        self.q_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        self.v_opt = torch.optim.Adam(self.v.parameters(), lr=lr)
        actor_params = list(self.actor.parameters())
        if self.log_std is not None:
            actor_params.append(self.log_std)
        self.actor_opt = torch.optim.Adam(actor_params, lr=lr)
        self.actor_scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(self.actor_opt, T_max=int(steps))
                                if self.kostrikov else None)
        self.to(self.device)

    def _scale(self, x: Tensor) -> Tensor:
        return torch.tanh(x) * (self.high - self.low) / 2 + (self.high + self.low) / 2

    def act(self, obs):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, -1)
        with torch.no_grad():
            return self._scale(self.actor(o))[0].cpu().numpy()

    def update(self, batch: dict) -> dict:
        obs = batch["obs"].to(self.device); act = batch["actions"].to(self.device)
        rew = batch["rewards"].to(self.device).reshape(-1)
        nobs = batch["next_obs"].to(self.device)
        done = batch["terminals"].to(self.device).float().reshape(-1)
        with torch.no_grad():
            next_v = (self.v(nobs).squeeze(-1) if self.kostrikov else self.v_target(nobs).squeeze(-1))
            target_q = rew + self.gamma * (1.0 - done) * next_v
        q1 = self.q1(torch.cat([obs, act], dim=-1)).squeeze(-1)
        q2 = self.q2(torch.cat([obs, act], dim=-1)).squeeze(-1)
        q_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.q_opt.zero_grad(set_to_none=True); q_loss.backward(); self.q_opt.step()
        with torch.no_grad():
            if self.kostrikov:
                qt1 = self.q1_target(torch.cat([obs, act], dim=-1)).squeeze(-1)
                qt2 = self.q2_target(torch.cat([obs, act], dim=-1)).squeeze(-1)
                q_min = torch.minimum(qt1, qt2)
            else:
                q_min = torch.minimum(self.q1(torch.cat([obs, act], dim=-1)).squeeze(-1),
                                      self.q2(torch.cat([obs, act], dim=-1)).squeeze(-1))
        v = self.v(obs).squeeze(-1)
        diff = q_min - v
        weight = torch.where(diff > 0, self.tau, 1.0 - self.tau)
        v_loss = (weight * diff.pow(2)).mean()
        self.v_opt.zero_grad(set_to_none=True); v_loss.backward(); self.v_opt.step()
        with torch.no_grad():
            if self.kostrikov:
                qt1 = self.q1_target(torch.cat([obs, act], dim=-1)).squeeze(-1)
                qt2 = self.q2_target(torch.cat([obs, act], dim=-1)).squeeze(-1)
                q_min = torch.minimum(qt1, qt2)
            else:
                q_min = torch.minimum(self.q1(torch.cat([obs, act], dim=-1)).squeeze(-1),
                                      self.q2(torch.cat([obs, act], dim=-1)).squeeze(-1))
            adv = (q_min - self.v(obs).squeeze(-1)).detach()
            if self.ref_actor:
                # Reference IQL extraction: raw advantage, exp(beta*adv),
                # clamp at 100, weighted MSE only (no extra unweighted BC term).
                aw = torch.exp(self.beta * adv).clamp(max=100.0)
            else:
                adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)
                aw = torch.exp(self.beta * adv).clamp(max=20.0)
        pred = self._scale(self.actor(obs))
        if self.gaussian_actor:
            # Kostrikov-style IQL Gaussian actor: state-independent log_std,
            # weighted Gaussian NLL; evaluation uses the mean action.
            log_std = self.log_std.clamp(-5.0, 2.0)
            std = torch.exp(log_std)
            nll = -torch.distributions.Normal(pred, std).log_prob(act).sum(dim=-1)
            actor_loss = (aw * nll).mean()
        else:
            mse = ((pred - act) ** 2).mean(dim=-1)
            # AWR plus a BC stabilizer; the BC term prevents early AWR collapse.
            actor_loss = (aw * mse).mean() + (0.0 if self.ref_actor else mse.mean())
        self.actor_opt.zero_grad(set_to_none=True); actor_loss.backward(); self.actor_opt.step()
        if self.actor_scheduler is not None:
            self.actor_scheduler.step()
        with torch.no_grad():
            for p, tp in zip(self.v.parameters(), self.v_target.parameters()):
                tp.mul_(0.995).add_(p, alpha=0.005)
            if self.kostrikov:
                for p, tp in zip(self.q1.parameters(), self.q1_target.parameters()):
                    tp.mul_(0.995).add_(p, alpha=0.005)
                for p, tp in zip(self.q2.parameters(), self.q2_target.parameters()):
                    tp.mul_(0.995).add_(p, alpha=0.005)
        return {"q": float(q_loss), "v": float(v_loss), "actor": float(actor_loss),
                "adv": float(adv.mean()), "q_mean": float(q_min.mean()),
                "v_mean": float(v.mean())}

    def checkpoint(self) -> dict:
        payload = {"q1": self.q1.state_dict(), "q2": self.q2.state_dict(), "v": self.v.state_dict(),
                   "actor": self.actor.state_dict(), "obs_dim": self.obs_dim, "action_dim": self.action_dim,
                   "hidden": self.hidden, "action_low": self.low.cpu().numpy(), "action_high": self.high.cpu().numpy(),
                   "ref_actor": self.ref_actor, "kostrikov": self.kostrikov,
                   "gaussian_actor": self.gaussian_actor}
        if self.log_std is not None:
            payload["log_std"] = self.log_std.detach().cpu().numpy()
        return payload
