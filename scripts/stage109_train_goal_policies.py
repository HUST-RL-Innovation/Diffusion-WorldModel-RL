"""Pendulum goal-conditioned candidate-generator pilot.

Trains two generators on future-state goals:
- deterministic goal-conditioned MLP (Gaussian-noise candidates)
- goal-conditioned diffusion BC
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from utils import load_transition_batch


class GoalMLP(nn.Module):
    def __init__(self, obs_dim=3, goal_dim=3, hidden=256, action_dim=1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim + goal_dim + 1, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, action_dim))

    def forward(self, obs, goal, remaining):
        return torch.tanh(self.net(torch.cat([obs, goal, remaining], dim=-1))) * 2.0


def build_examples(data, horizon):
    groups = {}
    for i, e in enumerate(data.episode_ids):
        groups.setdefault(int(e), []).append(i)
    obs, goals, actions, rem = [], [], [], []
    for ids in groups.values():
        ids = np.asarray(ids, dtype=np.int64)
        for j in range(0, len(ids) - horizon):
            obs.append(data.obs[ids[j]])
            goals.append(data.obs[ids[j + horizon]])
            actions.append(data.actions[ids[j]])
            rem.append(horizon)
    return (np.asarray(obs, dtype=np.float32), np.asarray(goals, dtype=np.float32),
            np.asarray(actions, dtype=np.float32), np.asarray(rem, dtype=np.float32))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/stage64/pendulum/quality_100/train.npz")
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--out-dir", default="checkpoints/stage109")
    args = p.parse_args(argv)
    torch.set_num_threads(1); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    data = load_transition_batch(ROOT / args.data)
    obs, goals, actions, rem = build_examples(data, args.horizon)
    print("examples", len(obs), "obs", obs.shape, "actions", actions.shape)
    out = ROOT / args.out_dir; out.mkdir(parents=True, exist_ok=True)
    # Gaussian MLP generator
    mlp = GoalMLP()
    opt = torch.optim.Adam(mlp.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    for step in range(1, args.steps + 1):
        ids = torch.as_tensor(rng.integers(0, len(obs), args.batch), dtype=torch.long)
        o = torch.as_tensor(obs[ids]); g = torch.as_tensor(goals[ids])
        a = torch.as_tensor(actions[ids]); r = torch.as_tensor(rem[ids]).reshape(-1, 1)
        pred = mlp(o, g, r)
        loss = F.mse_loss(pred, a)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % 1000 == 0 or step == args.steps:
            print("mlp", step, float(loss), flush=True)
    torch.save({"model_state_dict": mlp.state_dict(), "obs_dim": 3, "goal_dim": 3,
                "action_dim": 1, "horizon": args.horizon, "action_low": [-2.0],
                "action_high": [2.0], "seed": args.seed}, out / "goal_mlp_s43.pt")
    # Goal-conditioned diffusion BC
    cond_dim = 3 + 3 + 1
    den = ConditionalMLPDenoiser(action_dim=1, condition_dim=cond_dim, hidden_dim=256, time_dim=64)
    diff = GaussianDiffusionPolicy(den, action_dim=1, num_steps=16,
                                   action_low=(-2.0,), action_high=(2.0,))
    opt = torch.optim.Adam(diff.parameters(), lr=args.lr)
    for step in range(1, args.steps + 1):
        ids = torch.as_tensor(rng.integers(0, len(obs), args.batch), dtype=torch.long)
        o = torch.as_tensor(obs[ids]); g = torch.as_tensor(goals[ids])
        a = torch.as_tensor(actions[ids]); r = torch.as_tensor(rem[ids]).reshape(-1, 1)
        cond = torch.cat([o, g, r], dim=-1)
        loss = diff.training_loss(cond, a)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % 1000 == 0 or step == args.steps:
            print("diff", step, float(loss), flush=True)
    torch.save({"policy_state_dict": diff.state_dict(), "condition_dim": cond_dim,
                "action_dim": 1, "num_steps": 16, "horizon": args.horizon,
                "action_low": [-2.0], "action_high": [2.0], "seed": args.seed},
               out / "goal_diffusion_s43.pt")
    print("saved", out)


if __name__ == "__main__":
    main()
