"""Fit a critic for a frozen policy using offline transitions."""

from __future__ import annotations

import argparse
import copy
import csv
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn


def mlp(input_dim, output_dim, hidden):
    return nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, output_dim))


class FQECritic(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden, reward_scale):
        super().__init__()
        self.net = mlp(obs_dim + action_dim, 1, hidden)
        self.reward_scale = reward_scale
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))

    def scaled_value(self, obs, action):
        normalized_obs = (obs - self.obs_mean) / self.obs_std
        return self.net(torch.cat((normalized_obs, action), dim=-1)).squeeze(-1)

    def forward(self, obs, action):
        """Return one Q estimate per (state, action) in original reward units."""
        return self.scaled_value(obs, action) / self.reward_scale

    # The project's world-model scorer takes the minimum of two critics.
    # Both aliases intentionally expose this single fitted critic.
    q1 = forward
    q2 = forward


def load_fqe(checkpoint, device="cpu"):
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    critic = FQECritic(**payload["architecture"])
    critic.load_state_dict(payload["critic"])
    return critic.to(device).eval().requires_grad_(False)


def load_actor(repo, seed, policy, actor_path=None):
    # Reuse the same policy architecture and deterministic action scaling as Stage 11.2.
    sys.path.insert(0, str(repo))
    if policy == "iql":
        from models.stage76 import IQLAgent as Agent

        path = repo / f"checkpoints/stage107/iql_walker_s{seed}.pt"
    else:
        from models.stage73 import TD3BCAgent as Agent

        path = repo / f"checkpoints/stage104/td3bc_walker_s{seed}.pt"
    if actor_path is not None:
        path = repo / actor_path
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "seed" in checkpoint and int(checkpoint["seed"]) != seed:
        raise ValueError("Actor seed does not match the checkpoint")
    agent = Agent(checkpoint["obs_dim"], checkpoint["action_dim"], checkpoint["action_low"],
                  checkpoint["action_high"], hidden=checkpoint["hidden"], device="cpu")
    agent.actor.load_state_dict(checkpoint["actor"])
    return agent.eval().requires_grad_(False), path


def load_split(path, obs_dim, action_dim):
    with np.load(path, allow_pickle=False) as source:
        obs, actions, rewards, next_obs, terminals = (
            torch.from_numpy(np.asarray(source[key], dtype=np.float32))
            for key in ("obs", "actions", "rewards", "next_obs", "terminals")
        )
        episodes = np.unique(source["episode_ids"])
    size = len(obs)
    rewards, terminals = rewards.reshape(-1), terminals.reshape(-1)
    if not size or obs.shape != (size, obs_dim) or next_obs.shape != obs.shape:
        raise ValueError(f"Invalid observation shapes in {path}")
    if actions.shape != (size, action_dim) or rewards.shape != (size,) or terminals.shape != (size,):
        raise ValueError(f"Invalid transition shapes in {path}")
    if not all(torch.isfinite(value).all() for value in (obs, actions, rewards, next_obs, terminals)):
        raise ValueError(f"Nonfinite transition in {path}")
    if not torch.all((terminals == 0) | (terminals == 1)):
        raise ValueError(f"Nonbinary termination mask in {path}")
    return episodes, (obs, actions, rewards, next_obs, terminals)


@torch.no_grad()
def prepare(split, agent, reward_scale):
    obs, actions, rewards, next_obs, terminals = split
    next_actions = torch.cat([agent._scale(agent.actor(states)) for states in next_obs.split(8192)])
    return obs, actions, rewards * reward_scale, next_obs, next_actions, 1.0 - terminals


def bellman_residual(critic, target, data, indices):
    obs, actions, rewards, next_obs, next_actions, bootstrap = (column[indices] for column in data)
    with torch.no_grad():
        labels = rewards + 0.99 * bootstrap * target.scaled_value(next_obs, next_actions)
    return critic.scaled_value(obs, actions) - labels


def train(args):
    repo = args.repo.resolve()
    torch.set_num_threads(args.threads)
    fit_seed = args.seed if args.fit_seed is None else args.fit_seed
    torch.manual_seed(fit_seed)
    sampler = torch.Generator().manual_seed(fit_seed + 113000)
    diagnostic_rng = torch.Generator().manual_seed(fit_seed + 113100)
    agent, actor_path = load_actor(repo, args.seed, args.policy, args.actor_path)
    data_dir = repo / args.dataset_dir
    train_path, val_path = data_dir / "train.npz", data_dir / "val.npz"
    train_ids, train_split = load_split(train_path, agent.obs_dim, agent.action_dim)
    val_ids, val_split = load_split(val_path, agent.obs_dim, agent.action_dim)
    if np.intersect1d(train_ids, val_ids).size:
        raise ValueError("Training and validation episodes overlap")

    # Internal reward scaling improves conditioning. Inference always returns original units.
    architecture = {"obs_dim": agent.obs_dim, "action_dim": agent.action_dim,
                    "hidden": args.hidden, "reward_scale": 0.1}
    critic = FQECritic(**architecture)
    train_obs = train_split[0]
    critic.obs_mean.copy_(train_obs.mean(dim=0))
    critic.obs_std.copy_(train_obs.std(dim=0, unbiased=False).clamp_min(1e-3))
    fit = prepare(train_split, agent, critic.reward_scale)
    heldout = prepare(val_split, agent, critic.reward_scale)
    del train_split, val_split, agent

    target = copy.deepcopy(critic).requires_grad_(False)
    optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4)
    val_indices = torch.randperm(len(heldout[0]), generator=diagnostic_rng)[:4096]
    start = time.perf_counter()
    episode_counts = {"train": int(train_ids.size), "val": int(val_ids.size)}
    transition_counts = {"train": len(fit[0]), "val": len(heldout[0])}
    print(f"FQE {args.policy} seed={args.seed} episodes={episode_counts} transitions={transition_counts}", flush=True)
    metrics_path = args.out.with_suffix(".csv")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("step", "train_td_ema", "val_td_rmse", "val_q_mean", "val_q_std", "elapsed_s"))
        ema = 0.0
        for step in range(1, args.steps + 1):
            indices = torch.randint(len(fit[0]), (args.batch_size,), generator=sampler)
            residual = bellman_residual(critic, target, fit, indices)
            loss = residual.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for parameter, target_parameter in zip(critic.parameters(), target.parameters()):
                    target_parameter.lerp_(parameter, 0.01)
                ema = 0.99 * ema + 0.01 * float(loss)
                if step == 1 or step % args.log_every == 0 or step == args.steps:
                    train_rmse = (ema / (1.0 - 0.99 ** step)) ** 0.5 / critic.reward_scale
                    # This is a held-out logged-transition Bellman residual, not ground-truth policy value error.
                    val_rmse = float(bellman_residual(critic, target, heldout, val_indices).square().mean().sqrt())
                    val_rmse /= critic.reward_scale
                    values = critic(heldout[0][val_indices], heldout[1][val_indices])
                    stats = (train_rmse, val_rmse, float(values.mean()), float(values.std(unbiased=False)))
                    if not np.isfinite(stats).all():
                        raise RuntimeError(f"Nonfinite FQE diagnostics at step {step}")
                    writer.writerow((step, *stats, time.perf_counter() - start))
                    stream.flush()
                    print(f"step={step} train_td_rmse={train_rmse:.3f} val_td_rmse={val_rmse:.3f} "
                          f"val_q_mean={stats[2]:.3f}", flush=True)

    payload = {"critic": critic.state_dict(), "architecture": architecture,
               "policy": args.policy, "seed": args.seed, "fit_seed": fit_seed, "steps": args.steps,
               "gamma": 0.99, "target_tau": 0.01, "learning_rate": 3e-4,
               "batch_size": args.batch_size, "episode_counts": episode_counts,
               "transition_counts": transition_counts, "actor": str(actor_path.relative_to(repo)),
               "train": str(train_path.relative_to(repo)), "val": str(val_path.relative_to(repo))}
    with args.out.open("xb") as stream:
        torch.save(payload, stream)
    print(f"saved={args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--seed", default=43, type=int, help="Source policy seed")
    parser.add_argument("--fit-seed", type=int, help="Initialization and batch order, defaults to policy seed")
    parser.add_argument("--actor-path", type=Path, help="Frozen policy checkpoint inside the repository")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/stage104/walker2d"))
    parser.add_argument("--policy", choices=("iql", "td3bc"), default="iql")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", default=20000, type=int)
    parser.add_argument("--threads", default=2, type=int)
    parser.add_argument("--batch-size", default=256, type=int)
    parser.add_argument("--hidden", default=256, type=int)
    parser.add_argument("--log-every", default=1000, type=int)
    args = parser.parse_args()
    if min(args.steps, args.threads, args.batch_size, args.hidden, args.log_every) < 1:
        parser.error("training sizes and intervals must be positive")
    if args.out.suffix != ".pt" or args.out.exists() or args.out.with_suffix(".csv").exists():
        parser.error("--out must be an unused .pt path with no adjacent .csv")
    train(args)


if __name__ == "__main__":
    main()
