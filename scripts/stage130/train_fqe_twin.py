"""Stage 13.0 Twin-Q FQE trainer for frozen offline policies.

Extends the R05 FQE script with:
- independent twin critics q1/q2 instead of q1 is q2 aliases;
- new policy seeds (no 43/44/45 restriction);
- GPU training (`--device cuda`);
- optional single-Q fallback (`--single-q`) for ablation.
"""
from __future__ import annotations

import argparse
import copy
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


def mlp(input_dim, output_dim, hidden):
    return nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, output_dim))


class TwinFQECritic(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden, reward_scale=0.1):
        super().__init__()
        self.net1 = mlp(obs_dim + action_dim, 1, hidden)
        self.net2 = mlp(obs_dim + action_dim, 1, hidden)
        self.reward_scale = reward_scale
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))

    def _scaled(self, net, obs, action):
        normalized_obs = (obs - self.obs_mean) / self.obs_std
        return net(torch.cat((normalized_obs, action), dim=-1)).squeeze(-1)

    def q1(self, obs, action):
        return self._scaled(self.net1, obs, action) / self.reward_scale

    def q2(self, obs, action):
        return self._scaled(self.net2, obs, action) / self.reward_scale

    def forward(self, obs, action):
        return self.q1(obs, action)

    def scaled_q1(self, obs, action):
        return self._scaled(self.net1, obs, action)

    def scaled_q2(self, obs, action):
        return self._scaled(self.net2, obs, action)


class SingleFQECritic(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden, reward_scale=0.1):
        super().__init__()
        self.net = mlp(obs_dim + action_dim, 1, hidden)
        self.reward_scale = reward_scale
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))

    def _scaled(self, obs, action):
        normalized_obs = (obs - self.obs_mean) / self.obs_std
        return self.net(torch.cat((normalized_obs, action), dim=-1)).squeeze(-1)

    def forward(self, obs, action):
        return self._scaled(obs, action) / self.reward_scale

    q1 = forward
    q2 = forward


def load_fqe(checkpoint, device="cpu"):
    """Load either a Twin-Q or legacy single-Q checkpoint."""
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    arch = {k: v for k, v in payload["architecture"].items() if k != "twin"}
    twin = payload.get("twin", payload["architecture"].get("twin", False))
    cls = TwinFQECritic if twin else SingleFQECritic
    critic = cls(**arch)
    critic.load_state_dict(payload["critic"])
    return critic.to(device).eval().requires_grad_(False)


def load_actor(repo, seed, policy, actor_path=None):
    sys.path.insert(0, str(repo))
    if policy == "iql":
        from models.stage76 import IQLAgent as Agent
        path = repo / f"checkpoints/stage107/iql_walker_s{seed}.pt"
    else:
        from models.stage73 import TD3BCAgent as Agent
        path = repo / f"checkpoints/stage104/td3bc_walker_s{seed}.pt"
    if actor_path is not None:
        p = Path(actor_path)
        path = p if p.is_absolute() else repo / p
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "seed" in checkpoint and int(checkpoint["seed"]) != seed:
        raise ValueError("Actor seed does not match the checkpoint")
    agent = Agent(checkpoint["obs_dim"], checkpoint["action_dim"], checkpoint["action_low"],
                  checkpoint["action_high"], hidden=checkpoint["hidden"], device="cpu")
    agent.actor.load_state_dict(checkpoint["actor"])
    # Stage 13.5 audit: actor-only loading left q1/q2/v randomly initialized for
    # IQL; that made the Stage 13.3/13.4 F16_iqlQ arm invalid.  Load the full
    # IQL critic/value heads when present so IQL-Q scoring uses trained weights.
    if policy == "iql":
        for key in ("q1", "q2", "v"):
            if key in checkpoint:
                getattr(agent, key).load_state_dict(checkpoint[key])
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
    return episodes, (obs, actions, rewards, next_obs, terminals)


@torch.no_grad()
def prepare(split, agent, reward_scale):
    obs, actions, rewards, next_obs, terminals = split
    next_actions = torch.cat([agent._scale(agent.actor(states)) for states in next_obs.split(8192)])
    return obs, actions, rewards * reward_scale, next_obs, next_actions, 1.0 - terminals


def residual(critic, target, data, indices, twin):
    obs, actions, rewards, next_obs, next_actions, bootstrap = (c[indices] for c in data)
    with torch.no_grad():
        if twin:
            tail = torch.minimum(target.scaled_q1(next_obs, next_actions),
                                 target.scaled_q2(next_obs, next_actions))
        else:
            tail = target._scaled(next_obs, next_actions)
        labels = rewards + 0.99 * bootstrap * tail
    if twin:
        r1 = critic.scaled_q1(obs, actions) - labels
        r2 = critic.scaled_q2(obs, actions) - labels
        return r1, r2
    return critic._scaled(obs, actions) - labels


def train(args):
    repo = args.repo.resolve()
    torch.set_num_threads(args.threads)
    fit_seed = args.seed if args.fit_seed is None else args.fit_seed
    torch.manual_seed(fit_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(fit_seed)
    device = torch.device(args.device)
    sampler = torch.Generator().manual_seed(fit_seed + 130000)
    diagnostic_rng = torch.Generator().manual_seed(fit_seed + 130100)
    agent, actor_path = load_actor(repo, args.seed, args.policy, args.actor_path)
    data_dir = repo / args.data_dir
    train_path, val_path = data_dir / "train.npz", data_dir / "val.npz"
    train_ids, train_split = load_split(train_path, agent.obs_dim, agent.action_dim)
    val_ids, val_split = load_split(val_path, agent.obs_dim, agent.action_dim)
    if np.intersect1d(train_ids, val_ids).size:
        raise ValueError("Training and validation episodes overlap")

    twin = not args.single_q
    architecture = {"obs_dim": agent.obs_dim, "action_dim": agent.action_dim,
                    "hidden": args.hidden, "reward_scale": 0.1}
    critic = TwinFQECritic(**architecture) if twin else SingleFQECritic(**architecture)
    train_obs = train_split[0]
    critic.obs_mean.copy_(train_obs.mean(dim=0))
    critic.obs_std.copy_(train_obs.std(dim=0, unbiased=False).clamp_min(1e-3))
    fit = prepare(train_split, agent, critic.reward_scale)
    heldout = prepare(val_split, agent, critic.reward_scale)
    del train_split, val_split, agent
    fit = tuple(x.to(device) for x in fit)
    heldout = tuple(x.to(device) for x in heldout)
    critic = critic.to(device)
    target = copy.deepcopy(critic).requires_grad_(False)
    optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4)
    val_indices_cpu = torch.randperm(len(heldout[0]), generator=diagnostic_rng)[:4096]
    val_indices = val_indices_cpu.to(device)
    start = time.perf_counter()
    episode_counts = {"train": int(train_ids.size), "val": int(val_ids.size)}
    transition_counts = {"train": len(fit[0]), "val": len(heldout[0])}
    print(f"FQE twin={twin} policy={args.policy} seed={args.seed} device={device} "
          f"episodes={episode_counts} transitions={transition_counts}", flush=True)
    metrics_path = args.out.with_suffix(".csv")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("step", "train_td_ema", "val_td_rmse", "val_q_mean", "val_q_std", "q_gap", "elapsed_s"))
        ema = 0.0
        for step in range(1, args.steps + 1):
            indices = torch.randint(len(fit[0]), (args.batch_size,), generator=sampler).to(device)
            res = residual(critic, target, fit, indices, twin)
            if twin:
                r1, r2 = res
                loss = 0.5 * (r1.square().mean() + r2.square().mean())
            else:
                loss = res.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for parameter, target_parameter in zip(critic.parameters(), target.parameters()):
                    target_parameter.lerp_(parameter, 0.01)
                ema = 0.99 * ema + 0.01 * float(loss)
                if step == 1 or step % args.log_every == 0 or step == args.steps:
                    train_rmse = (ema / (1.0 - 0.99 ** step)) ** 0.5 / critic.reward_scale
                    vres = residual(critic, target, heldout, val_indices, twin)
                    if twin:
                        val_rmse = float((0.5 * (vres[0].square().mean() + vres[1].square().mean())).sqrt()) / critic.reward_scale
                        q1 = critic.q1(heldout[0][val_indices], heldout[1][val_indices])
                        q2 = critic.q2(heldout[0][val_indices], heldout[1][val_indices])
                        qmean, qstd, qgap = float(q1.mean()), float(q1.std(unbiased=False)), float((q1 - q2).abs().mean())
                    else:
                        val_rmse = float(vres.square().mean().sqrt()) / critic.reward_scale
                        q1 = critic(heldout[0][val_indices], heldout[1][val_indices])
                        qmean, qstd, qgap = float(q1.mean()), float(q1.std(unbiased=False)), 0.0
                    stats = (train_rmse, val_rmse, qmean, qstd, qgap, time.perf_counter() - start)
                    if not np.isfinite(stats).all():
                        raise RuntimeError(f"Nonfinite FQE diagnostics at step {step}")
                    writer.writerow((step, *stats))
                    stream.flush()
                    print(f"step={step} train_td_rmse={train_rmse:.3f} val_td_rmse={val_rmse:.3f} "
                          f"val_q_mean={qmean:.3f} q_gap={qgap:.3f}", flush=True)

    payload = {"critic": critic.state_dict(), "architecture": architecture, "twin": twin,
               "policy": args.policy, "seed": args.seed, "fit_seed": fit_seed, "steps": args.steps,
               "gamma": 0.99, "target_tau": 0.01, "learning_rate": 3e-4,
               "batch_size": args.batch_size, "episode_counts": episode_counts,
               "transition_counts": transition_counts, "actor": str(actor_path),
               "train": str(train_path), "val": str(val_path), "device": str(device)}
    with args.out.open("xb") as stream:
        torch.save(payload, stream)
    print(f"saved={args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--seed", default=43, type=int, help="Source policy seed")
    parser.add_argument("--fit-seed", type=int, help="Initialization and batch order; defaults to policy seed")
    parser.add_argument("--actor-path", type=Path, help="Frozen policy checkpoint (repo-relative or absolute)")
    parser.add_argument("--data-dir", default="data/stage104/walker2d", type=Path)
    parser.add_argument("--policy", choices=("iql", "td3bc"), default="iql")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", default=100000, type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", default=4, type=int)
    parser.add_argument("--batch-size", default=256, type=int)
    parser.add_argument("--hidden", default=256, type=int)
    parser.add_argument("--log-every", default=5000, type=int)
    parser.add_argument("--single-q", action="store_true", help="Train the legacy single critic (ablation)")
    args = parser.parse_args()
    if min(args.steps, args.threads, args.batch_size, args.hidden, args.log_every) < 1:
        parser.error("training sizes and intervals must be positive")
    if args.out.suffix != ".pt" or args.out.exists() or args.out.with_suffix(".csv").exists():
        parser.error("--out must be an unused .pt path with no adjacent .csv")
    train(args)


if __name__ == "__main__":
    main()
