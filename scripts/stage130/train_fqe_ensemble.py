"""Stage 13.0 RATS: train an M-member independent FQE ensemble for a frozen actor."""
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

# Reuse the audited data/actor loaders from the Twin-Q trainer.
from train_fqe_twin import load_actor, load_split, prepare, mlp


class RandomPrior(nn.Module):
    """Fixed random prior function over normalized state and raw action."""
    def __init__(self, input_dim, hidden):
        super().__init__()
        self.net = mlp(input_dim, 1, hidden)
    def forward(self, x):
        return self.net(x).squeeze(-1)


class EnsembleFQECritic(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden, num_critics=5, reward_scale=0.1,
                 rpf=False, prior_scale=1.0):
        super().__init__()
        self.num_critics = int(num_critics)
        self.reward_scale = reward_scale
        self.rpf = bool(rpf)
        self.prior_scale = float(prior_scale)
        self.nets = nn.ModuleList([mlp(obs_dim + action_dim, 1, hidden)
                                   for _ in range(self.num_critics)])
        self.priors = nn.ModuleList([RandomPrior(obs_dim + action_dim, hidden)
                                     for _ in range(self.num_critics)]) if self.rpf else None
        if self.priors is not None:
            for p in self.priors.parameters():
                p.requires_grad_(False)
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))

    def _scaled(self, i, obs, action):
        normalized_obs = (obs - self.obs_mean) / self.obs_std
        x = torch.cat((normalized_obs, action), dim=-1)
        out = self.nets[i](x).squeeze(-1)
        if self.rpf:
            with torch.no_grad():
                prior_out = self.priors[i](x)
            out = out + self.prior_scale * prior_out
        return out

    def q_all(self, obs, action):
        """[M, B] raw Q values in reward units."""
        return torch.stack([self._scaled(i, obs, action) for i in range(self.num_critics)], dim=0) / self.reward_scale

    def scaled_q_all(self, obs, action):
        return torch.stack([self._scaled(i, obs, action) for i in range(self.num_critics)], dim=0)

    def q_stats(self, obs, action):
        qs = self.q_all(obs, action)
        return qs.mean(0), qs.std(0, unbiased=True), qs.min(0).values

    def q1(self, obs, action):
        return self.q_all(obs, action)[0]

    def q2(self, obs, action):
        return self.q_all(obs, action)[1]

    def forward(self, obs, action):
        return self.q1(obs, action)


def load_fqe_ensemble(checkpoint, device="cpu"):
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    arch = dict(payload["architecture"])
    arch.setdefault("num_critics", int(payload.get("num_critics", 5)))
    critic = EnsembleFQECritic(**arch)
    critic.load_state_dict(payload["critic"])
    return critic.to(device).eval().requires_grad_(False)


def train(args):
    repo = args.repo.resolve()
    torch.set_num_threads(args.threads)
    fit_seed = args.seed if args.fit_seed is None else args.fit_seed
    torch.manual_seed(fit_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(fit_seed)
    device = torch.device(args.device)
    agent, actor_path = load_actor(repo, args.seed, args.policy, args.actor_path)
    data_dir = repo / args.data_dir
    train_ids, train_split = load_split(data_dir / "train.npz", agent.obs_dim, agent.action_dim)
    val_ids, val_split = load_split(data_dir / "val.npz", agent.obs_dim, agent.action_dim)
    if np.intersect1d(train_ids, val_ids).size:
        raise ValueError("Training and validation episodes overlap")
    if args.reward_shift != 0.0:
        # Stage 13.6: allow AntMaze's raw {0,1} rewards to be shifted to {-1,0}
        # before the fixed reward_scale, matching the IQL trainer.  The shift is
        # recorded in the checkpoint payload so mismatched actors/FQEs are
        # detectable.  bootstrap remains 1 - terminals (timeouts bootstrap).
        shift = float(args.reward_shift)
        def _shift(split):
            obs, actions, rewards, next_obs, terminals = split
            return obs, actions, rewards + shift, next_obs, terminals
        train_split = _shift(train_split)
        val_split = _shift(val_split)
        print(f"reward_shift={shift:.3f} train_rewards=[{float(train_split[2].min()):.3f},"
              f"{float(train_split[2].max()):.3f}] bootstrap=1-terminals", flush=True)

    architecture = {"obs_dim": agent.obs_dim, "action_dim": agent.action_dim,
                    "hidden": args.hidden, "reward_scale": 0.1,
                    "num_critics": args.num_critics,
                    "rpf": bool(args.rpf), "prior_scale": float(args.prior_scale)}
    # Independent member initialization; create each net under a distinct seed.
    critic = EnsembleFQECritic(**architecture)
    for m, net in enumerate(critic.nets):
        torch.manual_seed(fit_seed * 100 + m)
        net.apply(lambda mod: mod.reset_parameters() if hasattr(mod, "reset_parameters") else mod)
        if critic.rpf:
            torch.manual_seed(fit_seed * 1000 + m)
            critic.priors[m].apply(lambda mod: mod.reset_parameters() if hasattr(mod, "reset_parameters") else mod)
    critic.obs_mean.copy_(train_split[0].mean(dim=0))
    critic.obs_std.copy_(train_split[0].std(dim=0, unbiased=False).clamp_min(1e-3))
    fit = prepare(train_split, agent, critic.reward_scale)
    heldout = prepare(val_split, agent, critic.reward_scale)
    del train_split, val_split, agent
    fit = tuple(x.to(device) for x in fit)
    heldout = tuple(x.to(device) for x in heldout)
    critic = critic.to(device)
    target = copy.deepcopy(critic).requires_grad_(False)
    optimizer = torch.optim.Adam(critic.nets.parameters(), lr=3e-4)
    sampler = torch.Generator().manual_seed(fit_seed + 130000)
    samplers = [torch.Generator().manual_seed(fit_seed + 130000 + 17 * m)
                for m in range(args.num_critics)]
    diagnostic_rng = torch.Generator().manual_seed(fit_seed + 130100)
    val_indices = torch.randperm(len(heldout[0]), generator=diagnostic_rng)[:4096].to(device)
    val_diag_n = min(512, len(val_indices))
    rand_rng = torch.Generator().manual_seed(fit_seed + 130101)
    action_dim = heldout[1].shape[1]
    val_rand_actions = (
        torch.rand((args.cql_k, val_diag_n, action_dim), generator=rand_rng) * 2.0 - 1.0
    ).to(device)
    start = time.perf_counter()
    episode_counts = {"train": int(train_ids.size), "val": int(val_ids.size)}
    transition_counts = {"train": len(fit[0]), "val": len(heldout[0])}
    print(f"FQE ensemble M={args.num_critics} policy={args.policy} seed={args.seed} device={device} "
          f"episodes={episode_counts} transitions={transition_counts}", flush=True)
    metrics_path = args.out.with_suffix(".csv")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("step", "train_td_ema", "val_td_rmse", "val_q_mean", "val_q_std",
                         "ens_std_mean", "val_q_rand_mean", "ood_gap", "elapsed_s"))
        ema = 0.0
        for step in range(1, args.steps + 1):
            if args.independent_batch:
                loss_m = 0.0
                for m in range(critic.num_critics):
                    idx_m = torch.randint(len(fit[0]), (args.batch_size,), generator=samplers[m]).to(device)
                    o_m, a_m, r_m, no_m, na_m, b_m = (c[idx_m] for c in fit)
                    with torch.no_grad():
                        y_m = r_m + 0.99 * b_m * target._scaled(m, no_m, na_m)
                    loss_m = loss_m + (critic._scaled(m, o_m, a_m) - y_m).square().mean()
                loss = loss_m / critic.num_critics
            else:
                idx = torch.randint(len(fit[0]), (args.batch_size,), generator=sampler).to(device)
                obs, actions, rewards, next_obs, next_actions, bootstrap = (c[idx] for c in fit)
                with torch.no_grad():
                    if args.independent_target:
                        labels = rewards.unsqueeze(0) + 0.99 * bootstrap.unsqueeze(0) * target.scaled_q_all(next_obs, next_actions)
                    else:
                        tail = target.scaled_q_all(next_obs, next_actions).mean(0)
                        labels = (rewards + 0.99 * bootstrap * tail).unsqueeze(0)
                res = critic.scaled_q_all(obs, actions) - labels
                loss = res.square().mean()
            td_loss = loss.detach()
            if args.cql_alpha > 0.0:
                if args.independent_batch:
                    raise ValueError("--cql-alpha currently requires shared batches")
                rand_actions = torch.rand((args.cql_k, args.batch_size, actions.shape[1]),
                                          device=device) * 2.0 - 1.0
                obs_rep = obs.unsqueeze(0).expand(args.cql_k, -1, -1).reshape(args.cql_k * args.batch_size, -1)
                # CQL must be computed in the same scaled-Q space as the TD loss.
                q_rand_s = critic.scaled_q_all(obs_rep, rand_actions.reshape(-1, actions.shape[1])).reshape(
                    critic.num_critics, args.cql_k, args.batch_size)
                q_data_s = critic.scaled_q_all(obs, actions)
                if args.cql_mode == "margin":
                    # Non-negative CQL-margin: includes q_data in the logsumexp so
                    # that q_data is never pushed upward when q_rand < q_data.
                    cat_q = torch.cat([q_rand_s, q_data_s.unsqueeze(1)], dim=1)
                    cql_pen = (torch.logsumexp(cat_q, dim=1) - q_data_s).mean()
                else:
                    # CQL(H) in scaled space: random + noisy data-policy actions.
                    pi_noise = (actions.unsqueeze(0) + 0.1 * torch.randn(
                        (args.cql_k, args.batch_size, actions.shape[1]), device=device)).clamp(-1.0, 1.0)
                    q_pi_s = critic.scaled_q_all(obs_rep, pi_noise.reshape(-1, actions.shape[1])).reshape(
                        critic.num_critics, args.cql_k, args.batch_size)
                    cat_q = torch.cat([q_rand_s, q_pi_s], dim=1)
                    cql_pen = (torch.logsumexp(cat_q, dim=1) - np.log(2 * args.cql_k) - q_data_s).mean()
                loss = loss + args.cql_alpha * cql_pen
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for parameter, target_parameter in zip(critic.nets.parameters(), target.nets.parameters()):
                    target_parameter.lerp_(parameter, 0.01)
                ema = 0.99 * ema + 0.01 * float(td_loss)
                if step == 1 or step % args.log_every == 0 or step == args.steps:
                    train_rmse = (ema / (1.0 - 0.99 ** step)) ** 0.5 / critic.reward_scale
                    vobs, vacts = heldout[0][val_indices], heldout[1][val_indices]
                    vrew, vnobs, vnacts, vboot = (heldout[i][val_indices] for i in (2, 3, 4, 5))
                    with torch.no_grad():
                        if args.independent_target:
                            vlabels = vrew.unsqueeze(0) + 0.99 * vboot.unsqueeze(0) * target.scaled_q_all(vnobs, vnacts)
                        else:
                            vlabels = (vrew + 0.99 * vboot * target.scaled_q_all(vnobs, vnacts).mean(0)).unsqueeze(0)
                        vres = critic.scaled_q_all(vobs, vacts) - vlabels
                        val_rmse = float(vres.square().mean().sqrt()) / critic.reward_scale
                        qall = critic.q_all(vobs, vacts)
                        qmean = float(qall.mean()); qstd = float(qall.mean(0).std(unbiased=False))
                        ens_std = float(qall.std(0, unbiased=True).mean())
                        vsub = vobs[:val_diag_n]
                        vrand = critic.q_all(
                            vsub.unsqueeze(0).expand(args.cql_k, -1, -1).reshape(args.cql_k * val_diag_n, -1),
                            val_rand_actions.reshape(-1, val_rand_actions.shape[-1]),
                        ).mean()
                        qrand_mean = float(vrand)
                        ood_gap = float(qall[:, :val_diag_n].mean()) - qrand_mean
                    stats = (train_rmse, val_rmse, qmean, qstd, ens_std, qrand_mean, ood_gap,
                             time.perf_counter() - start)
                    if not np.isfinite(stats).all():
                        raise RuntimeError(f"Nonfinite FQE diagnostics at step {step}")
                    writer.writerow((step, *stats)); stream.flush()
                    print(f"step={step} train_td_rmse={train_rmse:.3f} val_td_rmse={val_rmse:.3f} "
                          f"val_q_mean={qmean:.3f} val_q_std={qstd:.3f} ens_std={ens_std:.3f} "
                          f"val_q_rand_mean={qrand_mean:.3f} ood_gap={ood_gap:.3f}", flush=True)

    payload = {"critic": critic.state_dict(), "architecture": architecture,
               "num_critics": args.num_critics, "ensemble": True,
               "independent_target": bool(args.independent_target), "rpf": bool(args.rpf),
               "prior_scale": float(args.prior_scale),
               "independent_batch": bool(args.independent_batch),
                "cql_alpha": float(args.cql_alpha), "cql_k": int(args.cql_k),
                "cql_mode": args.cql_mode,
                "reward_shift": float(args.reward_shift), "reward_scale": 0.1,
                "bootstrap": "1-terminals", "data_dir": str(data_dir),
                "policy": args.policy, "seed": args.seed, "fit_seed": fit_seed,
               "steps": args.steps, "gamma": 0.99, "target_tau": 0.01,
               "learning_rate": 3e-4, "batch_size": args.batch_size,
               "episode_counts": episode_counts, "transition_counts": transition_counts,
               "actor": str(actor_path), "device": str(device)}
    with args.out.open("xb") as stream:
        torch.save(payload, stream)
    print(f"saved={args.out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--seed", default=84, type=int)
    p.add_argument("--fit-seed", type=int)
    p.add_argument("--actor-path", required=True, type=Path)
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--policy", choices=("iql", "td3bc"), default="iql")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--steps", default=100000, type=int)
    p.add_argument("--num-critics", default=5, type=int)
    p.add_argument("--independent-target", action="store_true",
                   help="each member regresses to its own target net (no mean-target collapse)")
    p.add_argument("--independent-batch", action="store_true",
                   help="each member samples its own mini-batch")
    p.add_argument("--rpf", action="store_true", help="randomized prior functions per member")
    p.add_argument("--prior-scale", default=1.0, type=float)
    p.add_argument("--cql-alpha", default=0.0, type=float,
                   help="CQL conservative penalty weight (0 disables)")
    p.add_argument("--cql-k", default=10, type=int,
                   help="number of uniform random actions for the CQL penalty")
    p.add_argument("--cql-mode", choices=("margin", "cql_h"), default="margin",
                   help="margin: non-negative logsumexp([q_rand,q_data])-q_data in scaled space; "
                        "cql_h: scaled CQL(H) with random + noisy data-policy actions")
    p.add_argument("--reward-shift", default=0.0, type=float,
                   help="additive reward shift applied before reward_scale "
                        "(use -1.0 for AntMaze raw {0,1} rewards)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", default=1, type=int)
    p.add_argument("--batch-size", default=256, type=int)
    p.add_argument("--hidden", default=256, type=int)
    p.add_argument("--log-every", default=5000, type=int)
    args = p.parse_args()
    if args.out.suffix != ".pt" or args.out.exists() or args.out.with_suffix(".csv").exists():
        p.error("--out must be an unused .pt path with no adjacent .csv")
    train(args)


if __name__ == "__main__":
    main()
