"""Evaluate IQL / TD3BC Walker2d baselines in the real environment."""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.stage73 import TD3BCAgent
from models.stage76 import IQLAgent


def load_policy(name, seed):
    if name == "td3bc":
        c = torch.load(ROOT / f"checkpoints/stage104/td3bc_walker_s{seed}.pt", map_location="cpu", weights_only=False)
        a = TD3BCAgent(int(c["obs_dim"]), int(c["action_dim"]), c["action_low"], c["action_high"],
                       hidden=int(c["hidden"]), device="cpu")
        a.actor.load_state_dict(c["actor"]); a.eval(); return a
    c = torch.load(ROOT / f"checkpoints/stage107/iql_walker_s{seed}.pt", map_location="cpu", weights_only=False)
    a = IQLAgent(int(c["obs_dim"]), int(c["action_dim"]), c["action_low"], c["action_high"],
                 hidden=int(c["hidden"]), device="cpu")
    a.actor.load_state_dict(c["actor"]); a.eval(); return a


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", choices=["iql", "td3bc"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed-start", type=int, default=220000)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    agent = load_policy(args.policy, args.seed)
    env = gym.make("Walker2d-v4")
    rows = []
    for ep in range(args.episodes):
        seed = args.seed_start + ep
        obs, _ = env.reset(seed=seed); ret = 0.0; length = 0; done = False
        while not done:
            action = agent.act(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated); ret += float(reward); length += 1
        rows.append({"policy": args.policy, "seed": args.seed, "episode": ep,
                     "reset_seed": seed, "return": ret, "length": length})
    env.close()
    path = ROOT / args.out; path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    returns = np.asarray([r["return"] for r in rows])
    summary = {"policy": args.policy, "seed": args.seed, "episodes": args.episodes,
               "mean_return": float(returns.mean()), "median_return": float(np.median(returns)),
               "std_return": float(returns.std(ddof=1))}
    (path.parent / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[stage107] {args.policy} s={args.seed} mean={summary['mean_return']:.1f} median={summary['median_return']:.1f}")


if __name__ == "__main__":
    main()
