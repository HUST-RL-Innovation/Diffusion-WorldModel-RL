"""Evaluate TD3+BC checkpoints with an optional diffusion prior."""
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


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed-start", type=int, default=120000)
    p.add_argument("--gravity", type=float, default=10.0)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    ckpt = torch.load(ROOT / args.checkpoint, map_location="cpu", weights_only=False)
    agent = TD3BCAgent(int(ckpt["obs_dim"]), int(ckpt["action_dim"]), ckpt["action_low"], ckpt["action_high"],
                       hidden=int(ckpt["hidden"]), device="cpu")
    agent.actor.load_state_dict(ckpt["actor"]); agent.eval()
    env = gym.make("Pendulum-v1", g=args.gravity)
    rows = []
    for ep in range(args.episodes):
        seed = args.seed_start + ep
        obs, _ = env.reset(seed=seed); ret = 0.0; length = 0; done = False
        while not done:
            action = agent.act(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated); ret += float(reward); length += 1
        rows.append({"seed": args.seed, "episode": ep, "reset_seed": seed, "return": ret, "length": length})
    env.close()
    out = ROOT / args.out; out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    returns = np.asarray([r["return"] for r in rows])
    summary = {"seed": args.seed, "episodes": args.episodes, "mean_return": float(returns.mean()),
               "median_return": float(np.median(returns)), "std_return": float(returns.std(ddof=1))}
    (out.parent / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[stage101] {args.checkpoint} mean={summary['mean_return']:.1f} median={summary['median_return']:.1f}")


if __name__ == "__main__":
    main()
