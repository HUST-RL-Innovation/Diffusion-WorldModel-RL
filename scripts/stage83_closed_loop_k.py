"""Closed-loop candidate-count scan for the Pendulum planner."""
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

from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5 import ResidualWorldModelEnsemble, WorldModelPlanner
from scripts.stage5_train_diffusion import load_trained_policy


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--gravity", type=float, required=True)
    p.add_argument("--candidates", type=int, required=True)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed-start", type=int, default=150000)
    p.add_argument("--out-root", default="runs/stage83/closed_loop_k")
    args = p.parse_args(argv)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    torch.set_num_threads(1)
    device = "cpu"
    teacher, _ = build_sac_agent_from_checkpoint(ROOT / "checkpoints/hybrid/offline_stable_offline.pt", device=device)
    models = ROOT / f"checkpoints/stage5/replicas/{args.seed}"
    world = ResidualWorldModelEnsemble.from_checkpoint(models / "world_ensemble.pt", device=device)
    diffusion = load_trained_policy(models / "diffusion_rl.pt", {}, teacher, torch.device(device))
    planner = WorldModelPlanner(world, teacher, diffusion, candidates=args.candidates, horizon=2,
                                source="diffusion", sampler="ddpm", trust_radius=None,
                                bootstrap_weight=args.alpha)
    env = gym.make("Pendulum-v1", g=args.gravity)
    out = ROOT / args.out_root / f"g{args.gravity:g}" / f"K{args.candidates}" / f"s{args.seed}"
    if out.exists():
        raise FileExistsError(out)
    rows = []
    try:
        for ep in range(args.episodes):
            reset_seed = args.seed_start + ep
            obs, _ = env.reset(seed=reset_seed)
            ret = 0.0; length = 0; done = False
            while not done:
                action = planner.act(obs, device=device)
                obs, reward, terminated, truncated, _ = env.step(action)
                done = bool(terminated or truncated)
                ret += float(reward); length += 1
            rows.append({"seed": args.seed, "gravity": args.gravity, "candidates": args.candidates,
                         "episode": ep, "reset_seed": reset_seed, "return": ret, "length": length})
    finally:
        env.close()
    for _ in range(3):
        try:
            out.mkdir(parents=True, exist_ok=True)
            break
        except FileExistsError:
            if out.is_dir():
                break
    with (out / "episodes.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    returns = np.asarray([r["return"] for r in rows])
    summary = {"seed": args.seed, "gravity": args.gravity, "candidates": args.candidates,
               "episodes": args.episodes, "mean_return": float(returns.mean()),
               "median_return": float(np.median(returns)), "std_return": float(returns.std(ddof=1)),
               "tail500": int((returns < -500).sum())}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[stage83] g={args.gravity} K={args.candidates} s={args.seed} "
          f"mean={summary['mean_return']:.1f} median={summary['median_return']:.1f} tail500={summary['tail500']}", flush=True)


if __name__ == "__main__":
    main()
