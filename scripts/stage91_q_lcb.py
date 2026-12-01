"""Closed-loop Q-ensemble lower-confidence-bound scoring."""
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
    p.add_argument("--gravity", type=float, default=10.0)
    p.add_argument("--beta", type=float, required=True)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--candidates", type=int, default=32)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed-start", type=int, default=151000)
    p.add_argument("--out-root", default="runs/stage91/q_lcb_dev")
    args = p.parse_args(argv)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed); torch.set_num_threads(1)
    teacher, _ = build_sac_agent_from_checkpoint(ROOT / "checkpoints/hybrid/offline_stable_offline.pt", device="cpu")
    models = ROOT / f"checkpoints/stage5/replicas/{args.seed}"
    world = ResidualWorldModelEnsemble.from_checkpoint(models / "world_ensemble.pt", device="cpu")
    diff = load_trained_policy(models / "diffusion_rl.pt", {}, teacher, torch.device("cpu"))
    planner = WorldModelPlanner(world, teacher, diff, candidates=args.candidates, horizon=2,
                                source="diffusion", sampler="ddpm", trust_radius=None,
                                bootstrap_weight=args.alpha, q_gap_penalty=args.beta)
    env = gym.make("Pendulum-v1", g=args.gravity)
    out = ROOT / args.out_root / f"g{args.gravity:g}" / f"b{args.beta:g}" / f"s{args.seed}"
    if out.exists():
        print("skip", out.relative_to(ROOT)); return
    rows = []
    try:
        for ep in range(args.episodes):
            reset_seed = args.seed_start + ep
            obs, _ = env.reset(seed=reset_seed); ret = 0.0; length = 0; done = False
            while not done:
                action = planner.act(obs, device="cpu")
                obs, reward, terminated, truncated, _ = env.step(action)
                done = bool(terminated or truncated); ret += float(reward); length += 1
            rows.append({"seed": args.seed, "gravity": args.gravity, "beta": args.beta,
                         "episode": ep, "reset_seed": reset_seed, "return": ret, "length": length})
    finally:
        env.close()
    for _ in range(3):
        try:
            out.mkdir(parents=True, exist_ok=True); break
        except FileExistsError:
            if out.is_dir(): break
    with (out / "episodes.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    returns = np.asarray([r["return"] for r in rows])
    summary = {"seed": args.seed, "gravity": args.gravity, "beta": args.beta, "episodes": args.episodes,
               "mean_return": float(returns.mean()), "median_return": float(np.median(returns)),
               "tail500": int((returns < -500).sum())}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[stage91] g={args.gravity} beta={args.beta} s={args.seed} mean={summary['mean_return']:.1f} median={summary['median_return']:.1f}", flush=True)


if __name__ == "__main__":
    main()
