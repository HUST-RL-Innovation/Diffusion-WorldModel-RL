"""Fair final evaluation of offline-only, hybrid, and online-only checkpoints.

Run after training all three modes. Never uses test trajectories in training.
Evaluation rollout interactions are separate from the training interaction budget.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs import make_env_from_config, reset_env, step_env_full
from models.sac import build_sac_agent_from_checkpoint
from utils import load_config


def evaluate_one(agent, env_config, episodes, seed):
    env = make_env_from_config(env_config, seed=seed)
    returns = []
    interactions = 0
    try:
        for ep in range(episodes):
            obs = reset_env(env, seed=seed + ep)
            total = 0.0
            for _ in range(100000):
                action = agent.act(obs, deterministic=True)
                obs, rew, terminated, truncated, _ = step_env_full(env, action)
                interactions += 1
                total += rew
                if terminated or truncated:
                    break
            else:
                raise RuntimeError("No env termination or truncation")
            returns.append(total)
    finally:
        if hasattr(env, "close"):
            env.close()
    return np.asarray(returns), interactions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(ROOT / "configs/hybrid_pendulum.yaml"))
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=30000)
    p.add_argument("--reference", default="hybrid")
    p.add_argument("--output-prefix", default="runs/hybrid/compare")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if len(args.checkpoints) != len(args.labels):
        p.error("--checkpoints and --labels must have the same number of items")
    if len(set(args.labels)) != len(args.labels):
        p.error("Labels must be unique")
    if args.episodes < 2:
        p.error("Use at least two episodes for sample CIs")
    if args.reference not in args.labels:
        p.error("--reference must match one label")
    config = load_config(args.config)
    all_returns = {}
    total_eval_interactions = 0
    for checkpoint, label in zip(args.checkpoints, args.labels):
        path = Path(checkpoint)
        if not path.is_absolute():
            path = ROOT / path
        agent, payload = build_sac_agent_from_checkpoint(
            path, device=args.device, load_critics=False
        )
        if payload.get("config", {}).get("env", {}).get("id") != config["env"]["id"]:
            raise ValueError(f"{label} checkpoint environment doesn't match config")
        returns, cost = evaluate_one(agent, config["env"], args.episodes, args.seed)
        all_returns[label] = returns
        total_eval_interactions += cost
        print(f"{label:16s} mean={returns.mean():9.3f} std={returns.std():9.3f} "
              f"train_env_steps={payload.get('online_training_env_steps', 'unknown')}")

    ref = all_returns[args.reference]
    summary = {"reference": args.reference, "seed": args.seed,
               "episodes": args.episodes, "eval_environment_steps": total_eval_interactions,
               "policies": {}}
    for label, returns in all_returns.items():
        delta = returns - ref
        ci = 1.96 * delta.std(ddof=1) / np.sqrt(args.episodes)
        print(f"paired {label} - {args.reference}: mean_delta={delta.mean():.3f} "
              f"approx95CI=+/-{ci:.3f}")
        summary["policies"][label] = {
            "mean_return": float(returns.mean()),
            "std_return": float(returns.std()),
            "paired_delta_mean": float(delta.mean()),
            "paired_delta_ci95_halfwidth": float(ci),
        }
    out = Path(args.output_prefix)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reset_seed", *args.labels])
        for i in range(args.episodes):
            writer.writerow([i, args.seed + i, *[float(all_returns[label][i]) for label in args.labels]])
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved returns and summary: {out.with_suffix('.csv')}, {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
