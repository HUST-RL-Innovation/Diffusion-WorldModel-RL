"""Closed-loop Pendulum pilot: unconditioned vs goal-conditioned candidate pools."""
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

from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5 import ResidualWorldModelEnsemble
from scripts.stage5_train_diffusion import load_trained_policy
from scripts.stage109_train_goal_policies import GoalMLP

GOAL = torch.tensor([1.0, 0.0, 0.0]).reshape(1, 3)
REMAIN = torch.tensor([[10.0]])


def load_goal_diffusion(path):
    c = torch.load(path, map_location="cpu", weights_only=False)
    cond_dim = int(c["condition_dim"])
    den = ConditionalMLPDenoiser(action_dim=1, condition_dim=cond_dim, hidden_dim=256, time_dim=64)
    p = GaussianDiffusionPolicy(den, action_dim=1, num_steps=int(c["num_steps"]),
                                action_low=c["action_low"], action_high=c["action_high"])
    p.load_state_dict(c["policy_state_dict"]); p.eval(); return p


def score_candidates(obs_t, cand, world, teacher, gamma=0.99, goal_weight=1.0):
    n = cand.shape[0]
    state = obs_t.repeat(n, 1)
    action = cand
    total = torch.zeros(n)
    for h in range(2):
        state, reward, unc = world.predict(state, action)
        total = total + (gamma ** h) * (reward - 1.0 * unc)
        if h + 1 < 2:
            action, _ = teacher.actor.sample(state, deterministic=True, with_logprob=False)
    next_a, _ = teacher.actor.sample(state, deterministic=True, with_logprob=False)
    q = torch.minimum(teacher.q1(state, next_a), teacher.q2(state, next_a)).reshape(-1)
    gd = ((state[:, :2] - GOAL[:, :2]) ** 2).sum(dim=-1) + (state[:, 2] - GOAL[:, 2]) ** 2
    return total + (gamma ** 2) * (q - goal_weight * gd)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generator", choices=["existing", "goal_mlp", "goal_diff", "teacher"], required=True)
    p.add_argument("--candidates", type=int, default=4)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--eval-start", type=int, default=300000)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--goal-weight", type=float, default=1.0)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed); torch.set_num_threads(1)
    teacher, _ = build_sac_agent_from_checkpoint(ROOT / "checkpoints/hybrid/offline_stable_offline.pt", device="cpu")
    world = ResidualWorldModelEnsemble.from_checkpoint(
        str(ROOT / f"checkpoints/stage5/replicas/{args.seed}/world_ensemble.pt"), device="cpu")
    existing = None; mlp = None; gdiff = None
    if args.generator == "existing":
        existing = load_trained_policy(ROOT / f"checkpoints/stage5/replicas/{args.seed}/diffusion_rl.pt", {}, teacher, torch.device("cpu"))
    elif args.generator == "goal_mlp":
        c = torch.load(ROOT / "checkpoints/stage109/goal_mlp_s43.pt", map_location="cpu", weights_only=False)
        mlp = GoalMLP(); mlp.load_state_dict(c["model_state_dict"]); mlp.eval()
    elif args.generator == "goal_diff":
        gdiff = load_goal_diffusion(ROOT / "checkpoints/stage109/goal_diffusion_s43.pt")
    env = gym.make("Pendulum-v1")
    rows = []
    for ep in range(args.episodes):
        seed = args.eval_start + ep
        obs, _ = env.reset(seed=seed); ret = 0.0; length = 0; done = False
        while not done:
            obs_t = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
            if args.generator == "teacher":
                a = teacher.actor.sample(obs_t, deterministic=True, with_logprob=False)[0]
                action = a[0].detach().numpy()
            else:
                with torch.no_grad():
                    if args.generator == "existing":
                        cand = existing.sample_many(obs_t, num_samples=args.candidates)[0]
                    elif args.generator == "goal_mlp":
                        cond = torch.cat([obs_t, GOAL, REMAIN], dim=-1)
                        mean = mlp(obs_t, GOAL, REMAIN)
                        cand = (mean + torch.randn(args.candidates, 1) * 0.25).clamp(-2.0, 2.0)
                    else:
                        cond = torch.cat([obs_t, GOAL, REMAIN], dim=-1)
                        cand = gdiff.sample_many(cond, num_samples=args.candidates)[0]
                    scores = score_candidates(obs_t, cand, world, teacher, goal_weight=args.goal_weight)
                    action = cand[int(scores.argmax())].numpy()
            obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated); ret += float(reward); length += 1
        final = np.asarray(obs, dtype=np.float32)
        goal_hit = bool(abs(final[0] - 1.0) < 0.1 and abs(final[1]) < 0.15 and abs(final[2]) < 0.2)
        rows.append({"generator": args.generator, "candidates": args.candidates,
                     "seed": args.seed, "eval_start": args.eval_start, "episode": ep,
                     "reset_seed": seed, "return": ret, "length": length, "goal_hit": int(goal_hit)})
    env.close()
    path = ROOT / args.out; path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    returns = np.asarray([r["return"] for r in rows])
    summary = {"generator": args.generator, "candidates": args.candidates,
               "seed": args.seed, "eval_start": args.eval_start, "episodes": args.episodes,
               "mean_return": float(returns.mean()), "median_return": float(np.median(returns)),
               "goal_hit_rate": float(np.mean([r["goal_hit"] for r in rows]))}
    (path.parent / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[stage109] {args.generator} K={args.candidates} eval={args.eval_start} "
          f"mean={summary['mean_return']:.1f} goal={summary['goal_hit_rate']:.0%}", flush=True)


if __name__ == "__main__":
    main()
