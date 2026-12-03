"""Pendulum pilot audit: candidate-pool oracle vs selected vs teacher baseline."""
from __future__ import annotations

import argparse
import csv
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
from models.stage5 import ResidualWorldModelEnsemble
from scripts.stage5_train_diffusion import load_trained_policy
from scripts.stage109_goal_closed_loop import GOAL, REMAIN, load_goal_diffusion, score_candidates
from scripts.stage109_train_goal_policies import GoalMLP

GAMMA = 0.99


def observe(state):
    angle, speed = state.T
    return np.column_stack((np.cos(angle), np.sin(angle), speed)).astype(np.float32)


def physics(state, actions):
    angle, speed = state.T
    torque = np.clip(actions, -2.0, 2.0)
    normalized = (angle + np.pi) % (2.0 * np.pi) - np.pi
    reward = -(normalized**2 + 0.1 * speed**2 + 0.001 * torque**2)
    speed = np.clip(speed + (1.5 * 10.0 * np.sin(angle) + 3.0 * torque) * 0.05, -8.0, 8.0)
    return np.column_stack((angle + speed * 0.05, speed)), reward


def teacher_action(teacher, obs):
    a, _ = teacher.actor.sample(torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1),
                                deterministic=True, with_logprob=False)
    return a[0].detach().numpy()


def long_return(teacher, state, first_action, horizon=80):
    state = np.asarray(state, dtype=np.float64).reshape(1, 2); ret = 0.0
    for t in range(horizon):
        a = np.asarray(first_action if t == 0 else teacher_action(teacher, observe(state)), dtype=np.float32)
        state, r = physics(state, a)
        ret += (GAMMA ** t) * float(r[0])
    return ret


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generator", choices=["existing", "goal_mlp", "goal_diff"], required=True)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--states", type=int, default=18)
    p.add_argument("--pool", type=int, default=32)
    p.add_argument("--episodes", type=int, default=6)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed); torch.set_num_threads(1)
    teacher, _ = build_sac_agent_from_checkpoint(ROOT / "checkpoints/hybrid/offline_stable_offline.pt", device="cpu")
    world = ResidualWorldModelEnsemble.from_checkpoint(
        str(ROOT / f"checkpoints/stage5/replicas/{args.seed}/world_ensemble.pt"), device="cpu")
    existing = mlp = gdiff = None
    if args.generator == "existing":
        existing = load_trained_policy(ROOT / f"checkpoints/stage5/replicas/{args.seed}/diffusion_rl.pt", {}, teacher, torch.device("cpu"))
    elif args.generator == "goal_mlp":
        c = torch.load(ROOT / "checkpoints/stage109/goal_mlp_s43.pt", map_location="cpu", weights_only=False)
        mlp = GoalMLP(); mlp.load_state_dict(c["model_state_dict"]); mlp.eval()
    else:
        gdiff = load_goal_diffusion(ROOT / "checkpoints/stage109/goal_diffusion_s43.pt")
    env = gym.make("Pendulum-v1")
    states = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=310000 + ep)
        for t in range(100):
            if t in (0, 5, 15):
                states.append(env.unwrapped.state.copy())
            obs, _, term, trunc, _ = env.step(teacher_action(teacher, obs))
            if term or trunc: break
    env.close()
    states = np.asarray(states[:args.states], dtype=np.float64)
    rows = []
    for sidx, state in enumerate(states):
        obs_t = torch.as_tensor(observe(state.reshape(1, 2)), dtype=torch.float32)
        with torch.no_grad():
            if args.generator == "existing":
                cand = existing.sample_many(obs_t, num_samples=args.pool)[0]
            elif args.generator == "goal_mlp":
                mean = mlp(obs_t, GOAL, REMAIN)
                cand = (mean + torch.randn(args.pool, 1) * 0.25).clamp(-2.0, 2.0)
            else:
                cond = torch.cat([obs_t, GOAL, REMAIN], dim=-1)
                cand = gdiff.sample_many(cond, num_samples=args.pool)[0]
            scores = score_candidates(obs_t, cand, world, teacher)
        cand_np = cand.numpy(); scores_np = scores.numpy()
        longs = np.asarray([long_return(teacher, state, a) for a in cand_np])
        baseline = long_return(teacher, state, teacher_action(teacher, observe(state.reshape(1, 2)))[0])
        for k in (4, 32):
            pidx = int(scores_np[:k].argmax())
            rows.append({"generator": args.generator, "state": sidx, "k": k,
                         "oracle_vs_baseline": float(longs.max() - baseline),
                         "selected_vs_baseline": float(longs[pidx] - baseline),
                         "selected_return": float(longs[pidx]), "baseline_return": float(baseline),
                         "oracle_return": float(longs.max())})
    path = ROOT / args.out; path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for k in (4, 32):
        r = [x for x in rows if x["k"] == k]
        print(f"[stage109-audit] {args.generator} K={k} "
              f"oracle={np.mean([x['oracle_vs_baseline'] for x in r]):.2f} "
              f"selected={np.mean([x['selected_vs_baseline'] for x in r]):.2f}")


if __name__ == "__main__":
    main()
