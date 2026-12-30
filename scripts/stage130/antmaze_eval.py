"""Evaluate a frozen IQL/TD3 actor on D4RL-v2-compatible AntMaze.

Uses `antmaze_d4rl_env.D4RLAntMazeEnv` (D4RL U_MAZE_TEST / BIG_MAZE_TEST map,
29-D qpos+qvel observation, R-cell start, per-reset goal around the single G
cell, 0.5 success radius, episode ends at success).  See that module for why
the raw gymnasium_robotics v4 env is not compatible with D4RL v2 data.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from antmaze_d4rl_env import D4RLAntMazeEnv, MAX_EPISODE_STEPS, SUCCESS_RADIUS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--actor-path", required=True, type=Path)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--task", required=True, choices=("umaze", "medium_diverse"))
    p.add_argument("--policy", choices=("iql", "td3bc"), default="iql")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--n-resets", type=int, default=64)
    p.add_argument("--resets-base", type=int, default=650000)
    p.add_argument("--adapter", default="d4rl_v2_compat")
    a = p.parse_args()
    for x in [str(a.repo / "scripts/stage120"), str(a.repo / "scripts/stage130"), str(a.repo), str(a.repo / "scripts")]:
        if x not in sys.path:
            sys.path.insert(0, x)
    from train_fqe_twin import load_actor
    actor, _ = load_actor(a.repo, a.seed, a.policy, a.actor_path)
    env = D4RLAntMazeEnv(a.task)
    max_steps = MAX_EPISODE_STEPS[a.task]
    eps = []
    for r in range(a.resets_base, a.resets_base + a.n_resets):
        o, info = env.reset(seed=r)
        obs = env.policy_obs(o)
        ret, length, success = 0.0, 0, False
        for t in range(max_steps):
            act = np.asarray(actor.act(obs), dtype=np.float32)
            o, rew, terminated, truncated, info = env.step(act)
            obs = env.policy_obs(o)
            ret += float(rew)
            length += 1
            if info.get("success", False):
                success = True
            if terminated or truncated:
                break
        eps.append({"reset": r, "return": ret, "length": length, "success": bool(success)})
    env.close()
    res = {
        "task": a.task, "seed": a.seed, "policy": a.policy, "n": len(eps),
        "adapter": a.adapter, "success_radius": SUCCESS_RADIUS,
        "max_episode_steps": max_steps,
        "success_rate": float(np.mean([e["success"] for e in eps])),
        "mean_return": float(np.mean([e["return"] for e in eps])),
        "mean_length": float(np.mean([e["length"] for e in eps])),
        "episodes": eps,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("task", "seed", "policy", "adapter", "n", "success_rate", "mean_return", "mean_length")}))


if __name__ == "__main__":
    main()
