"""Evaluate a frozen IQL/TD3 actor on AntMaze (v4 env; obs=27+goal2; success info)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics  # noqa: F401  register AntMaze envs
import numpy as np

TASKS = {"umaze": "AntMaze_UMaze-v4", "medium_diverse": "AntMaze_Medium_Diverse_GR-v4"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--actor-path", required=True, type=Path)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--task", required=True, choices=tuple(TASKS))
    p.add_argument("--policy", choices=("iql", "td3bc"), default="iql")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--n-resets", type=int, default=64)
    p.add_argument("--resets-base", type=int, default=650000)
    a = p.parse_args()
    for x in [str(a.repo / "scripts/stage120"), str(a.repo / "scripts/stage130"), str(a.repo), str(a.repo / "scripts")]:
        if x not in sys.path: sys.path.insert(0, x)
    from train_fqe_twin import load_actor
    actor, _ = load_actor(a.repo, a.seed, a.policy, a.actor_path)
    env = gym.make(TASKS[a.task])
    eps = []
    for r in range(a.resets_base, a.resets_base + a.n_resets):
        o, _ = env.reset(seed=r)
        obs = np.concatenate([o["observation"], o["desired_goal"]]).astype(np.float32)
        ret = 0.0; length = 0; success = False
        for t in range(1000):
            act = np.asarray(actor.act(obs), dtype=np.float32)
            o, rew, term, trunc, info = env.step(act)
            obs = np.concatenate([o["observation"], o["desired_goal"]]).astype(np.float32)
            ret += float(rew); length += 1
            if info.get("success", False): success = True
            if term or trunc: break
        eps.append({"reset": r, "return": ret, "length": length, "success": bool(success)})
    env.close()
    res = {"task": a.task, "seed": a.seed, "policy": a.policy, "n": len(eps),
           "success_rate": float(np.mean([e["success"] for e in eps])),
           "mean_return": float(np.mean([e["return"] for e in eps])),
           "mean_length": float(np.mean([e["length"] for e in eps])), "episodes": eps}
    a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("task", "seed", "success_rate", "mean_return", "mean_length", "n")}))


if __name__ == "__main__":
    main()
