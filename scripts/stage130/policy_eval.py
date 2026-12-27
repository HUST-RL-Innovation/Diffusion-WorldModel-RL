"""Evaluate a frozen actor without search (B arm) on 64 standard starts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

TASKS = {"hopper": "Hopper-v5", "walker": "Walker2d-v5", "halfcheetah": "HalfCheetah-v5"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--actor-path", required=True, type=Path)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--task", required=True, choices=tuple(TASKS))
    p.add_argument("--policy", choices=("iql", "td3bc"), default="iql")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--n-resets", type=int, default=64)
    p.add_argument("--resets-base", type=int, default=650000)
    args = p.parse_args()
    import sys
    for x in [str(args.repo / "scripts/stage120"), str(args.repo / "scripts/stage130"), str(args.repo), str(args.repo / "scripts")]:
        if x not in sys.path: sys.path.insert(0, x)
    from train_fqe_twin import load_actor
    actor, _ = load_actor(args.repo, args.seed, args.policy, args.actor_path)
    env = gym.make(TASKS[args.task])
    out = []
    for r in range(args.resets_base, args.resets_base + args.n_resets):
        obs, _ = env.reset(seed=r)
        ret = 0.0; length = 0; term = trunc = False
        for t in range(1000):
            a = np.asarray(actor.act(obs), dtype=np.float32)
            obs, rew, term, trunc, _ = env.step(a)
            ret += float(rew); length += 1
            if term or trunc: break
        out.append({"reset": r, "return": ret, "length": length, "terminated": bool(term), "truncated": bool(trunc)})
    env.close()
    res = {"task": args.task, "seed": args.seed, "policy": args.policy, "actor": str(args.actor_path),
           "n": len(out), "mean_return": float(np.mean([x["return"] for x in out])),
           "mean_length": float(np.mean([x["length"] for x in out])),
           "term_rate": float(np.mean([x["terminated"] for x in out])), "episodes": out}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("task", "seed", "mean_return", "mean_length", "term_rate", "n")}))


if __name__ == "__main__":
    main()
