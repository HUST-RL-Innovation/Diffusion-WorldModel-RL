"""R05 smoke: 32 boundary episodes (2 tasks x 2 seeds x 2 starts x 4 arms)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import gymnasium as gym
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def setup(repo: Path):
    prior = repo / "runs/stage115_local_rank_20261212"
    for p in reversed([str(repo), str(prior / "code"), str(repo / "scripts/stage115"), str(HERE)]):
        if p not in sys.path:
            sys.path.insert(0, p)


@torch.inference_mode()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--models-dir", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    setup(Path(args.repo))
    import roles
    torch.set_num_threads(1)
    run = Path(args.run_dir); store = roles.ModelStore(Path(args.repo), Path(args.models_dir), "walker")
    # Use a fresh store per task because task is part of the path.
    rows = []
    for task, base in (("walker", 650000), ("hopper", 660000)):
        store = roles.ModelStore(Path(args.repo), Path(args.models_dir), task)
        env = gym.make(roles.ENV_NAMES[task])
        for seed in (60, 83):
            for reset in (base, base + 1):
                for arm in ("B", "L", "F", "P4"):
                    h = seed if arm == "L" else None
                    z = roles.run_arm(env, store, (seed, seed), 0, seed, seed, seed, h,
                                      arm, reset, noise_seed=seed)
                    rows.append({"task": task, "seed": seed, "reset": reset, "arm": arm,
                                 "return": z["return"], "length": z["length"],
                                 "terminated": z["terminated"], "truncated": z["truncated"],
                                 "calls": z["calls"], "first": z["first"]})
        env.close()
    assert len(rows) == 32, len(rows)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["task", "seed", "reset", "arm", "return", "length",
                                          "terminated", "truncated", "calls", "first"])
        w.writeheader(); w.writerows(rows)
    print(json.dumps({"episodes": len(rows), "tasks": ["walker", "hopper"]}))


if __name__ == "__main__":
    main()
