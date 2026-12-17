"""Stage 13.0 Gate-1 evaluation for converged models.

Runs B/L/F for a Stage 13 model bundle under one protocol:
  standard: stride 5, 16 opportunities
  dense5:   stride 5, no 16 cap (up to 200 opportunities)
  dense1:   every step (up to 1000 opportunities)

Uses the frozen Stage 12 run_arm implementation with a Stage 13 model store
(Twin-Q FQE, optional WM done head, Stage 13 seeds 84-95).
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

TASKS = ["walker", "hopper"]
SEEDS = list(range(84, 96))
RESET_BASE = 650000
PROTOCOLS = {"standard": (5, 16), "dense5": (5, 200), "dense1": (1, 1000)}


def setup(repo: Path):
    for p in [str(repo / "scripts/stage120"), str(repo / "scripts/stage130"),
              str(repo), str(repo / "scripts")]:
        if p not in sys.path:
            sys.path.insert(0, p)


class Stage13Store:
    def __init__(self, repo: Path, models_dir: Path, task: str, world_kind: str = "done"):
        self.repo, self.models_dir, self.task, self.world_kind = Path(repo), Path(models_dir), task, world_kind
        self.cache = {}

    def get(self, seed: int):
        if seed not in self.cache:
            from scripts.stage105_walker_audit import load_iql, load_diff
            from models.stage5 import ResidualWorldModelEnsemble
            from train_fqe_twin import load_fqe
            label = f"{self.task}_s{seed}"
            folder = self.models_dir
            actor = load_iql(folder / f"iql_{label}.pt")
            proposal = load_diff(folder / f"diff_{label}.pt")
            world = ResidualWorldModelEnsemble.from_checkpoint(
                str(folder / f"world_{self.world_kind}_{label}.pt"), device="cpu")
            q = load_fqe(folder / f"fqe_{label}.pt")
            self.cache[seed] = type("M", (), {"actor": actor, "proposal": proposal, "world": world, "q": q})()
        return self.cache[seed]


def job_for(index: int):
    assert 0 <= index < 24, index
    return TASKS[index // 12], SEEDS[index % 12]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--models-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--protocol", choices=tuple(PROTOCOLS), default="standard")
    p.add_argument("--world-kind", choices=("done", "nodone"), default="done")
    p.add_argument("--index", type=int, help="0-23: 12 walker then 12 hopper, seeds 84-95")
    p.add_argument("--task", choices=TASKS)
    p.add_argument("--seed", type=int)
    p.add_argument("--shard", type=int, default=0, help="0-3; each shard uses 16 starts")
    p.add_argument("--all-starts", action="store_true", help="run all 64 starts in one job")
    p.add_argument("--resets-base", type=int, default=RESET_BASE)
    args = p.parse_args(argv)
    if args.index is not None:
        task, seed = job_for(args.index)
    else:
        task, seed = args.task, args.seed
    setup(args.repo)
    import roles
    from train_fqe_twin import load_fqe
    roles.load_fqe = load_fqe
    stride, interventions = PROTOCOLS[args.protocol]
    roles.STRIDE, roles.INTERVENTIONS, roles.MAX_STEPS = stride, interventions, 1000
    store = Stage13Store(args.repo, args.models_dir, task, args.world_kind)
    env = gym.make(roles.ENV_NAMES[task])
    resets = list(range(args.resets_base, args.resets_base + 64))
    if not args.all_starts:
        resets = resets[args.shard * 16: args.shard * 16 + 16]
    dest = args.out_dir / "raw" / f"{args.protocol}_{args.world_kind}_{task}_s{seed}_sh{args.shard}.jsonl.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    with gzip.open(dest.with_suffix(".partial"), "xt", compresslevel=4) as f:
        for reset in resets:
            arms = {}
            for arm in ("B", "L", "F"):
                out = roles.run_arm(env, store, (seed, seed), 0, seed, seed, seed, seed, arm,
                                    reset, noise_seed=seed, collect_first=True)
                arms[arm] = out
            rec = {"task": task, "seed": seed, "reset": reset,
                   "protocol": args.protocol, "world_kind": args.world_kind,
                   "stride": stride, "interventions": interventions, "arms": arms}
            f.write(json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n")
    env.close()
    dest.with_suffix(".partial").replace(dest)
    print(json.dumps({"task": task, "seed": seed, "protocol": args.protocol,
                      "world_kind": args.world_kind, "shard": args.shard, "resets": len(resets)}))


if __name__ == "__main__":
    main()
