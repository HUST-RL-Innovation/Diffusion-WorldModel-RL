"""R06/R07 episode collection for the Stage 12 independent replication."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def setup(repo: Path):
    prior = repo / "runs/stage115_local_rank_20261212"
    for p in reversed([str(repo), str(prior / "code"), str(repo / "scripts/stage115"), str(HERE)]):
        if p not in sys.path:
            sys.path.insert(0, p)


def row_for(matrix: Path, phase: str, index: int):
    with matrix.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["phase"] == phase and int(r["index"]) == index]
    assert len(rows) == 1, (phase, index, len(rows))
    return rows[0]


@torch.inference_mode()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--models-dir", required=True)
    p.add_argument("--matrix", required=True)
    p.add_argument("--phase", choices=["cal", "test"], required=True)
    p.add_argument("--index", type=int, required=True)
    args = p.parse_args(argv)
    setup(Path(args.repo))
    import roles
    torch.set_num_threads(1)
    run, models = Path(args.run_dir), Path(args.models_dir)
    row = row_for(Path(args.matrix), args.phase, args.index)
    task = row["task"]; seed = int(row["seed_or_pair"])
    arms = row["outputs"].split("|")
    first, last = int(row["reset_first"]), int(row["reset_last"])
    assert last - first + 1 == 16
    store = roles.ModelStore(Path(args.repo), models, task)
    env = gym.make(roles.ENV_NAMES[task])
    assert env.spec.max_episode_steps == 1000
    dest = run / "raw" / f"{args.phase}_{args.index:03d}.jsonl.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    n = 0
    with gzip.open(dest.with_suffix(".partial"), "xt", compresslevel=3) as f:
        for reset in range(first, last + 1):
            out = {}
            for arm in arms:
                h = seed if arm == "L" else None
                z = roles.run_arm(env, store, (seed, seed), 0, seed, seed, seed, h, arm,
                                  reset, noise_seed=seed)
                out[arm] = z
                n += 1
            rec = {"phase": args.phase, "index": args.index, "task": task,
                   "seed": seed, "reset": reset,
                   "start": roles.start_for(reset), "arms": out}
            f.write(json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n")
    env.close()
    assert n == 16 * len(arms)
    dest.with_suffix(".partial").replace(dest)
    print(json.dumps({"phase": args.phase, "index": args.index, "task": task,
                      "seed": seed, "episodes": n}))


if __name__ == "__main__":
    main()
