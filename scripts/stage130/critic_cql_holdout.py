"""Evaluate CQL alpha0.1 FQE on Hopper Holdout 96-107 (same arms as Step1.1)."""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from critic_pessimism_holdout import run, ARMS_IQL, digest

SEED_BASE, HALF, NPARTS = 96, 12, 2
QD_NAME = "stage134_cql_holdout/alpha01"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    assert 0 <= a.index < HALF * NPARTS
    seed = SEED_BASE + a.index // NPARTS; part = a.index % NPARTS
    task, policy, md_name = "hopper", "iql", "stage130_holdout"
    name = f"cqlholdout_s{seed}_part{part}.jsonl.gz"
    a.out.mkdir(parents=True, exist_ok=True); path = a.out / name
    if path.exists() and not a.smoke: raise FileExistsError(path)
    sys.path.insert(0, str(a.repo / "scripts/stage130"))
    from rats_eval import setup, Store, ENVS
    setup(a.repo); torch.set_num_threads(1)
    md, qd = a.root / "checkpoints" / md_name, a.root / "checkpoints" / QD_NAME
    paths = [md / f"{t}_{task}_s{seed}.pt" for t in (policy, "diff", "world_done")] + [qd / f"fqe_{task}_s{seed}.pt"]
    hashes = {x.name: digest(x) for x in paths}
    model = Store(a.repo, md, qd, task, policy).get(seed)
    env = gym.make(ENVS[task]); begin = 650000 + 32 * part
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp, "xt") as f:
        for reset in range(begin, begin + (1 if a.smoke else 32)):
            start = int(np.random.default_rng([114, reset]).integers(5, 25))
            noise = np.random.default_rng([seed, reset]).integers(0, np.iinfo(np.int64).max, 1000)
            rows = [run(env, model, reset, start, noise, arm) for arm in ARMS_IQL]
            f.write(json.dumps(dict(tag="alpha01", task=task, policy=policy, seed=seed, reset=reset,
                                    start=start, rows=rows), separators=(",", ":"), allow_nan=False) + "\n")
    env.close()
    path.with_suffix(".meta.json").write_text(json.dumps(dict(name=name, index=a.index, tag="alpha01",
        seed_base=SEED_BASE, half=HALF, sha256=hashes, code=digest(Path(__file__)), smoke=a.smoke), indent=2))
    tmp.rename(path)


if __name__ == "__main__":
    main()
