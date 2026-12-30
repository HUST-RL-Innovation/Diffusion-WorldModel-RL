"""Stage 13.5 short-window scorer evaluation: plain vs calibrated CQL FQEs.

Dev seeds 84-89, three tasks (Hopper, Walker, HalfCheetah), 16-takeover scorer
window, 64 starts/model, same start/noise seeds.  Tags are read from
`checkpoints/stage135_cql/<tag>`; plain reference is included automatically.
F16_iqlQ is intentionally excluded (its Stage 13.3/13.4 version was invalid;
correct IQL-Q results are in the separate IDQL script).
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from critic_pessimism_holdout import run, digest

ARMS = ["B", "F16_mean", "F16_minQ", "F16_lcb2", "A16_lcb2", "F16_soft"]
SEED_BASE, HALF, NPARTS = 84, 6, 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--cql-tags", required=True,
                   help="comma-separated tags under checkpoints/stage135_cql")
    p.add_argument("--tasks", default="hopper,walker,halfcheetah",
                   help="comma-separated tasks")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    tags = [x for x in a.cql_tags.split(",") if x]
    tasks = [x for x in a.tasks.split(",") if x]
    cells = ["plain"] + tags
    per_task = len(cells) * HALF * NPARTS
    assert 0 <= a.index < len(tasks) * per_task
    task = tasks[a.index // per_task]
    local = a.index % per_task
    g = local // (HALF * NPARTS)
    inner = local % (HALF * NPARTS)
    tag = cells[g]
    seed = SEED_BASE + inner // NPARTS
    part = inner % NPARTS
    name = f"cqlsw_{task}_{tag}_s{seed}_part{part}.jsonl.gz"
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / name
    if path.exists() and not a.smoke:
        print("skip existing", name, flush=True)
        return
    start_time = time.monotonic()
    sys.path.insert(0, str(a.repo / "scripts/stage130"))
    from rats_eval import setup, Store, ENVS
    setup(a.repo); torch.set_num_threads(1)
    md_name = "stage130" if task in ("hopper", "walker") else "stage130_hc"
    if tag == "plain":
        qd_name = "stage130_ens_hc" if task == "halfcheetah" else "stage130_ens_200k"
    else:
        qd_name = f"stage135_cql/{tag}"
    md, qd = a.root / "checkpoints" / md_name, a.root / "checkpoints" / qd_name
    paths = [md / f"{t}_{task}_s{seed}.pt" for t in ("iql", "diff", "world_done")] + [qd / f"fqe_{task}_s{seed}.pt"]
    hashes = {x.name: digest(x) for x in paths}
    model = Store(a.repo, md, qd, task, "iql").get(seed)
    env = gym.make(ENVS[task])
    begin = 650000 + 32 * part
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp, "xt") as f:
        for reset in range(begin, begin + (1 if a.smoke else 32)):
            start = int(np.random.default_rng([114, reset]).integers(5, 25))
            noise = np.random.default_rng([seed, reset]).integers(0, np.iinfo(np.int64).max, 1000)
            rows = [run(env, model, reset, start, noise, arm) for arm in ARMS]
            f.write(json.dumps(dict(tag=tag, task=task, policy="iql", seed=seed, reset=reset,
                                    start=start, rows=rows), separators=(",", ":"), allow_nan=False) + "\n")
            if a.smoke:
                print(name, reset, round(time.monotonic() - start_time, 1), flush=True)
    env.close()
    meta = dict(name=name, index=a.index, task=task, tag=tag, seed_base=SEED_BASE,
                half=HALF, sha256=hashes, code=digest(Path(__file__)), smoke=a.smoke,
                seconds=time.monotonic() - start_time, arms=ARMS)
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    tmp.rename(path)


if __name__ == "__main__":
    main()
