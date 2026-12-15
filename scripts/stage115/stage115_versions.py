"""Repeat the historical local score comparison with version and target crossed."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys

import gymnasium as gym
import torch

from stage113_train_fqe import load_fqe
from stage115_eval import evaluate_reset

GROUPS = (("v4", 43), ("v4", 44), ("v5", 43), ("v5", 44),
          ("v4", 46), ("v4", 47), ("v4", 48))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True, choices=range(84))
    parser.add_argument("--mode", choices=("smoke", "evaluate"), required=True)
    args = parser.parse_args()
    repo, run = args.repo.resolve(), args.run.resolve()
    sys.path.insert(0, str(repo))
    from scripts.stage105_walker_audit import load_diff, load_iql

    version, seed = GROUPS[args.index // 12]
    base, count = 290000 + 12 * (args.index % 12), 12
    if args.mode == "smoke":
        base, count = 289700 + args.index, 1
    out = run / "raw" / f"version_{args.mode}_{version}_s{seed}_r{base}.jsonl.gz"
    if out.exists():
        raise FileExistsError(out)

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    historical = repo / "runs/stage113_walker_fqe_20261212"
    if seed in (43, 44):
        actor = load_iql(repo / f"checkpoints/stage107/iql_walker_s{seed}.pt")
        proposal = load_diff(repo / f"checkpoints/stage104/diffusion_bc_walker_s{seed}.pt")
        matched = load_fqe(historical / f"fqe_iql_s{seed}.pt")
    else:
        actor = load_iql(run / "models" / f"iql_walker_s{seed}.pt")
        proposal = load_diff(run / "models" / f"diff_walker_s{seed}.pt")
        matched = load_fqe(run / "models" / f"fqe_walker_s{seed}.pt")
    critics = {"matched": matched, "historical45": load_fqe(historical / "fqe_iql_s45.pt")}
    env = gym.make(f"Walker2d-{version}")
    try:
        with gzip.open(out.with_suffix(".partial"), "xt", encoding="utf-8") as f:
            for reset in range(base, base + count):
                row = evaluate_reset(env, actor, proposal, critics, seed, reset)
                row["version"] = version
                print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f)
                print(f"version={version} seed={seed} reset={reset}", flush=True)
        out.with_suffix(".partial").rename(out)
    finally:
        env.close()


if __name__ == "__main__":
    main()
