"""P0: train independent FQE evaluators for one fixed IQL actor."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--repo", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--models-dir", required=True)
    p.add_argument("--task", default="hopper")
    p.add_argument("--actor-seed", type=int, default=52)
    p.add_argument("--fit-seed-base", type=int, default=13000)
    p.add_argument("--steps", type=int, default=30000)
    args = p.parse_args(argv)
    assert 0 <= args.index < 5
    repo, run_dir, models = Path(args.repo), Path(args.run_dir), Path(args.models_dir)
    fit_seed = args.fit_seed_base + args.index
    label = f"{args.task}_s{args.actor_seed}_f{fit_seed}"
    data = ("runs/stage115_local_rank_20261212/hopper" if args.task == "hopper"
            else "data/stage104/walker2d")
    actor = models / f"iql_{args.task}_s{args.actor_seed}.pt"
    out = run_dir / "models" / f"fqe_p0_{label}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    cmd = [sys.executable, "-u", "runs/stage115_local_rank_20261212/code/stage113_train_fqe.py",
           "--repo", str(repo), "--seed", str(args.actor_seed),
           "--actor-path", str(actor.relative_to(repo)), "--dataset-dir", data,
           "--policy", "iql", "--fit-seed", str(fit_seed),
           "--steps", str(args.steps), "--threads", "1", "--out", str(out)]
    print(json.dumps({"index": args.index, "fit_seed": fit_seed, "actor": str(actor),
                      "out": str(out), "cmd": cmd}), flush=True)
    subprocess.run(cmd, cwd=repo, check=True)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
