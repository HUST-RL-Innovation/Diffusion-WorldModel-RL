"""Run Stage 13.0 convergence training roles for one task/seed or array index."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

TASKS = ["walker", "hopper", "halfcheetah"]
SEEDS = list(range(84, 96))


def job_for(index: int):
    assert 0 <= index < 24, index
    return TASKS[index // 12], SEEDS[index % 12]


def run(cmd, cwd):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run([str(x) for x in cmd], cwd=str(cwd), check=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", required=True, choices=("iql", "fqe", "world_done", "world_nodone", "diff"))
    p.add_argument("--task", choices=TASKS)
    p.add_argument("--seed", type=int)
    p.add_argument("--index", type=int, help="array index 0-23: tasks x seeds")
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--config-dir", required=True, type=Path)
    p.add_argument("--output-root", required=True, type=Path)
    p.add_argument("--profile", choices=("full", "smoke"), default="full")
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--wait-actor", action="store_true", help="FQE: wait until the IQL actor exists")
    p.add_argument("--tag", default="", help="output-root suffix, e.g. _12k or _single_q")
    p.add_argument("--single-q", action="store_true", help="FQE: train one critic (ablation)")
    args = p.parse_args(argv)
    if args.index is not None:
        task, seed = job_for(args.index)
    else:
        task, seed = args.task, args.seed
    repo = args.repo.resolve(); cfg_dir = args.config_dir; root = args.output_root
    ckpt = root / ("checkpoints/stage130_smoke" if args.profile == "smoke" else f"checkpoints/stage130{args.tag}")
    py = sys.executable
    if args.role == "iql":
        run([py, "-B", "scripts/stage76_train_iql.py",
             "--config", cfg_dir / f"iql_{task}_s{seed}.yaml", "--device", args.device], repo)
    elif args.role == "fqe":
        steps = 100 if args.profile == "smoke" else 100000
        actor = ckpt / f"iql_{task}_s{seed}.pt"
        out = ckpt / f"fqe_{task}_s{seed}.pt"
        data_dir = "data/stage104/walker2d" if task == "walker" else "runs/stage115_local_rank_20261212/hopper"
        if out.exists():
            print(f"exists, skip {out}"); return
        if args.wait_actor:
            while not actor.exists():
                print(f"waiting for actor {actor}", flush=True)
                time.sleep(30)
        run([py, "-B", "scripts/stage130/train_fqe_twin.py",
             "--repo", repo, "--seed", seed, "--fit-seed", seed,
             "--actor-path", actor, "--data-dir", data_dir,
             "--policy", "iql", "--steps", steps, "--device", args.device,
             "--threads", args.threads, "--log-every", 100 if args.profile == "smoke" else 5000,
             "--out", out] + (["--single-q"] if args.single_q else []), repo)
    elif args.role in ("world_done", "world_nodone"):
        cfg = cfg_dir / f"{args.role}_{task}_s{seed}.yaml"
        run([py, "-B", "scripts/stage5_train_model.py", "--config", cfg, "--device", args.device], repo)
    elif args.role == "diff":
        cfg = cfg_dir / f"diff_{task}_s{seed}.yaml"
        steps = 100 if args.profile == "smoke" else 50000
        run([py, "-B", "scripts/train_policy.py", "--config", cfg, "--device", args.device,
             "--steps", steps, "--run-name", f"stage130_diff_{task}_s{seed}"], repo)


if __name__ == "__main__":
    main()
