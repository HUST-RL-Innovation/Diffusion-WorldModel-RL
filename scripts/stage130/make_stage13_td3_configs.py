"""Generate Stage 13.0 TD3+BC dev configs (Hopper/Walker medium, seeds 84-89, 200k steps)."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

SEEDS = list(range(84, 90))
TASKS = {"walker": ("data/stage104/walker2d", 6), "hopper": ("runs/stage115_local_rank_20261212/hopper", 3)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/configs", type=Path)
    p.add_argument("--out-dir", default="/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130_td3/configs", type=Path)
    p.add_argument("--steps", type=int, default=200000)
    args = p.parse_args(); args.out_dir.mkdir(parents=True, exist_ok=True)
    root = "/home/hlx/workspace/Diffusion-WorldModel-RL"
    for task, (data, dim) in TASKS.items():
        for seed in SEEDS:
            cfg = {
                "seed": seed,
                "data": {"train": f"{data}/train.npz", "val": f"{data}/val.npz"},
                "action_low": [-1.0] * dim, "action_high": [1.0] * dim,
                "training": {"steps": args.steps, "batch_size": 256, "hidden": 256,
                             "gamma": 0.99, "tau": 0.005, "lr": 0.0003,
                             "policy_noise": 0.2, "noise_clip": 0.5, "bc_coef": 1.0},
                "output": f"{root}/checkpoints/stage130_td3/td3bc_{task}_s{seed}.pt",
                "output_dir": f"{root}/runs/stage130_td3/td3bc_{task}_s{seed}",
            }
            (args.out_dir / f"td3bc_{task}_s{seed}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("wrote", len(list(args.out_dir.glob("*.yaml"))), "configs")


if __name__ == "__main__":
    main()
