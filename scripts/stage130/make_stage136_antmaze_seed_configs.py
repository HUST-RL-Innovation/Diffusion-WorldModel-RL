"""Generate Stage 13.6 Phase 3B AntMaze IQL configs for unseen seeds 135-146."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

TASKS = ("umaze", "medium_diverse")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="/home/hlx/workspace/Diffusion-WorldModel-RL", type=Path)
    p.add_argument("--seed-start", type=int, default=135)
    p.add_argument("--n-seeds", type=int, default=12)
    a = p.parse_args()
    out = a.root / "runs/stage136_antmaze/configs"; out.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        for seed in range(a.seed_start, a.seed_start + a.n_seeds):
            cfg = {
                "seed": seed,
                "data": {
                    "train": str(a.root / f"data/stage135/antmaze_{task}/train.npz"),
                    "val": str(a.root / f"data/stage135/antmaze_{task}/val.npz"),
                },
                "action_low": [-1.0] * 8,
                "action_high": [1.0] * 8,
                "training": {
                    "steps": 1000000, "batch_size": 256, "hidden": 256,
                    "gamma": 0.99, "tau": 0.9, "beta": 10.0, "lr": 0.0003,
                },
                "output": str(a.root / f"checkpoints/stage136_antmaze/iql/iql_antmaze_{task}_s{seed}.pt"),
                "output_dir": str(a.root / f"runs/stage136_antmaze/iql_train/iql_antmaze_{task}_s{seed}"),
            }
            (out / f"iql_antmaze_{task}_s{seed}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("wrote", len(list(out.glob("iql_antmaze_*_s*.yaml"))), "configs to", out)


if __name__ == "__main__":
    main()
