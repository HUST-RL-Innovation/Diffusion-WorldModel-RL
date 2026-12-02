"""Generate Walker2d configs for seeds 43/44/45."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def write(path, cfg):
    path = ROOT / path
    if path.exists():
        if yaml.safe_load(path.read_text(encoding="utf-8")) != cfg:
            raise FileExistsError(path)
    else:
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print(f"[created] {path.relative_to(ROOT)}")


def main() -> None:
    for seed in (43, 44, 45):
        write(f"configs/stage104_td3bc_walker_s{seed}.yaml", {
            "seed": seed,
            "data": {"train": "data/stage104/walker2d/train.npz", "val": "data/stage104/walker2d/val.npz"},
            "action_low": [-1.0] * 6, "action_high": [1.0] * 6,
            "training": {"steps": 10000, "batch_size": 256, "hidden": 256, "gamma": 0.99,
                         "tau": 0.005, "lr": 0.0003, "policy_noise": 0.2, "noise_clip": 0.5,
                         "bc_coef": 1.0},
            "output": f"checkpoints/stage104/td3bc_walker_s{seed}.pt",
            "output_dir": f"runs/stage104/td3bc/s{seed}",
        })
        write(f"configs/stage104_diffusion_bc_walker_s{seed}.yaml", {
            "seed": seed,
            "env": {"id": "Walker2d-v4", "horizon": 1000},
            "data": {"dataset_dir": "data/stage104/walker2d"},
            "policy": {"condition_type": "obs", "num_diffusion_steps": 16},
            "denoiser": {"hidden_dim": 256, "time_dim": 64},
            "training": {"steps": 10000, "batch_size": 256, "learning_rate": 0.0003,
                         "log_every": 200, "eval_every": 500, "eval_batch_size": 2048,
                         "checkpoint_dir": "checkpoints/stage104",
                         "checkpoint_name": f"diffusion_bc_walker_s{seed}.pt"},
            "world_model": {"checkpoint": ""},
        })
        write(f"configs/stage104_world_walker_s{seed}.yaml", {
            "seed": seed,
            "torch_threads": 1,
            "data": {"train": "data/stage104/walker2d/train.npz", "val": "data/stage104/walker2d/val.npz"},
            "world_model": {"checkpoint": f"checkpoints/stage104/world_walker_s{seed}.pt",
                            "members": 5, "hidden_dim": 256, "pendulum_projection": False,
                            "steps": 6000, "batch_size": 256, "eval_every": 250,
                            "lr": 0.0003, "obs_mse_scale": 1.0, "reward_mse_scale": 1.0},
            "output_dir": f"runs/stage104/world/s{seed}",
        })


if __name__ == "__main__":
    main()
