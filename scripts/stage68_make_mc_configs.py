"""Generate Stage6.8 MountainCar offline-SAC and ensemble configs."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEDS = (43, 44, 45)
DATA = "data/stage67/mountaincar_expert"


def sac_cfg(seed: int) -> dict:
    return {
        "seed": seed,
        "env": {"id": "MountainCarContinuous-v0", "horizon": 999},
        "data": {"offline_train": f"{DATA}/train.npz", "offline_val": f"{DATA}/val.npz"},
        "model": {"hidden_dim": 256},
        "training": {
            "batch_size": 256, "gamma": 0.99, "tau": 0.005,
            "actor_lr": 0.0003, "critic_lr": 0.0003, "alpha_lr": 0.0003,
            "init_alpha": 0.2, "autotune_alpha": True, "target_entropy": None,
        },
        "offline": {
            "actor_bc_warmup_updates": 1000, "gradient_updates": 6000,
            "bc_weight": 5.0, "normalized_actor_q": True, "actor_q_weight": 1.0,
            "validate_every": 500, "stop_mse_ratio": 2.0, "stop_patience": 3,
            "conservative_weight": 0.1, "conservative_samples": 4, "log_every": 500,
        },
        "online": {
            "environment_steps": 1000, "replay_capacity": 50000,
            "random_steps_scratch": 100, "updates_per_step": 1,
            "offline_fraction_start": 0.75, "offline_fraction_end": 0.2,
            "bc_weight_start": 3.0, "bc_weight_end": 0.1,
            "conservative_weight_start": 0.1, "conservative_weight_end": 0.0,
            "log_every": 500, "eval_every": 1000,
        },
        "evaluation": {"episodes": 10, "seed": 130000},
        "outputs": {"directory": "runs/stage68/mc_sac", "checkpoint_directory": "checkpoints/stage68"},
    }


def world_cfg(seed: int) -> dict:
    return {
        "seed": seed,
        "env": {"id": "MountainCarContinuous-v0", "horizon": 999},
        "data": {"train": f"{DATA}/train.npz", "val": f"{DATA}/val.npz"},
        "world_model": {
            "checkpoint": f"checkpoints/stage68/mc_world_s{seed}.pt",
            "members": 5, "hidden_dim": 256, "pendulum_projection": False,
            "steps": 6000, "batch_size": 256, "eval_every": 250, "lr": 0.0003,
            "obs_mse_scale": 1.0, "reward_mse_scale": 1.0,
            "max_val_next_obs_mse": 0.1, "max_val_reward_mse": 1.0,
        },
        "output_dir": f"runs/stage68/mc_world/s{seed}",
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    for seed in SEEDS:
        for kind, cfg in (("mc_sac", sac_cfg(seed)), ("mc_world", world_cfg(seed))):
            path = ROOT / "configs" / f"stage68_{kind}_s{seed}.yaml"
            text = yaml.safe_dump(cfg, sort_keys=False)
            if path.exists():
                if yaml.safe_load(path.read_text(encoding="utf-8")) != cfg:
                    raise FileExistsError(f"config differs: {path}")
            elif args.check:
                raise FileNotFoundError(path)
            else:
                path.write_text(text, encoding="utf-8")
                print(f"[created] {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
