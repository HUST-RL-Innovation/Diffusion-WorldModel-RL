"""Generate 3 seeds of LunarLander ensemble world-model configs."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEDS = (43, 44, 45)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    for seed in SEEDS:
        cfg = {
            "seed": seed, "env": {"id": "LunarLanderContinuous-v3", "horizon": 1000},
            "data": {"train": "data/stage74/lunarlander/sac_s43/train.npz",
                     "val": "data/stage74/lunarlander/sac_s43/val.npz"},
            "world_model": {"checkpoint": f"checkpoints/stage75/lunar_world_s{seed}.pt",
                            "members": 5, "hidden_dim": 256, "pendulum_projection": False,
                            "steps": 6000, "batch_size": 256, "eval_every": 250, "lr": 0.0003,
                            "obs_mse_scale": 1.0, "reward_mse_scale": 1.0,
                            "max_val_next_obs_mse": 0.1, "max_val_reward_mse": 10.0},
            "output_dir": f"runs/stage75/lunar_world/s{seed}",
        }
        path = ROOT / "configs" / f"stage75_lunar_world_s{seed}.yaml"
        if path.exists():
            if yaml.safe_load(path.read_text(encoding="utf-8")) != cfg:
                raise FileExistsError(path)
        elif args.check:
            raise FileNotFoundError(path)
        else:
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            print(f"[created] {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
