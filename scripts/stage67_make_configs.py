"""Generate Stage6.7 MountainCar expert BC configs."""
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


def mlp_cfg(seed: int) -> dict:
    return {
        "seed": seed,
        "env": {"id": "MountainCarContinuous-v0", "horizon": 999},
        "data": {"dataset_dir": DATA},
        "model": {"hidden_dim": 256},
        "training": {
            "steps": 5000,
            "batch_size": 256,
            "learning_rate": 0.0003,
            "log_every": 100,
            "eval_every": 250,
            "eval_batch_size": 1024,
            "checkpoint_dir": "checkpoints/stage67",
            "checkpoint_name": f"mountaincar_mlp_bc_s{seed}.pt",
        },
    }


def diffusion_cfg(seed: int) -> dict:
    return {
        "seed": seed,
        "env": {"id": "MountainCarContinuous-v0", "horizon": 999},
        "data": {"dataset_dir": DATA},
        "policy": {"condition_type": "obs", "num_diffusion_steps": 16},
        "denoiser": {"hidden_dim": 256, "time_dim": 64},
        "training": {
            "steps": 8000,
            "batch_size": 256,
            "learning_rate": 0.0003,
            "log_every": 100,
            "eval_every": 250,
            "eval_batch_size": 1024,
            "checkpoint_dir": "checkpoints/stage67",
            "checkpoint_name": f"mountaincar_diffusion_s{seed}.pt",
        },
        "world_model": {"checkpoint": "checkpoints/world_model_pendulum.pt"},
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    for seed in SEEDS:
        for kind, cfg in (("mlp_bc", mlp_cfg(seed)), ("diffusion", diffusion_cfg(seed))):
            path = ROOT / "configs" / f"stage67_mountaincar_{kind}_s{seed}.yaml"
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
