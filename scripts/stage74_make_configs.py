"""Generate Stage7.4 LunarLander BC / diffusion / TD3+BC configs."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEDS = (43, 44, 45)
DATA = "data/stage74/lunarlander/sac_s43"


def mlp(seed: int) -> dict:
    return {"seed": seed, "env": {"id": "LunarLanderContinuous-v3", "horizon": 1000},
            "data": {"dataset_dir": DATA}, "model": {"hidden_dim": 256},
            "training": {"steps": 6000, "batch_size": 256, "learning_rate": 0.0003,
                         "log_every": 100, "eval_every": 250, "eval_batch_size": 1024,
                         "checkpoint_dir": "checkpoints/stage74", "checkpoint_name": f"mlp_lunar_s{seed}.pt"}}


def diffusion(seed: int) -> dict:
    return {"seed": seed, "env": {"id": "LunarLanderContinuous-v3", "horizon": 1000},
            "data": {"dataset_dir": DATA}, "policy": {"condition_type": "obs", "num_diffusion_steps": 16},
            "denoiser": {"hidden_dim": 256, "time_dim": 64},
            "training": {"steps": 10000, "batch_size": 256, "learning_rate": 0.0003,
                         "log_every": 100, "eval_every": 250, "eval_batch_size": 1024,
                         "checkpoint_dir": "checkpoints/stage74", "checkpoint_name": f"diffusion_lunar_s{seed}.pt"},
            "world_model": {"checkpoint": "checkpoints/world_model_pendulum.pt"}}


def td3bc(seed: int) -> dict:
    return {"seed": seed, "data": {"train": f"{DATA}/train.npz", "val": f"{DATA}/val.npz"},
            "action_low": [-1.0, -1.0], "action_high": [1.0, 1.0],
            "training": {"steps": 8000, "batch_size": 256, "hidden": 256, "gamma": 0.99,
                         "tau": 0.005, "lr": 0.0003, "policy_noise": 0.2, "noise_clip": 0.5, "bc_coef": 1.0},
            "output": f"checkpoints/stage74/td3bc_lunar_s{seed}.pt", "output_dir": f"runs/stage74/td3bc/s{seed}"}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    for seed in SEEDS:
        for kind, cfg in (("mlp_bc", mlp(seed)), ("diffusion", diffusion(seed)), ("td3bc", td3bc(seed))):
            path = ROOT / "configs" / f"stage74_lunar_{kind}_s{seed}.yaml"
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
