"""Generate TD3+BC diffusion-prior configs."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEDS = (43, 44, 45)
WEIGHTS = (0.0, 0.05, 0.1, 0.25)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    for seed in SEEDS:
        for w in WEIGHTS:
            cfg = {
                "seed": seed,
                "data": {"train": "data/stage64/pendulum/quality_100/train.npz",
                         "val": "data/stage64/pendulum/quality_100/val.npz"},
                "action_low": [-2.0], "action_high": [2.0],
                "prior": f"data/stage101/diffusion_prior_s{seed}.npz",
                "training": {"steps": 8000, "batch_size": 256, "hidden": 256, "gamma": 0.99,
                             "tau": 0.005, "lr": 0.0003, "policy_noise": 0.2,
                             "noise_clip": 0.5, "bc_coef": 1.0, "prior_coef": w},
                "output": f"checkpoints/stage101/td3bc_prior_w{w:g}_s{seed}.pt",
                "output_dir": f"runs/stage101/td3bc_prior/w{w:g}/s{seed}",
            }
            path = ROOT / "configs" / f"stage101_td3bc_prior_w{w:g}_s{seed}.yaml"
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
