"""Generate TD3+BC configs for 3 seeds."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEDS = (43, 44, 45)


def build(seed: int) -> dict:
    return {
        "seed": seed,
        "data": {"train": "data/stage64/pendulum/quality_100/train.npz",
                 "val": "data/stage64/pendulum/quality_100/val.npz"},
        "action_low": [-2.0], "action_high": [2.0],
        "training": {
            "steps": 8000, "batch_size": 256, "hidden": 256,
            "gamma": 0.99, "tau": 0.005, "lr": 0.0003,
            "policy_noise": 0.2, "noise_clip": 0.5, "bc_coef": 1.0,
        },
        "output": f"checkpoints/stage73/td3bc_s{seed}.pt",
        "output_dir": f"runs/stage73/td3bc/s{seed}",
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    for seed in SEEDS:
        path = ROOT / "configs" / f"stage73_td3bc_s{seed}.yaml"
        cfg = build(seed)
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
