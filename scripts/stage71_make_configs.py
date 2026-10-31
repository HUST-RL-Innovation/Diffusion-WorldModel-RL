"""Generate Stage7.1 corrected-experiment configs.

Corrections:
  * Dreamer critic is trained (value graph retained in REINFORCE mode).
  * Dreamer-with-BC-prior vs Dreamer-without-prior control.
  * Latent BC uses validation for checkpoint selection, test only once.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEDS = (43, 44, 45)


def dreamer(seed: int, with_bc: bool) -> dict:
    cfg = {
        "seed": seed,
        "data": {
            "train": "data/stage64/pendulum/quality_100/train.npz",
            "val": "data/stage64/pendulum/quality_100/val.npz",
        },
        "world": {
            "checkpoint": f"checkpoints/stage65_v2/rssm_quality_100_s{seed}.pt",
            "steps": 0,
            "seq_len": 16,
            "batch_size": 32,
            "lr": 0.0001,
            "beta": 0.05,
            "free_bits": 0.02,
        },
        "actor": {
            "steps": 1500,
            "horizon": 15,
            "hidden": 256,
            "lr": 0.0003,
            "gamma": 0.99,
            "lambda": 0.95,
            "mode": "reinforce",
            "bc_coef": 5.0 if with_bc else 0.0,
            "action_low": [-2.0],
            "action_high": [2.0],
        },
        "output": f"checkpoints/stage71/dreamer_{'bc' if with_bc else 'nobc'}_s{seed}.pt",
        "output_dir": f"runs/stage71/dreamer_{'bc' if with_bc else 'nobc'}/s{seed}",
    }
    if with_bc:
        cfg["actor"]["init_checkpoint"] = f"checkpoints/stage67/latent_bc_s{seed}.pt"
    return cfg


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    for seed in SEEDS:
        for name, with_bc in (("dreamer_bc", True), ("dreamer_nobc", False)):
            path = ROOT / "configs" / f"stage71_{name}_s{seed}.yaml"
            cfg = dreamer(seed, with_bc)
            if path.exists():
                if yaml.safe_load(path.read_text(encoding="utf-8")) != cfg:
                    raise FileExistsError(f"config differs: {path}")
            elif args.check:
                raise FileNotFoundError(path)
            else:
                path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
                print(f"[created] {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
