"""Generate Stage8.0 joint RSSM+diffusion configs."""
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
            "seed": seed,
            "data": {"train": "data/stage64/pendulum/quality_100/train.npz",
                     "val": "data/stage64/pendulum/quality_100/val.npz"},
            "world": f"checkpoints/stage65_v2/rssm_quality_100_s{seed}.pt",
            "initial_policy": f"checkpoints/stage72/latent_diffusion_norm_s{seed}.pt",
            "training": {"steps": 1000, "batch_size": 8, "seq_len": 16,
                         "world_lr": 0.00005, "policy_lr": 0.0001,
                         "beta": 0.05, "free_bits": 0.02, "diffusion_weight": 0.5},
            "output_dir": f"runs/stage80/joint/s{seed}",
            "world_out": f"checkpoints/stage80/joint_world_s{seed}.pt",
            "policy_out": f"checkpoints/stage80/joint_policy_s{seed}.pt",
        }
        path = ROOT / "configs" / f"stage80_joint_s{seed}.yaml"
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
