"""Generate IQL configs for the Walker2d Minari dataset."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    for seed in (43, 44, 45):
        cfg = {
            "seed": seed,
            "data": {"train": "data/stage104/walker2d/train.npz",
                     "val": "data/stage104/walker2d/val.npz"},
            "action_low": [-1.0] * 6, "action_high": [1.0] * 6,
            "training": {"steps": 12000, "batch_size": 256, "hidden": 256,
                         "gamma": 0.99, "tau": 0.7, "beta": 0.5, "lr": 0.0003},
            "output": f"checkpoints/stage107/iql_walker_s{seed}.pt",
            "output_dir": f"runs/stage107/iql_walker/s{seed}",
        }
        path = ROOT / "configs" / f"stage107_iql_walker_s{seed}.yaml"
        if path.exists():
            if yaml.safe_load(path.read_text(encoding="utf-8")) != cfg:
                raise FileExistsError(path)
        else:
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            print(f"[created] {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
