"""Generate IQL configs for LunarLanderContinous-v3."""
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
        cfg = {"seed": seed, "data": {"train": "data/stage74/lunarlander/sac_s43/train.npz",
                                      "val": "data/stage74/lunarlander/sac_s43/val.npz"},
               "action_low": [-1.0, -1.0], "action_high": [1.0, 1.0],
               "training": {"steps": 12000, "batch_size": 256, "hidden": 256, "gamma": 0.99,
                            "tau": 0.7, "beta": 0.5, "lr": 0.0003},
               "output": f"checkpoints/stage76/iql_lunar_s{seed}.pt",
               "output_dir": f"runs/stage76/iql_lunar/s{seed}"}
        path = ROOT / "configs" / f"stage76_iql_lunar_s{seed}.yaml"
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
