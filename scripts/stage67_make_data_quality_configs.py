"""Build Stage6.7 policy data-quantity configs (anchor-only diffusion)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.stage63_a import build_config as build_anchor_config

QUALITIES = ("quality_050", "quality_025")
SEEDS = (43, 44, 45)


def build(quality: str, seed: int) -> dict:
    cfg = build_anchor_config("anchor_only", seed)
    cfg["data"] = {
        "train": f"data/stage64/pendulum/{quality}/train.npz",
        "val": f"data/stage64/pendulum/{quality}/val.npz",
        "test": f"data/stage64/pendulum/{quality}/test.npz",
    }
    cfg["diffusion"]["checkpoint"] = f"checkpoints/stage67/data_quality/{quality}/s{seed}/diffusion_rl.pt"
    cfg["output_dir"] = f"runs/stage67/data_quality/{quality}/s{seed}"
    cfg["evaluation"]["seed"] = 100000
    cfg["evaluation"]["episodes"] = 100
    cfg["stage67"] = {
        "experiment": "policy_data_quantity",
        "quality": quality,
        "training_seed": seed,
        "variant": "anchor_only",
        "note": "same recipe as Stage6.3 anchor_only; only train episodes differ",
    }
    return cfg


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    for quality in QUALITIES:
        for seed in SEEDS:
            path = ROOT / "configs" / f"stage67_policy_{quality}_s{seed}.yaml"
            cfg = build(quality, seed)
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
