"""Generate the tuned Stage6.5 RSSM configs (v2).

v2 increases latent/deter capacity, sequence length and training steps after
the v1 pilot showed that a 16-d latent/3000-step model underfit the omega
dimension.  All qualities use the same recipe.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

QUALITIES = ("quality_100", "quality_050", "quality_025")
SEEDS = (43, 44, 45)


def config_path(quality: str, seed: int) -> Path:
    return ROOT / "configs" / f"stage65_rssm_v2_{quality}_s{seed}.yaml"


def build(quality: str, seed: int) -> dict:
    base = f"data/stage64/pendulum/{quality}"
    return {
        "seed": seed,
        "quality": quality,
        "profile": "v2",
        "data": {
            "train": f"{base}/train.npz",
            "val": f"{base}/val.npz",
            "test": f"{base}/test.npz",
        },
        "world_model": {
            "checkpoint": f"checkpoints/stage65_v2/rssm_{quality}_s{seed}.pt",
            "deter_dim": 160,
            "latent_dim": 32,
            "hidden_dim": 256,
            "seq_len": 32,
            "batch_size": 64,
            "steps": 6000,
            "lr": 0.0008,
            "eval_every": 500,
            "val_windows": 64,
            "beta": 0.05,
            "free_bits": 0.02,
            "kl_warmup": 500,
            "clip_grad": 10.0,
        },
        "output_dir": f"runs/stage65_v2/{quality}/s{seed}",
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    for quality in QUALITIES:
        for seed in SEEDS:
            path = config_path(quality, seed)
            cfg = build(quality, seed)
            text = yaml.safe_dump(cfg, sort_keys=False)
            if path.exists():
                if yaml.safe_load(path.read_text(encoding="utf-8")) != cfg:
                    raise FileExistsError(f"config differs: {path}")
                print(f"[verified] {path.relative_to(ROOT)}")
            elif args.check:
                raise FileNotFoundError(path)
            else:
                path.write_text(text, encoding="utf-8")
                print(f"[created] {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
