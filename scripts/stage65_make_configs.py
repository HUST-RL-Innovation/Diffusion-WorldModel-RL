"""Generate Stage6.5 RSSM configs for 3 data qualities x 3 training seeds."""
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
    return ROOT / "configs" / f"stage65_rssm_{quality}_s{seed}.yaml"


def build(quality: str, seed: int) -> dict:
    base = f"data/stage64/pendulum/{quality}"
    return {
        "seed": seed,
        "quality": quality,
        "data": {
            "train": f"{base}/train.npz",
            "val": f"{base}/val.npz",
            "test": f"{base}/test.npz",
        },
        "world_model": {
            "checkpoint": f"checkpoints/stage65/rssm_{quality}_s{seed}.pt",
            "deter_dim": 128,
            "latent_dim": 16,
            "hidden_dim": 128,
            "seq_len": 16,
            "batch_size": 32,
            "steps": 3000,
            "lr": 0.001,
            "eval_every": 250,
            "val_windows": 64,
            "beta": 0.1,
            "free_bits": 0.05,
            "kl_warmup": 500,
            "clip_grad": 10.0,
        },
        "output_dir": f"runs/stage65/{quality}/s{seed}",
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
