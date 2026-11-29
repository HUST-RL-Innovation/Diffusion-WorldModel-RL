"""Generate latent-conditioned diffusion BC configs (Stage7.2)."""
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
        "data": {
            "train": f"runs/stage65_v2/latents/quality_100/s{seed}_train_state.npz",
            "val": f"runs/stage65_v2/latents/quality_100/s{seed}_val_state.npz",
        },
        "policy": {
            "num_diffusion_steps": 16,
            "action_low": [-2.0],
            "action_high": [2.0],
        },
        "denoiser": {"hidden_dim": 256, "time_dim": 64},
        "training": {
            "steps": 8000, "batch_size": 256, "learning_rate": 0.0003,
            "eval_batch_size": 1024,
        },
        "output": f"checkpoints/stage72/latent_diffusion_s{seed}.pt",
        "output_dir": f"runs/stage72/train/s{seed}",
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    for seed in SEEDS:
        path = ROOT / "configs" / f"stage72_latent_diffusion_s{seed}.yaml"
        cfg = build(seed)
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
