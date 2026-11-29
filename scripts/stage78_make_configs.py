"""Generate stronger latent-diffusion fusion variants (Stage7.8)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEDS = (43, 44, 45)


def build(seed: int, variant: str) -> dict:
    if variant == "qstrong":
        weights = {"bc_weight": 1.0, "q_weight": 1.0, "imagine_weight": 0.25, "anchor_weight": 0.1}
    elif variant == "qonly":
        weights = {"bc_weight": 1.0, "q_weight": 1.0, "imagine_weight": 0.0, "anchor_weight": 0.0}
    elif variant == "imagine":
        weights = {"bc_weight": 1.0, "q_weight": 0.25, "imagine_weight": 0.5, "anchor_weight": 0.1}
    else:
        raise ValueError(variant)
    return {
        "seed": seed,
        "data": {"train": f"runs/stage65_v2/latents/quality_100/s{seed}_train_state.npz",
                 "val": f"runs/stage65_v2/latents/quality_100/s{seed}_val_state.npz"},
        "policy": {"num_diffusion_steps": 16, "action_low": [-2.0], "action_high": [2.0]},
        "denoiser": {"hidden_dim": 256, "time_dim": 64},
        "initial_checkpoint": f"checkpoints/stage72/latent_diffusion_norm_s{seed}.pt",
        "teacher": "checkpoints/hybrid/offline_stable_offline.pt",
        "world": f"checkpoints/stage5/replicas/{seed}/world_ensemble.pt",
        "training": {"steps": 4000, "batch_size": 128, "lr": 0.0001, "gamma": 0.99, "horizon": 2, **weights},
        "output": f"checkpoints/stage78/latent_diffusion_{variant}_s{seed}.pt",
        "output_dir": f"runs/stage78/train_{variant}/s{seed}",
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    for seed in SEEDS:
        for variant in ("qstrong", "qonly", "imagine"):
            path = ROOT / "configs" / f"stage78_latent_{variant}_s{seed}.yaml"
            cfg = build(seed, variant)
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
