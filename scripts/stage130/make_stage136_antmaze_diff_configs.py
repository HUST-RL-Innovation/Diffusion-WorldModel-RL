"""Generate Stage 13.6 Phase 3B AntMaze DDPM configs for seeds 135-146."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

TASKS = {"umaze": 700, "medium_diverse": 1000}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="/home/hlx/workspace/Diffusion-WorldModel-RL", type=Path)
    p.add_argument("--seed-start", type=int, default=135)
    p.add_argument("--n-seeds", type=int, default=12)
    a = p.parse_args()
    out = a.root / "runs/stage136_antmaze/configs"; out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = a.root / "checkpoints/stage136_antmaze/diff"
    for task, horizon in TASKS.items():
        for seed in range(a.seed_start, a.seed_start + a.n_seeds):
            cfg = {
                "seed": seed,
                "env": {"id": f"antmaze_{task}", "horizon": horizon},
                "data": {"dataset_dir": str(a.root / f"data/stage135/antmaze_{task}")},
                "policy": {"condition_type": "obs", "num_diffusion_steps": 16},
                "denoiser": {"hidden_dim": 256, "time_dim": 64},
                "training": {
                    "steps": 50000, "batch_size": 256, "learning_rate": 0.0003,
                    "log_every": 1000, "eval_every": 2000, "eval_batch_size": 2048,
                    "checkpoint_dir": str(ckpt_dir),
                    "checkpoint_name": f"diff_antmaze_{task}_s{seed}.pt",
                },
                "world_model": {"checkpoint": ""},
            }
            (out / f"diff_antmaze_{task}_s{seed}.yaml").write_text(
                yaml.safe_dump(cfg, sort_keys=False))
    print("wrote", len(list(out.glob("diff_antmaze_*_s*.yaml"))), "diff configs to", out)


if __name__ == "__main__":
    main()
