"""Generate Stage 13.5 AntMaze IQL 1-shot gate configs (true trajectory split)."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/home/hlx/workspace/Diffusion-WorldModel-RL", type=Path)
    a = p.parse_args()
    out = a.root / "runs/stage135_antmaze/configs"; out.mkdir(parents=True, exist_ok=True)
    for task in ("umaze", "medium_diverse"):
        cfg = {
            "seed": 134,
            "data": {
                "train": str(a.root / f"data/stage135/antmaze_{task}/train.npz"),
                "val": str(a.root / f"data/stage135/antmaze_{task}/val.npz"),
            },
            "action_low": [-1.0] * 8,
            "action_high": [1.0] * 8,
            "training": {
                "steps": 1000000, "batch_size": 256, "hidden": 256,
                "gamma": 0.99, "tau": 0.9, "beta": 10.0, "lr": 0.0003,
            },
            "output": str(a.root / f"checkpoints/stage135_antmaze/iql_antmaze_{task}_s134.pt"),
            "output_dir": str(a.root / f"runs/stage135_antmaze/iql_antmaze_{task}_s134"),
        }
        (out / f"iql_antmaze_{task}_s134.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("wrote", len(list(out.glob("*.yaml"))))


if __name__ == "__main__":
    main()
