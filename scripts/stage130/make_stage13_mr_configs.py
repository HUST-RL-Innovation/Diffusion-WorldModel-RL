"""Create Stage 13.0 medium-replay configs by reusing dev configs with data/root substitutions."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

SEEDS = list(range(84, 90))
TASKS = {
    "walker": ("data/stage104/walker2d", "data/stage130/walker_medium_replay"),
    "hopper": ("runs/stage115_local_rank_20261212/hopper", "data/stage130/hopper_medium_replay"),
}


def repl(x, old, new):
    if isinstance(x, str):
        return x.replace(old, new)
    if isinstance(x, list):
        return [repl(v, old, new) for v in x]
    if isinstance(x, dict):
        return {k: repl(v, old, new) for k, v in x.items()}
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/configs", type=Path)
    p.add_argument("--out", default="/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130_mr/configs", type=Path)
    args = p.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    for task, (old_data, new_data) in TASKS.items():
        for seed in SEEDS:
            for role, name in (("iql", f"iql_{task}_s{seed}.yaml"),
                               ("world_done", f"world_done_{task}_s{seed}.yaml"),
                               ("diff", f"diff_{task}_s{seed}.yaml")):
                cfg = yaml.safe_load((args.base / name).read_text())
                cfg = repl(cfg, old_data, new_data)
                cfg = repl(cfg, "/checkpoints/stage130/", "/checkpoints/stage130_mr/")
                cfg = repl(cfg, "/runs/stage130/", "/runs/stage130_mr/")
                if "seed" in cfg:
                    cfg["seed"] = seed
                (args.out / name).write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("wrote", len(list(args.out.glob("*.yaml"))), "configs to", args.out)


if __name__ == "__main__":
    main()
