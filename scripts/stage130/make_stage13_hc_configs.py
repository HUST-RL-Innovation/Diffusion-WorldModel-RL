"""Create HalfCheetah medium configs from the Walker base configs (same obs=17/action=6 dims)."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

SEEDS = list(range(84, 90))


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
    p.add_argument("--out", default="/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130_hc/configs", type=Path)
    args = p.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for role, name in (("iql", f"iql_walker_s{seed}.yaml"),
                           ("world_done", f"world_done_walker_s{seed}.yaml"),
                           ("diff", f"diff_walker_s{seed}.yaml")):
            cfg = yaml.safe_load((args.base / name).read_text())
            cfg = repl(cfg, "data/stage104/walker2d", "data/stage130/halfcheetah_medium")
            cfg = repl(cfg, "/checkpoints/stage130/", "/checkpoints/stage130_hc/")
            cfg = repl(cfg, "/runs/stage130/", "/runs/stage130_hc/")
            # replace task name in paths and diffusion env id; do not touch data dir names
            cfg = repl(cfg, "walker", "halfcheetah")
            if isinstance(cfg.get("env"), dict):
                cfg["env"]["id"] = "HalfCheetah-v5"
            if isinstance(cfg.get("training"), dict) and "checkpoint_dir" in cfg["training"]:
                d = cfg["training"]["checkpoint_dir"]
                if d.endswith("/stage130"):
                    cfg["training"]["checkpoint_dir"] = d + "_hc"
            out = args.out / name.replace("walker", "halfcheetah")
            out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("wrote", len(list(args.out.glob("*.yaml"))), "configs to", args.out)


if __name__ == "__main__":
    main()
