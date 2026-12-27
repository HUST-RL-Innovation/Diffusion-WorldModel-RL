"""Generate Hopper MR 2x2 configs: old/fixed split x beta 0.5/3.0 (seed 84)."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path("/home/hlx/workspace/Diffusion-WorldModel-RL")
BASE = ROOT / "runs/stage130_mr/configs/iql_hopper_s84.yaml"
OUT = ROOT / "runs/stage131_mr2x2/configs"
CONDS = {
    "old_beta3": ("data/stage130/hopper_medium_replay", 3.0),
    "fixed_beta05": ("data/stage131/hopper_mr_fixed", 0.5),
    "fixed_beta3": ("data/stage131/hopper_mr_fixed", 3.0),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (data, beta) in CONDS.items():
        cfg = yaml.safe_load(BASE.read_text())
        cfg["data"] = {"train": f"{data}/train.npz", "val": f"{data}/val.npz"}
        cfg["training"]["beta"] = beta
        cfg["training"]["steps"] = 200000
        cfg["output"] = str(ROOT / f"checkpoints/stage131_mr2x2/iql_hopper_s84_{name}.pt")
        cfg["output_dir"] = str(ROOT / f"runs/stage131_mr2x2/{name}")
        (OUT / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(name, data, beta)


if __name__ == "__main__":
    main()
