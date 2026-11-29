"""Train the TD3+BC offline baseline on the fixed Pendulum dataset."""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.stage73 import TD3BCAgent
from utils import load_config, load_transition_batch


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device(args.device)
    data = load_transition_batch(ROOT / cfg["data"]["train"])
    obs = torch.as_tensor(data.obs, dtype=torch.float32)
    actions = torch.as_tensor(data.actions, dtype=torch.float32)
    rewards = torch.as_tensor(data.rewards, dtype=torch.float32)
    next_obs = torch.as_tensor(data.next_obs, dtype=torch.float32)
    terminals = torch.as_tensor(getattr(data, "terminals", np.zeros_like(data.rewards)), dtype=torch.float32)
    agent = TD3BCAgent(
        obs.shape[1], actions.shape[1], cfg["action_low"], cfg["action_high"],
        hidden=int(cfg["training"]["hidden"]), gamma=float(cfg["training"]["gamma"]),
        tau=float(cfg["training"]["tau"]), policy_noise=float(cfg["training"]["policy_noise"]),
        noise_clip=float(cfg["training"]["noise_clip"]), bc_coef=float(cfg["training"]["bc_coef"]),
        lr=float(cfg["training"]["lr"]), device=device,
    )
    rng = np.random.default_rng(seed)
    steps = int(cfg["training"]["steps"]); batch = int(cfg["training"]["batch_size"])
    out = ROOT / cfg["output"]; out.parent.mkdir(parents=True, exist_ok=True)
    log = ROOT / cfg["output_dir"] / "training.csv"; log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "critic", "actor", "bc", "q"]); writer.writeheader()
        for step in range(1, steps + 1):
            ids = torch.as_tensor(rng.integers(0, len(obs), size=batch), dtype=torch.long)
            info = agent.update({"obs": obs[ids], "actions": actions[ids], "rewards": rewards[ids],
                                 "next_obs": next_obs[ids], "terminals": terminals[ids]})
            if step % 500 == 0 or step == steps:
                writer.writerow({"step": step, **info}); f.flush()
                print(f"[stage73] {step}/{steps} critic={info['critic']:.3f} actor={info['actor']:.3f} bc={info['bc']:.4f}", flush=True)
    torch.save({**agent.checkpoint(), "config": cfg, "seed": seed}, out)
    print(f"[stage73] saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
