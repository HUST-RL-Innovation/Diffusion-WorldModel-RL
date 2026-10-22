"""Stage6.6: wall-clock latency for the deployed Pendulum policies.

Measures per-action latency at batch size 1 on the current device.  CPU and GPU
numbers are not comparable; record the device in the output.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.behavior_cloning.mlp import MLPBehaviorCloningPolicy
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5 import ResidualWorldModelEnsemble, WorldModelPlanner
from scripts.stage5_train_diffusion import build_policy as build_diffusion_policy
from scripts.stage5_train_diffusion import load_trained_policy


def build(name: str, seed: int, device: torch.device):
    teacher, _ = build_sac_agent_from_checkpoint(
        ROOT / "checkpoints/hybrid/offline_stable_offline.pt", device=device
    )
    if name == "sac":
        return lambda obs: teacher.act(obs, deterministic=True)
    if name == "mlp_bc":
        ckpt = torch.load(ROOT / "checkpoints/mlp_bc_pendulum.pt", map_location=device, weights_only=False)
        model = MLPBehaviorCloningPolicy(
            int(ckpt["obs_dim"]), int(ckpt["action_dim"]), hidden_dim=int(ckpt["hidden_dim"]),
            action_low=ckpt["action_low"], action_high=ckpt["action_high"],
        ).to(device)
        model.load_state_dict(ckpt["policy_state_dict"])
        model.eval()
        def act(obs):
            with torch.no_grad():
                return model(torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1))[0].cpu().numpy()
        return act
    if name == "diffusion_bc":
        ckpt = torch.load(ROOT / "checkpoints/diffusion_pendulum.pt", map_location=device, weights_only=False)
        source = ckpt["config"]
        cfg = {"diffusion": {"hidden_dim": int(source["denoiser"]["hidden_dim"]),
                             "time_dim": int(source["denoiser"]["time_dim"]),
                             "steps": int(source["policy"]["num_diffusion_steps"])}}
        dims = (int(ckpt["obs_dim"]), int(ckpt["action_dim"]),
                np.asarray(ckpt["action_low"]), np.asarray(ckpt["action_high"]))
        policy = build_diffusion_policy(cfg, dims, device)
        policy.load_state_dict(ckpt["policy_state_dict"])
        policy.eval()
        def act(obs):
            with torch.no_grad():
                return policy.sample(torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1))[0].cpu().numpy()
        return act
    diffusion = load_trained_policy(ROOT / f"checkpoints/stage5/replicas/{seed}/diffusion_rl.pt", {}, teacher, device)
    if name == "diffusion_rl":
        def act(obs):
            with torch.no_grad():
                return diffusion.sample(torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1))[0].cpu().numpy()
        return act
    world = ResidualWorldModelEnsemble.from_checkpoint(
        ROOT / f"checkpoints/stage5/replicas/{seed}/world_ensemble.pt", device=device
    )
    planner = WorldModelPlanner(
        world, teacher, diffusion, candidates=4, horizon=2, gamma=0.99,
        uncertainty_weight=1.0, source="diffusion", sampler="ddpm",
        score_mode="world_full", trust_radius=1.0,
    )
    if name == "planner":
        return lambda obs: planner.act(obs, device=device)
    if name == "safe":
        def act(obs):
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1)
            action, info = planner.select(obs_t)
            if float(info.get("uncertainty", 0.0)) > 0.002:
                return teacher.act(obs, deterministic=True)
            return action[0].detach().cpu().numpy()
        return act
    raise ValueError(name)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policies", default="sac,mlp_bc,diffusion_bc,diffusion_rl,planner,safe")
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="runs/stage66/latency")
    args = p.parse_args(argv)
    device = torch.device(args.device)
    torch.set_num_threads(1)
    obs = np.asarray([0.8, 0.6, 0.3], dtype=np.float32)
    rows = []
    for name in [x.strip() for x in args.policies.split(",") if x.strip()]:
        fn = build(name, args.seed, device)
        for _ in range(10):
            fn(obs)
        times = []
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            fn(obs)
            times.append((time.perf_counter() - t0) * 1000.0)
        rows.append(
            {
                "policy": name,
                "device": str(device),
                "repeats": args.repeats,
                "mean_ms": float(np.mean(times)),
                "median_ms": float(statistics.median(times)),
                "p95_ms": float(np.percentile(times, 95)),
                "min_ms": float(np.min(times)),
                "max_ms": float(np.max(times)),
            }
        )
        print(rows[-1])
    out = ROOT / args.out
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "latency.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "latency.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
