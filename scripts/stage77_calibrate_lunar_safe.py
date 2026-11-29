"""Calibrate LunarLander safe fallback threshold on dev seeds.

Runs the WM+SAC planner, records per-step ensemble disagreement, and writes
episode-level stats.  A separate final eval applies the selected threshold.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs import infer_env_spec, reset_env, step_env_full, make_env_from_config
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5 import ResidualWorldModelEnsemble, WorldModelPlanner


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", default="43,44,45")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed-start", type=int, default=145000)
    p.add_argument("--candidates", type=int, default=8)
    p.add_argument("--horizon", type=int, default=4)
    p.add_argument("--trust", type=float, default=0.25)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="runs/stage77/safe_calibration")
    args = p.parse_args(argv)
    device = torch.device(args.device); torch.set_num_threads(1)
    teacher = build_sac_agent_from_checkpoint(ROOT / "checkpoints/stage74/sac_lunar_s43.pt", device=device)[0]
    out = ROOT / args.out; out.mkdir(parents=True, exist_ok=True)
    steps_path = out / "steps.csv"; eps_path = out / "episodes.csv"
    with steps_path.open("x", newline="", encoding="utf-8") as fs, eps_path.open("x", newline="", encoding="utf-8") as fe:
        sw = csv.DictWriter(fs, fieldnames=["seed", "episode", "step", "uncertainty", "reward", "done"]); sw.writeheader()
        ew = csv.DictWriter(fe, fieldnames=["seed", "episode", "return", "success", "mean_unc", "max_unc", "frac_unc_gt_0.1", "frac_unc_gt_0.5"]); ew.writeheader()
        for seed in [int(x) for x in args.seeds.split(",") if x.strip()]:
            world = ResidualWorldModelEnsemble.from_checkpoint(str(ROOT / f"checkpoints/stage75/lunar_world_s{seed}.pt"), device=device)
            planner = WorldModelPlanner(world, teacher, None, candidates=args.candidates, horizon=args.horizon,
                                        source="sac", sac_noise=0.1, sampler="ddim", trust_radius=args.trust)
            env = make_env_from_config({"id": "LunarLanderContinuous-v3", "horizon": 1000}, seed=seed)
            spec = infer_env_spec(env)
            try:
                for ep in range(args.episodes):
                    reset_seed = args.seed_start + ep
                    random.seed(seed * 100000 + ep * 31 + 23); np.random.seed(seed * 100000 + ep * 31 + 23); torch.manual_seed(seed * 100000 + ep * 31 + 23)
                    obs = reset_env(env, seed=reset_seed); ret = 0.0; t = 0; uncs = []
                    while True:
                        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1)
                        with torch.no_grad():
                            action, info = planner.select(obs_t)
                        unc = float(info["uncertainty"])
                        a = action[0].detach().cpu().numpy()
                        obs, reward, terminated, truncated, _ = step_env_full(env, np.clip(a, spec.action_low, spec.action_high))
                        ret += float(reward); t += 1; uncs.append(unc)
                        done = bool(terminated or truncated)
                        sw.writerow({"seed": seed, "episode": ep, "step": t, "uncertainty": unc, "reward": float(reward), "done": int(done)})
                        if done:
                            break
                    arr = np.asarray(uncs)
                    ew.writerow({"seed": seed, "episode": ep, "return": float(ret), "success": int(ret >= 200),
                                 "mean_unc": float(arr.mean()), "max_unc": float(arr.max()),
                                 "frac_unc_gt_0.1": float((arr > 0.1).mean()),
                                 "frac_unc_gt_0.5": float((arr > 0.5).mean())})
                    print(f"[stage77] seed={seed} ep={ep} ret={ret:.1f} mean_unc={arr.mean():.4f} max_unc={arr.max():.4f}", flush=True)
            finally:
                env.close()
    print(f"[stage77] wrote {steps_path.relative_to(ROOT)} and {eps_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
