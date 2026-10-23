"""Closed-loop MountainCar evaluation: offline SAC, BC, and WM planners."""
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

from envs import infer_env_spec, reset_env, step_env_full
from envs.task_registry import TASKS, make_task_env
from models.behavior_cloning import MLPBehaviorCloningPolicy
from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5 import ResidualWorldModelEnsemble, WorldModelPlanner


def diffusion_policy(path: Path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    source = ckpt["config"]
    denoiser = ConditionalMLPDenoiser(
        action_dim=int(ckpt["action_dim"]), condition_dim=int(ckpt["obs_dim"]),
        time_dim=int(source["denoiser"]["time_dim"]), hidden_dim=int(source["denoiser"]["hidden_dim"]),
    ).to(device)
    policy = GaussianDiffusionPolicy(
        denoiser=denoiser, action_dim=int(ckpt["action_dim"]),
        num_steps=int(source["policy"]["num_diffusion_steps"]),
        action_low=ckpt["action_low"], action_high=ckpt["action_high"],
    ).to(device)
    policy.load_state_dict(ckpt["policy_state_dict"]); policy.eval()
    return policy


def mlp_policy(path: Path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = MLPBehaviorCloningPolicy(
        int(ckpt["obs_dim"]), int(ckpt["action_dim"]), hidden_dim=int(ckpt["hidden_dim"]),
        action_low=ckpt["action_low"], action_high=ckpt["action_high"],
    ).to(device)
    model.load_state_dict(ckpt["policy_state_dict"]); model.eval()
    return model


def heuristic(obs):
    position, velocity = (float(x) for x in np.asarray(obs, dtype=np.float32).reshape(-1))
    if position < -0.5:
        return np.asarray([1.0], dtype=np.float32)
    return np.asarray([1.0 if velocity >= 0.0 else -1.0], dtype=np.float32)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", default="43,44,45")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed-start", type=int, default=130000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-root", default="runs/stage68/mc_eval")
    p.add_argument("--policies", default="heuristic,sac_offline,mlp_bc,diffusion_bc,planner_sac,planner_diffusion")
    p.add_argument("--planner-candidates", type=int, default=8)
    p.add_argument("--planner-horizon", type=int, default=3)
    p.add_argument("--planner-trust", type=float, default=1.0)
    args = p.parse_args(argv)
    device = torch.device(args.device); torch.set_num_threads(1)
    for seed in [int(x) for x in args.seeds.split(",") if x.strip()]:
        teacher = build_sac_agent_from_checkpoint(ROOT / f"checkpoints/stage68/mc_sac_s{seed}_offline.pt", device=device)[0]
        world = ResidualWorldModelEnsemble.from_checkpoint(
            str(ROOT / f"checkpoints/stage68/mc_world_s{seed}.pt"), device=device)
        mlp = mlp_policy(ROOT / f"checkpoints/stage67/mountaincar_mlp_bc_s{seed}.pt", device)
        diff = diffusion_policy(ROOT / f"checkpoints/stage67/mountaincar_diffusion_s{seed}.pt", device)
        planners = {
            "planner_sac": WorldModelPlanner(
                world, teacher, diff, candidates=args.planner_candidates, horizon=args.planner_horizon,
                source="sac", sac_noise=0.25, sampler="ddim", trust_radius=args.planner_trust),
            "planner_diffusion": WorldModelPlanner(
                world, teacher, diff, candidates=args.planner_candidates, horizon=args.planner_horizon,
                source="diffusion", sampler="ddim", trust_radius=args.planner_trust),
        }
        env = make_task_env("mountaincar", seed=seed)
        spec = infer_env_spec(env)
        for name in [x.strip() for x in args.policies.split(",") if x.strip()]:
            out = ROOT / args.out_root / name / f"s{seed}"
            if out.exists():
                print("skip", out); continue
            rows = []
            try:
                for ep in range(args.episodes):
                    reset_seed = args.seed_start + ep
                    random.seed(seed * 100000 + ep * 19 + 17)
                    np.random.seed(seed * 100000 + ep * 19 + 17)
                    torch.manual_seed(seed * 100000 + ep * 19 + 17)
                    obs = reset_env(env, seed=reset_seed)
                    ret, length = 0.0, 0
                    while True:
                        if name == "heuristic":
                            action = heuristic(obs)
                        elif name == "sac_offline":
                            action = teacher.act(obs, deterministic=True)
                        elif name == "mlp_bc":
                            with torch.no_grad():
                                action = mlp(torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1))[0].cpu().numpy()
                        elif name == "diffusion_bc":
                            with torch.no_grad():
                                action = diff.sample(torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1))[0].cpu().numpy()
                        elif name in planners:
                            action = planners[name].act(obs, device=device)
                        else:
                            raise ValueError(name)
                        obs, reward, terminated, truncated, _ = step_env_full(env, np.clip(action, spec.action_low, spec.action_high))
                        ret += float(reward); length += 1
                        if terminated or truncated:
                            break
                    rows.append({"task": "mountaincar", "policy": name, "seed": seed, "episode": ep,
                                 "reset_seed": reset_seed, "return": ret, "length": length})
            finally:
                env.close()
            out.mkdir(parents=True, exist_ok=True)
            with (out / "episodes.csv").open("x", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            returns = np.asarray([r["return"] for r in rows])
            summary = {"task": "mountaincar", "policy": name, "seed": seed, "episodes": args.episodes,
                       "mean_return": float(returns.mean()), "std_return": float(returns.std(ddof=1)),
                       "median_return": float(np.median(returns)),
                       "success_rate": float((returns >= TASKS["mountaincar"].success_threshold).mean()),
                       "lt_minus_500": int((returns < -500).sum())}
            (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[stage68] mc/{name}/s{seed}: mean={summary['mean_return']:.1f} "
                  f"succ={summary['success_rate']:.0%}", flush=True)


if __name__ == "__main__":
    main()
