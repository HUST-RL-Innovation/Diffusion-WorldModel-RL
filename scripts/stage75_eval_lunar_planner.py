"""Evaluate LunarLander with ensemble-world-model planners (closed loop)."""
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
from envs import make_env_from_config
from models.behavior_cloning import MLPBehaviorCloningPolicy
from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5 import ResidualWorldModelEnsemble, WorldModelPlanner
from models.stage73 import TD3BCAgent


def load_mlp(path, device):
    c = torch.load(path, map_location=device, weights_only=False)
    m = MLPBehaviorCloningPolicy(int(c["obs_dim"]), int(c["action_dim"]), hidden_dim=int(c["hidden_dim"]),
                                 action_low=c["action_low"], action_high=c["action_high"]).to(device)
    m.load_state_dict(c["policy_state_dict"]); m.eval(); return m


def load_diff(path, device):
    c = torch.load(path, map_location=device, weights_only=False); cfg = c["config"]
    d = ConditionalMLPDenoiser(action_dim=int(c["action_dim"]), condition_dim=int(c["obs_dim"]),
                               time_dim=int(cfg["denoiser"]["time_dim"]),
                               hidden_dim=int(cfg["denoiser"]["hidden_dim"])).to(device)
    p = GaussianDiffusionPolicy(denoiser=d, action_dim=int(c["action_dim"]),
                                num_steps=int(cfg["policy"]["num_diffusion_steps"]),
                                action_low=c["action_low"], action_high=c["action_high"]).to(device)
    p.load_state_dict(c["policy_state_dict"]); p.eval(); return p


def load_td3(path, device):
    c = torch.load(path, map_location=device, weights_only=False)
    a = TD3BCAgent(int(c["obs_dim"]), int(c["action_dim"]), c["action_low"], c["action_high"],
                   hidden=int(c["hidden"]), device=device)
    a.actor.load_state_dict(c["actor"]); a.eval(); return a


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", default="43,44,45")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed-start", type=int, default=140000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-root", default="runs/stage75/lunar_planner_eval")
    p.add_argument("--candidates", type=int, default=8)
    p.add_argument("--horizon", type=int, default=4)
    p.add_argument("--trust", type=float, default=0.25)
    p.add_argument("--safe-threshold", type=float, default=1.0)
    p.add_argument("--policies", default="sac,mlp_bc,td3bc,planner_sac,planner_diffusion,safe_sac")
    args = p.parse_args(argv)
    policies = [x.strip() for x in args.policies.split(",") if x.strip()]
    device = torch.device(args.device); torch.set_num_threads(1)
    for seed in [int(x) for x in args.seeds.split(",") if x.strip()]:
        teacher = build_sac_agent_from_checkpoint(ROOT / "checkpoints/stage74/sac_lunar_s43.pt", device=device)[0]
        world = ResidualWorldModelEnsemble.from_checkpoint(str(ROOT / f"checkpoints/stage75/lunar_world_s{seed}.pt"), device=device)
        diff = load_diff(ROOT / f"checkpoints/stage74/diffusion_lunar_s{seed}.pt", device)
        mlp = load_mlp(ROOT / f"checkpoints/stage74/mlp_lunar_s{seed}.pt", device)
        td3 = load_td3(ROOT / f"checkpoints/stage74/td3bc_lunar_s{seed}.pt", device)
        planners = {
            "planner_sac": WorldModelPlanner(world, teacher, diff, candidates=args.candidates,
                                             horizon=args.horizon, source="sac", sac_noise=0.1,
                                             sampler="ddim", trust_radius=args.trust),
            "planner_diffusion": WorldModelPlanner(world, teacher, diff, candidates=args.candidates,
                                                   horizon=args.horizon, source="diffusion",
                                                   sampler="ddim", trust_radius=args.trust),
        }
        for name in policies:
            out = ROOT / args.out_root / name / f"s{seed}"
            if out.exists():
                print("skip", out); continue
            env = make_env_from_config({"id": "LunarLanderContinuous-v3", "horizon": 1000}, seed=seed)
            spec = infer_env_spec(env); rows = []
            try:
                for ep in range(args.episodes):
                    reset_seed = args.seed_start + ep
                    random.seed(seed * 100000 + ep * 29 + 19); np.random.seed(seed * 100000 + ep * 29 + 19); torch.manual_seed(seed * 100000 + ep * 29 + 19)
                    obs = reset_env(env, seed=reset_seed); ret = 0.0; length = 0
                    while True:
                        if name == "sac":
                            action = teacher.act(obs, deterministic=True)
                        elif name == "mlp_bc":
                            with torch.no_grad():
                                action = mlp(torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1))[0].cpu().numpy()
                        elif name == "td3bc":
                            action = td3.act(obs)
                        elif name == "planner_sac":
                            action = planners[name].act(obs, device=device)
                        elif name == "planner_diffusion":
                            action = planners[name].act(obs, device=device)
                        else:
                            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1)
                            picked, info = planners["planner_sac"].select(obs_t)
                            action = (teacher.act(obs, deterministic=True) if info["uncertainty"] > args.safe_threshold
                                      else picked[0].detach().cpu().numpy())
                        obs, reward, terminated, truncated, _ = step_env_full(env, np.clip(action, spec.action_low, spec.action_high))
                        ret += float(reward); length += 1
                        if terminated or truncated:
                            break
                    rows.append({"task": "lunarlander", "policy": name, "seed": seed, "episode": ep,
                                 "reset_seed": reset_seed, "return": ret, "length": length})
            finally:
                env.close()
            try:
                out.mkdir(parents=True, exist_ok=True)
            except FileExistsError:
                if not out.is_dir():
                    raise
            with (out / "episodes.csv").open("x", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            returns = np.asarray([r["return"] for r in rows])
            summary = {"task": "lunarlander", "policy": name, "seed": seed, "episodes": args.episodes,
                       "mean_return": float(returns.mean()), "std_return": float(returns.std(ddof=1)),
                       "median_return": float(np.median(returns)), "success_rate": float((returns >= 200).mean())}
            (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[stage75] lunar/{name}/s{seed}: mean={summary['mean_return']:.1f} succ={summary['success_rate']:.0%}", flush=True)


if __name__ == "__main__":
    main()
