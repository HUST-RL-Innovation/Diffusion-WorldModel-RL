"""Evaluate SAC / MLP BC / Diffusion BC / TD3+BC on LunarLanderContinuous-v3."""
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
from models.behavior_cloning import MLPBehaviorCloningPolicy
from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage73 import TD3BCAgent
from models.stage76 import IQLAgent
from envs import make_env_from_config


def load_mlp(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = MLPBehaviorCloningPolicy(int(ckpt["obs_dim"]), int(ckpt["action_dim"]),
                                     hidden_dim=int(ckpt["hidden_dim"]),
                                     action_low=ckpt["action_low"], action_high=ckpt["action_high"]).to(device)
    model.load_state_dict(ckpt["policy_state_dict"]); model.eval(); return model


def load_diff(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    denoiser = ConditionalMLPDenoiser(action_dim=int(ckpt["action_dim"]), condition_dim=int(ckpt["obs_dim"]),
                                      time_dim=int(cfg["denoiser"]["time_dim"]),
                                      hidden_dim=int(cfg["denoiser"]["hidden_dim"])).to(device)
    pol = GaussianDiffusionPolicy(denoiser=denoiser, action_dim=int(ckpt["action_dim"]),
                                  num_steps=int(cfg["policy"]["num_diffusion_steps"]),
                                  action_low=ckpt["action_low"], action_high=ckpt["action_high"]).to(device)
    pol.load_state_dict(ckpt["policy_state_dict"]); pol.eval(); return pol


def load_td3(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    agent = TD3BCAgent(int(ckpt["obs_dim"]), int(ckpt["action_dim"]), ckpt["action_low"], ckpt["action_high"],
                       hidden=int(ckpt["hidden"]), device=device)
    agent.actor.load_state_dict(ckpt["actor"]); agent.eval(); return agent


def load_iql(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    agent = IQLAgent(int(ckpt["obs_dim"]), int(ckpt["action_dim"]), ckpt["action_low"], ckpt["action_high"],
                     hidden=int(ckpt["hidden"]), device=device)
    agent.actor.load_state_dict(ckpt["actor"]); agent.eval(); return agent


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", default="43,44,45")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed-start", type=int, default=140000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-root", default="runs/stage74/eval")
    args = p.parse_args(argv)
    device = torch.device(args.device); torch.set_num_threads(1)
    teacher = build_sac_agent_from_checkpoint(ROOT / "checkpoints/stage74/sac_lunar_s43.pt", device=device)[0]
    for seed in [int(x) for x in args.seeds.split(",") if x.strip()]:
        mlp = load_mlp(ROOT / f"checkpoints/stage74/mlp_lunar_s{seed}.pt", device)
        diff = load_diff(ROOT / f"checkpoints/stage74/diffusion_lunar_s{seed}.pt", device)
        td3 = load_td3(ROOT / f"checkpoints/stage74/td3bc_lunar_s{seed}.pt", device)
        iql = load_iql(ROOT / f"checkpoints/stage76/iql_lunar_s{seed}.pt", device)
        for name in ("sac", "mlp_bc", "diffusion_bc", "td3bc", "iql"):
            out = ROOT / args.out_root / name / f"s{seed}"
            if out.exists():
                print("skip", out); continue
            env = make_env_from_config({"id": "LunarLanderContinuous-v3", "horizon": 1000}, seed=seed)
            spec = infer_env_spec(env)
            rows = []
            try:
                for ep in range(args.episodes):
                    reset_seed = args.seed_start + ep
                    random.seed(seed * 100000 + ep * 23 + 17)
                    np.random.seed(seed * 100000 + ep * 23 + 17)
                    torch.manual_seed(seed * 100000 + ep * 23 + 17)
                    obs = reset_env(env, seed=reset_seed)
                    ret, length = 0.0, 0
                    while True:
                        if name == "sac":
                            action = teacher.act(obs, deterministic=True)
                        elif name == "mlp_bc":
                            with torch.no_grad():
                                action = mlp(torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1))[0].cpu().numpy()
                        elif name == "diffusion_bc":
                            with torch.no_grad():
                                action = diff.sample(torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1))[0].cpu().numpy()
                        elif name == "td3bc":
                            action = td3.act(obs)
                        else:
                            action = iql.act(obs)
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
                # Concurrent array tasks may create the same parent between
                # Path.exists() and mkdir(); that is fine if it is a directory.
                if not out.is_dir():
                    raise
            with (out / "episodes.csv").open("x", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            returns = np.asarray([r["return"] for r in rows])
            summary = {"task": "lunarlander", "policy": name, "seed": seed, "episodes": args.episodes,
                       "mean_return": float(returns.mean()), "std_return": float(returns.std(ddof=1)),
                       "median_return": float(np.median(returns)),
                       "success_rate": float((returns >= 200.0).mean())}
            (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[stage74] lunar/{name}/s{seed}: mean={summary['mean_return']:.1f} succ={summary['success_rate']:.0%}", flush=True)


if __name__ == "__main__":
    main()
