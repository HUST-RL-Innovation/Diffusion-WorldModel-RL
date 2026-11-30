"""Latent-space MPC: RSSM prior + latent diffusion proposals + latent BC fallback."""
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
from envs.task_registry import PENDULUM_OOD_TASKS, TASKS, make_task_env
from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.stage65 import LatentRSSM
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from scripts.stage67_latent_bc import LatentPolicy

DEFAULT_TASKS = ("pendulum",) + PENDULUM_OOD_TASKS


def load_diffusion(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    den = ConditionalMLPDenoiser(
        action_dim=int(ckpt["action_dim"]), condition_dim=int(ckpt["latent_dim"]),
        time_dim=int(cfg["denoiser"]["time_dim"]), hidden_dim=int(cfg["denoiser"]["hidden_dim"]),
    ).to(device)
    pol = GaussianDiffusionPolicy(denoiser=den, action_dim=int(ckpt["action_dim"]),
                                   num_steps=int(cfg["policy"]["num_diffusion_steps"]),
                                   action_low=ckpt["action_low"], action_high=ckpt["action_high"]).to(device)
    pol.load_state_dict(ckpt["policy_state_dict"]); pol.eval()
    mean = ckpt.get("latent_mean"); std = ckpt.get("latent_std")
    if mean is not None:
        mean = torch.as_tensor(mean, dtype=torch.float32, device=device)
        std = torch.as_tensor(std, dtype=torch.float32, device=device)
    return pol, mean, std


def load_bc(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    pol = LatentPolicy(int(ckpt["latent_dim"]), int(ckpt["action_dim"]), hidden=int(ckpt["hidden"]),
                       action_low=tuple(ckpt["action_low"]), action_high=tuple(ckpt["action_high"])).to(device)
    pol.load_state_dict(ckpt["model_state_dict"]); pol.eval(); return pol


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    p.add_argument("--seeds", default="43,44,45")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed-start", type=int, default=120000)
    p.add_argument("--candidates", type=int, default=4)
    p.add_argument("--horizon", type=int, default=3)
    p.add_argument("--trust", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--terminal-q", action="store_true", help="add gamma^H * min(Q1,Q2) at the rollout tail")
    p.add_argument("--teacher", default="checkpoints/hybrid/offline_stable_offline.pt")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-root", default="runs/stage79/latent_plan_eval")
    args = p.parse_args(argv)
    device = torch.device(args.device); torch.set_num_threads(1)
    teacher = build_sac_agent_from_checkpoint(ROOT / args.teacher, device=device)[0] if args.terminal_q else None
    for seed in [int(x) for x in args.seeds.split(",") if x.strip()]:
        world = LatentRSSM.from_checkpoint(str(ROOT / f"checkpoints/stage65_v2/rssm_quality_100_s{seed}.pt"), device=device)
        diff, mean, std = load_diffusion(ROOT / f"checkpoints/stage72/latent_diffusion_norm_s{seed}.pt", device)
        bc = load_bc(ROOT / f"checkpoints/stage67/latent_bc_s{seed}.pt", device)
        for task in [x.strip() for x in args.tasks.split(",") if x.strip()]:
            env = make_task_env(task, seed=seed); spec = infer_env_spec(env)
            out = ROOT / args.out_root / task / f"s{seed}"
            if out.exists():
                env.close(); print("skip", out); continue
            rows = []
            try:
                for ep in range(args.episodes):
                    reset_seed = args.seed_start + ep
                    random.seed(seed * 100000 + ep * 37 + 29); np.random.seed(seed * 100000 + ep * 37 + 29); torch.manual_seed(seed * 100000 + ep * 37 + 29)
                    obs = reset_env(env, seed=reset_seed); h, z, a_prev = world.init_state(1, device)
                    ret = 0.0; length = 0
                    while True:
                        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1)
                        h, z_s, post, _, _, _ = world.observe_step(h, z, a_prev, obs_t, torch.zeros_like(a_prev))
                        z = post.mean; feat = torch.cat([h, z], dim=-1)
                        with torch.no_grad():
                            bc_a = bc(feat)
                            cond = (feat - mean) / std if mean is not None else feat
                            diff_a = diff.sample_many(cond, num_samples=max(1, args.candidates - 1))[0]
                            cands = torch.cat([bc_a, diff_a], dim=0)
                            if args.trust is not None:
                                keep = (cands - bc_a).abs().amax(dim=-1) <= args.trust + 1e-7
                                keep[0] = True
                                cands = cands[keep]
                            best_a, best_score = None, -float("inf")
                            for a0 in cands:
                                hh, zz = h, z; a = a0.reshape(1, -1); score = 0.0; obs_hat = None
                                for t in range(args.horizon):
                                    hh, zz, _, obs_hat, reward = world.imagine_step(hh, zz, a)
                                    score += (args.gamma ** t) * float(reward.mean())
                                    if t + 1 < args.horizon:
                                        a = bc(torch.cat([hh, zz], dim=-1))
                                if teacher is not None:
                                    next_a = bc(torch.cat([hh, zz], dim=-1))
                                    q = torch.minimum(teacher.q1(obs_hat, next_a), teacher.q2(obs_hat, next_a))
                                    score += (args.gamma ** args.horizon) * float(q.mean())
                                if score > best_score:
                                    best_score = score; best_a = a0
                            action = best_a.detach().cpu().numpy()
                        obs, reward, terminated, truncated, _ = step_env_full(env, np.clip(action, spec.action_low, spec.action_high))
                        a_prev = torch.as_tensor(action, dtype=torch.float32, device=device).reshape(1, -1)
                        ret += float(reward); length += 1
                        if terminated or truncated:
                            break
                    rows.append({"task": task, "policy": "latent_plan", "seed": seed, "episode": ep,
                                 "reset_seed": reset_seed, "return": ret, "length": length})
            finally:
                env.close()
            for _ in range(3):
                try:
                    out.mkdir(parents=True, exist_ok=True)
                    break
                except FileExistsError:
                    if out.is_dir():
                        break
            with (out / "episodes.csv").open("x", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            returns = np.asarray([r["return"] for r in rows])
            summary = {"task": task, "policy": "latent_plan", "seed": seed, "episodes": args.episodes,
                       "mean_return": float(returns.mean()), "std_return": float(returns.std(ddof=1)),
                       "median_return": float(np.median(returns)), "lt_minus_500": int((returns < -500).sum())}
            (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[stage79] {task}/latent_plan/s{seed}: mean={summary['mean_return']:.1f} median={summary['median_return']:.1f} tail500={summary['lt_minus_500']}/{args.episodes}", flush=True)


if __name__ == "__main__":
    main()
