"""Evaluate a latent-conditioned diffusion policy with online RSSM posterior."""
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
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage65 import LatentRSSM

DEFAULT_TASKS = ("pendulum",) + PENDULUM_OOD_TASKS


def load_policy(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    denoiser = ConditionalMLPDenoiser(
        action_dim=int(ckpt["action_dim"]), condition_dim=int(ckpt["latent_dim"]),
        time_dim=int(cfg["denoiser"]["time_dim"]), hidden_dim=int(cfg["denoiser"]["hidden_dim"]),
    ).to(device)
    policy = GaussianDiffusionPolicy(
        denoiser=denoiser, action_dim=int(ckpt["action_dim"]),
        num_steps=int(cfg["policy"]["num_diffusion_steps"]),
        action_low=ckpt["action_low"], action_high=ckpt["action_high"],
    ).to(device)
    policy.load_state_dict(ckpt["policy_state_dict"]); policy.eval()
    mean = ckpt.get("latent_mean")
    std = ckpt.get("latent_std")
    if mean is not None and std is not None:
        mean = torch.as_tensor(mean, dtype=torch.float32, device=device)
        std = torch.as_tensor(std, dtype=torch.float32, device=device)
    return policy, mean, std


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    p.add_argument("--seeds", default="43,44,45")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed-start", type=int, default=120000)
    p.add_argument("--rssm", default="checkpoints/stage65_v2/rssm_quality_100_s{seed}.pt")
    p.add_argument("--policy", default="checkpoints/stage72/latent_diffusion_s{seed}.pt")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-root", default="runs/stage72/latent_diffusion_eval")
    p.add_argument("--q-filter", type=int, default=0,
                   help="if >0, sample K latent-diffusion actions and pick argmax min(Q1,Q2)")
    p.add_argument("--teacher", default="checkpoints/hybrid/offline_stable_offline.pt")
    p.add_argument("--policy-name", default=None,
                   help="output policy name; defaults to latent_diffusion or latent_diffusion_qK")
    args = p.parse_args(argv)
    device = torch.device(args.device); torch.set_num_threads(1)
    policy_name = args.policy_name or ("latent_diffusion_q" + str(args.q_filter) if args.q_filter else "latent_diffusion")
    teacher = None
    if args.q_filter > 0:
        teacher, _ = build_sac_agent_from_checkpoint(ROOT / args.teacher, device=device)
    for seed in [int(x) for x in args.seeds.split(",") if x.strip()]:
        world = LatentRSSM.from_checkpoint(str(ROOT / args.rssm.format(seed=seed)), device=device)
        policy, latent_mean, latent_std = load_policy(ROOT / args.policy.format(seed=seed), device)
        for task in [x.strip() for x in args.tasks.split(",") if x.strip()]:
            env = make_task_env(task, seed=seed)
            spec = infer_env_spec(env)
            low = np.asarray(spec.action_low, dtype=np.float32); high = np.asarray(spec.action_high, dtype=np.float32)
            out = ROOT / args.out_root / task / f"s{seed}"
            if out.exists():
                env.close(); print("skip", out); continue
            rows = []
            try:
                for ep in range(args.episodes):
                    reset_seed = args.seed_start + ep
                    random.seed(seed * 100000 + ep * 17 + 977)
                    np.random.seed(seed * 100000 + ep * 17 + 977)
                    torch.manual_seed(seed * 100000 + ep * 17 + 977)
                    obs = reset_env(env, seed=reset_seed)
                    h, z, a_prev = world.init_state(1, device)
                    ret = 0.0; length = 0
                    while True:
                        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1)
                        h, z_s, post, _, _, _ = world.observe_step(h, z, a_prev, obs_t, torch.zeros_like(a_prev))
                        z = post.mean
                        cond = torch.cat([h, z], dim=-1)
                        if latent_mean is not None:
                            cond = (cond - latent_mean) / latent_std
                        with torch.no_grad():
                            if teacher is None:
                                action = policy.sample(cond)[0].detach().cpu().numpy()
                            else:
                                candidates = policy.sample_many(cond, num_samples=args.q_filter)[0]
                                obs_rep = obs_t.repeat(args.q_filter, 1)
                                q = torch.minimum(teacher.q1(obs_rep, candidates), teacher.q2(obs_rep, candidates)).reshape(-1)
                                action = candidates[int(q.argmax())].detach().cpu().numpy()
                        obs, reward, terminated, truncated, _ = step_env_full(env, np.clip(action, low, high))
                        a_prev = torch.as_tensor(action, dtype=torch.float32, device=device).reshape(1, -1)
                        ret += float(reward); length += 1
                        if terminated or truncated:
                            break
                    rows.append({"task": task, "policy": policy_name, "seed": seed, "episode": ep,
                                 "reset_seed": reset_seed, "return": ret, "length": length})
            finally:
                env.close()
            try:
                out.mkdir(parents=True, exist_ok=True)
            except FileExistsError:
                if not out.is_dir():
                    raise
            with (out / "episodes.csv").open("x", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            returns = np.asarray([r["return"] for r in rows])
            summary = {"task": task, "policy": policy_name, "seed": seed, "episodes": args.episodes,
                       "mean_return": float(returns.mean()), "std_return": float(returns.std(ddof=1)),
                       "median_return": float(np.median(returns)),
                       "lt_minus_500": int((returns < -500).sum())}
            (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[stage72] {task}/{policy_name}/s{seed}: mean={summary['mean_return']:.1f} "
                  f"median={summary['median_return']:.1f} tail500={summary['lt_minus_500']}/{args.episodes}", flush=True)


if __name__ == "__main__":
    main()
