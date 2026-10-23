"""Evaluate a latent BC policy with online RSSM posterior encoding."""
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
from models.stage65 import LatentRSSM
from scripts.stage67_latent_bc import LatentPolicy

DEFAULT_TASKS = ("pendulum",) + PENDULUM_OOD_TASKS


def load_policy(path: Path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = LatentPolicy(int(ckpt["latent_dim"]), int(ckpt["action_dim"]),
                         hidden=int(ckpt["hidden"]),
                         action_low=tuple(ckpt["action_low"]), action_high=tuple(ckpt["action_high"])).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    p.add_argument("--seeds", default="43,44,45")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed-start", type=int, default=120000)
    p.add_argument("--rssm", default=None,
                   help="checkpoint template, {seed} is substituted; default checkpoints/stage65_v2/rssm_quality_100_s{seed}.pt")
    p.add_argument("--policy", default=None,
                   help="policy template; default checkpoints/stage67/latent_bc_s{seed}.pt")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-root", default="runs/stage67/latent_eval")
    args = p.parse_args(argv)
    device = torch.device(args.device)
    torch.set_num_threads(1)
    tasks = [x.strip() for x in args.tasks.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    rssm_t = args.rssm or "checkpoints/stage65_v2/rssm_quality_100_s{seed}.pt"
    policy_t = args.policy or "checkpoints/stage67/latent_bc_s{seed}.pt"
    for seed in seeds:
        rssm = LatentRSSM.from_checkpoint(str(ROOT / rssm_t.format(seed=seed)), device=device)
        policy = load_policy(ROOT / policy_t.format(seed=seed), device)
        for task in tasks:
            spec = TASKS[task]
            out = ROOT / args.out_root / task / f"s{seed}"
            if out.exists():
                print(f"[stage67] skip existing {out.relative_to(ROOT)}")
                continue
            env = make_task_env(task, seed=seed)
            env_spec = infer_env_spec(env)
            low = np.asarray(env_spec.action_low, dtype=np.float32)
            high = np.asarray(env_spec.action_high, dtype=np.float32)
            rows = []
            try:
                for ep in range(args.episodes):
                    reset_seed = args.seed_start + ep
                    random.seed(seed * 100000 + ep * 17 + 531)
                    np.random.seed(seed * 100000 + ep * 17 + 531)
                    torch.manual_seed(seed * 100000 + ep * 17 + 531)
                    state = reset_env(env, seed=reset_seed)
                    h, z, a_prev = rssm.init_state(1, device)
                    ret, length = 0.0, 0
                    while True:
                        obs_t = torch.as_tensor(state, dtype=torch.float32, device=device).reshape(1, -1)
                        h, z_sample, post, _, _, _ = rssm.observe_step(
                            h, z, a_prev, obs_t, torch.zeros_like(a_prev)
                        )
                        z = post.mean
                        with torch.no_grad():
                            action = policy(torch.cat([h, z], dim=-1))[0].detach().cpu().numpy()
                        state, reward, terminated, truncated, _ = step_env_full(
                            env, np.clip(action, low, high)
                        )
                        a_prev = torch.as_tensor(action, dtype=torch.float32, device=device).reshape(1, -1)
                        ret += float(reward)
                        length += 1
                        if terminated or truncated:
                            break
                    rows.append({"task": task, "policy": "latent_bc", "seed": seed, "episode": ep,
                                 "reset_seed": reset_seed, "return": ret, "length": length})
            finally:
                env.close()
            out.mkdir(parents=True, exist_ok=True)
            with (out / "episodes.csv").open("x", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
            returns = np.asarray([r["return"] for r in rows])
            summary = {"task": task, "policy": "latent_bc", "seed": seed, "episodes": args.episodes,
                       "mean_return": float(returns.mean()), "std_return": float(returns.std(ddof=1)),
                       "median_return": float(np.median(returns)),
                       "lt_minus_500": int((returns < -500).sum()),
                       "lt_minus_1000": int((returns < -1000).sum())}
            (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[stage67] {task}/latent_bc/s{seed}: mean={summary['mean_return']:.1f} "
                  f"median={summary['median_return']:.1f} tail500={summary['lt_minus_500']}/{args.episodes}", flush=True)


if __name__ == "__main__":
    main()
