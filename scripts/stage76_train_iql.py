"""Train IQL-style offline baseline on Pendulum."""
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

from models.stage76 import IQLAgent
from utils import load_config, load_transition_batch


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--ref-actor", action="store_true",
                   help="reference IQL extraction: raw adv, clamp100, weighted MSE only")
    p.add_argument("--kostrikov-iql", action="store_true",
                   help="Kostrikov-style IQL: live V for Q-target, EMA Q-target for V/adv, cosine LR")
    p.add_argument("--normalize-rewards", action="store_true",
                   help="D4RL reward normalization by episode-return range")
    p.add_argument("--reward-shift", type=float, default=0.0,
                   help="additive reward shift (use -1.0 for D4RL AntMaze {0,1}->{-1,0})")
    p.add_argument("--gaussian-actor", action="store_true",
                   help="Kostrikov-style Gaussian actor with state-independent log_std; eval uses mean")
    args = p.parse_args(argv)
    cfg = load_config(args.config); seed = int(cfg["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device(args.device)
    data = load_transition_batch(ROOT / cfg["data"]["train"])
    obs = torch.as_tensor(data.obs, dtype=torch.float32)
    act = torch.as_tensor(data.actions, dtype=torch.float32)
    reward_np = data.rewards.astype("float64", copy=True)
    if args.normalize_rewards and data.episode_ids is not None:
        ep_ret = np.array([reward_np[data.episode_ids == e].sum() for e in np.unique(data.episode_ids)])
        lo, hi = float(ep_ret.min()), float(ep_ret.max())
        reward_np = reward_np * (1000.0 / max(hi - lo, 1e-6))
        print(f"[stage76] reward normalization: min={lo:.2f} max={hi:.2f} scale={1000.0/max(hi-lo,1e-6):.4f}", flush=True)
    if args.reward_shift != 0.0:
        reward_np = reward_np + float(args.reward_shift)
        print(f"[stage76] reward shift={args.reward_shift:.3f} new min={reward_np.min():.3f} max={reward_np.max():.3f}", flush=True)
    rew = torch.as_tensor(reward_np, dtype=torch.float32)
    nobs = torch.as_tensor(data.next_obs, dtype=torch.float32)
    term = torch.as_tensor(getattr(data, "terminals", np.zeros_like(data.rewards)), dtype=torch.float32)
    agent = IQLAgent(obs.shape[1], act.shape[1], cfg["action_low"], cfg["action_high"],
                     hidden=int(cfg["training"]["hidden"]), gamma=float(cfg["training"]["gamma"]),
                     tau=float(cfg["training"]["tau"]), beta=float(cfg["training"]["beta"]),
                     lr=float(cfg["training"]["lr"]), device=device, ref_actor=args.ref_actor,
                     kostrikov=args.kostrikov_iql, steps=int(cfg["training"]["steps"]),
                     gaussian_actor=args.gaussian_actor)
    rng = np.random.default_rng(seed); steps = int(cfg["training"]["steps"]); batch = int(cfg["training"]["batch_size"])
    out = ROOT / cfg["output"]; out.parent.mkdir(parents=True, exist_ok=True)
    log = ROOT / cfg["output_dir"] / "training.csv"; log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["step", "q", "v", "actor", "adv", "q_mean", "v_mean"]); w.writeheader()
        for step in range(1, steps + 1):
            ids = torch.as_tensor(rng.integers(0, len(obs), size=batch), dtype=torch.long)
            info = agent.update({"obs": obs[ids], "actions": act[ids], "rewards": rew[ids],
                                 "next_obs": nobs[ids], "terminals": term[ids]})
            if step % 500 == 0 or step == steps:
                w.writerow({"step": step, **info}); f.flush()
                print(f"[stage76] {step}/{steps} q={info['q']:.3f} v={info['v']:.3f} "
                      f"actor={info['actor']:.4f} qm={info['q_mean']:.2f} vm={info['v_mean']:.2f}", flush=True)
    torch.save({**agent.checkpoint(), "config": cfg, "seed": seed}, out)
    try:
        shown = out.relative_to(ROOT)
    except ValueError:
        shown = out
    print(f"[stage76] saved {shown}")


if __name__ == "__main__":
    main()
