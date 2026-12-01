"""LunarLander trust-region SAC planner: candidate-count scan."""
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
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--candidates", type=int, required=True)
    p.add_argument("--sac-noise", type=float, default=0.25)
    p.add_argument("--trust", type=float, default=0.25)
    p.add_argument("--horizon", type=int, default=4)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed-start", type=int, default=150000)
    p.add_argument("--out-root", default="runs/stage96/lunar_sac_trust_k")
    args = p.parse_args(argv)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed); torch.set_num_threads(1)
    device = "cpu"
    teacher = build_sac_agent_from_checkpoint(ROOT / "checkpoints/stage74/sac_lunar_s43.pt", device=device)[0]
    world = ResidualWorldModelEnsemble.from_checkpoint(str(ROOT / f"checkpoints/stage75/lunar_world_s{args.seed}.pt"), device=device)
    planner = WorldModelPlanner(world, teacher, None, candidates=args.candidates, horizon=args.horizon,
                                source="sac", sac_noise=args.sac_noise, trust_radius=args.trust)
    env = make_env_from_config({"id": "LunarLanderContinuous-v3", "horizon": 1000}, seed=args.seed)
    spec = infer_env_spec(env)
    out = ROOT / args.out_root / f"K{args.candidates}" / f"s{args.seed}"
    if out.exists():
        print("skip", out.relative_to(ROOT)); return
    rows = []
    try:
        for ep in range(args.episodes):
            reset_seed = args.seed_start + ep
            random.seed(args.seed * 100000 + ep * 31 + 23); np.random.seed(args.seed * 100000 + ep * 31 + 23); torch.manual_seed(args.seed * 100000 + ep * 31 + 23)
            obs = reset_env(env, seed=reset_seed); ret = 0.0; length = 0; done = False
            while not done:
                action = planner.act(obs, device=device)
                obs, reward, terminated, truncated, _ = step_env_full(env, np.clip(action, spec.action_low, spec.action_high))
                done = bool(terminated or truncated); ret += float(reward); length += 1
            rows.append({"seed": args.seed, "candidates": args.candidates, "episode": ep,
                         "reset_seed": reset_seed, "return": ret, "length": length})
    finally:
        env.close()
    for _ in range(3):
        try:
            out.mkdir(parents=True, exist_ok=True); break
        except FileExistsError:
            if out.is_dir(): break
    with (out / "episodes.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    returns = np.asarray([r["return"] for r in rows])
    summary = {"seed": args.seed, "candidates": args.candidates, "trust": args.trust,
               "sac_noise": args.sac_noise, "episodes": args.episodes,
               "mean_return": float(returns.mean()), "median_return": float(np.median(returns)),
               "success_rate": float((returns >= 200).mean()), "tail500": int((returns < -500).sum())}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[stage96] lunar K={args.candidates} trust={args.trust} s={args.seed} "
          f"mean={summary['mean_return']:.1f} succ={summary['success_rate']:.0%}", flush=True)


if __name__ == "__main__":
    main()
