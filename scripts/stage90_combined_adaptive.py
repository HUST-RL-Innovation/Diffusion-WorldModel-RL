"""Combined Q-gap + ensemble-disagreement adaptive candidate budget."""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5 import ResidualWorldModelEnsemble, WorldModelPlanner
from scripts.stage5_train_diffusion import load_trained_policy


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--gravity", type=float, default=10.0)
    p.add_argument("--qgap-threshold", type=float, default=0.2)
    p.add_argument("--disagreement-threshold", type=float, default=0.003)
    p.add_argument("--mode", choices=["or", "and"], default="or")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed-start", type=int, default=151000)
    p.add_argument("--out-root", default="runs/stage90/combo_dev")
    args = p.parse_args(argv)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed); torch.set_num_threads(1)
    teacher, _ = build_sac_agent_from_checkpoint(ROOT / "checkpoints/hybrid/offline_stable_offline.pt", device="cpu")
    models = ROOT / f"checkpoints/stage5/replicas/{args.seed}"
    world = ResidualWorldModelEnsemble.from_checkpoint(models / "world_ensemble.pt", device="cpu")
    diff = load_trained_policy(models / "diffusion_rl.pt", {}, teacher, torch.device("cpu"))
    p4 = WorldModelPlanner(world, teacher, diff, candidates=4, horizon=2, source="diffusion",
                           sampler="ddpm", trust_radius=None, bootstrap_weight=args.alpha)
    p32 = WorldModelPlanner(world, teacher, diff, candidates=32, horizon=2, source="diffusion",
                            sampler="ddpm", trust_radius=None, bootstrap_weight=args.alpha)
    env = gym.make("Pendulum-v1", g=args.gravity)
    tag = f"{args.mode}_q{args.qgap_threshold:g}_d{args.disagreement_threshold:g}"
    out = ROOT / args.out_root / f"g{args.gravity:g}" / tag / f"s{args.seed}"
    if out.exists():
        print("skip", out.relative_to(ROOT)); return
    rows = []
    try:
        for ep in range(args.episodes):
            reset_seed = args.seed_start + ep
            obs, _ = env.reset(seed=reset_seed); ret = 0.0; length = 0; ksum = 0; done = False
            while not done:
                obs_t = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
                with torch.no_grad():
                    a_t, _ = teacher.actor.sample(obs_t, deterministic=True, with_logprob=False)
                    qgap = float((teacher.q1(obs_t, a_t) - teacher.q2(obs_t, a_t)).abs().mean())
                    _, _, dis = world.predict(obs_t, a_t)
                    dis = float(dis.mean())
                high_q = qgap > args.qgap_threshold
                high_d = dis > args.disagreement_threshold
                risk = (high_q or high_d) if args.mode == "or" else (high_q and high_d)
                k = 4 if risk else 32
                ksum += k
                planner = p4 if k == 4 else p32
                action = planner.act(obs, device="cpu")
                obs, reward, terminated, truncated, _ = env.step(action)
                done = bool(terminated or truncated); ret += float(reward); length += 1
            rows.append({"seed": args.seed, "gravity": args.gravity, "mode": args.mode,
                         "episode": ep, "reset_seed": reset_seed, "return": ret,
                         "length": length, "mean_k": ksum / max(length, 1)})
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
    summary = {"seed": args.seed, "gravity": args.gravity, "mode": args.mode,
               "episodes": args.episodes, "mean_return": float(returns.mean()),
               "median_return": float(np.median(returns)), "tail500": int((returns < -500).sum()),
               "mean_k": float(np.mean([r["mean_k"] for r in rows]))}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[stage90] g={args.gravity} {tag} s={args.seed} mean={summary['mean_return']:.1f} meanK={summary['mean_k']:.1f}", flush=True)


if __name__ == "__main__":
    main()
