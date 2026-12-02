"""Protocol v2: nested candidate pools for Pendulum planner cells.

All K values are prefixes of one 32-candidate pool.  Selectors:
- model: score first K with world model + terminal Q, take argmax
- random: choose uniformly from eligible first K
- subset_model: choose random K of the 32 and model-select within it
"""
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
from models.stage5 import ResidualWorldModelEnsemble
from models.stage5.policy import imagined_value
from scripts.stage5_train_diffusion import load_trained_policy


def proposal_pool(world, teacher, diffusion, obs_t, source, pool=32, sac_noise=0.25):
    if source == "diffusion":
        return diffusion.sample_many(obs_t, num_samples=pool)
    low = torch.as_tensor(teacher.actor.action_low, dtype=torch.float32)
    high = torch.as_tensor(teacher.actor.action_high, dtype=torch.float32)
    a, _ = teacher.actor.sample(obs_t.repeat(pool, 1), deterministic=True, with_logprob=False)
    a = a.reshape(1, pool, -1)
    noise = torch.randn_like(a) * sac_noise * (high - low)
    noise[:, 0] = 0.0
    return (a + noise).clamp(min=low, max=high)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--gravity", type=float, default=10.0)
    p.add_argument("--source", choices=["diffusion", "sac"], required=True)
    p.add_argument("--trust", default="none")
    p.add_argument("--candidates", type=int, required=True)
    p.add_argument("--selector", choices=["model", "random", "subset_model"], default="model")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--pool", type=int, default=32)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed-start", type=int, default=150000)
    p.add_argument("--out-root", default="runs/stage102/protocol_v2")
    args = p.parse_args(argv)
    trust = None if args.trust == "none" else float(args.trust)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed); torch.set_num_threads(1)
    teacher, _ = build_sac_agent_from_checkpoint(ROOT / "checkpoints/hybrid/offline_stable_offline.pt", device="cpu")
    models = ROOT / f"checkpoints/stage5/replicas/{args.seed}"
    world = ResidualWorldModelEnsemble.from_checkpoint(models / "world_ensemble.pt", device="cpu")
    diffusion = None
    if args.source == "diffusion":
        diffusion = load_trained_policy(models / "diffusion_rl.pt", {}, teacher, torch.device("cpu"))
    env = gym.make("Pendulum-v1", g=args.gravity)
    tag = f"{args.source}_trust{args.trust}_K{args.candidates}_{args.selector}"
    out = ROOT / args.out_root / f"g{args.gravity:g}" / tag / f"s{args.seed}"
    if out.exists():
        print("skip", out.relative_to(ROOT)); return
    rows = []
    try:
        for ep in range(args.episodes):
            reset_seed = args.seed_start + ep
            obs, _ = env.reset(seed=reset_seed); ret = 0.0; length = 0; done = False
            while not done:
                obs_t = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
                with torch.no_grad():
                    pool = proposal_pool(world, teacher, diffusion, obs_t, args.source, args.pool)[0]  # [P,A]
                    anchor = pool[0]
                    if args.selector == "subset_model":
                        rest = torch.randperm(len(pool) - 1) + 1
                        idx = torch.cat([torch.zeros(1, dtype=torch.long), rest[:args.candidates - 1]])
                    else:
                        idx = torch.arange(args.candidates)
                    cand = pool[idx]
                    dist = (cand - anchor).abs().amax(dim=-1)
                    valid = torch.ones(len(cand), dtype=torch.bool)
                    if trust is not None:
                        valid = dist <= trust + 1e-7
                    valid[0] = True
                    if args.selector in {"model", "subset_model"}:
                        rep = obs_t.repeat(len(cand), 1)
                        vals, _ = imagined_value(rep, cand, world, teacher, 0.99, 2, 1.0,
                                                 bootstrap_weight=args.alpha, q_gap_penalty=0.0)
                        vals = vals.masked_fill(~valid, -torch.inf)
                        action = cand[int(vals.argmax().item())].numpy()
                    else:
                        choices = torch.nonzero(valid, as_tuple=False).reshape(-1)
                        action = cand[int(choices[torch.randint(len(choices), (1,)).item()])].numpy()
                obs, reward, terminated, truncated, _ = env.step(action)
                done = bool(terminated or truncated); ret += float(reward); length += 1
            rows.append({"seed": args.seed, "gravity": args.gravity, "source": args.source,
                         "trust": args.trust, "candidates": args.candidates, "selector": args.selector,
                         "episode": ep, "reset_seed": reset_seed, "return": ret, "length": length})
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
    summary = {"seed": args.seed, "gravity": args.gravity, "source": args.source, "trust": args.trust,
               "candidates": args.candidates, "selector": args.selector, "episodes": args.episodes,
               "mean_return": float(returns.mean()), "median_return": float(np.median(returns)),
               "tail500": int((returns < -500).sum())}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[stage102] g={args.gravity} {tag} s={args.seed} mean={summary['mean_return']:.1f}", flush=True)


if __name__ == "__main__":
    main()
