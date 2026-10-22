"""Stage6.3-B: inference-only planner factorial.

Questions
---------
1. Does the hard trust region matter?  (trust_radius = None vs 1.0)
2. Does the world-model score matter beyond conservatism?
   (world_full vs q_only vs reward_only vs random within the same trust set)
3. Does planning help a strong base policy?  (diffusion vs SAC source)
4. Does the warm-started diffusion policy change the planner result?
   (warm diffusion + base world/SAC)

Design
------
For every seed we evaluate the same 18 cells on the same 100 reset seeds:
  base in {diffusion, sac}
  score in {world_full, q_only, reward_only, random}
  trust in {None, 1.0}
plus a `first` no-ranking control and a `warm` planner.

All cells for a given base share the same candidate RNG stream per episode, so
score/trust comparisons are paired at the candidate-set level.  Different
bases obviously generate different candidates.

This script does NOT train anything and does NOT modify checkpoints.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs import infer_env_spec, make_env_from_config, reset_env, step_env_full
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5 import ResidualWorldModelEnsemble, WorldModelPlanner
from scripts.stage5_train_diffusion import load_trained_policy

EVAL_SEED = 101000
EPISODES = 100
CANDIDATES = 4
HORIZON = 2
GAMMA = 0.99


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


@torch.no_grad()
def select_random(planner: WorldModelPlanner, obs: torch.Tensor):
    """Random admissible candidate, with the same trust mask/fallback as the planner."""
    candidates = planner.propose(obs)
    b, k, _ = candidates.shape
    scores = torch.rand((b, k), device=obs.device)
    if planner.trust_radius is not None:
        shift = (candidates - candidates[:, :1, :]).abs().amax(dim=-1)
        admissible = shift <= planner.trust_radius + 1e-7
        admissible[:, 0] = True
        scores = scores.masked_fill(~admissible, -torch.inf)
    idx = scores.argmax(dim=-1)
    picked = candidates[torch.arange(b, device=obs.device), idx]
    return picked, {
        "selected_index_mean": float(idx.float().mean().item()),
        "predicted_score": 0.0,
        "uncertainty": 0.0,
    }


def cell_specs(has_warm: bool):
    specs = []
    for base in ("diffusion", "sac"):
        for score in ("world_full", "q_only", "reward_only", "random"):
            for trust in (None, 1.0):
                specs.append({"base": base, "score": score, "trust": trust})
    specs.append({"base": "diffusion", "score": "first", "trust": None})
    if has_warm:
        specs.append({"base": "warm", "score": "world_full", "trust": 1.0})
    return specs


def cell_name(spec: dict) -> str:
    trust = "none" if spec["trust"] is None else f"{spec['trust']:.2f}"
    return f"{spec['base']}__{spec['score']}__trust{trust}"


def resolve_warm(seed: int, override: str | None) -> Path | None:
    candidates = []
    if override:
        candidates.append(ROOT / override)
    candidates += [
        ROOT / f"checkpoints/stage63/c_qnorm/s{seed}/warm_diffusion.pt",
        ROOT / f"checkpoints/stage61/conservative_full/s{seed}/warm_diffusion.pt",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True, choices=(43, 44, 45))
    p.add_argument("--episodes", type=int, default=EPISODES)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", default=None)
    p.add_argument("--warm-diffusion", default=None)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    if args.episodes < 1:
        raise ValueError("--episodes must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; submit through Slurm on an L40 node")
    device = torch.device(args.device)
    torch.set_num_threads(1)
    seed = int(args.seed)
    episodes = 2 if args.smoke else int(args.episodes)
    out = Path(args.output) if args.output else ROOT / f"runs/stage63/b/s{seed}"
    if args.smoke:
        out = out / "smoke"
    out.mkdir(parents=True, exist_ok=True)

    teacher, _ = build_sac_agent_from_checkpoint(
        ROOT / "checkpoints/hybrid/offline_stable_offline.pt", device=device
    )
    world = ResidualWorldModelEnsemble.from_checkpoint(
        ROOT / f"checkpoints/stage5/replicas/{seed}/world_ensemble.pt", device=device
    )
    diffusion = load_trained_policy(
        ROOT / f"checkpoints/stage5/replicas/{seed}/diffusion_rl.pt", {}, teacher, device
    )
    warm_path = resolve_warm(seed, args.warm_diffusion)
    warm = load_trained_policy(warm_path, {}, teacher, device) if warm_path is not None else None
    print(f"[stage63b] seed={seed} warm={warm_path} episodes={episodes}", flush=True)

    specs = cell_specs(warm is not None)
    policies = {
        "diffusion": diffusion,
        "warm": warm,
        "sac": None,
    }
    for spec in specs:
        name = cell_name(spec)
        csv_path = out / f"episodes_{name}.csv"
        json_path = out / f"summary_{name}.json"
        if csv_path.exists() or json_path.exists():
            print(f"[stage63b] skip existing cell {name}", flush=True)
            continue
        base = spec["base"]
        source = "sac" if base == "sac" else "diffusion"
        policy_obj = policies[base]
        planner = WorldModelPlanner(
            world,
            teacher,
            policy_obj,
            candidates=CANDIDATES,
            horizon=HORIZON,
            gamma=GAMMA,
            uncertainty_weight=0.0 if spec["score"] == "reward_only" else 1.0,
            source=source,
            sampler="ddpm",
            score_mode=spec["score"] if spec["score"] in ("world_full", "q_only", "reward_only", "first") else "world_full",
            trust_radius=spec["trust"],
        )
        rows = []
        env = make_env_from_config({"id": "Pendulum-v1", "horizon": 200}, seed=seed)
        try:
            spec_env = infer_env_spec(env)
            low = np.asarray(spec_env.action_low, dtype=np.float32)
            high = np.asarray(spec_env.action_high, dtype=np.float32)
            for ep in range(episodes):
                reset_seed = EVAL_SEED + ep
                _seed_everything(900000 + reset_seed * 17)
                state = reset_env(env, seed=reset_seed)
                ret = 0.0
                length = 0
                idx_means, unc_means, score_means = [], [], []
                for _ in range(200):
                    obs_t = torch.as_tensor(state, dtype=torch.float32, device=device).reshape(1, -1)
                    if spec["score"] == "random":
                        action_t, info = select_random(planner, obs_t)
                    else:
                        action_t, info = planner.select(obs_t)
                    action = action_t[0].detach().cpu().numpy().astype(np.float32)
                    state, reward, terminated, truncated, _ = step_env_full(
                        env, np.clip(action, low, high)
                    )
                    ret += float(reward)
                    length += 1
                    idx_means.append(float(info.get("selected_index_mean", 0.0)))
                    unc_means.append(float(info.get("uncertainty", 0.0)))
                    score_means.append(float(info.get("predicted_score", 0.0)))
                    if terminated or truncated:
                        break
                rows.append(
                    {
                        "cell": name,
                        "base": base,
                        "score": spec["score"],
                        "trust": "none" if spec["trust"] is None else f"{spec['trust']:.2f}",
                        "seed": seed,
                        "episode": ep,
                        "reset_seed": reset_seed,
                        "return": ret,
                        "length": length,
                        "mean_selected_index": float(np.mean(idx_means)) if idx_means else 0.0,
                        "mean_uncertainty": float(np.mean(unc_means)) if unc_means else 0.0,
                        "mean_predicted_score": float(np.mean(score_means)) if score_means else 0.0,
                    }
                )
        finally:
            env.close()

        with csv_path.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        returns = np.asarray([r["return"] for r in rows], dtype=np.float64)
        summary = {
            "cell": name,
            "base": base,
            "score": spec["score"],
            "trust": "none" if spec["trust"] is None else spec["trust"],
            "seed": seed,
            "episodes": episodes,
            "mean_return": float(returns.mean()),
            "std_return": float(returns.std(ddof=1)) if episodes > 1 else 0.0,
            "median_return": float(np.median(returns)),
            "lt_minus_500": int((returns < -500).sum()),
            "lt_minus_1000": int((returns < -1000).sum()),
            "mean_selected_index": float(np.mean([r["mean_selected_index"] for r in rows])),
            "mean_uncertainty": float(np.mean([r["mean_uncertainty"] for r in rows])),
        }
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[stage63b] {name}: mean={summary['mean_return']:.2f} "
            f"median={summary['median_return']:.2f} tail500={summary['lt_minus_500']}/{episodes}",
            flush=True,
        )


if __name__ == "__main__":
    main()
