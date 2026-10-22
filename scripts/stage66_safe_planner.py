"""Stage6.6: risk-aware fallback around the trust-region diffusion planner.

At each step the planner selects among K diffusion candidates.  If the selected
candidate's ensemble disagreement exceeds a threshold, execute the frozen SAC
actor instead.  This is an inference-only safety mechanism: it does not retrain
the diffusion policy or the world model.

The threshold is tuned on a separate dev seed band (121000+) and reported on the
Stage6.4 final band (120000+).
"""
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
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5 import ResidualWorldModelEnsemble, WorldModelPlanner
from scripts.stage5_train_diffusion import load_trained_policy

DEFAULT_TASKS = ("pendulum",) + PENDULUM_OOD_TASKS
DEFAULT_THRESHOLDS = (0.0005, 0.001, 0.002, 0.003, 0.005, 0.01)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def build_models(seed: int, device: torch.device):
    teacher, _ = build_sac_agent_from_checkpoint(
        ROOT / "checkpoints/hybrid/offline_stable_offline.pt", device=device
    )
    world = ResidualWorldModelEnsemble.from_checkpoint(
        ROOT / f"checkpoints/stage5/replicas/{seed}/world_ensemble.pt", device=device
    )
    diffusion = load_trained_policy(
        ROOT / f"checkpoints/stage5/replicas/{seed}/diffusion_rl.pt", {}, teacher, device
    )
    planner = WorldModelPlanner(
        world,
        teacher,
        diffusion,
        candidates=4,
        horizon=2,
        gamma=0.99,
        uncertainty_weight=1.0,
        source="diffusion",
        sampler="ddpm",
        score_mode="world_full",
        trust_radius=1.0,
    )
    return teacher, planner


def run_policy(task: str, policy: str, threshold: float | None, seed: int, episodes: int,
               seed_start: int, device: torch.device, teacher, planner, out: Path):
    spec = TASKS[task]
    env = make_task_env(task, seed=seed)
    env_spec = infer_env_spec(env)
    low = np.asarray(env_spec.action_low, dtype=np.float32)
    high = np.asarray(env_spec.action_high, dtype=np.float32)
    rows = []
    fallbacks = 0
    uncertainties = []
    try:
        for ep in range(episodes):
            reset_seed = seed_start + ep
            seed_all(seed * 100000 + ep * 17 + 531)
            state = reset_env(env, seed=reset_seed)
            ret, length = 0.0, 0
            while True:
                if policy == "sac":
                    action = teacher.act(state, deterministic=True)
                elif policy == "planner":
                    action = planner.act(state, device=device)
                elif policy == "safe":
                    obs_t = torch.as_tensor(state, dtype=torch.float32, device=device).reshape(1, -1)
                    action_t, info = planner.select(obs_t)
                    unc = float(info.get("uncertainty", 0.0))
                    uncertainties.append(unc)
                    if threshold is not None and unc > threshold:
                        action = teacher.act(state, deterministic=True)
                        fallbacks += 1
                    else:
                        action = action_t[0].detach().cpu().numpy()
                else:
                    raise ValueError(policy)
                state, reward, terminated, truncated, _ = step_env_full(
                    env, np.clip(np.asarray(action, dtype=np.float32), low, high)
                )
                ret += float(reward)
                length += 1
                if terminated or truncated:
                    break
            rows.append(
                {
                    "task": task,
                    "policy": policy,
                    "threshold": "none" if threshold is None else threshold,
                    "seed": seed,
                    "episode": ep,
                    "reset_seed": reset_seed,
                    "return": ret,
                    "length": length,
                    "fallback": int(fallbacks),
                }
            )
    finally:
        env.close()
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "episodes.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    returns = np.asarray([r["return"] for r in rows])
    summary = {
        "task": task,
        "policy": policy,
        "threshold": threshold,
        "seed": seed,
        "episodes": episodes,
        "mean_return": float(returns.mean()),
        "std_return": float(returns.std(ddof=1)),
        "median_return": float(np.median(returns)),
        "lt_minus_500": int((returns < -500).sum()),
        "lt_minus_1000": int((returns < -1000).sum()),
        "fallback_rate": float(fallbacks / max(1, episodes * 200)),
        "mean_uncertainty": float(np.mean(uncertainties)) if uncertainties else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[stage66] {task}/{policy}/s{seed}: mean={summary['mean_return']:.1f} "
        f"median={summary['median_return']:.1f} tail500={summary['lt_minus_500']}/{episodes} "
        f"fallback={summary['fallback_rate']:.4f}",
        flush=True,
    )
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    p.add_argument("--seeds", default="43")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed-start", type=int, default=120000)
    p.add_argument("--thresholds", default=",".join(str(x) for x in DEFAULT_THRESHOLDS))
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-root", default="runs/stage66/eval")
    args = p.parse_args(argv)
    tasks = [x.strip() for x in args.tasks.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    thresholds = [float(x) for x in args.thresholds.split(",") if x.strip()]
    device = torch.device(args.device)
    torch.set_num_threads(1)
    out_root = ROOT / args.out_root
    for seed in seeds:
        teacher, planner = build_models(seed, device)
        for task in tasks:
            specs = [("planner", None), ("sac", None)] + [
                (f"safe_{t:g}", t) for t in thresholds
            ]
            for policy, threshold in specs:
                out = out_root / task / policy / f"s{seed}"
                if out.exists():
                    print(f"[stage66] skip existing {out.relative_to(ROOT)}", flush=True)
                    continue
                run_policy(
                    task, "safe" if policy.startswith("safe_") else policy,
                    threshold, seed, args.episodes, args.seed_start, device,
                    teacher, planner, out,
                )


if __name__ == "__main__":
    main()
