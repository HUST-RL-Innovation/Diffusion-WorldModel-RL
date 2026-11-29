"""Stage6.4: unified task/data/evaluation harness.

Evaluates existing Pendulum policies on the nominal task and controlled OOD
variants, and provides a random/zero baseline on the second task
(MountainCarContinuous-v0).  Every policy uses the same reset seeds and the
same action clipping; per-episode CSVs are written for paired analysis.

This script does not train models and does not modify checkpoints.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs import infer_env_spec, reset_env, step_env_full
from envs.policies import named_heuristic_policy
from envs.task_registry import PENDULUM_OOD_TASKS, TASKS, is_success, make_task_env
from models.behavior_cloning.mlp import MLPBehaviorCloningPolicy
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5 import ResidualWorldModelEnsemble, WorldModelPlanner, differentiable_ddim
from models.stage73 import TD3BCAgent
from models.stage76 import IQLAgent
from scripts.stage5_train_diffusion import build_policy as build_diffusion_policy
from scripts.stage5_train_diffusion import load_trained_policy

DEFAULT_TASKS = ("pendulum",) + PENDULUM_OOD_TASKS + ("mountaincar",)
DEFAULT_POLICIES = ("random", "heuristic", "mlp_bc", "sac", "diffusion_bc", "diffusion_rl", "planner")
PENDULUM_ONLY = {"heuristic", "mlp_bc", "sac", "cql", "td3bc", "iql", "diffusion_bc", "diffusion_rl", "planner"}


def _mountaincar_expert(obs: np.ndarray) -> np.ndarray:
    position, velocity = (float(x) for x in np.asarray(obs, dtype=np.float32).reshape(-1))
    if position < -0.5:
        return np.asarray([1.0], dtype=np.float32)
    return np.asarray([1.0 if velocity >= 0.0 else -1.0], dtype=np.float32)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _load_mlp_bc(device: torch.device) -> MLPBehaviorCloningPolicy:
    ckpt = torch.load(ROOT / "checkpoints/mlp_bc_pendulum.pt", map_location=device, weights_only=False)
    model = MLPBehaviorCloningPolicy(
        int(ckpt["obs_dim"]),
        int(ckpt["action_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        action_low=ckpt["action_low"],
        action_high=ckpt["action_high"],
    ).to(device)
    model.load_state_dict(ckpt["policy_state_dict"])
    model.eval()
    return model


def _load_diffusion_bc(device: torch.device):
    ckpt = torch.load(ROOT / "checkpoints/diffusion_pendulum.pt", map_location=device, weights_only=False)
    source = ckpt["config"]
    cfg = {
        "diffusion": {
            "hidden_dim": int(source["denoiser"]["hidden_dim"]),
            "time_dim": int(source["denoiser"]["time_dim"]),
            "steps": int(source["policy"]["num_diffusion_steps"]),
        }
    }
    dims = (
        int(ckpt["obs_dim"]),
        int(ckpt["action_dim"]),
        np.asarray(ckpt["action_low"], dtype=np.float32),
        np.asarray(ckpt["action_high"], dtype=np.float32),
    )
    policy = build_diffusion_policy(cfg, dims, device)
    policy.load_state_dict(ckpt["policy_state_dict"])
    policy.eval()
    return policy


def build_policy(name: str, task: str, seed: int, device: torch.device, spec) -> Callable[[np.ndarray], np.ndarray] | None:
    """Return a callable policy, or None if the policy is not defined for this task."""
    low = np.asarray(spec.action_low, dtype=np.float32)
    high = np.asarray(spec.action_high, dtype=np.float32)
    rng = np.random.default_rng(seed * 100003 + 7)

    if name == "random":
        return lambda obs: rng.uniform(low, high).astype(np.float32)
    if name == "zero":
        return lambda obs: np.zeros_like(low, dtype=np.float32)

    if task == "mountaincar":
        if name == "heuristic":
            return _mountaincar_expert
        if name == "mlp_bc":
            path = ROOT / f"checkpoints/stage67/mountaincar_mlp_bc_s{seed}.pt"
            if not path.is_file():
                return None
            ckpt = torch.load(path, map_location=device, weights_only=False)
            model = MLPBehaviorCloningPolicy(
                int(ckpt["obs_dim"]), int(ckpt["action_dim"]), hidden_dim=int(ckpt["hidden_dim"]),
                action_low=ckpt["action_low"], action_high=ckpt["action_high"],
            ).to(device)
            model.load_state_dict(ckpt["policy_state_dict"])
            model.eval()
            return lambda obs: model(
                torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1)
            )[0].detach().cpu().numpy()
        if name in {"diffusion_bc", "diffusion_bc_mean", "diffusion_bc_ddim"}:
            path = ROOT / f"checkpoints/stage67/mountaincar_diffusion_s{seed}.pt"
            if not path.is_file():
                return None
            ckpt = torch.load(path, map_location=device, weights_only=False)
            source = ckpt["config"]
            cfg = {"diffusion": {
                "hidden_dim": int(source["denoiser"]["hidden_dim"]),
                "time_dim": int(source["denoiser"]["time_dim"]),
                "steps": int(source["policy"]["num_diffusion_steps"]),
            }}
            dims = (int(ckpt["obs_dim"]), int(ckpt["action_dim"]),
                    np.asarray(ckpt["action_low"]), np.asarray(ckpt["action_high"]))
            policy = build_diffusion_policy(cfg, dims, device)
            policy.load_state_dict(ckpt["policy_state_dict"])
            policy.eval()
            if name == "diffusion_bc_mean":
                return lambda obs: policy.sample_mean(
                    torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1), num_samples=8
                )[0].detach().cpu().numpy()
            if name == "diffusion_bc_ddim":
                return lambda obs: differentiable_ddim(
                    policy, torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1)
                )[0].detach().cpu().numpy()
            return lambda obs: policy.sample(
                torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1)
            )[0].detach().cpu().numpy()
        return None

    if not TASKS[task].is_pendulum:
        return None

    if name == "heuristic":
        return lambda obs: named_heuristic_policy(
            "Pendulum-v1", obs, action_low=low, action_high=high, noise_scale=0.1, rng=rng
        )

    teacher, _ = build_sac_agent_from_checkpoint(
        ROOT / "checkpoints/hybrid/offline_stable_offline.pt", device=device
    )
    if name == "sac":
        return lambda obs: teacher.act(obs, deterministic=True)

    if name == "cql":
        path = ROOT / f"checkpoints/hybrid/stage67_cql_s{seed}_offline.pt"
        if not path.is_file():
            return None
        agent, _ = build_sac_agent_from_checkpoint(path, device=device)
        return lambda obs: agent.act(obs, deterministic=True)

    if name == "td3bc":
        path = ROOT / f"checkpoints/stage73/td3bc_s{seed}.pt"
        if not path.is_file():
            return None
        ckpt = torch.load(path, map_location=device, weights_only=False)
        agent = TD3BCAgent(
            int(ckpt["obs_dim"]), int(ckpt["action_dim"]), ckpt["action_low"], ckpt["action_high"],
            hidden=int(ckpt["hidden"]), device=device,
        )
        agent.actor.load_state_dict(ckpt["actor"])
        agent.q1.load_state_dict(ckpt["q1"]); agent.q2.load_state_dict(ckpt["q2"])
        agent.eval()
        return lambda obs: agent.act(obs, deterministic=True)

    if name == "iql":
        path = ROOT / f"checkpoints/stage76/iql_s{seed}.pt"
        if not path.is_file():
            return None
        ckpt = torch.load(path, map_location=device, weights_only=False)
        agent = IQLAgent(int(ckpt["obs_dim"]), int(ckpt["action_dim"]), ckpt["action_low"],
                         ckpt["action_high"], hidden=int(ckpt["hidden"]), device=device)
        agent.actor.load_state_dict(ckpt["actor"]); agent.eval()
        return lambda obs: agent.act(obs)

    if name == "mlp_bc":
        model = _load_mlp_bc(device)
        return lambda obs: model(
            torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1)
        )[0].detach().cpu().numpy()

    if name == "diffusion_bc":
        policy = _load_diffusion_bc(device)
        return lambda obs: policy.sample(
            torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1)
        )[0].detach().cpu().numpy()

    diffusion_path = ROOT / f"checkpoints/stage5/replicas/{seed}/diffusion_rl.pt"
    if not diffusion_path.is_file():
        return None
    diffusion = load_trained_policy(diffusion_path, {}, teacher, device)

    if name == "diffusion_rl":
        return lambda obs: diffusion.sample(
            torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1)
        )[0].detach().cpu().numpy()

    if name == "planner":
        world_path = ROOT / f"checkpoints/stage5/replicas/{seed}/world_ensemble.pt"
        if not world_path.is_file():
            return None
        world = ResidualWorldModelEnsemble.from_checkpoint(world_path, device=device)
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
        return lambda obs: planner.act(obs, device=device)

    raise ValueError(f"Unknown policy {name!r}")


def evaluate_task_policy(
    task: str,
    policy_name: str,
    seed: int,
    episodes: int,
    device: torch.device,
    out_root: Path,
) -> dict | None:
    spec = TASKS[task]
    env = make_task_env(task, seed=seed)
    try:
        env_spec = infer_env_spec(env)
    except Exception:
        env.close()
        raise
    policy = build_policy(policy_name, task, seed, device, env_spec)
    if policy is None:
        env.close()
        print(f"[stage64] skip {task}/{policy_name}/s{seed}: policy unavailable for task", flush=True)
        return None

    out = out_root / task / policy_name / f"s{seed}"
    if out.exists():
        env.close()
        print(f"[stage64] skip existing {out.relative_to(ROOT)}", flush=True)
        return None
    out.mkdir(parents=True, exist_ok=True)
    low = np.asarray(env_spec.action_low, dtype=np.float32)
    high = np.asarray(env_spec.action_high, dtype=np.float32)
    rows = []
    try:
        for ep in range(episodes):
            reset_seed = spec.eval_seed_start + ep
            _seed_everything(seed * 100000 + ep * 17 + 531)
            state = reset_env(env, seed=reset_seed)
            ret, length = 0.0, 0
            while True:
                action = np.asarray(policy(state), dtype=np.float32).reshape(low.shape)
                state, reward, terminated, truncated, _ = step_env_full(env, np.clip(action, low, high))
                ret += float(reward)
                length += 1
                if terminated or truncated:
                    break
            rows.append(
                {
                    "task": task,
                    "policy": policy_name,
                    "seed": seed,
                    "episode": ep,
                    "reset_seed": reset_seed,
                    "return": ret,
                    "length": length,
                    "success": is_success(task, ret),
                }
            )
    finally:
        env.close()

    with (out / "episodes.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    returns = np.asarray([r["return"] for r in rows], dtype=np.float64)
    summary = {
        "task": task,
        "policy": policy_name,
        "seed": seed,
        "episodes": episodes,
        "mean_return": float(returns.mean()),
        "std_return": float(returns.std(ddof=1)) if episodes > 1 else 0.0,
        "median_return": float(np.median(returns)),
        "lt_minus_500": int((returns < -500).sum()),
        "lt_minus_1000": int((returns < -1000).sum()),
        "success_rate": float(np.mean([bool(r["success"]) for r in rows])) if spec.success_threshold is not None else None,
        "reset_seed_start": spec.eval_seed_start,
        "episodes_count": episodes,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[stage64] {task}/{policy_name}/s{seed}: mean={summary['mean_return']:.1f} "
        f"median={summary['median_return']:.1f} tail500={summary['lt_minus_500']}/{episodes}",
        flush=True,
    )
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    p.add_argument("--policies", default=",".join(DEFAULT_POLICIES))
    p.add_argument("--seeds", default="43,44,45")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-root", default="runs/stage64/eval")
    args = p.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu or submit through Slurm")
    device = torch.device(args.device)
    torch.set_num_threads(1)
    tasks = [x.strip() for x in args.tasks.split(",") if x.strip()]
    policies = [x.strip() for x in args.policies.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    for task in tasks:
        if task not in TASKS:
            raise KeyError(f"unknown task {task!r}")
    out_root = ROOT / args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        for policy in policies:
            if not TASKS[task].is_pendulum and policy in PENDULUM_ONLY:
                if not (task == "mountaincar" and policy in {"heuristic", "mlp_bc", "diffusion_bc", "diffusion_bc_mean", "diffusion_bc_ddim"}):
                    continue
            for seed in seeds:
                evaluate_task_policy(task, policy, seed, args.episodes, device, out_root)


if __name__ == "__main__":
    main()
