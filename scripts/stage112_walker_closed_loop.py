"""Compare frozen Walker2d scorers on paired closed-loop evaluation episodes."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

import stage112_walker_score_probe as probe


DIRECT_POLICIES = {
    "direct_iql": "iql",
    "direct_td3bc": "td3bc",
}
IMAGINED_SCORERS = {
    "original_plan": ("td3bc", "td3bc"),
    "matched_iql_plan": ("iql", "iql"),
}
NATIVE_SCORERS = {
    "native_iql_plan": "iql",
    "native_td3bc_plan": "td3bc",
}
DEFAULT_MODES = ("direct_iql", "original_plan", "matched_iql_plan")
MODES = (*DIRECT_POLICIES, *IMAGINED_SCORERS, *NATIVE_SCORERS, "near_iql_plan")


def planned_action(models, obs, mode, k, noise_seed):
    # Each paired mode uses the same diffusion innovations at the same episode step.
    # The states, and hence the conditional action pools, can diverge across modes.
    torch.manual_seed(int(noise_seed))
    pool = probe.candidate_pool(models, obs)[:k]
    if mode in IMAGINED_SCORERS:
        actor, critic = IMAGINED_SCORERS[mode]
        scores = probe.score_candidates(models, obs, pool, actor, critic)
    elif mode in NATIVE_SCORERS:
        scores = probe.native_q(models, obs, pool, NATIVE_SCORERS[mode])
    else:
        anchor = pool.new_tensor(models.action("iql", obs))
        scores = -(pool - anchor).square().sum(dim=-1)
    if scores.shape != (k,) or not torch.isfinite(scores).all():
        raise RuntimeError(f"Invalid {mode} candidate scores: shape={tuple(scores.shape)}")
    return pool[int(scores.argmax())].cpu().numpy()


@torch.inference_mode()
def evaluate_episode(env, models, mode, seed, reset_seed, k, max_steps):
    obs, _ = env.reset(seed=reset_seed)
    planner = mode not in DIRECT_POLICIES
    diffusion_seeds = np.random.default_rng([seed, reset_seed]).integers(
        0, np.iinfo(np.int64).max, size=max_steps, dtype=np.int64
    )
    total = 0.0
    terminated = truncated = False
    start = time.perf_counter()
    for step, noise_seed in enumerate(diffusion_seeds, start=1):
        if planner:
            action = planned_action(models, obs, mode, k, noise_seed)
        else:
            action = models.action(DIRECT_POLICIES[mode], obs)
        obs, reward, terminated, truncated, _ = env.step(np.asarray(action, dtype=np.float32))
        if not np.isfinite(reward):
            raise RuntimeError(f"Invalid reward for {mode}/{reset_seed} at step {step}: {reward}")
        total += float(reward)
        if terminated or truncated:
            break
    return {
        "mode": mode,
        "seed": seed,
        "reset_seed": reset_seed,
        "return": total,
        "length": step,
        "terminated": int(terminated),
        "truncated": int(truncated),
        "capped_by_runner": int(not (terminated or truncated)),
        "decisions": step if planner else 0,
        "candidate_pool_size": 32 if planner else 0,
        "candidates_scored": k if planner else 0,
        "elapsed_s": time.perf_counter() - start,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--reset-start", type=int, default=230000)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--k", choices=(4, 32), type=int, default=32)
    parser.add_argument("--max-steps", type=int, help="Optional cap for a smoke check")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=DEFAULT_MODES)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.episodes < 1 or args.seed < 0 or args.reset_start < 0:
        parser.error("--episodes must be positive and seeds must be nonnegative")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if len(set(args.modes)) != len(args.modes):
        parser.error("--modes cannot repeat a mode")
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")

    torch.set_num_threads(1)
    models = probe.load_frozen(args.repo, args.seed)
    env = gym.make("Walker2d-v4")
    rows = []
    try:
        max_steps = env.spec.max_episode_steps
        if args.max_steps is not None:
            max_steps = min(max_steps, args.max_steps)
        for reset_seed in range(args.reset_start, args.reset_start + args.episodes):
            for mode in args.modes:
                row = evaluate_episode(env, models, mode, args.seed, reset_seed, args.k, max_steps)
                rows.append(row)
                print(f"{mode} seed={args.seed} reset={reset_seed} "
                      f"return={row['return']:.3f} length={row['length']} "
                      f"seconds={row['elapsed_s']:.2f}", flush=True)
    finally:
        env.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
