"""Evaluate offline-fitted IQL scoring with paired Walker2d episodes."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

import stage112_walker_closed_loop as previous
import stage112_walker_score_probe as probe
from stage113_eval_fqe import fqe_scores
from stage113_train_fqe import load_fqe


BASELINES = ("direct_iql", "original_plan", "near_iql_plan")
FQE_MODES = ("fqe_q_plan", "fqe_world_plan", "fqe_q_abstain", "fqe_world_abstain")
MODES = (*BASELINES, *FQE_MODES)


def fqe_action(models, fqe, obs, mode, k, noise_seed):
    torch.manual_seed(int(noise_seed))
    pool = probe.candidate_pool(models, obs)[:k]
    abstain = mode.endswith("_abstain")
    if abstain:
        baseline = pool.new_tensor(models.action("iql", obs))
        actions = torch.cat((pool, baseline.reshape(1, -1)), dim=0)
    else:
        actions = pool
    scores = fqe_scores(models, fqe, obs, actions, imagined=mode.startswith("fqe_world"))
    if scores.shape != (len(actions),) or not torch.isfinite(scores).all():
        raise RuntimeError(f"Invalid {mode} candidate scores: shape={tuple(scores.shape)}")
    index = int(scores[:k].argmax())
    if abstain and scores[index] <= scores[k]:
        return baseline.cpu().numpy(), False
    return pool[index].cpu().numpy(), True


@torch.inference_mode()
def evaluate_episode(env, models, fqe, mode, seed, reset_seed, k, max_steps):
    if mode in BASELINES:
        row = previous.evaluate_episode(env, models, mode, seed, reset_seed, k, max_steps)
        row["interventions"] = row["decisions"]
        row["intervention_rate"] = row["interventions"] / row["length"]
        return row

    obs, _ = env.reset(seed=reset_seed)
    # Retain the Stage 11.2 random stream for paired methods and independent shards.
    diffusion_seeds = np.random.default_rng([seed, reset_seed]).integers(
        0, np.iinfo(np.int64).max, size=max_steps, dtype=np.int64,
    )
    start = time.perf_counter()
    interventions = 0
    total = 0.0
    for step, noise_seed in enumerate(diffusion_seeds, start=1):
        action, intervened = fqe_action(models, fqe, obs, mode, k, noise_seed)
        obs, reward, terminated, truncated, _ = env.step(np.asarray(action, dtype=np.float32))
        if not np.isfinite(reward):
            raise RuntimeError(f"Invalid reward for {mode}/{reset_seed} at step {step}: {reward}")
        total += float(reward)
        interventions += int(intervened)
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
        "decisions": step,
        "candidate_pool_size": probe.POOL,
        "candidates_scored": k,
        "elapsed_s": time.perf_counter() - start,
        "interventions": interventions,
        "intervention_rate": interventions / step,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--fqe-checkpoint", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=(43, 44, 45))
    parser.add_argument("--reset-start", type=int, default=240000)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--k", type=int, choices=(4, 32), default=32)
    parser.add_argument("--max-steps", type=int, help="Optional cap for a smoke check")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.episodes < 1 or args.reset_start < 0:
        parser.error("--episodes must be positive and --reset-start must be nonnegative")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if len(set(args.modes)) != len(args.modes):
        parser.error("--modes cannot repeat a mode")
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")

    torch.set_num_threads(1)
    models = probe.load_frozen(args.repo, args.seed)
    fqe = load_fqe(args.fqe_checkpoint, device="cpu")
    env = gym.make("Walker2d-v4")
    rows = []
    try:
        max_steps = env.spec.max_episode_steps
        if args.max_steps is not None:
            max_steps = min(max_steps, args.max_steps)
        for reset_seed in range(args.reset_start, args.reset_start + args.episodes):
            for mode in args.modes:
                row = evaluate_episode(env, models, fqe, mode, args.seed, reset_seed, args.k, max_steps)
                rows.append(row)
                print(f"{mode} seed={args.seed} reset={reset_seed} return={row['return']:.3f} "
                      f"length={row['length']} interventions={row['interventions']}", flush=True)
    finally:
        env.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
