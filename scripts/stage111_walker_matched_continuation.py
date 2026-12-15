"""Audit a frozen Walker2d action pool under matched continuation policies."""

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


GROUPS = ("td3bc_visited", "planner_visited")
AUDIT_STEPS = (0, 5, 15, 30)
GAMMA = 0.99
HORIZON = 80
POOL = 32


def replay(env, reset_seed, action_prefix):
    obs, _ = env.reset(seed=reset_seed)
    for action in action_prefix:
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            raise RuntimeError(f"Replay stopped before the audit state for reset {reset_seed}")
    return obs


def branch(env, policy, reset_seed, action_prefix, first_action):
    obs = replay(env, reset_seed, action_prefix)
    action = first_action if first_action is not None else policy(obs)
    total = 0.0
    for t in range(HORIZON):
        if t:
            action = policy(obs)
        obs, reward, terminated, truncated, _ = env.step(np.asarray(action, dtype=np.float32))
        total += GAMMA ** t * reward
        if terminated or truncated:
            break
    return float(total), t + 1, bool(terminated), bool(truncated)


def collect_groups(env, teacher_policy, planner, episodes, states):
    groups = {}
    for group in GROUPS:
        snapshots = []
        for ep in range(episodes):
            reset_seed = 200000 + ep
            obs, _ = env.reset(seed=reset_seed)
            action_prefix = []
            for step in range(100):
                if step in AUDIT_STEPS:
                    snapshots.append((reset_seed, list(action_prefix), np.asarray(obs, dtype=np.float32).copy()))
                action = teacher_policy(obs) if group == "td3bc_visited" else planner.act(obs, device="cpu")
                action = np.asarray(action, dtype=np.float32)
                obs, _, terminated, truncated, _ = env.step(action)
                action_prefix.append(action)
                if terminated or truncated:
                    break
        if len(snapshots) < states:
            raise RuntimeError(f"{group} collected {len(snapshots)} states but {states} were requested")
        groups[group] = snapshots[:states]
    return groups


def read_archive(path):
    if path is None:
        return {}
    with path.open(encoding="utf-8", newline="") as file:
        return {(r["group"], int(r["state"])): r for r in csv.DictReader(file)}


def verify_archive(archive, group, state, td3_returns, iql_baseline, chosen4, chosen32, tolerance):
    old = archive[group, state]
    baseline = td3_returns[-1]
    candidates = td3_returns[:-1]
    recalculated = {
        "baseline_long": baseline,
        "iql_long": iql_baseline,
        "pred4_vs_baseline": candidates[chosen4] - baseline,
        "pred32_vs_baseline": candidates[chosen32] - baseline,
        "oracle_vs_baseline": max(candidates) - baseline,
    }
    errors = {key: abs(value - float(old[key])) for key, value in recalculated.items()}
    if max(errors.values()) > tolerance:
        raise RuntimeError(f"Stage105 archive parity failed at {group}/{state}: {errors}")
    return max(errors.values())


@torch.no_grad()
def run(args):
    root = args.repo.resolve()
    sys.path.insert(0, str(root))
    from scripts import stage105_walker_audit as old

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(1)
    teacher = old.load_teacher(root / f"checkpoints/stage104/td3bc_walker_s{args.seed}.pt")
    world = old.ResidualWorldModelEnsemble.from_checkpoint(
        str(root / f"checkpoints/stage104/world_walker_s{args.seed}.pt"), device="cpu"
    )
    diffusion = old.load_diff(root / f"checkpoints/stage104/diffusion_bc_walker_s{args.seed}.pt")
    iql = old.load_iql(root / f"checkpoints/stage107/iql_walker_s{args.seed}.pt")
    planner = old.WorldModelPlanner(
        world, teacher, diffusion, candidates=4, horizon=2, source="diffusion",
        sampler="ddpm", trust_radius=None,
    )
    def teacher_policy(obs):
        return old.teacher_action(teacher, obs)

    continuation = {"td3bc": teacher_policy, "iql": iql.act}
    archive = read_archive(args.archived)
    env = gym.make("Walker2d-v4")
    rows = []
    parity_error = 0.0
    replay_error = 0.0
    try:
        groups = collect_groups(env, teacher_policy, planner, args.episodes, args.states)
        for group, items in groups.items():
            for index, (reset_seed, prefix, obs) in enumerate(items):
                obs_t = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
                pool = diffusion.sample_many(obs_t, num_samples=POOL)[0]
                if index >= args.limit_per_group:
                    # Preserve the archived candidate RNG stream in the second group.
                    continue
                screen, _ = old.imagined_value(obs_t.repeat(POOL, 1), pool, world, teacher, GAMMA, 2, 1.0)
                scores = screen.cpu().numpy()
                if not torch.isfinite(pool).all() or not np.isfinite(scores).all():
                    raise RuntimeError(f"Invalid candidates or scores at {group}/{index}")
                chosen4, chosen32 = int(scores[:4].argmax()), int(scores.argmax())
                actions = list(pool.cpu().numpy()) + [None]
                reconstructed = replay(env, reset_seed, prefix)
                error = float(np.max(np.abs(reconstructed - obs)))
                replay_error = max(replay_error, error)
                if not np.isfinite(error) or error > args.replay_tolerance:
                    raise RuntimeError(f"Replay mismatch at {group}/{index}: {error}")
                returns = {}
                for name, policy in continuation.items():
                    returns[name] = []
                    for candidate_index, action in enumerate(actions):
                        ret, length, terminated, truncated = branch(env, policy, reset_seed, prefix, action)
                        returns[name].append(ret)
                        rows.append({
                            "seed": args.seed,
                            "group": group,
                            "state": index,
                            "reset_seed": reset_seed,
                            "trajectory_id": f"{group}:{reset_seed}",
                            "step": len(prefix),
                            "continuation": name,
                            "candidate_index": candidate_index if action is not None else -1,
                            "is_baseline": int(action is None),
                            "first_action": json.dumps(
                                action.tolist() if action is not None else np.asarray(policy(reconstructed)).tolist(),
                                separators=(",", ":"),
                            ),
                            "score": float(scores[candidate_index]) if action is not None else "",
                            "picked_k4": int(candidate_index == chosen4),
                            "picked_k32": int(candidate_index == chosen32),
                            "return_80": ret,
                            "length": length,
                            "terminated": int(terminated),
                            "truncated": int(truncated),
                            "replay_error": error,
                        })
                if archive:
                    parity_error = max(parity_error, verify_archive(
                        archive, group, index, returns["td3bc"], returns["iql"][-1], chosen4, chosen32,
                        args.parity_tolerance,
                    ))
            print(f"{group}: completed {min(args.limit_per_group, len(items))} matched states", flush=True)
    finally:
        env.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"seed={args.seed} max_replay_error={replay_error:.3e} "
        f"max_archive_parity_error={parity_error:.3e} branches={len(rows)} file={args.out}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(43, 44, 45), default=43)
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--states", type=int, default=18)
    parser.add_argument("--limit-per-group", type=int, default=18)
    parser.add_argument("--archived", type=Path)
    parser.add_argument("--replay-tolerance", type=float, default=1e-6)
    parser.add_argument("--parity-tolerance", type=float, default=5e-4)
    args = parser.parse_args()
    if min(args.episodes, args.states, args.limit_per_group) < 1:
        parser.error("episode and state counts must be positive")
    if not all(np.isfinite(t) and t >= 0 for t in (args.replay_tolerance, args.parity_tolerance)):
        parser.error("parity and replay tolerances must be finite and nonnegative")
    if args.archived and (args.states != 18 or args.episodes != 6):
        parser.error("Stage105 parity requires 18 sampled states and 6 generated trajectories")
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    run(args)


if __name__ == "__main__":
    main()
