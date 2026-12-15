"""Evaluate frozen Walker2d scorers on shared pools and matched true continuations."""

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


POLICIES = ("td3bc", "iql")
GROUPS = ("td3bc_visited", "iql_visited", "planner_visited")
SCORE_PAIRS = tuple((actor, critic) for actor in POLICIES for critic in POLICIES)
AUDIT_STEPS = (5, 15, 30)
GAMMA = 0.99
HORIZON = 80
POOL = 32


class RolloutAdapter:
    """Share the original score implementation while varying actor and twin Q."""

    def __init__(self, actor, critic):
        self.actor = actor
        self.q1 = critic.q1
        self.q2 = critic.q2


class FrozenModels:
    def __init__(self, audit, world, diffusion, td3bc, iql_agent):
        self.world = world
        self.diffusion = diffusion
        self.td3bc = td3bc
        self.iql = audit.TeacherAdapter(iql_agent)
        self.policies = {"td3bc": self.td3bc, "iql": self.iql}
        self.rollouts = {
            (actor, critic): RolloutAdapter(self.policies[actor].actor, self.policies[critic])
            for actor, critic in SCORE_PAIRS
        }
        self.imagined_value = audit.imagined_value
        self.planner = audit.WorldModelPlanner(
            world, td3bc, diffusion, candidates=4, horizon=2, source="diffusion",
            sampler="ddpm", trust_radius=None,
        )
        self.teacher_action = audit.teacher_action

    def action(self, policy, obs):
        return self.teacher_action(self.policies[policy], obs)


def load_frozen(repo, seed, device="cpu"):
    if torch.device(device).type != "cpu":
        raise ValueError("Frozen Walker2d audit currently supports CPU inference")
    root = Path(repo).resolve()
    sys.path.insert(0, str(root))
    from scripts import stage105_walker_audit as audit

    td3bc = audit.load_teacher(root / f"checkpoints/stage104/td3bc_walker_s{seed}.pt")
    world = audit.ResidualWorldModelEnsemble.from_checkpoint(
        str(root / f"checkpoints/stage104/world_walker_s{seed}.pt"), device="cpu"
    )
    diffusion = audit.load_diff(root / f"checkpoints/stage104/diffusion_bc_walker_s{seed}.pt")
    iql_path = root / f"checkpoints/stage107/iql_walker_s{seed}.pt"
    iql_agent = audit.load_iql(iql_path)
    checkpoint = torch.load(iql_path, map_location="cpu", weights_only=False)
    iql_agent.q1.load_state_dict(checkpoint["q1"])
    iql_agent.q2.load_state_dict(checkpoint["q2"])
    iql_agent.eval()
    return FrozenModels(audit, world, diffusion, td3bc, iql_agent)


def candidate_pool(models, obs):
    state = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
    return models.diffusion.sample_many(state, num_samples=POOL)[0]


def score_candidates(models, obs, pool, actor, critic):
    state = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1).repeat(len(pool), 1)
    actions = torch.as_tensor(pool, dtype=torch.float32)
    value, _ = models.imagined_value(
        state, actions, models.world, models.rollouts[actor, critic], GAMMA, 2, 1.0,
    )
    return value


def native_q(models, obs, pool, critic):
    state = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1).repeat(len(pool), 1)
    actions = torch.as_tensor(pool, dtype=torch.float32)
    policy = models.policies[critic]
    return torch.minimum(policy.q1(state, actions), policy.q2(state, actions))


def score_table(models, obs, actions):
    scores = {
        f"score_{actor}_{critic}": score_candidates(models, obs, actions, actor, critic)
        for actor, critic in SCORE_PAIRS
    }
    scores.update({f"score_q_{critic}": native_q(models, obs, actions, critic) for critic in POLICIES})
    if any(not torch.isfinite(values).all() for values in scores.values()):
        raise RuntimeError("Scorer produced nonfinite values")
    return scores


def seed_torch(model_seed, reset_seed, step, stream):
    # A separate stream for each use and step is independent of Slurm sharding.
    seed = np.random.SeedSequence([model_seed, reset_seed, step, stream]).generate_state(1, dtype=np.uint64)[0]
    torch.manual_seed(int(seed))


def snapshots(env, models, model_seed, reset_seed, group, audit_steps):
    obs, _ = env.reset(seed=reset_seed)
    prefix = []
    for step in range(max(audit_steps) + 1):
        if step in audit_steps:
            yield step, tuple(prefix), np.asarray(obs, dtype=np.float32).copy()
        if step == max(audit_steps):
            break
        if group == "planner_visited":
            seed_torch(model_seed, reset_seed, step, 0)
            action = models.planner.act(obs, device="cpu")
        else:
            action = models.action(group.removesuffix("_visited"), obs)
        action = np.asarray(action, dtype=np.float32)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
        prefix.append(action)


def replay(env, reset_seed, prefix):
    obs, _ = env.reset(seed=reset_seed)
    for action in prefix:
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            raise RuntimeError(f"Replay ended before the snapshot for reset {reset_seed}")
    return obs


def branch(env, models, policy, reset_seed, prefix, first):
    replay(env, reset_seed, prefix)
    action = first
    total = 0.0
    for t in range(HORIZON):
        obs, reward, terminated, truncated, _ = env.step(action)
        total += GAMMA ** t * reward
        if terminated or truncated:
            break
        action = models.action(policy, obs)
    return float(total), t + 1, bool(terminated), bool(truncated)


@torch.no_grad()
def run(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(1)
    models = load_frozen(args.repo, args.seed)
    env = gym.make("Walker2d-v4")
    rows = []
    max_replay_error = 0.0
    try:
        for group in args.groups:
            group_start = len(rows)
            for reset_seed in range(args.reset_start, args.reset_start + args.episodes):
                # Collect all snapshots before running branches in the same env.
                visited = list(snapshots(env, models, args.seed, reset_seed, group, args.audit_steps))
                for step, prefix, obs in visited:
                    reconstructed = replay(env, reset_seed, prefix)
                    error = float(np.max(np.abs(reconstructed - obs)))
                    max_replay_error = max(max_replay_error, error)
                    if not np.isfinite(error) or error > args.replay_tolerance:
                        raise RuntimeError(f"Replay mismatch at {group}/{reset_seed}/{step}: {error}")
                    # Match diffusion noise for the same reset/step across visit groups.
                    seed_torch(args.seed, reset_seed, step, 1)
                    pool = candidate_pool(models, obs)
                    if not torch.isfinite(pool).all():
                        raise RuntimeError(f"Nonfinite candidate at {group}/{reset_seed}/{step}")
                    pool_scores = score_table(models, obs, pool)
                    for policy in POLICIES:
                        first = models.action(policy, reconstructed)
                        base_scores = score_table(models, obs, first.reshape(1, -1))
                        for index, action in enumerate([*pool.numpy(), first]):
                            baseline = index == POOL
                            returns = branch(env, models, policy, reset_seed, prefix, action)
                            total, length, terminated, truncated = returns
                            scores, row_index = (base_scores, 0) if baseline else (pool_scores, index)
                            rows.append({
                                "seed": args.seed,
                                "group": group,
                                "reset_seed": reset_seed,
                                "step": step,
                                "continuation": policy,
                                "candidate_index": -1 if baseline else index,
                                "is_baseline": int(baseline),
                                "first_action": json.dumps(action.tolist(), separators=(",", ":")),
                                "return_80": total,
                                "length": length,
                                "terminated": int(terminated),
                                "truncated": int(truncated),
                                "replay_error": error,
                                **{key: float(values[row_index]) for key, values in scores.items()},
                            })
            states = (len(rows) - group_start) // (len(POLICIES) * (POOL + 1))
            if not states:
                raise RuntimeError(f"No snapshots reached the specified audit steps in {group}")
            print(f"{group}: {states} states across {args.episodes} resets", flush=True)
    finally:
        env.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"seed={args.seed} max_replay_error={max_replay_error:.3e} rows={len(rows)} out={args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(43, 44, 45), default=43)
    parser.add_argument("--reset-start", type=int, default=210000)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--audit-steps", nargs="+", type=int, default=AUDIT_STEPS)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--replay-tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    if args.episodes < 1 or args.reset_start < 0 or min(args.audit_steps) < 0:
        parser.error("resets and audit steps must be nonnegative and episode count must be positive")
    if len(set(args.groups)) != len(args.groups) or len(set(args.audit_steps)) != len(args.audit_steps):
        parser.error("groups and audit steps must be unique")
    if not np.isfinite(args.replay_tolerance) or args.replay_tolerance < 0:
        parser.error("replay tolerance must be finite and nonnegative")
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    run(args)


if __name__ == "__main__":
    main()
