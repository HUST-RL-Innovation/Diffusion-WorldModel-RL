"""Rerank fixed Walker2d branches using independently fitted IQL values."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch

import stage112_walker_score_probe as probe
from stage113_train_fqe import load_fqe


def read_branches(paths, seed):
    groups = defaultdict(lambda: defaultdict(dict))
    for path in paths:
        with path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                if int(row["seed"]) != seed:
                    raise ValueError(f"Unexpected model seed in {path}: {row['seed']}")
                if row["continuation"] != "iql":
                    continue
                group, reset, step = row["group"], int(row["reset_seed"]), int(row["step"])
                index = int(row["candidate_index"])
                state = groups[group, reset][step]
                if index in state:
                    raise ValueError(f"Duplicate branch in {path}: {group}/{reset}/{step}/{index}")
                state[index] = row
    if not groups:
        raise ValueError("No IQL-continuation branches loaded")
    expected = {-1, *range(probe.POOL)}
    for (group, reset), steps in groups.items():
        if group not in probe.GROUPS:
            raise ValueError(f"Unexpected visitation group: {group}")
        for step, state in steps.items():
            if state.keys() != expected:
                raise ValueError(f"Incomplete or unexpected candidate pool at {group}/{reset}/{step}")
    return groups


def fqe_scores(models, fqe, obs, actions, *, imagined=False):
    """Return direct FQE Q or the original two-step scoring rule with an FQE tail."""
    actions = torch.as_tensor(actions, dtype=torch.float32)
    states = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1).repeat(len(actions), 1)
    if imagined:
        critic = SimpleNamespace(actor=models.policies["iql"].actor, q1=fqe, q2=fqe)
        scores, _ = models.imagined_value(states, actions, models.world, critic, probe.GAMMA, 2, 1.0)
    else:
        scores = fqe(states, actions)
    if scores.shape != (len(actions),) or not torch.isfinite(scores).all():
        raise RuntimeError(f"Invalid FQE scores: shape {tuple(scores.shape)}")
    return scores


def evaluate_state(models, fqe, obs, candidates, baseline_action, archive, context):
    ordered_rows = [archive[i] for i in range(probe.POOL)]
    baseline = float(archive[-1]["return_80"])
    gains = np.asarray([float(row["return_80"]) - baseline for row in ordered_rows])
    actions = torch.cat((candidates, torch.as_tensor(baseline_action).reshape(1, -1)), dim=0)
    scores = {
        "original": np.asarray([float(row["score_td3bc_td3bc"]) for row in ordered_rows]),
        "iql_native_q": np.asarray([float(row["score_q_iql"]) for row in ordered_rows]),
        "iql_matched_world": np.asarray([float(row["score_iql_iql"]) for row in ordered_rows]),
        "fqe_q": fqe_scores(models, fqe, obs, actions).numpy(),
        "fqe_world": fqe_scores(models, fqe, obs, actions, imagined=True).numpy(),
    }
    if not np.isfinite(gains).all() or not all(np.isfinite(score).all() for score in scores.values()):
        raise ValueError(f"Nonfinite archived gains or scores at {context}")

    picked = {method: int(score[:probe.POOL].argmax()) for method, score in scores.items()}
    for method in ("fqe_q", "fqe_world"):
        best = picked[method]
        picked[f"{method}_abstain"] = best if scores[method][best] > scores[method][-1] else -1
    # Use archived action precision, as in the Stage 11.2 nearest-action analysis.
    archived_pool = np.asarray([json.loads(row["first_action"]) for row in ordered_rows])
    archived_baseline = np.asarray(json.loads(archive[-1]["first_action"]))
    picked.update(nearest_own_actor=int(np.square(archived_pool - archived_baseline).sum(axis=1).argmin()),
                  pool_oracle=int(gains.argmax()), direct_control=-1, uniform=None)

    original_gain = float(gains[picked["original"]])
    for method, index in picked.items():
        if index is None:
            gain = float(gains.mean())
        elif index == -1:
            gain = 0.0
        else:
            gain = float(gains[index])
        estimated_gain = ""
        if method.startswith("fqe_"):
            score = scores[method.removesuffix("_abstain")]
            estimated_gain = float(score[index] - score[-1])
        yield {
            **context, "method": method, "selected_index": "" if index is None else index,
            "gain_80": gain, "delta_vs_original_80": gain - original_gain,
            "baseline_return_80": baseline, "predicted_gain": estimated_gain,
        }


def max_difference(left, right, description):
    first = np.asarray(left)
    second = np.asarray(right)
    if first.shape != second.shape or not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError(f"Malformed replay or reference for {description}")
    return float(np.abs(first - second).max())


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    groups = read_branches(args.csv_paths, args.seed)
    models = probe.load_frozen(args.repo, args.seed)
    fqe = load_fqe(args.checkpoint, device="cpu")
    env = gym.make("Walker2d-v4")
    rows = []
    max_state_error = max_pool_error = max_baseline_error = 0.0
    try:
        for (group, reset), by_step in sorted(groups.items()):
            snapshots = list(probe.snapshots(env, models, args.seed, reset, group, tuple(sorted(by_step))))
            if {step for step, _, _ in snapshots} != by_step.keys():
                raise RuntimeError(f"Could not recreate all archived snapshots at {group}/{reset}")
            for step, prefix, obs in snapshots:
                archive = by_step[step]
                context = {"split": args.split, "continuation": "iql", "group": group,
                           "seed": args.seed, "reset_seed": reset, "step": step}
                replay = probe.replay(env, reset, prefix)
                baseline_action = models.action("iql", replay)
                probe.seed_torch(args.seed, reset, step, 1)
                candidates = probe.candidate_pool(models, obs)
                state_error = max_difference(obs, replay, context)
                archived_pool = [json.loads(archive[i]["first_action"]) for i in range(probe.POOL)]
                pool_error = max_difference(candidates.numpy(), archived_pool, context)
                baseline_error = max_difference(baseline_action, json.loads(archive[-1]["first_action"]), context)
                if max(state_error, pool_error, baseline_error) > args.replay_tolerance:
                    raise RuntimeError(f"Replay mismatch at {context}: state={state_error:g}, "
                                       f"candidates={pool_error:g}, baseline={baseline_error:g}")
                max_state_error = max(max_state_error, state_error)
                max_pool_error = max(max_pool_error, pool_error)
                max_baseline_error = max(max_baseline_error, baseline_error)
                rows.extend(evaluate_state(models, fqe, obs, candidates, baseline_action, archive, context))
    finally:
        env.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    count = sum(len(steps) for steps in groups.values())
    print(f"seed={args.seed} split={args.split} states={count} rows={len(rows)} "
          f"max_state_error={max_state_error:.3g} max_pool_error={max_pool_error:.3g} "
          f"max_baseline_error={max_baseline_error:.3g} out={args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(43, 44, 45), required=True)
    parser.add_argument("--split", choices=("archived", "fresh"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay-tolerance", type=float, default=1e-6)
    parser.add_argument("csv_paths", nargs="+", type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.replay_tolerance) or args.replay_tolerance < 0:
        parser.error("--replay-tolerance must be finite and nonnegative")
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    run(args)


if __name__ == "__main__":
    main()
