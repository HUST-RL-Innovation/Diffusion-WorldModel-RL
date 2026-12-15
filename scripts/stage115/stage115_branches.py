"""Replay every first proposal followed by an identical IQL continuation."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys

import gymnasium as gym
import numpy as np
import torch

from stage113_train_fqe import load_fqe
from stage115_fit import TARGETS, TASKS


def replay(env, reset, prefix):
    obs, _ = env.reset(seed=reset)
    for action in prefix:
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            raise ValueError("Prefix ended before intervention")
    return obs


def branch(env, actor, reset, prefix, state, first):
    obs = replay(env, reset, prefix)
    if not np.array_equal(obs, state):
        raise ValueError("State replay mismatch")
    total = 0.0
    for t in range(80):
        action = first if t == 0 else actor.act(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += (0.99 ** t) * float(reward)
        if terminated or truncated:
            break
    if not np.isfinite(total):
        raise ValueError("Non-finite branch")
    return total


@torch.inference_mode()
def audit(env, actor, diffusion, critic, record):
    reset = record["reset"]
    obs, _ = env.reset(seed=reset)
    prefix = []
    for _ in range(record["start"]):
        prefix.append(actor.act(obs))
        obs, _, terminated, truncated, _ = env.step(prefix[-1])
        if terminated or truncated:
            if record["first"] is not None or len(prefix) != record["results"]["iql"]["length"]:
                raise ValueError("Early termination differs")
            return None
    saved = record["first"]["inputs"]
    baseline = actor.act(obs)
    if not np.array_equal(obs, saved["state"]) or not np.array_equal(baseline, saved["baseline"]):
        raise ValueError("Recorded state or baseline differs")
    torch.manual_seed(saved["noise"])
    state = torch.tensor(obs, dtype=torch.float32).view(1, -1)
    pool = diffusion.sample_many(state, num_samples=32)[0]
    scores = critic(state.expand(32, -1), pool)
    if pool.tolist() != saved["pool"] or scores.tolist() != record["first"]["scores"]["matched"]:
        raise ValueError("Failed to reproduce frozen pool or matched critic")
    actions = np.vstack((pool.numpy(), baseline))
    values = [branch(env, actor, reset, prefix, obs, action) for action in actions]
    return {"reset": reset, "target": record["target"], "returns": values[:32], "baseline": values[-1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--index", required=True, type=int, choices=range(36))
    parser.add_argument("--mode", choices=("smoke", "evaluate"), required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from scripts.stage105_walker_audit import load_diff, load_iql

    torch.set_num_threads(1)
    target = TARGETS[args.index // 12]
    base = {"walker": 290000, "hopper": 300000}[args.task]
    reset = base + 12 * (args.index % 12) if args.mode == "evaluate" else base - 100 + args.index
    model_name = f"{args.task}_s{target}"
    path = args.run / "raw" / f"{args.mode}_{model_name}_r{reset}.jsonl.gz"
    dest = path.with_name("branches_" + path.name)
    if dest.exists():
        raise FileExistsError(dest)
    actor = load_iql(args.run / "models" / f"iql_{model_name}.pt")
    proposal = load_diff(args.run / "models" / f"diff_{model_name}.pt")
    critic = load_fqe(args.run / "models" / f"fqe_{model_name}.pt")
    env = gym.make(TASKS[args.task][0])
    reached = 0
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            records = [json.loads(line) for line in f]
        if len(records) != (12 if args.mode == "evaluate" else 1):
            raise ValueError("Unexpected input count")
        with gzip.open(dest.with_suffix(".partial"), "xt", encoding="utf-8") as f:
            for offset, record in enumerate(records):
                if record["target"] != target or record["reset"] != reset + offset:
                    raise ValueError("Wrong input record")
                result = audit(env, actor, proposal, critic, record)
                if result is not None:
                    print(json.dumps(result, allow_nan=False), file=f)
                    reached += 1
        dest.with_suffix(".partial").rename(dest)
        print(f"Reproduced {reached} pools and {reached * 33} branches")
    finally:
        env.close()


if __name__ == "__main__":
    main()
