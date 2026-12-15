"""Evaluate fixed-budget local and unrestricted FQE choices on new target policies."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import gymnasium as gym
import numpy as np
import torch

from stage113_train_fqe import load_fqe
from stage115_fit import REFITS, SOURCES, TARGETS, TASKS


def load_critics(repo, run, task, target):
    checkpoints = run / "models"
    paths = {"matched": (checkpoints / f"fqe_{task}_s{target}.pt", target, target)}
    if task == "walker":
        paths["historical45"] = (repo / "runs/stage113_walker_fqe_20261212/fqe_iql_s45.pt", 45, 45)
        for source in SOURCES:
            for fit in REFITS:
                name = f"refit_s{source}_f{fit}"
                paths[name] = (checkpoints / f"fqe_{name}.pt", source, fit)

    critics = {}
    for name, (path, source, fit) in paths.items():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (payload["policy"], payload["seed"], payload.get("fit_seed", source),
                payload["steps"]) != ("iql", source, fit, 30000):
            raise ValueError(f"FQE provenance mismatch in {path}")
        critics[name] = load_fqe(path)
    return critics


def decide(method, near, scores, rank):
    if method == "nearest":
        return int(near[0])
    if method == "local_random":
        return int(near[rank])
    if method == "prefix_random":
        return rank
    if method == "full_fqe":
        return int(scores.argmax())
    if method == "prefix_fqe":
        return int(scores[:4].argmax())
    return int(near[scores[near].argmax()])


@torch.inference_mode()
def evaluate_reset(env, actor, proposal, critics, target, reset):
    limit = env.spec.max_episode_steps
    start = int(np.random.default_rng([114, reset]).integers(5, 25))
    noise = np.random.default_rng([target, reset]).integers(0, np.iinfo(np.int64).max, limit)
    ranks = np.random.default_rng([target, reset, 114]).integers(32, size=limit) % 4
    methods = ["iql", "nearest", "prefix_random", "local_random", "prefix_fqe", "full_fqe",
               "local_fqe"] + [name for name in critics if name != "matched"]
    results = {}
    first = None
    shared_hash = None
    for method in methods:
        scorer = method if method in critics else "matched"
        prefix = hashlib.sha256()
        obs, _ = env.reset(seed=reset)
        total = 0.0
        first_window = 0.0
        indices, distances = [], []
        for t in range(limit):
            action = np.asarray(actor.act(obs), dtype=np.float32)
            if t <= start:
                prefix.update(np.asarray(obs).tobytes())
                prefix.update(action.tobytes())
            if method != "iql" and t >= start and (t - start) % 5 == 0:
                state = torch.as_tensor(obs, dtype=torch.float32).view(1, -1)
                torch.manual_seed(int(noise[t]))
                pool = proposal.sample_many(state, num_samples=32)[0]
                dist = (pool - pool.new_tensor(action)).square().sum(dim=1)
                near = torch.argsort(dist, stable=True)[:4]
                scores = critics[scorer](state.expand(32, -1), pool)
                if not torch.isfinite(dist).all() or not torch.isfinite(scores).all():
                    raise RuntimeError("Nonfinite distance or Q")
                rank = int(ranks[t])
                idx = decide(method, near, scores, rank)
                if t == start:
                    initial = dict(state=obs.tolist(), baseline=action.tolist(), pool=pool.tolist(),
                                   near=near.tolist(), rank=rank, noise=int(noise[t]))
                    if first is None:
                        first = {"inputs": initial, "scores": {}}
                    if first["inputs"] != initial:
                        raise RuntimeError("Methods received different initial proposals")
                    if first["scores"].setdefault(scorer, scores.tolist()) != scores.tolist():
                        raise RuntimeError("Inconsistent first scores")
                indices.append(idx)
                distances.append(float(dist[idx].sqrt()))
                action = pool[idx].numpy()
            obs, reward, terminated, truncated, _ = env.step(action)
            if not np.isfinite(reward) or not np.isfinite(obs).all():
                raise RuntimeError("Nonfinite rollout")
            total += float(reward)
            if start <= t < start + 80:
                first_window += 0.99 ** (t - start) * float(reward)
            if terminated or truncated:
                break
        if not (terminated or truncated):
            raise RuntimeError("Incomplete episode")
        if shared_hash is None:
            shared_hash = prefix.hexdigest()
        if prefix.hexdigest() != shared_hash:
            raise RuntimeError("Initial trajectory disagreement")
        results[method] = dict(total=total, length=t + 1, terminated=bool(terminated),
                               truncated=bool(truncated), indices=indices, distances=distances,
                               window=first_window, prefix=prefix.hexdigest())
    return dict(target=target, reset=reset, start=start, first=first, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--index", required=True, type=int, choices=range(36))
    parser.add_argument("--mode", choices=("smoke", "evaluate"), required=True)
    args = parser.parse_args()
    repo, run = args.repo.resolve(), args.run.resolve()
    sys.path.insert(0, str(repo))
    from scripts.stage105_walker_audit import load_diff, load_iql

    torch.set_num_threads(1)
    target = TARGETS[args.index // 12]
    torch.manual_seed(target)
    base = {"walker": 290000, "hopper": 300000}[args.task]
    count = 12
    begin = base + (args.index % 12) * count
    if args.mode == "smoke":
        begin, count = base - 100 + args.index, 1
    dest = run / "raw" / f"{args.mode}_{args.task}_s{target}_r{begin}.jsonl.gz"
    if dest.exists():
        raise FileExistsError(dest)
    actor = load_iql(run / "models" / f"iql_{args.task}_s{target}.pt")
    proposal = load_diff(run / "models" / f"diff_{args.task}_s{target}.pt")
    critics = load_critics(repo, run, args.task, target)
    env = gym.make(TASKS[args.task][0])
    try:
        if env.observation_space.shape != (actor.obs_dim,) or env.action_space.shape != (actor.action_dim,):
            raise RuntimeError("Checkpoint dimensions and environment disagree")
        with gzip.open(dest.with_suffix(".partial"), "xt", encoding="utf-8") as stream:
            for reset in range(begin, begin + count):
                record = evaluate_reset(env, actor, proposal, critics, target, reset)
                print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=stream)
                print(f"finished target={target} reset={reset} arms={len(record['results'])}", flush=True)
        dest.with_suffix(".partial").rename(dest)
    finally:
        env.close()


if __name__ == "__main__":
    main()
