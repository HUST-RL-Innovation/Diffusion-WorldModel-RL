"""Paired sparse action replacements on frozen Walker2d policies."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

import stage112_walker_score_probe as probe
from stage113_eval_fqe import fqe_scores
from stage113_train_fqe import load_fqe

METHODS = ("fqe", "original", "uniform", "nearest", "local_fqe", "local_random")
INTERVALS = (0, 80, 20, 5)  # 0 means the first opportunity only.


def digest(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def select(models, fqe, obs, baseline, method, noise_seed, random_rank, first):
    torch.manual_seed(int(noise_seed))
    pool = probe.candidate_pool(models, obs)
    if pool.shape != (32, 6) or not torch.isfinite(pool).all():
        raise RuntimeError("Invalid proposal pool")
    dist = (pool - pool.new_tensor(baseline)).square().sum(-1)
    near = torch.argsort(dist, stable=True)[:4]
    if first or method in ("fqe", "local_fqe"):
        actions = torch.cat((pool, pool.new_tensor(baseline).reshape(1, -1)))
        q = fqe_scores(models, fqe, obs, actions)
    if first or method == "original":
        original = probe.score_candidates(models, obs, pool, "td3bc", "td3bc")
        if original.shape != (32,) or not torch.isfinite(original).all():
            raise RuntimeError("Invalid planning scores")
    if method == "fqe":
        index = int(q[:32].argmax())
    elif method == "original":
        index = int(original.argmax())
    elif method == "uniform":
        index = int(random_rank)
    elif method == "nearest":
        index = int(near[0])
    elif method == "local_fqe":
        index = int(near[q[near].argmax()])
    elif method == "local_random":
        index = int(near[random_rank % 4])
    else:
        raise ValueError(method)
    action = pool[index].numpy()
    details = None
    if first:
        details = dict(pool=pool.tolist(), baseline=baseline.tolist(), sq_dist=dist.tolist(),
                       q=q.tolist(), original=original.tolist(), rank=int(random_rank),
                       noise=int(noise_seed), state=np.asarray(obs).tolist())
    return action, index, float(dist[index].sqrt()), details


@torch.inference_mode()
def episode(env, models, fqe, seed, reset, method, period, start, noise, ranks):
    obs, _ = env.reset(seed=reset)
    total = window = distance_sum = 0.0
    steps_in_window = count = 0
    first_index = -1
    first_pool = None
    prefix, window_hash = hashlib.sha256(), hashlib.sha256()
    for t, noise_seed in enumerate(noise):
        baseline = np.asarray(models.action("iql", obs), dtype=np.float32)
        due = method != "iql" and (t == start or (t > start and period and (t - start) % period == 0))
        if due:
            action, index, distance, details = select(
                models, fqe, obs, baseline, method, noise_seed, int(ranks[t]), t == start)
            if t == start:
                first_pool, first_index = details, index
            distance_sum += distance
            count += 1
        else:
            action = baseline
        if t <= start:
            prefix.update(np.asarray(obs).tobytes())
            prefix.update(baseline.tobytes())
        if not np.isfinite(action).all():
            raise ValueError("Non-finite action")
        obs, reward, terminated, truncated, _ = env.step(action)
        if not np.isfinite(reward) or not np.isfinite(obs).all():
            raise ValueError("Non-finite transition")
        total += float(reward)
        if start <= t < start + 80:
            window += 0.99 ** (t - start) * float(reward)
            steps_in_window += 1
            window_hash.update(bytes.fromhex(digest(action, obs, np.float64(reward))))
        if terminated or truncated:
            break
    if not (terminated or truncated):
        raise RuntimeError("Environment did not signal episode end")
    return dict(seed=seed, reset=reset, method=method, period=period, start=start,
                total=total, length=t + 1, terminated=int(terminated), truncated=int(truncated),
                count=count, distance_sum=distance_sum, first_index=first_index, window=window,
                window_steps=steps_in_window, prefix_hash=prefix.hexdigest(),
                window_hash=window_hash.hexdigest()), first_pool


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True, choices=[43, 44, 45])
    p.add_argument("--reset-start", type=int, required=True)
    p.add_argument("--episodes", type=int, required=True)
    args = p.parse_args()
    if args.episodes < 1 or args.reset_start < 0:
        p.error("Invalid reset range")
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"sparse_s{args.seed}_r{args.reset_start}"
    if stem.with_suffix(".csv").exists() or stem.with_suffix(".jsonl").exists():
        p.error("Output exists")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    models = probe.load_frozen(args.repo, args.seed)
    fqe = load_fqe(args.checkpoint_dir / f"fqe_iql_s{args.seed}.pt")
    env = gym.make("Walker2d-v4")
    rows, pools = [], []
    try:
        n = env.spec.max_episode_steps
        for reset in range(args.reset_start, args.reset_start + args.episodes):
            start = int(np.random.default_rng([114, reset]).integers(5, 25))
            noise = np.random.default_rng([args.seed, reset]).integers(0, np.iinfo(np.int64).max, n)
            ranks = np.random.default_rng([args.seed, reset, 114]).integers(32, size=n)
            ref, _ = episode(env, models, fqe, args.seed, reset, "iql", -1, start, noise, ranks)
            rows.append(ref)
            shared = None
            for method in METHODS:
                first_window = None
                for period in INTERVALS:
                    row, pool = episode(env, models, fqe, args.seed, reset, method, period, start, noise, ranks)
                    if ref["prefix_hash"] != row["prefix_hash"]:
                        raise RuntimeError("Unpaired prefix")
                    if pool is not None:
                        if shared is None:
                            shared = pool
                        if pool != shared:
                            raise RuntimeError("Initial pool, scores or states changed")
                    if period == 0:
                        first_window = row["window_hash"]
                    if period == 80 and first_window != row["window_hash"]:
                        raise RuntimeError("Different first 80 steps for matched schedules")
                    rows.append(row)
            pools.append(dict(seed=args.seed, reset=reset, start=start, data=shared))
            print(f"seed={args.seed} reset={reset} start={start} rows={len(rows)}", flush=True)
    finally:
        env.close()
    with stem.with_suffix(".jsonl").open("x", encoding="utf-8") as file:
        for record in pools:
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=file)
    with stem.with_suffix(".csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
