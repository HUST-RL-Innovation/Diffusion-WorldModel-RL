"""Independent reset validation of the five-step, four-neighbour Walker2d rule."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from stage114_sparse import episode
from stage113_train_fqe import load_fqe
import stage112_walker_score_probe as probe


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
    seed = args.seed
    stem = args.out / f"confirm_s{seed}_r{args.reset_start}"
    if stem.with_suffix(".csv").exists() or stem.with_suffix(".jsonl").exists():
        p.error("Output exists")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    models = probe.load_frozen(args.repo, seed)
    critics = {s: load_fqe(args.checkpoint_dir / f"fqe_iql_s{s}.pt") for s in (43, 44, 45)}
    env = gym.make("Walker2d-v4")
    rows, pools = [], []
    modes = [("iql", "iql", seed), ("fqe", "fqe", seed), ("nearest", "nearest", seed),
             ("local_random", "local_random", seed), ("local_fqe", "local_fqe", seed),
             ("next", "local_fqe", 43 + (seed - 43 + 1) % 3),
             ("prev", "local_fqe", 43 + (seed - 43 + 2) % 3)]
    try:
        n = env.spec.max_episode_steps
        for reset in range(args.reset_start, args.reset_start + args.episodes):
            start = int(np.random.default_rng([114, reset]).integers(5, 25))
            noise = np.random.default_rng([seed, reset]).integers(0, np.iinfo(np.int64).max, n)
            ranks = np.random.default_rng([seed, reset, 114]).integers(32, size=n)
            shared = prefix = None
            scores = {}
            for label, method, q_seed in modes:
                row, pool = episode(env, models, critics[q_seed], seed, reset, method,
                                    -1 if method == "iql" else 5, start, noise, ranks)
                row["method"] = label
                row["critic"] = q_seed if method in ("local_fqe", "fqe") else -1
                if method == "iql":
                    prefix = row["prefix_hash"]
                if row["prefix_hash"] != prefix:
                    raise ValueError("Unpaired prefix")
                if pool is not None:
                    q = pool.pop("q")
                    if scores.setdefault(q_seed, q) != q:
                        raise ValueError("Different scores for one critic")
                    if shared is None:
                        shared = pool
                    if pool != shared:
                        raise ValueError("Initial proposal pools differ")
                rows.append(row)
            pools.append(dict(seed=seed, reset=reset, start=start, data=shared, scores=scores))
            print(f"seed={seed} reset={reset} start={start} rows={len(rows)}", flush=True)
    finally:
        env.close()
    with stem.with_suffix(".jsonl").open("x", encoding="utf-8") as f:
        for obj in pools:
            print(json.dumps(obj, allow_nan=False, separators=(",", ":")), file=f)
    with stem.with_suffix(".csv").open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
