"""Compare local DDPM actions to feasible random directions at the same radii."""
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
from stage115_fit import TARGETS, TASKS


def random_directions(base, radii, rng):
    origin = base.astype(np.float64)
    actions = []
    for radius in radii:
        if radius == 0.0:
            actions.append(origin)
            continue
        for _ in range(512):
            vectors = rng.standard_normal((64, len(base)))
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            positions = origin + radius * vectors
            eligible = np.flatnonzero((np.abs(positions) <= 1).all(axis=1))
            if len(eligible):
                actions.append(positions[eligible[0]])
                break
        else:
            raise RuntimeError(f"No feasible direction at radius {radius} for {base}")
    return np.asarray(actions, dtype=np.float32)


@torch.inference_mode()
def evaluate(env, actor, proposal, critic, target, reset):
    start = int(np.random.default_rng([114, reset]).integers(5, 25))
    noise = np.random.default_rng([target, reset]).integers(0, np.iinfo(np.int64).max, 1000)
    ranks = np.random.default_rng([target, reset, 114]).integers(32, size=1000) % 4
    results, first = {}, None
    for method in ("iql", "local_fqe", "local_random", "sphere_fqe", "sphere_random"):
        obs, _ = env.reset(seed=reset)
        total = max_error = 0.0
        choices = []
        distances = []
        prefix = hashlib.sha256()
        for t in range(1000):
            action = actor.act(obs)
            if t <= start:
                prefix.update(obs.tobytes())
                prefix.update(action.tobytes())
            if method != "iql" and t >= start and (t - start) % 5 == 0:
                state = torch.as_tensor(obs, dtype=torch.float32).view(1, -1)
                torch.manual_seed(int(noise[t]))
                pool = proposal.sample_many(state, num_samples=32)[0]
                d2 = (pool - pool.new_tensor(action)).square().sum(1)
                near = torch.argsort(d2, stable=True)[:4]
                local = pool[near].numpy()
                radii = np.linalg.norm(local.astype(np.float64) - action, axis=1)
                rng = np.random.default_rng([115, target, reset, t])
                sphere = random_directions(action, radii, rng)
                actual = np.linalg.norm(sphere.astype(np.float64) - action, axis=1)
                error = float(np.abs(radii - actual).max())
                if not np.isfinite(error) or error > 1e-5:
                    raise ValueError("Unmatched candidate distances")
                max_error = max(max_error, error)
                candidates = torch.cat((pool, torch.from_numpy(sphere)))
                scores = critic(state.expand(36, -1), candidates)
                if not torch.isfinite(scores).all():
                    raise ValueError("Invalid scores")
                local_q = scores[near].numpy()
                sphere_q = scores[32:].numpy()
                rank = int(ranks[t])
                if t == start:
                    inputs = dict(state=obs.tolist(), baseline=action.tolist(), pool=pool.tolist(),
                                  near=near.tolist(), sphere=sphere.tolist(), rank=rank,
                                  local_q=local_q.tolist(), sphere_q=sphere_q.tolist())
                    if first is None:
                        first = inputs
                    if inputs != first:
                        raise ValueError("First intervention mismatch")
                available, q = (sphere, sphere_q) if method.startswith("sphere") else (local, local_q)
                index = rank if method.endswith("random") else int(q.argmax())
                choices.append(index)
                distances.append(float(radii[index]))
                action = available[index]
            obs, reward, terminated, truncated, _ = env.step(action)
            if not np.isfinite(reward) or not np.isfinite(obs).all():
                raise ValueError("Nonfinite transition")
            total += float(reward)
            if terminated or truncated:
                break
        if not (terminated or truncated):
            raise ValueError("Incomplete episode")
        results[method] = dict(total=total, length=t + 1, terminated=bool(terminated),
                               truncated=bool(truncated), prefix=prefix.hexdigest(), choices=choices,
                               distances=distances, max_error=max_error)
        if results[method]["prefix"] != results["iql"]["prefix"]:
            raise ValueError("Prefix mismatch")
    return dict(target=target, reset=reset, start=start, first=first, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True, choices=range(48))
    parser.add_argument("--mode", choices=("smoke", "evaluate"), required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from scripts.stage105_walker_audit import load_diff, load_iql

    torch.set_num_threads(1)
    task = "walker" if args.index < 24 else "hopper"
    seed = TARGETS[(args.index % 24) // 8]
    base = 310000 if task == "walker" else 320000
    begin, count = base + 12 * (args.index % 8), 12
    if args.mode == "smoke":
        begin, count = base - 100 + args.index, 1
    out = args.run / "raw" / f"direction_{args.mode}_{task}_s{seed}_r{begin}.jsonl.gz"
    if out.exists():
        raise FileExistsError(out)
    stem = f"{task}_s{seed}.pt"
    actor = load_iql(args.run / "models" / f"iql_{stem}")
    proposal = load_diff(args.run / "models" / f"diff_{stem}")
    critic = load_fqe(args.run / "models" / f"fqe_{stem}")
    env = gym.make(TASKS[task][0])
    try:
        with gzip.open(out.with_suffix(".partial"), "xt", encoding="utf-8") as f:
            for reset in range(begin, begin + count):
                row = evaluate(env, actor, proposal, critic, seed, reset)
                print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f)
                print(f"task={task} seed={seed} reset={reset}", flush=True)
        out.with_suffix(".partial").rename(out)
    finally:
        env.close()


if __name__ == "__main__":
    main()
