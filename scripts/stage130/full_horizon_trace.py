"""Stage 13.5 Task 2: full-horizon Hopper/Walker failure-dynamics traces.

Two modes:
  holdout — IQL Holdout 96-107; arms B, R16, F16_mean, F16_lcb2, A16_lcb2;
            standard termination.
  a3      — dev 84-89 no-termination counterfactual; arms B, F1, F16, A16,
            G4_true4, L16, F16s5, Burst; terminate_when_unhealthy=False.

Trace grid: every 2 steps through k=200, then every 10 steps to episode end,
plus the final step. First unhealthy step and unhealthy count are exact.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

HOLDOUT_TASKS = ["hopper", "walker"]
HOLDOUT_ARMS = ["B", "R16", "F16_mean", "F16_lcb2", "A16_lcb2"]
A3_TASKS = ["hopper", "walker"]
A3_ARMS = ["B", "F1", "F16", "A16", "G4_true4", "L16", "F16s5", "Burst"]
A3_SCHEDULE = {
    "B": [], "F1": [0], "F16": list(range(16)), "A16": list(range(16)),
    "G4_true4": list(range(16)), "L16": list(range(16)),
    "F16s5": [5 * i for i in range(16)],
    "Burst": list(range(8)) + list(range(68, 76)),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record_trace(k, step, start, term, trunc):
    if step < start:
        return False
    if k <= 200:
        return (k % 2 == 0) or term or trunc
    return (k % 10 == 0) or term or trunc


def _health(env, unhealthy_count, first_unhealthy, k):
    healthy = bool(env.unwrapped.is_healthy)
    if not healthy:
        unhealthy_count += 1
        if first_unhealthy is None:
            first_unhealthy = int(k)
    return healthy, unhealthy_count, first_unhealthy


@torch.inference_mode()
def run_holdout(env, model, reset, start, noise, arm):
    obs, _ = env.reset(seed=reset)
    rewards, trace = [], []
    first_unhealthy, unhealthy_count = None, 0
    for step in range(1000):
        anchor = np.asarray(model.actor.act(obs), dtype=np.float32)
        action = anchor
        if arm != "B" and start <= step < start + 16:
            state = torch.as_tensor(obs, dtype=torch.float32).view(1, -1)
            orig = torch.as_tensor(anchor, dtype=torch.float32).view(1, -1)
            torch.manual_seed(int(noise[step]))
            pool = model.proposal.sample_many(state, num_samples=32)[0]
            if arm == "R16":
                best, take = 0, True
            else:
                q_mean, q_std, q_min = model.fqe.q_stats(state.repeat(32, 1), pool)
                q0_mean, q0_std, q0_min = model.fqe.q_stats(state, orig)
                q0_mean, q0_std = q0_mean[0], q0_std[0]
                if arm == "F16_mean":
                    best, take = int(q_mean.argmax()), True
                elif arm == "F16_lcb2":
                    lcb = q_mean - 2.0 * q_std
                    best, take = int(lcb.argmax()), True
                elif arm == "A16_lcb2":
                    lcb = q_mean - 2.0 * q_std
                    best = int(lcb.argmax())
                    take = bool(lcb[best] > (q0_mean - 2.0 * q0_std))
                else:
                    raise ValueError(arm)
            if take:
                action = pool[best].numpy()
        obs, reward, term, trunc, _ = env.step(action)
        rewards.append(float(reward))
        k = step - start
        _, unhealthy_count, first_unhealthy = _health(env, unhealthy_count, first_unhealthy, k)
        if _record_trace(k, step, start, term, trunc):
            trace.append([int(k), float(obs[0]), float(obs[1]),
                          float(np.linalg.norm(action - anchor))])
        if term or trunc:
            break
    assert term or trunc
    return {
        "arm": arm, "ret": float(sum(rewards)), "length": len(rewards),
        "terminated": int(term), "truncated": int(trunc),
        "prefix": float(sum(rewards[:start])),
        "trace": trace, "first_unhealthy": first_unhealthy,
        "unhealthy_count": int(unhealthy_count),
    }


@torch.inference_mode()
def run_a3(env, model, reset, start, noise, arm):
    obs, _ = env.reset(seed=reset)
    rewards, trace = [], []
    first_unhealthy, unhealthy_count = None, 0
    sched = set(start + x for x in A3_SCHEDULE[arm])
    for step in range(1000):
        anchor = np.asarray(model.actor.act(obs), dtype=np.float32)
        action = anchor
        if step in sched:
            state = torch.as_tensor(obs, dtype=torch.float32).view(1, -1)
            orig = torch.as_tensor(anchor, dtype=torch.float32).view(1, -1)
            torch.manual_seed(int(noise[step]))
            if arm == "G4_true4":
                pool = model.proposal.sample_many(state, num_samples=4)[0]
                values = model.fqe.q_stats(state.repeat(4, 1), pool)[0]
                best = int(values.argmax())
                take = True
            else:
                pool = model.proposal.sample_many(state, num_samples=32)[0]
                values = model.fqe.q_stats(state.repeat(32, 1), pool)[0]
                q0 = model.fqe.q_stats(state, orig)[0][0]
                if arm == "L16":
                    dist = (pool - orig).square().sum(1)
                    ids = torch.argsort(dist, stable=True)[:4]
                    best = int(ids[values[ids].argmax()])
                else:
                    best = int(values.argmax())
                take = (arm != "A16") or bool(values[best] > q0)
            if take:
                action = pool[best].numpy()
        obs, reward, term, trunc, _ = env.step(action)
        rewards.append(float(reward))
        k = step - start
        _, unhealthy_count, first_unhealthy = _health(env, unhealthy_count, first_unhealthy, k)
        if _record_trace(k, step, start, term, trunc):
            trace.append([int(k), float(obs[0]), float(obs[1]),
                          float(np.linalg.norm(action - anchor))])
        if term or trunc:
            break
    assert term or trunc
    return {
        "arm": arm, "ret": float(sum(rewards)), "length": len(rewards),
        "terminated": int(term), "truncated": int(trunc),
        "prefix": float(sum(rewards[:start])),
        "trace": trace, "first_unhealthy": first_unhealthy,
        "unhealthy_count": int(unhealthy_count),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=("holdout", "a3"), required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.mode == "holdout":
        tasks, arms, half, seed_base = HOLDOUT_TASKS, HOLDOUT_ARMS, 12, 96
        md_name, qd_name, no_term = "stage130_holdout", "stage130_ens_holdout", False
    else:
        tasks, arms, half, seed_base = A3_TASKS, A3_ARMS, 6, 84
        md_name, qd_name, no_term = "stage130", "stage130_ens_200k", True
    n_parts = 2
    assert 0 <= a.index < len(tasks) * half * n_parts
    g = a.index // (half * n_parts)
    local = a.index % (half * n_parts)
    task = tasks[g]
    seed = seed_base + local // n_parts
    part = local % n_parts
    name = f"trace_{task}_s{seed}_part{part}.jsonl.gz"
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / name
    if path.exists() and not a.smoke:
        raise FileExistsError(path)
    start_time = time.monotonic()
    sys.path.insert(0, str(a.repo / "scripts/stage130"))
    from rats_eval import setup, Store, ENVS
    setup(a.repo)
    torch.set_num_threads(1)
    md, qd = a.root / "checkpoints" / md_name, a.root / "checkpoints" / qd_name
    paths = [md / f"iql_{task}_s{seed}.pt", md / f"diff_{task}_s{seed}.pt",
             md / f"world_done_{task}_s{seed}.pt", qd / f"fqe_{task}_s{seed}.pt"]
    hashes = {x.name: digest(x) for x in paths}
    model = Store(a.repo, md, qd, task, "iql").get(seed)
    assert model.fqe.num_critics == 5 and not model.fqe.rpf
    env = gym.make(ENVS[task], terminate_when_unhealthy=not no_term) if no_term else gym.make(ENVS[task])
    begin = 650000 + 32 * part
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp, "xt") as f:
        for reset in range(begin, begin + (1 if a.smoke else 32)):
            start = int(np.random.default_rng([114, reset]).integers(5, 25))
            noise = np.random.default_rng([seed, reset]).integers(0, np.iinfo(np.int64).max, 1000)
            if a.mode == "holdout":
                rows = [run_holdout(env, model, reset, start, noise, arm) for arm in arms]
            else:
                rows = [run_a3(env, model, reset, start, noise, arm) for arm in arms]
            assert max(x["prefix"] for x in rows) == min(x["prefix"] for x in rows)
            f.write(json.dumps(dict(mode=a.mode, task=task, policy="iql", seed=seed,
                                    reset=reset, start=start, rows=rows,
                                    no_terminate=no_term),
                               separators=(",", ":"), allow_nan=False) + "\n")
            if (reset + 1) % 8 == 0 or a.smoke:
                print(name, reset, round(time.monotonic() - start_time, 1), flush=True)
    env.close()
    meta = dict(name=name, mode=a.mode, index=a.index, seed_base=seed_base, half=half,
                sha256=hashes, code=digest(Path(__file__)), smoke=a.smoke,
                no_terminate=no_term, seconds=time.monotonic() - start_time,
                arms=arms, torch=str(torch.__version__), gym=gym.__version__)
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    tmp.rename(path)


if __name__ == "__main__":
    main()
