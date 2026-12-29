"""Stage 13.2 holdout causal endpoint experiment (Hopper/Walker IQL, 96-107).

Pre-registered endpoints, fixed arms, true G4_true4 sampling, wall-clock timing,
state trace and optional counterfactual terminate_when_unhealthy=False.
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

CELLS = [
    ("hopper", "iql", "stage130_holdout", "stage130_ens_holdout"),
    ("walker", "iql", "stage130_holdout", "stage130_ens_holdout"),
    ("hopper", "td3bc", "stage132_holdout_td3", "stage132_holdout_td3_ens"),
    ("walker", "td3bc", "stage132_holdout_td3", "stage132_holdout_td3_ens"),
    ("halfcheetah", "iql", "stage132_holdout_hc", "stage132_holdout_hc_ens"),
]
# arm -> (mode, planned opportunities, gap)
ARMS = {
    "B": ("B", 0, 1),
    "F1": ("F", 1, 1),
    "F16": ("F", 16, 1),
    "A16": ("A", 16, 1),
    "F16s5": ("F", 16, 5),
    "G4_true4": ("G4", 16, 1),
    "L16": ("L", 16, 1),
    "Burst": ("Burst", 16, 1),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def schedule_for(arm: str, start: int):
    mode = ARMS[arm][0]
    if arm == "B":
        return []
    if arm == "Burst":
        return list(range(start, start + 8)) + list(range(start + 68, start + 76))
    if arm == "F16s5":
        return [start + 5 * i for i in range(16)]
    if arm == "F1":
        return [start]
    if arm in ("F16", "A16", "G4_true4", "L16"):
        return list(range(start, start + 16))
    raise ValueError(mode)


@torch.inference_mode()
def run(env, model, reset, start, noise, arm):
    mode = ARMS[arm][0]
    obs, _ = env.reset(seed=reset)
    rewards, actions = [], []
    decision_ms = 0.0
    trace = []
    unhealthy_steps = 0
    first_unhealthy = None
    recovered = False
    seen_unhealthy = False
    sched = set(schedule_for(arm, start))
    for step in range(1000):
        anchor = np.asarray(model.actor.act(obs), dtype=np.float32)
        action = anchor
        if step in sched:
            state = torch.as_tensor(obs, dtype=torch.float32).view(1, -1)
            orig = torch.as_tensor(anchor, dtype=torch.float32).view(1, -1)
            torch.manual_seed(int(noise[step]))
            t0 = time.perf_counter()
            if mode == "G4":
                # True G4: generate and score only 4 DDPM samples.
                pool = model.proposal.sample_many(state, num_samples=4)[0]
                values = model.fqe.q_stats(state.repeat(4, 1), pool)[0]
                assert torch.isfinite(values).all()
                best = int(values.argmax())
                q0 = None
                dist = (pool - orig).square().sum(1)
                take = True
            else:
                pool = model.proposal.sample_many(state, num_samples=32)[0]
                values = model.fqe.q_stats(state.repeat(32, 1), pool)[0]
                q0 = model.fqe.q_stats(state, orig)[0][0]
                assert torch.isfinite(values).all() and torch.isfinite(q0)
                dist = (pool - orig).square().sum(1)
                if mode == "L":
                    ids = torch.argsort(dist, stable=True)[:4]
                    best = int(ids[values[ids].argmax()])
                else:
                    best = int(values.argmax())
                take = (mode != "A") or bool(values[best] > q0)
            decision_ms += (time.perf_counter() - t0) * 1000.0
            if take:
                action = pool[best].numpy()
            actions.append({
                "step": step, "arm": arm, "best": best,
                "pred_gain": float(values[best] - q0) if q0 is not None else None,
                "dist": float(dist[best].sqrt()), "take": int(take),
                "n_samples": 4 if mode == "G4" else 32,
            })
        obs, reward, term, trunc, _ = env.step(action)
        rewards.append(float(reward))
        if start <= step <= start + 25:
            trace.append([int(step - start), float(obs[0]), float(obs[1]),
                          float(np.linalg.norm(action - anchor))])
        if getattr(env.unwrapped, "terminate_when_unhealthy", True) is False or not getattr(env.unwrapped, "_terminate_when_unhealthy", True):
            healthy = bool(env.unwrapped.is_healthy)
            if not healthy:
                unhealthy_steps += 1
                if first_unhealthy is None:
                    first_unhealthy = int(step - start)
                seen_unhealthy = True
            elif seen_unhealthy:
                recovered = True
        if term or trunc:
            break
    assert term or trunc
    post = np.array(rewards[start:], dtype=float)
    return {
        "arm": arm, "ret": float(sum(rewards)), "length": len(rewards),
        "terminated": int(term), "truncated": int(trunc), "calls": len(actions),
        "executed": sum(a["take"] for a in actions), "actions": actions,
        "prefix": float(sum(rewards[:start])),
        "first": float(post[0]) if post.size else None,
        "discounted": float(post @ (0.99 ** np.arange(post.size))),
        "ret100": float(post[:100].sum()),
        "early100": int(term and 0 < len(post) <= 100),
        "decision_ms_total": float(decision_ms), "trace": trace,
        "unhealthy_count": int(unhealthy_steps), "first_unhealthy": first_unhealthy,
        "recovered": bool(recovered),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--seed-base", type=int, default=96)
    p.add_argument("--half", type=int, default=12)
    p.add_argument("--ignore-index", action="store_true")
    p.add_argument("--no-terminate", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    n_parts = 2
    assert 0 <= a.index < len(CELLS) * a.half * n_parts
    g = a.index // (a.half * n_parts)
    local = a.index % (a.half * n_parts)
    seed = a.seed_base + local // n_parts
    part = local % n_parts
    task, policy, md_name, qd_name = CELLS[g]
    name = f"{task}_{policy}_s{seed}_part{part}.jsonl.gz"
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
    paths = [md / f"{tag}_{task}_s{seed}.pt" for tag in (policy, "diff", "world_done")] + [qd / f"fqe_{task}_s{seed}.pt"]
    hashes = {x.name: digest(x) for x in paths}
    model = Store(a.repo, md, qd, task, policy).get(seed)
    assert model.fqe.num_critics == 5 and not model.fqe.rpf
    kwargs = {"terminate_when_unhealthy": False} if a.no_terminate else {}
    env = gym.make(ENVS[task], **kwargs)
    begin = 650000 + 32 * part
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp, "xt") as f:
        for reset in range(begin, begin + (1 if a.smoke else 32)):
            start = int(np.random.default_rng([114, reset]).integers(5, 25))
            noise = np.random.default_rng([seed, reset]).integers(0, np.iinfo(np.int64).max, 1000)
            rows = [run(env, model, reset, start, noise, arm) for arm in ARMS]
            assert max(x["prefix"] for x in rows) == min(x["prefix"] for x in rows)
            by = {x["arm"]: x for x in rows}
            for first, other in [("F1", "F16"), ("F1", "F16s5"), ("F16", "Burst")]:
                def sig(acts):
                    return [(a["step"], a["best"], a["n_samples"]) for a in acts]
                assert sig(by[first]["actions"][:1]) == sig(by[other]["actions"][:1])
                assert by[first]["first"] == by[other]["first"]
            f.write(json.dumps(dict(task=task, policy=policy, seed=seed, reset=reset,
                                    start=start, rows=rows, no_terminate=a.no_terminate),
                                separators=(",", ":"), allow_nan=False) + "\n")
            if (reset + 1) % 8 == 0 or a.smoke:
                print(name, reset, round(time.monotonic() - start_time, 1), flush=True)
    env.close()
    meta = dict(name=name, index=a.index, cell=g, seed_base=a.seed_base, half=a.half,
                sha256=hashes, code=digest(Path(__file__)), smoke=a.smoke,
                no_terminate=a.no_terminate, seconds=time.monotonic() - start_time,
                torch=str(torch.__version__), gym=gym.__version__)
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    tmp.rename(path)


if __name__ == "__main__":
    main()
