"""Stage 13.3 Step 1.1: holdout pessimism/soft-scoring + R16 controls.

All arms use the same seed/reset/start/noise and the same 32-sample DDPM pool.
Arms: B, R16, F16_mean, F16_minQ, F16_lcb2, A16_lcb2, F16_soft, F16_iqlQ (IQL only).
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
ARMS_IQL = ["B", "R16", "F16_mean", "F16_minQ", "F16_lcb2", "A16_lcb2", "F16_soft", "F16_iqlQ"]
ARMS_TD3 = ["B", "R16", "F16_mean", "F16_minQ", "F16_lcb2", "A16_lcb2", "F16_soft"]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def run(env, model, reset, start, noise, arm):
    policy = "iql" if hasattr(model.actor, "q1") and arm == "F16_iqlQ" else "other"
    obs, _ = env.reset(seed=reset)
    rewards, actions = [], []
    decision_ms = 0.0
    trace = []
    for step in range(1000):
        anchor = np.asarray(model.actor.act(obs), dtype=np.float32)
        action = anchor
        if arm != "B" and start <= step < start + 16:
            state = torch.as_tensor(obs, dtype=torch.float32).view(1, -1)
            orig = torch.as_tensor(anchor, dtype=torch.float32).view(1, -1)
            torch.manual_seed(int(noise[step]))
            t0 = time.perf_counter()
            pool = model.proposal.sample_many(state, num_samples=32)[0]
            if arm == "R16":
                best, take = 0, True
                pred = None
            elif arm == "F16_iqlQ":
                sa = torch.cat([state.repeat(32, 1), pool], dim=-1)
                qi = torch.minimum(model.actor.q1(sa), model.actor.q2(sa)).squeeze(-1)
                assert torch.isfinite(qi).all()
                best, take = int(qi.argmax()), True
                pred = float(qi[best] - torch.minimum(
                    model.actor.q1(torch.cat([state, orig], dim=-1)),
                    model.actor.q2(torch.cat([state, orig], dim=-1))).squeeze())
            else:
                q_mean, q_std, q_min = model.fqe.q_stats(state.repeat(32, 1), pool)
                q0_mean, q0_std, q0_min = model.fqe.q_stats(state, orig)
                q0_mean, q0_std = q0_mean[0], q0_std[0]
                assert torch.isfinite(q_mean).all() and torch.isfinite(q_std).all()
                if arm == "F16_mean":
                    best, take, pred = int(q_mean.argmax()), True, float(q_mean.max() - q0_mean)
                elif arm == "F16_minQ":
                    best, take, pred = int(q_min.argmax()), True, float(q_min.max() - q0_min[0])
                elif arm == "F16_lcb2":
                    lcb = q_mean - 2.0 * q_std
                    best, take, pred = int(lcb.argmax()), True, float(lcb.max() - (q0_mean - 2.0 * q0_std))
                elif arm == "A16_lcb2":
                    lcb = q_mean - 2.0 * q_std
                    best = int(lcb.argmax())
                    take = bool(lcb[best] > (q0_mean - 2.0 * q0_std))
                    pred = float(lcb[best] - (q0_mean - 2.0 * q0_std))
                elif arm == "F16_soft":
                    z = (q_mean - q_mean.mean()) / q_mean.std(unbiased=False).clamp_min(1e-6)
                    probs = torch.softmax(2.0 * z, dim=0)
                    best, take, pred = int(torch.multinomial(probs, 1).item()), True, None
                else:
                    raise ValueError(arm)
            decision_ms += (time.perf_counter() - t0) * 1000.0
            if take:
                action = pool[best].numpy()
            actions.append({"step": step, "arm": arm, "best": best, "take": int(take),
                            "pred_gain": pred, "n_samples": 32})
        obs, reward, term, trunc, _ = env.step(action)
        rewards.append(float(reward))
        if start <= step <= start + 25:
            trace.append([int(step - start), float(obs[0]), float(obs[1]),
                          float(np.linalg.norm(action - anchor))])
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
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--seed-base", type=int, default=96)
    p.add_argument("--half", type=int, default=12)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    n_parts = 2
    assert 0 <= a.index < len(CELLS) * a.half * n_parts
    g = a.index // (a.half * n_parts); local = a.index % (a.half * n_parts)
    seed = a.seed_base + local // n_parts; part = local % n_parts
    task, policy, md_name, qd_name = CELLS[g]
    name = f"critic_{task}_{policy}_s{seed}_part{part}.jsonl.gz"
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
    arms = ARMS_IQL if policy == "iql" else ARMS_TD3
    env = gym.make(ENVS[task])
    begin = 650000 + 32 * part
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp, "xt") as f:
        for reset in range(begin, begin + (1 if a.smoke else 32)):
            start = int(np.random.default_rng([114, reset]).integers(5, 25))
            noise = np.random.default_rng([seed, reset]).integers(0, np.iinfo(np.int64).max, 1000)
            rows = [run(env, model, reset, start, noise, arm) for arm in arms]
            assert max(x["prefix"] for x in rows) == min(x["prefix"] for x in rows)
            f.write(json.dumps(dict(task=task, policy=policy, seed=seed, reset=reset,
                                    start=start, rows=rows), separators=(",", ":"), allow_nan=False) + "\n")
            if (reset + 1) % 8 == 0 or a.smoke:
                print(name, reset, round(time.monotonic() - start_time, 1), flush=True)
    env.close()
    meta = dict(name=name, index=a.index, cell=g, seed_base=a.seed_base, half=a.half,
                sha256=hashes, code=digest(Path(__file__)), smoke=a.smoke,
                seconds=time.monotonic() - start_time, arms=arms,
                torch=str(torch.__version__), gym=gym.__version__)
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    tmp.rename(path)


if __name__ == "__main__":
    main()
