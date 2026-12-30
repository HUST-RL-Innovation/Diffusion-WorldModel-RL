"""Stage 13.5 Task 2: zero-retrain IDQL / SfBC test-time baselines on IQL Holdout.

Three IQL Holdout cells (Hopper, Walker, HalfCheetah; seeds 96-107), 32 DDPM
proposals, 16 takeover steps, same start/noise seeds as Stage 13.3 Step 1.1.

Arms:
  B, R16 (controls)
  IDQL_exp70_N32, IDQL_exp90_N32  (expectile implicit weights, tau=.7/.9)
  IDQL_exp70_N4                    (N=4 expectile)
  IDQL_greedy_N4, IDQL_greedy_N32  (greedy twin-Q; N32 == Step 1.1 F16_iqlQ)
  SfBC_b0.5, SfBC_b2.0, SfBC_b5.0  (FQE Boltzmann importance resampling)

IDQL uses the full IQL checkpoint (q1, q2, v, actor), not the actor-only model
loaded by rats_eval.Store.  No weights are trained here.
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
    ("halfcheetah", "iql", "stage132_holdout_hc", "stage132_holdout_hc_ens"),
]
ARMS = [
    "B", "R16",
    "IDQL_exp70_N32", "IDQL_exp90_N32", "IDQL_exp70_N4",
    "IDQL_greedy_N4", "IDQL_greedy_N32",
    "SfBC_b0.5", "SfBC_b2.0", "SfBC_b5.0",
]
SFBC_BETA = {"SfBC_b0.5": 0.5, "SfBC_b2.0": 2.0, "SfBC_b5.0": 5.0}
METHOD = "idql_sfbc_stage135"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_iql_full(path: Path):
    from models.stage76 import IQLAgent
    ck = torch.load(path, map_location="cpu", weights_only=False)
    agent = IQLAgent(
        ck["obs_dim"], ck["action_dim"], ck["action_low"], ck["action_high"],
        hidden=ck["hidden"], device="cpu",
    )
    for key in ("q1", "q2", "v", "actor"):
        getattr(agent, key).load_state_dict(ck[key])
    return agent.eval().requires_grad_(False)


@torch.inference_mode()
def run(env, model, iql, reset, start, noise, arm):
    obs, _ = env.reset(seed=reset)
    rewards, actions = [], []
    decision_ms = 0.0
    for step in range(1000):
        anchor = np.asarray(iql.act(obs), dtype=np.float32)
        action = anchor
        if arm != "B" and start <= step < start + 16:
            state = torch.as_tensor(obs, dtype=torch.float32).view(1, -1)
            orig = torch.as_tensor(anchor, dtype=torch.float32).view(1, -1)
            torch.manual_seed(int(noise[step]))
            t0 = time.perf_counter()
            pool = model.proposal.sample_many(state, num_samples=32)[0]
            if arm == "R16":
                best, take, pred, n_samples = 0, True, None, 32
            elif arm.startswith("IDQL_"):
                sa = torch.cat([state.repeat(32, 1), pool], dim=-1)
                qi = torch.minimum(iql.q1(sa), iql.q2(sa)).squeeze(-1)
                v = iql.v(state).squeeze()
                assert torch.isfinite(qi).all() and torch.isfinite(v)
                if arm == "IDQL_greedy_N4":
                    best, take, n_samples = int(qi[:4].argmax()), True, 4
                    pred = float(qi[best] - v)
                elif arm == "IDQL_greedy_N32":
                    best, take, n_samples = int(qi.argmax()), True, 32
                    pred = float(qi[best] - v)
                elif arm in ("IDQL_exp70_N32", "IDQL_exp90_N32", "IDQL_exp70_N4"):
                    tau = 0.9 if arm == "IDQL_exp90_N32" else 0.7
                    n = 4 if arm.endswith("_N4") else 32
                    adv = qi[:n] - v
                    w = torch.where(adv >= 0, torch.full_like(adv, tau),
                                    torch.full_like(adv, 1.0 - tau))
                    probs = w / w.sum()
                    best = int(torch.multinomial(probs, 1).item())
                    take, n_samples = True, n
                    pred = float(qi[best] - v)
                else:
                    raise ValueError(arm)
            elif arm.startswith("SfBC_"):
                beta = SFBC_BETA[arm]
                q_mean, q_std, q_min = model.fqe.q_stats(state.repeat(32, 1), pool)
                q0_mean = model.fqe.q_stats(state, orig)[0][0]
                assert torch.isfinite(q_mean).all() and torch.isfinite(q0_mean)
                z = (q_mean - q_mean.mean()) / q_mean.std(unbiased=False).clamp_min(1e-6)
                probs = torch.softmax(beta * z, dim=0)
                best = int(torch.multinomial(probs, 1).item())
                take, n_samples = True, 32
                pred = float(q_mean[best] - q0_mean)
            else:
                raise ValueError(arm)
            decision_ms += (time.perf_counter() - t0) * 1000.0
            if take:
                action = pool[best].numpy()
            actions.append({"step": step, "arm": arm, "best": best, "take": int(take),
                            "pred_gain": pred, "n_samples": n_samples})
        obs, reward, term, trunc, _ = env.step(action)
        rewards.append(float(reward))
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
        "decision_ms_total": float(decision_ms),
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
    g = a.index // (a.half * n_parts)
    local = a.index % (a.half * n_parts)
    seed = a.seed_base + local // n_parts
    part = local % n_parts
    task, policy, md_name, qd_name = CELLS[g]
    name = f"idql_{task}_s{seed}_part{part}.jsonl.gz"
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
    iql = load_iql_full(md / f"iql_{task}_s{seed}.pt")
    env = gym.make(ENVS[task])
    begin = 650000 + 32 * part
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp, "xt") as f:
        for reset in range(begin, begin + (1 if a.smoke else 32)):
            start = int(np.random.default_rng([114, reset]).integers(5, 25))
            noise = np.random.default_rng([seed, reset]).integers(0, np.iinfo(np.int64).max, 1000)
            rows = [run(env, model, iql, reset, start, noise, arm) for arm in ARMS]
            assert max(x["prefix"] for x in rows) == min(x["prefix"] for x in rows)
            f.write(json.dumps(dict(task=task, policy=policy, seed=seed, reset=reset,
                                    start=start, rows=rows, method=METHOD),
                               separators=(",", ":"), allow_nan=False) + "\n")
            if (reset + 1) % 8 == 0 or a.smoke:
                print(name, reset, round(time.monotonic() - start_time, 1), flush=True)
    env.close()
    meta = dict(name=name, index=a.index, cell=g, seed_base=a.seed_base, half=a.half,
                sha256=hashes, code=digest(Path(__file__)), smoke=a.smoke,
                seconds=time.monotonic() - start_time, arms=ARMS, method=METHOD,
                torch=str(torch.__version__), gym=gym.__version__)
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    tmp.rename(path)


if __name__ == "__main__":
    main()
