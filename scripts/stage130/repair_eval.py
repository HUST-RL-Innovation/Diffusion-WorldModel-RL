"""Phase 3B-1: anchor-gated LCB repair evaluation.

Candidates always include the base action a_B.  A candidate a* overrides a_B only if
  J(a*) - J(a_B) > tau,
  WM spread(a*) <= kappa_s * WM spread(a_B),
  |Q1-Q2|(a*) <= kappa_q * |Q1-Q2|(a_B) + eps_q,
  p_done(a*) <= p_done(a_B) + delta_done.
H=0 uses direct Twin-Q FQE; H=2 uses the 2-step done-head WM score.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

TASKS = ["walker", "hopper"]
SEEDS = list(range(84, 90))
RESET_BASE = 650000
PROTOCOLS = {"standard": (5, 16), "dense5": (5, 200), "dense1": (1, 1000)}


def setup(repo: Path):
    for p in [str(repo / "scripts/stage120"), str(repo / "scripts/stage130"),
              str(repo), str(repo / "scripts")]:
        if p not in sys.path:
            sys.path.insert(0, p)


class Store:
    def __init__(self, models_dir: Path, task: str):
        self.models_dir, self.task, self.cache = Path(models_dir), task, {}

    def get(self, seed: int):
        if seed not in self.cache:
            from scripts.stage105_walker_audit import TeacherAdapter, load_iql, load_diff
            from models.stage5 import ResidualWorldModelEnsemble
            from train_fqe_twin import load_fqe
            label = f"{self.task}_s{seed}"
            self.cache[seed] = type("M", (), {
                "actor": load_iql(self.models_dir / f"iql_{label}.pt"),
                "proposal": load_diff(self.models_dir / f"diff_{label}.pt"),
                "world": ResidualWorldModelEnsemble.from_checkpoint(
                    str(self.models_dir / f"world_done_{label}.pt"), device="cpu"),
                "q": load_fqe(self.models_dir / f"fqe_{label}.pt", device="cpu"),
                "TeacherAdapter": TeacherAdapter,
            })()
        return self.cache[seed]


@torch.inference_mode()
def score_actions(scorer, horizon, actor, world, critic, teacher_cls, obs, actions):
    state = torch.as_tensor(obs, dtype=torch.float32).view(1, -1).repeat(len(actions), 1)
    if scorer == "fqe":
        from types import SimpleNamespace
        from models.stage5.policy import imagined_value
        adapter = SimpleNamespace(actor=teacher_cls(actor), q1=critic.q1, q2=critic.q2)
        qcrit = critic
    else:
        from models.stage5.policy import imagined_value
        adapter = teacher_cls(actor)
        qcrit = adapter
    if horizon == 2:
        score, _ = imagined_value(state, actions, world, adapter, 0.99, 2, 1.0)
    else:
        q1 = qcrit.q1(state, actions); q2 = qcrit.q2(state, actions)
        score = torch.minimum(q1, q2)
    return score


@torch.inference_mode()
def gate_metrics(scorer, horizon, actor, world, critic, teacher_cls, obs, action, qcrit):
    state = torch.as_tensor(obs, dtype=torch.float32).view(1, -1)
    act = torch.as_tensor(action, dtype=torch.float32).view(1, -1)
    if scorer == "fqe":
        q1, q2 = critic.q1(state, act), critic.q2(state, act)
    else:
        q1, q2 = qcrit.q1(state, act), qcrit.q2(state, act)
    ns, rs, sp, pd = world.predict_with_done(state, act)
    return {"qgap": float((q1 - q2).abs()), "spread": float(sp), "p_done": float(pd)}


def run_arm(env, store, variant, seed, reset, start, stride, interventions, params):
    name, scorer, horizon, rng_kind = variant
    model = store.get(seed)
    actor = model.actor; proposal = model.proposal; world = model.world; critic = model.q
    ta = model.TeacherAdapter
    obs, _ = env.reset(seed=reset)
    noise = np.random.default_rng([seed, reset]).integers(0, np.iinfo(np.int64).max, 1000)
    rewards = []; term = trunc = False; t = 0; calls = 0; overrides = 0
    stats = {"gain": [], "spread_ratio": [], "qgap_ratio": [], "pd_diff": [], "dist": [], "gate_pass": []}
    for t in range(1000):
        anchor = np.asarray(actor.act(obs), dtype=np.float32)
        action = anchor
        rel = t - start
        if name != "B" and 0 <= rel and rel % stride == 0:
            k = rel // stride
            if k < interventions:
                torch.manual_seed(int(noise[t]))
                with torch.no_grad():
                    pool = proposal.sample_many(torch.as_tensor(obs, dtype=torch.float32).view(1, -1),
                                                num_samples=32)[0]
                anc_t = torch.as_tensor(anchor, dtype=torch.float32).view(1, -1)
                dist = torch.cdist(anc_t, pool).squeeze(0)
                anchor_idx = int(dist.argmin()) if float(dist.min()) < 1e-6 else len(pool)
                pool_full = pool if anchor_idx < len(pool) else torch.cat([pool, anc_t], dim=0)
                near = torch.argsort((pool - anc_t).square().sum(1), stable=True)[:4].numpy()
                if rng_kind == "L":
                    cand = list(near)
                    if anchor_idx not in cand:
                        cand.append(anchor_idx)
                else:
                    cand = list(range(len(pool_full)))
                acts = pool_full[cand]
                scores = score_actions(scorer, horizon, actor, world, critic, ta, obs, acts)
                local_best = int(scores.argmax()); best_idx = cand[local_best]
                anchor_score = float(score_actions(scorer, horizon, actor, world, critic, ta, obs, anc_t)[0])
                best_score = float(scores[local_best])
                best_act = pool_full[best_idx].numpy()
                qcrit = critic if scorer == "fqe" else ta(actor)
                mb = gate_metrics(scorer, horizon, actor, world, critic, ta, obs, best_act, qcrit)
                ma = gate_metrics(scorer, horizon, actor, world, critic, ta, obs, anchor, qcrit)
                gain = best_score - anchor_score
                spread_ratio = mb["spread"] / max(ma["spread"], 1e-9)
                qgap_ratio = mb["qgap"] / max(ma["qgap"], 1e-9)
                pd_diff = mb["p_done"] - ma["p_done"]
                is_anchor = best_idx == anchor_idx
                gate = (not is_anchor and overrides < params["max_overrides"]
                        and gain > params["tau"] and spread_ratio <= params["ks"]
                        and qgap_ratio <= params["kq"] and pd_diff <= params["dd"])
                if gate:
                    action = best_act; overrides += 1
                stats["gain"].append(gain); stats["spread_ratio"].append(spread_ratio)
                stats["qgap_ratio"].append(qgap_ratio); stats["pd_diff"].append(pd_diff)
                stats["dist"].append(float((torch.as_tensor(action) - anc_t).norm()))
                stats["gate_pass"].append(int(gate))
                calls += 1
        obs, reward, term, trunc, _ = env.step(action)
        rewards.append(float(reward))
        if term or trunc:
            break
    assert term or trunc
    agg = {k: (float(np.mean(v)) if v else None) for k, v in stats.items()}
    return {"variant": name, "return": float(sum(rewards)), "length": len(rewards),
            "terminated": bool(term), "truncated": bool(trunc), "calls": calls,
            "overrides": overrides, "override_rate": overrides / calls if calls else 0.0,
            "stats": agg}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--models-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--protocol", choices=tuple(PROTOCOLS), default="standard")
    p.add_argument("--index", type=int, required=True, help="0-47: 12 models x 4 shards")
    p.add_argument("--tau", type=float, default=0.10)
    p.add_argument("--ks", type=float, default=1.05)
    p.add_argument("--kq", type=float, default=1.25)
    p.add_argument("--dd", type=float, default=1e-5)
    p.add_argument("--max-overrides", type=int, default=10**6)
    p.add_argument("--seed-base", type=int, default=84,
                   help="first seed; indices map over --half seeds x 2 tasks x 4 shards")
    p.add_argument("--half", type=int, default=6, help="number of seeds per task")
    args = p.parse_args(argv)
    setup(args.repo)
    assert 0 <= args.index < args.half * 2 * 4
    m = args.index // 4; shard = args.index % 4
    task = "walker" if m < args.half else "hopper"; seed = args.seed_base + (m % args.half)
    store = Store(args.models_dir, task)
    env = gym.make("Hopper-v5" if task == "hopper" else "Walker2d-v5")
    stride, interventions = PROTOCOLS[args.protocol]
    params = {"tau": args.tau, "ks": args.ks, "kq": args.kq, "dd": args.dd,
              "max_overrides": args.max_overrides}
    variants = [("B", None, None, None),
                ("G0_F", "fqe", 0, "F"), ("G0_L", "fqe", 0, "L"),
                ("G2_F", "fqe", 2, "F"), ("G2_L", "fqe", 2, "L")]
    resets = list(range(RESET_BASE, RESET_BASE + 64))[shard * 16: shard * 16 + 16]
    dest = args.out_dir / "raw" / f"repair_{args.protocol}_{task}_s{seed}_sh{shard}.jsonl.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    with gzip.open(dest.with_suffix(".partial"), "xt", compresslevel=4) as f:
        for reset in resets:
            start = int(np.random.default_rng([114, reset]).integers(5, 25))
            for v in variants:
                z = run_arm(env, store, v, seed, reset, start, stride, interventions, params)
                f.write(json.dumps({"task": task, "seed": seed, "reset": reset, "start": start,
                                    "protocol": args.protocol, "params": params, **z},
                                   allow_nan=False, separators=(",", ":")) + "\n")
    env.close(); dest.with_suffix(".partial").replace(dest)
    print(json.dumps({"task": task, "seed": seed, "shard": shard, "protocol": args.protocol}))


if __name__ == "__main__":
    main()
