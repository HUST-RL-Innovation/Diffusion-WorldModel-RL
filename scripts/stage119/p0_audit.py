"""P0: FQE-seed disagreement, regret and branch-value bias for K=4..32.

One fixed Hopper IQL actor (seed 52), one fixed proposal/WM, five independently
trained FQE evaluators (fit seeds 13000..13004).  Candidate pools are 32 actions;
K is either the nearest-K set to the actor (primary) or the first-K prefix
(secondary pure-count check).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def setup(repo: Path):
    prior = repo / "runs/stage115_local_rank_20261212"
    for p in reversed([str(repo), str(prior / "code"), str(repo / "scripts/stage115"), str(HERE)]):
        if p not in sys.path:
            sys.path.insert(0, p)


def sha256(path: Path):
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_models(repo, models_dir, run_dir, actor_seed=52):
    from scripts.stage105_walker_audit import TeacherAdapter, load_diff, load_iql
    from models.stage5 import ResidualWorldModelEnsemble
    from stage113_train_fqe import load_fqe
    label = f"hopper_s{actor_seed}"
    actor = load_iql(models_dir / f"iql_{label}.pt")
    proposal = load_diff(models_dir / f"diff_{label}.pt")
    world = ResidualWorldModelEnsemble.from_checkpoint(
        str(models_dir / f"world_{label}.pt"), device="cpu")
    qs = [load_fqe(run_dir / "models" / f"fqe_p0_hopper_s{actor_seed}_f{13000 + j}.pt")
          for j in range(5)]
    return actor, proposal, world, qs


def adapter(actor, q):
    from scripts.stage105_walker_audit import TeacherAdapter
    return SimpleNamespace(actor=TeacherAdapter(actor), q1=q.q1, q2=q.q2)


def wm_scores(world, q, actor, obs, pool):
    from models.stage5.policy import imagined_value
    state = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1).repeat(len(pool), 1)
    with torch.no_grad():
        s, _ = imagined_value(state, pool, world, adapter(actor, q), 0.99, 2, 1.0)
    return s


def direct_q(q, obs, pool):
    with torch.no_grad():
        return q(torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1).repeat(len(pool), 1),
                 pool)


def branch_return(env, actor, reset, prefix, first, horizon=80):
    obs, _ = env.reset(seed=reset)
    for a in prefix:
        obs, _, term, trunc, _ = env.step(np.asarray(a, dtype=np.float32))
        if term or trunc:
            raise RuntimeError("prefix terminated before branch state")
    obs, r, term, trunc, _ = env.step(np.asarray(first, dtype=np.float32))
    ret = float(r); done = bool(term or trunc); t = 0
    for t in range(1, horizon):
        if done:
            break
        obs, r, term, trunc, _ = env.step(np.asarray(actor.act(obs), dtype=np.float32))
        ret += (0.99 ** t) * float(r); done = bool(term or trunc)
    return ret


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--models-dir", required=True)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--states", type=int, default=32)
    args = p.parse_args(argv)
    setup(Path(args.repo))
    repo, run_dir, models_dir = Path(args.repo), Path(args.run_dir), Path(args.models_dir)
    out = Path(args.out_dir) if args.out_dir else run_dir / "summary"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    actor, proposal, world, qs = load_models(repo, models_dir, run_dir)
    env = gym.make("Hopper-v5")
    states = []
    reset = 603000
    while len(states) < args.states:
        obs, _ = env.reset(seed=reset)
        start = int(np.random.default_rng([114, reset]).integers(5, 25))
        prefix = []
        ok = True
        for _ in range(start):
            a = actor.act(obs); prefix.append(a)
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                ok = False; break
        if ok:
            states.append({"reset": reset, "start": start, "prefix": np.asarray(prefix, dtype=np.float32),
                           "obs": np.asarray(obs, dtype=np.float32)})
        reset += 1
        if reset > 603000 + 200:
            raise RuntimeError("too few states")
    choices, pool_rows, evaluator_rows = [], [], []
    branch_cache = {}
    for si, st in enumerate(states):
        obs = st["obs"]
        for pool_idx in (0, 1):
            noise_seed = int(np.random.default_rng([130, st["reset"], pool_idx]).integers(
                0, np.iinfo(np.int64).max))
            torch.manual_seed(noise_seed)
            with torch.no_grad():
                pool = proposal.sample_many(torch.as_tensor(obs, dtype=torch.float32).view(1, -1),
                                            num_samples=32)[0]
            anchor = np.asarray(actor.act(obs), dtype=np.float32)
            d2 = (pool - torch.as_tensor(anchor, dtype=torch.float32)).square().sum(1)
            near = torch.argsort(d2, stable=True).numpy()
            # True branch returns, once per candidate in this pool.
            key = (st["reset"], pool_idx)
            true = np.asarray([branch_return(env, actor, st["reset"], st["prefix"],
                                             pool[i].numpy()) for i in range(32)])
            branch_cache[key] = true
            for qi, q in enumerate(qs):
                w = wm_scores(world, q, actor, obs, pool).numpy()
                qd = direct_q(q, obs, pool).numpy()
                for mode in ("nearest", "prefix"):
                    for k in (4, 8, 16, 32):
                        idxs = near[:k] if mode == "nearest" else np.arange(k)
                        sel = int(idxs[int(w[idxs].argmax())])
                        pool_rows.append({
                            "state": si, "reset": st["reset"], "pool": pool_idx,
                            "mode": mode, "evaluator": qi, "K": k,
                            "selected": sel, "true": float(true[sel]),
                            "oracle": float(true[idxs].max()),
                            "regret": float(true[idxs].max() - true[sel]),
                            "direct_q": float(qd[sel]),
                            "wm_score": float(w[sel]),
                            "bias_direct": float(qd[sel] - true[sel]),
                            "bias_wm": float(w[sel] - true[sel]),
                            "abs_bias_direct": float(abs(qd[sel] - true[sel])),
                            "abs_bias_wm": float(abs(w[sel] - true[sel])),
                        })
    env.close()
    # Aggregate: agreement across the five evaluators at each (state, pool, mode, K).
    df = {}
    for r in pool_rows:
        df.setdefault((r["state"], r["reset"], r["pool"], r["mode"], r["K"]), []).append(r)
    agree_rows = []
    for key, rs in df.items():
        rs = sorted(rs, key=lambda x: x["evaluator"])
        idx = [r["selected"] for r in rs]
        pairs = sum(idx[i] == idx[j] for i in range(5) for j in range(i + 1, 5)) / 10
        agree_rows.append({"state": key[0], "reset": key[1], "pool": key[2], "mode": key[3], "K": key[4],
                           "all_agree": int(len(set(idx)) == 1), "pairwise_agreement": pairs,
                           "oracle": rs[0]["oracle"], "mean_regret": np.mean([r["regret"] for r in rs])})
    # Summary per mode/K.
    summary = []
    for mode in ("nearest", "prefix"):
        for k in (4, 8, 16, 32):
            rs = [r for r in pool_rows if r["mode"] == mode and r["K"] == k]
            ag = [r for r in agree_rows if r["mode"] == mode and r["K"] == k]
            summary.append({
                "mode": mode, "K": k, "n_pools": len(ag),
                "mean_pairwise_agreement": float(np.mean([r["pairwise_agreement"] for r in ag])),
                "all_agree_rate": float(np.mean([r["all_agree"] for r in ag])),
                "mean_regret": float(np.mean([r["regret"] for r in rs])),
                "median_regret": float(np.median([r["regret"] for r in rs])),
                "mean_oracle": float(np.mean([r["oracle"] for r in rs])),
                "mean_selected_true": float(np.mean([r["true"] for r in rs])),
                "mean_bias_direct": float(np.mean([r["bias_direct"] for r in rs])),
                "mae_direct": float(np.mean([r["abs_bias_direct"] for r in rs])),
                "mean_bias_wm": float(np.mean([r["bias_wm"] for r in rs])),
                "mae_wm": float(np.mean([r["abs_bias_wm"] for r in rs])),
            })
    with (out / "p0_audit_pool.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pool_rows[0])); w.writeheader(); w.writerows(pool_rows)
    with (out / "p0_audit_agreement.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(agree_rows[0])); w.writeheader(); w.writerows(agree_rows)
    with (out / "p0_audit_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    manifest = {"actor_seed": 52, "task": "hopper", "evaluator_fit_seeds": list(range(13000, 13005)),
                "states": len(states), "pools_per_state": 2, "candidate_pool": 32,
                "resets": [s["reset"] for s in states],
                "branch_horizon": 80, "branch_gamma": 0.99,
                "code_sha256": sha256(Path(__file__)),
                "summary": str(out / "p0_audit_summary.csv")}
    (out / "p0_audit_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
