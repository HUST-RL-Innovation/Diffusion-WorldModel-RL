"""Phase 2B-2a mechanism diagnostics on frozen 200k models.

Variants: B, FQE/IQL-Q scorer x H=0/H=2 x L/F, plus FQE H=2 anchor-included
controls.  No retraining.  Records anchor inclusion, override rate, distances,
scores, Q gaps, WM disagreement and done probability for selected/anchor.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch

TASKS = ["walker", "hopper"]
SEEDS = list(range(84, 90))
RESET_BASE = 650000
VARIANTS = [
    ("B", None, None, None, False),
    ("FQE_H2_L", "fqe", 2, "L", False),
    ("FQE_H2_F", "fqe", 2, "F", False),
    ("FQE_H0_L", "fqe", 0, "L", False),
    ("FQE_H0_F", "fqe", 0, "F", False),
    ("IQL_H2_L", "iql", 2, "L", False),
    ("IQL_H2_F", "iql", 2, "F", False),
    ("IQL_H0_L", "iql", 0, "L", False),
    ("IQL_H0_F", "iql", 0, "F", False),
    ("FQE_H2_L_A", "fqe", 2, "L", True),
    ("FQE_H2_F_A", "fqe", 2, "F", True),
]


def setup(repo: Path):
    for p in [str(repo / "scripts/stage120"), str(repo / "scripts/stage130"),
              str(repo), str(repo / "scripts")]:
        if p not in sys.path:
            sys.path.insert(0, p)


def load_components(models_dir: Path, task: str, seed: int):
    from scripts.stage105_walker_audit import TeacherAdapter, load_iql, load_diff
    from models.stage5 import ResidualWorldModelEnsemble
    from train_fqe_twin import load_fqe
    label = f"{task}_s{seed}"
    actor = load_iql(models_dir / f"iql_{label}.pt")
    proposal = load_diff(models_dir / f"diff_{label}.pt")
    world = ResidualWorldModelEnsemble.from_checkpoint(str(models_dir / f"world_done_{label}.pt"), device="cpu")
    critic = load_fqe(models_dir / f"fqe_{label}.pt", device="cpu")
    return actor, proposal, world, critic, TeacherAdapter


@torch.inference_mode()
def score_actions(scorer, horizon, actor, proposal, world, critic, obs, actions, teacher_adapter_cls):
    state = torch.as_tensor(obs, dtype=torch.float32).view(1, -1).repeat(len(actions), 1)
    if scorer == "fqe":
        adapter = SimpleNamespace(actor=teacher_adapter_cls(actor), q1=critic.q1, q2=critic.q2)
        qcritic = critic
    else:
        adapter = teacher_adapter_cls(actor)
        qcritic = adapter
    if horizon == 2:
        from models.stage5.policy import imagined_value
        score, _ = imagined_value(state, actions, world, adapter, 0.99, 2, 1.0)
    else:
        q1 = qcritic.q1(state, actions); q2 = qcritic.q2(state, actions)
        score = torch.minimum(q1, q2)
    return score


@torch.inference_mode()
def event_metrics(scorer, horizon, actor, proposal, world, critic, teacher_adapter_cls, obs, pool, pick, anchor, near):
    state = torch.as_tensor(obs, dtype=torch.float32).view(1, -1)
    sel = pool[pick].view(1, -1)
    anc = torch.as_tensor(anchor, dtype=torch.float32).view(1, -1)
    # Scores for selected and anchor using the same scorer.
    s_sel = score_actions(scorer, horizon, actor, proposal, world, critic, obs, sel, teacher_adapter_cls)[0]
    s_anc = score_actions(scorer, horizon, actor, proposal, world, critic, obs, anc, teacher_adapter_cls)[0]
    if scorer == "fqe":
        qcrit = critic
    else:
        qcrit = teacher_adapter_cls(actor)
    q1s, q2s = qcrit.q1(state, sel), qcrit.q2(state, sel)
    q1a, q2a = qcrit.q1(state, anc), qcrit.q2(state, anc)
    ns, rs, sp_s, pd_s = world.predict_with_done(state, sel)
    na, ra, sp_a, pd_a = world.predict_with_done(state, anc)
    sel_d = float((sel - anc).norm())
    pool_d = torch.cdist(anc, pool).squeeze(0)
    min_d = float(pool_d.min())
    return {
        "selected": int(pick), "selected_dist": sel_d,
        "min_pool_dist": min_d, "anchor_in_pool": bool(min_d < 1e-6),
        "override": bool(sel_d > 1e-6),
        "score_selected": float(s_sel), "score_anchor": float(s_anc),
        "score_gain": float(s_sel - s_anc),
        "q1_selected": float(q1s), "q2_selected": float(q2s),
        "q1_anchor": float(q1a), "q2_anchor": float(q2a),
        "q_gap_selected": float((q1s - q2s).abs()), "q_gap_anchor": float((q1a - q2a).abs()),
        "wm_spread_selected": float(sp_s), "wm_spread_anchor": float(sp_a),
        "p_done_selected": float(pd_s), "p_done_anchor": float(pd_a),
        "near": [int(x) for x in near] if near is not None else None,
    }


def run_variant(env, actor, proposal, world, critic, teacher_adapter_cls, variant, reset, seed, start):
    name, scorer, horizon, rng_kind, include_anchor = variant
    obs, _ = env.reset(seed=reset)
    noise = np.random.default_rng([seed, reset]).integers(0, np.iinfo(np.int64).max, 1000)
    events = []
    rewards = []; term = trunc = False; t = 0; calls = 0
    for t in range(1000):
        anchor = np.asarray(actor.act(obs), dtype=np.float32)
        action = anchor
        rel = t - start
        if name != "B" and 0 <= rel and rel % 5 == 0 and rel // 5 < 16:
            k = rel // 5
            torch.manual_seed(int(noise[t]))
            with torch.no_grad():
                pool = proposal.sample_many(torch.as_tensor(obs, dtype=torch.float32).view(1, -1),
                                            num_samples=32)[0]
            pool_full = pool
            near = torch.argsort((pool - torch.as_tensor(anchor, dtype=torch.float32)).square().sum(1),
                                 stable=True)[:4].numpy()
            if include_anchor:
                dist = torch.cdist(torch.as_tensor(anchor, dtype=torch.float32).view(1, -1), pool).squeeze(0)
                anchor_in = bool(float(dist.min()) < 1e-6)
                if not anchor_in:
                    pool_full = torch.cat([pool, torch.as_tensor(anchor, dtype=torch.float32).view(1, -1)], dim=0)
                    anchor_idx = len(pool)
                else:
                    anchor_idx = int(dist.argmin())
                if rng_kind == "L":
                    cand = list(near)
                    if anchor_idx not in cand:
                        cand.append(anchor_idx)
                else:
                    cand = list(range(len(pool_full)))
            else:
                cand = list(near) if rng_kind == "L" else list(range(len(pool_full)))
            acts = pool_full[cand]
            scores = score_actions(scorer, horizon, actor, proposal, world, critic, obs, acts, teacher_adapter_cls)
            pick = int(scores.argmax())
            pick_full = cand[pick]
            action = pool_full[pick_full].numpy()
            calls += 1
            ev = {"k": k, "t": t, "variant": name, "mode": rng_kind,
                  "action": [float(x) for x in action],
                  **event_metrics(scorer, horizon, actor, proposal, world, critic, teacher_adapter_cls,
                                  obs, pool_full, pick_full, anchor, near)}
            events.append(ev)
        obs, reward, term, trunc, _ = env.step(action)
        rewards.append(float(reward))
        if term or trunc:
            break
    assert term or trunc
    return {"variant": name, "return": float(sum(rewards)), "length": len(rewards),
            "terminated": bool(term), "truncated": bool(trunc), "calls": calls,
            "events": events}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--models-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--index", type=int, required=True, help="0-47: 12 models x 4 shards")
    p.add_argument("--all-starts", action="store_true")
    args = p.parse_args(argv)
    setup(args.repo)
    assert 0 <= args.index < 48
    m = args.index // 4; shard = args.index % 4
    task = "walker" if m < 6 else "hopper"
    seed = 84 + (m % 6)
    actor, proposal, world, critic, teacher_adapter_cls = load_components(args.models_dir, task, seed)
    env = gym.make("Hopper-v5" if task == "hopper" else "Walker2d-v5")
    resets = list(range(RESET_BASE, RESET_BASE + 64))
    if not args.all_starts:
        resets = resets[shard * 16: shard * 16 + 16]
    dest = args.out_dir / "raw" / f"mech_{task}_s{seed}_sh{shard}.jsonl.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    with gzip.open(dest.with_suffix(".partial"), "xt", compresslevel=4) as f:
        for reset in resets:
            start = int(np.random.default_rng([114, reset]).integers(5, 25))
            for variant in VARIANTS:
                z = run_variant(env, actor, proposal, world, critic, teacher_adapter_cls, variant, reset, seed, start)
                rec = {"task": task, "seed": seed, "reset": reset, "start": start, **z}
                f.write(json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n")
    env.close(); dest.with_suffix(".partial").replace(dest)
    print(json.dumps({"task": task, "seed": seed, "shard": shard, "variants": len(VARIANTS), "resets": len(resets)}))


if __name__ == "__main__":
    main()
