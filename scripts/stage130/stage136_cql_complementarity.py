"""Stage 13.6 Phase 1A: zero-retrain calibrated-CQL x structural dense1 matrix.

Dev seeds 84-89, Hopper/Walker/HalfCheetah, 64 paired starts/model, full-episode
dense1.  Every arm is evaluated with both the plain 5-member FQE and the
calibrated CQL margin 0.01 FQE.  TR16 / RATSB2 reuse rats_eval.rats_step.

Arms (per FQE tag):
  B          direct actor (identical across tags; recorded once per reset)
  F_H0       32 DDPM proposals, argmax mean FQE, every step from start
  G4_H0      first 4 of the 32 proposals, argmax mean FQE, every step
  L_H0       nearest 4 of the 32 proposals to the actor anchor, argmax mean FQE
  F_H0_s5    32 DDPM proposals, argmax mean FQE, every 5th step from start
  A_H0_lcb2  32 proposals + anchor, symmetric LCB(beta=2), take only if better
  L_H0_lcb2  nearest 4 + anchor, symmetric LCB(beta=2), take only if better
  TR16       anchor + 16 local Gaussian proposals, WM filter, LCB>UCB beta=.6,
             cooldown 5, zero DDPM
  RATSB2     anchor + 16 local + 16 DDPM, WM filter, LCB>UCB beta=.6,
             cooldown 5, DDPM budget 2

The code path for direct arms is self-contained; RATS arms call rats_eval.rats_step
so the existing trust-region logic is not reimplemented.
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

TASKS = ["hopper", "walker", "halfcheetah"]
ENVS = {"walker": "Walker2d-v5", "hopper": "Hopper-v5", "halfcheetah": "HalfCheetah-v5"}
ARMS = [
    "B", "F_H0", "G4_H0", "L_H0", "F_H0_s5",
    "A_H0_lcb2", "L_H0_lcb2", "TR16", "RATSB2",
]
RATS_ARMS = {"TR16", "RATSB2"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arm_cfg(arm: str) -> dict:
    cfg = {
        "pool_mode": "tr" if arm == "TR16" else "mix",
        "filter": "wm", "kappa_s": 1.05, "delta_d": 1e-5, "eps_s": 1e-5,
        "eps_q": 1e-6, "cooldown": 5, "k_local": 8, "k_ddpm": 16,
        "proj_radius": 0.30,
        "ddpm_budget": 0 if arm == "TR16" else 2,
        "budget_fallback": "anchor",
        "store_events": False,
    }
    return cfg


@torch.inference_mode()
def run_arm(env, model, reset: int, start: int, noise, arm: str, max_steps: int = 1000):
    from rats_eval import rats_step
    obs, _ = env.reset(seed=reset)
    rewards = []
    term = trunc = False
    calls = executed = overrides = ddpm_overrides = skipped = 0
    decision_ms = 0.0
    cooldown_left = 0
    cfg = arm_cfg(arm) if arm in RATS_ARMS else None
    for t in range(max_steps):
        anchor = np.asarray(model.actor.act(obs), dtype=np.float32)
        action = anchor
        rel = t - start
        if arm != "B" and rel >= 0:
            do_search = True
            if arm == "F_H0_s5":
                do_search = (rel % 5 == 0)
            if arm in RATS_ARMS and cooldown_left > 0:
                cooldown_left -= 1
                skipped += 1
                do_search = False
            if do_search:
                t0 = time.perf_counter()
                if arm in RATS_ARMS:
                    a, d, ov, origin = rats_step(
                        model, obs, anchor, torch.from_numpy(anchor), noise[t], cfg,
                        0.6, ddpm_used=ddpm_overrides,
                    )
                    if ov and origin == "ddpm" and ddpm_overrides >= cfg["ddpm_budget"]:
                        ov = False
                        a = anchor
                    calls += 1
                    if ov:
                        overrides += 1
                        cooldown_left = cfg["cooldown"]
                        if origin == "ddpm":
                            ddpm_overrides += 1
                        action = a
                    executed += int(ov)
                else:
                    torch.manual_seed(int(noise[t]))
                    state = torch.as_tensor(obs, dtype=torch.float32).view(1, -1)
                    orig = torch.as_tensor(anchor, dtype=torch.float32).view(1, -1)
                    pool = model.proposal.sample_many(state, num_samples=32)[0]
                    if arm == "G4_H0":
                        cand = pool[:4]
                        scores = model.fqe.q_stats(state.repeat(len(cand), 1), cand)[0]
                        best = int(scores.argmax())
                        action = cand[best].numpy()
                        executed += 1
                    elif arm == "L_H0":
                        dist = (pool - orig).square().sum(1)
                        cand = pool[torch.argsort(dist, stable=True)[:4]]
                        scores = model.fqe.q_stats(state.repeat(len(cand), 1), cand)[0]
                        best = int(scores.argmax())
                        action = cand[best].numpy()
                        executed += 1
                    elif arm in ("A_H0_lcb2", "L_H0_lcb2"):
                        if arm == "L_H0_lcb2":
                            dist = (pool - orig).square().sum(1)
                            cand = pool[torch.argsort(dist, stable=True)[:4]]
                        else:
                            cand = pool
                        qm, qs, _ = model.fqe.q_stats(state.repeat(len(cand), 1), cand)
                        q0m, q0s, _ = model.fqe.q_stats(state, orig)
                        lcb = qm - 2.0 * qs
                        lcb0 = q0m[0] - 2.0 * q0s[0]
                        best = int(lcb.argmax())
                        if float(lcb[best]) > float(lcb0):
                            action = cand[best].numpy()
                            executed += 1
                    else:  # F_H0 and F_H0_s5
                        scores = model.fqe.q_stats(state.repeat(32, 1), pool)[0]
                        best = int(scores.argmax())
                        action = pool[best].numpy()
                        executed += 1
                    calls += 1
                decision_ms += (time.perf_counter() - t0) * 1000.0
        obs, rew, term, trunc, _ = env.step(action)
        rewards.append(float(rew))
        if term or trunc:
            break
    # Smoke runs truncate the loop artificially; full runs must terminate.
    if max_steps >= 1000:
        assert term or trunc
    return {
        "arm": arm, "ret": float(sum(rewards)), "length": len(rewards),
        "terminated": int(term), "truncated": int(trunc),
        "calls": calls, "executed": executed, "overrides": overrides if arm in RATS_ARMS else executed,
        "ddpm_overrides": ddpm_overrides, "cooldown_skipped": skipped,
        "override_rate": (executed / calls) if calls else 0.0,
        "decision_ms_total": float(decision_ms),
        "prefix": float(sum(rewards[:start])) if start > 0 else 0.0,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--seed-base", type=int, default=84)
    p.add_argument("--half", type=int, default=6)
    p.add_argument("--n-parts", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--resets-per-part", type=int, default=16)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--cql-tag", default="margin_a0.01")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    arms = [x for x in a.arms.split(",") if x]
    assert "B" in arms
    per_task = a.half * a.n_parts
    assert 0 <= a.index < len(TASKS) * per_task
    task = TASKS[a.index // per_task]
    local = a.index % per_task
    seed = a.seed_base + local // a.n_parts
    part = local % a.n_parts
    n_resets = 1 if a.smoke else a.resets_per_part
    name = f"cqlcomp_{task}_s{seed}_sh{part}.jsonl.gz"
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / name
    if path.exists() and not a.smoke:
        print("skip existing", name, flush=True)
        return
    t_start = time.monotonic()
    sys.path.insert(0, str(a.repo / "scripts/stage130"))
    from rats_eval import setup, Store, ENVS as RATS_ENVS
    from train_fqe_ensemble import load_fqe_ensemble
    setup(a.repo)
    torch.set_num_threads(1)
    md_name = "stage130" if task in ("hopper", "walker") else "stage130_hc"
    plain_qd_name = "stage130_ens_hc" if task == "halfcheetah" else "stage130_ens_200k"
    cql_qd_name = f"stage135_cql/{a.cql_tag}"
    md = a.root / "checkpoints" / md_name
    plain_qd = a.root / "checkpoints" / plain_qd_name
    cql_qd = a.root / "checkpoints" / cql_qd_name
    ckpt_paths = [md / f"{x}_{task}_s{seed}.pt" for x in ("iql", "diff", "world_done")]
    ckpt_paths += [plain_qd / f"fqe_{task}_s{seed}.pt", cql_qd / f"fqe_{task}_s{seed}.pt"]
    hashes = {x.name: digest(x) for x in ckpt_paths}
    model = Store(a.repo, md, plain_qd, task, "iql").get(seed)
    plain_fqe = model.fqe
    cql_fqe = load_fqe_ensemble(cql_qd / f"fqe_{task}_s{seed}.pt", device="cpu")
    assert plain_fqe.num_critics == 5 and cql_fqe.num_critics == 5
    env = gym.make(RATS_ENVS[task])
    begin = 650000 + a.resets_per_part * part
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp, "xt") as f:
        for reset in range(begin, begin + n_resets):
            start = int(np.random.default_rng([114, reset]).integers(5, 25))
            noise = np.random.default_rng([seed, reset]).integers(0, np.iinfo(np.int64).max, 1000)
            # B uses only the actor and is shared by both FQE tags.
            model.fqe = plain_fqe
            b_row = run_arm(env, model, reset, start, noise, "B", a.max_steps)
            rows = []
            for tag, fqe in (("plain", plain_fqe), (f"{a.cql_tag}", cql_fqe)):
                model.fqe = fqe
                b = dict(b_row); b["tag"] = tag
                rows.append(b)
                for arm in arms:
                    if arm == "B":
                        continue
                    r = run_arm(env, model, reset, start, noise, arm, a.max_steps)
                    r["tag"] = tag
                    rows.append(r)
            prefix_vals = [r["prefix"] for r in rows]
            assert max(prefix_vals) - min(prefix_vals) < 1e-6, prefix_vals
            f.write(json.dumps(dict(task=task, policy="iql", seed=seed, reset=reset,
                                    start=start, protocol="dense1", max_steps=a.max_steps,
                                    cql_tag=a.cql_tag, rows=rows),
                               separators=(",", ":"), allow_nan=False) + "\n")
            print(name, reset, len(rows), round(time.monotonic() - t_start, 1), flush=True)
    env.close()
    meta = dict(name=name, index=a.index, task=task, seed_base=a.seed_base,
                half=a.half, n_parts=a.n_parts, max_steps=a.max_steps,
                resets_per_part=a.resets_per_part, cql_tag=a.cql_tag, arms=arms,
                sha256=hashes, code=digest(Path(__file__)), smoke=a.smoke,
                seconds=time.monotonic() - t_start,
                torch=str(torch.__version__), gym=str(gym.__version__))
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    tmp.rename(path)


if __name__ == "__main__":
    main()
