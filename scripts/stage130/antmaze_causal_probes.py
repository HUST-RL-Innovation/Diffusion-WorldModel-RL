"""Stage 13.6 Phase 3A AntMaze causal probes and physical-instability diagnostics.

Runs on the validated D4RL-v2-compatible AntMaze adapter with the s134 IQL
actor and the s134 DDPM/FQE pilots.  Two protocols:

  short  : B, R16, F1, F16, A16, G4_true4, L16, F16s5, Burst (16-opportunity
           schedule from a random t0; exact Stage 13.2 definitions).
  dense1 : B, F_H0, L_H0, CQL_F_H0, IDQL_exp90 (every step from t0 to episode end).

Physical diagnostics per episode: flip_frac (up_z<0 or z<0.30), first flip
step, stalled (unfinished and any 100-step xy displacement <0.5), min goal
distance.  `--start-mode mid` uses U{50..149} for the medium-diverse mid-episode
check instead of the primary U{5..24}.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

SHORT_ARMS = ["B", "R16", "F1", "F16", "A16", "G4_true4", "L16", "F16s5", "Burst"]
DENSE_ARMS = ["B", "F_H0", "L_H0", "CQL_F_H0", "IDQL_exp90"]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def schedule_for(arm: str, start: int):
    if arm == "B":
        return []
    if arm == "Burst":
        return list(range(start, start + 8)) + list(range(start + 68, start + 76))
    if arm == "F16s5":
        return [start + 5 * i for i in range(16)]
    if arm == "F1":
        return [start]
    if arm in ("R16", "F16", "A16", "G4_true4", "L16"):
        return list(range(start, start + 16))
    raise ValueError(arm)


@torch.inference_mode()
def run_episode(env, actor, proposal, fqe_plain, fqe_cql, iql, reset, start, noise,
                arm, protocol, max_steps):
    obs_dict, _ = env.reset(seed=reset)
    obs = env.policy_obs(obs_dict)
    goal_xy = np.asarray(env.d4rl_goal(), dtype=np.float64)
    xy_hist = []
    flipped_steps = 0
    first_flip_step = None
    min_goal_dist = float("inf")
    rewards = []
    calls = executed = 0
    decision_ms = 0.0
    term = trunc = False
    success = False
    sched = set(schedule_for(arm, start)) if protocol == "short" else None
    for t in range(max_steps):
        anchor = np.asarray(actor.act(obs), dtype=np.float32)
        action = anchor
        intervene = False
        if arm != "B":
            if protocol == "short":
                intervene = t in sched
            else:
                intervene = t >= start
        if intervene:
            t0 = time.perf_counter()
            state = torch.as_tensor(obs, dtype=torch.float32).view(1, -1)
            orig = torch.as_tensor(anchor, dtype=torch.float32).view(1, -1)
            torch.manual_seed(int(noise[t]))
            if protocol == "short":
                if arm == "G4_true4":
                    pool = proposal.sample_many(state, num_samples=4)[0]
                    values = fqe_plain.q_stats(state.repeat(4, 1), pool)[0]
                    best = int(values.argmax())
                    action = pool[best].numpy()
                    executed += 1
                elif arm == "R16":
                    pool = proposal.sample_many(state, num_samples=32)[0]
                    action = pool[0].numpy()
                    executed += 1
                else:
                    pool = proposal.sample_many(state, num_samples=32)[0]
                    q_mean, q_std, q_min = fqe_plain.q_stats(state.repeat(32, 1), pool)
                    assert torch.isfinite(q_mean).all() and torch.isfinite(q_std).all()
                    if arm == "L16":
                        d = (pool - orig).square().sum(1)
                        ids = torch.argsort(d, stable=True)[:4]
                        best = int(ids[q_mean[ids].argmax()])
                        action = pool[best].numpy()
                        executed += 1
                    elif arm == "A16":
                        q0 = fqe_plain.q_stats(state, orig)[0][0]
                        best = int(q_mean.argmax())
                        if bool(q_mean[best] > q0):
                            action = pool[best].numpy()
                            executed += 1
                    else:
                        best = int(q_mean.argmax())
                        action = pool[best].numpy()
                        executed += 1
                calls += 1
            else:
                pool = proposal.sample_many(state, num_samples=32)[0]
                if arm in ("F_H0", "L_H0", "CQL_F_H0"):
                    fqe = fqe_cql if arm == "CQL_F_H0" else fqe_plain
                    q_mean = fqe.q_stats(state.repeat(32, 1), pool)[0]
                    assert torch.isfinite(q_mean).all()
                    if arm == "L_H0":
                        d = (pool - orig).square().sum(1)
                        ids = torch.argsort(d, stable=True)[:4]
                        best = int(ids[q_mean[ids].argmax()])
                    else:
                        best = int(q_mean.argmax())
                    action = pool[best].numpy()
                elif arm == "IDQL_exp90":
                    sa = torch.cat([state.repeat(32, 1), pool], dim=-1)
                    qi = torch.minimum(iql.q1(sa), iql.q2(sa)).squeeze(-1)
                    v = iql.v(state).squeeze()
                    assert torch.isfinite(qi).all() and torch.isfinite(v)
                    adv = qi - v
                    w = torch.where(adv >= 0, torch.full_like(adv, 0.9),
                                    torch.full_like(adv, 0.1))
                    probs = w / w.sum()
                    best = int(torch.multinomial(probs, 1).item())
                    action = pool[best].numpy()
                else:
                    raise ValueError(arm)
                executed += 1
                calls += 1
            decision_ms += (time.perf_counter() - t0) * 1000.0
        obs_dict, rew, term, trunc, info = env.step(action)
        obs = env.policy_obs(obs_dict)
        rewards.append(float(rew))
        if info.get("success", False) or rew > 0.5:
            success = True
        xy = np.asarray(obs[:2], dtype=np.float64)
        z = float(obs[2])
        qw, qx, qy, qz = (float(obs[3]), float(obs[4]), float(obs[5]), float(obs[6]))
        up_z = 1.0 - 2.0 * (qx * qx + qy * qy)
        is_flipped = (up_z < 0.0) or (z < 0.30)
        if is_flipped:
            flipped_steps += 1
            if first_flip_step is None:
                first_flip_step = int(t)
        xy_hist.append(xy)
        d = float(np.linalg.norm(xy - goal_xy))
        if d < min_goal_dist:
            min_goal_dist = d
        if term or trunc:
            break
    # The D4RL adapter has no TimeLimit wrapper; reaching the task horizon is
    # an explicit truncation for this analysis.
    if not (term or trunc):
        trunc = True
    length = len(rewards)
    assert term or trunc, (reset, arm, length)
    xy_arr = np.asarray(xy_hist)
    stalled = False
    if (not success) and len(xy_arr) >= 100:
        disp100 = np.linalg.norm(xy_arr[100:] - xy_arr[:-100], axis=1)
        stalled = bool(np.any(disp100 < 0.5))
    post = np.array(rewards[start:], dtype=float)
    return {
        "arm": arm, "ret": float(sum(rewards)), "length": length,
        "terminated": int(term), "truncated": int(trunc),
        "success": int(success), "calls": calls, "executed": executed,
        "prefix": float(sum(rewards[:start])),
        "flipped_steps": int(flipped_steps),
        "flip_frac": float(flipped_steps / max(length, 1)),
        "first_flip_step": first_flip_step,
        "stalled": int(stalled),
        "min_goal_dist": float(min_goal_dist) if np.isfinite(min_goal_dist) else None,
        "discounted": float(post @ (0.99 ** np.arange(post.size))) if post.size else 0.0,
        "first": float(post[0]) if post.size else None,
        "decision_ms_total": float(decision_ms),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--tasks", default="umaze,medium_diverse")
    p.add_argument("--protocol", choices=("short", "dense1"), required=True)
    p.add_argument("--start-mode", choices=("early", "mid"), default="early")
    p.add_argument("--arms", default=None)
    p.add_argument("--seed", type=int, default=134)
    p.add_argument("--resets-per-part", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=0,
                   help="0 uses the task horizon (700 umaze, 1000 medium)")
    p.add_argument("--cql-tag", default="margin_a0.01")
    p.add_argument("--plain-dir", default="checkpoints/stage136_antmaze/plain")
    p.add_argument("--diff-path", default=None)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    tasks = [x for x in a.tasks.split(",") if x]
    arms = [x for x in (a.arms.split(",") if a.arms else
                        (SHORT_ARMS if a.protocol == "short" else DENSE_ARMS)) if x]
    n_parts = 64 // a.resets_per_part
    assert 64 % a.resets_per_part == 0
    assert 0 <= a.index < len(tasks) * n_parts
    task = tasks[a.index // n_parts]
    part = a.index % n_parts
    name = f"antmaze_{a.protocol}_{a.start_mode}_{task}_s{a.seed}_p{part}.jsonl.gz"
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / name
    if path.exists() and not a.smoke:
        print("skip existing", name, flush=True)
        return
    sys.path.insert(0, str(a.repo / "scripts/stage130"))
    from rats_eval import setup
    setup(a.repo)
    from stage105_walker_audit import load_diff
    from train_fqe_twin import load_actor
    from train_fqe_ensemble import load_fqe_ensemble
    from antmaze_d4rl_env import D4RLAntMazeEnv, MAX_EPISODE_STEPS
    torch.set_num_threads(1)
    actor_path = a.root / f"checkpoints/stage135_antmaze/iql_antmaze_{task}_s{a.seed}.pt"
    diff_path = (a.root / a.diff_path if a.diff_path else
                 a.root / f"checkpoints/stage136_antmaze/diff/diff_antmaze_{task}_s{a.seed}.pt")
    plain_path = a.root / a.plain_dir / f"fqe_antmaze_{task}_s{a.seed}.pt"
    cql_path = a.root / "checkpoints/stage136_antmaze" / a.cql_tag / f"fqe_antmaze_{task}_s{a.seed}.pt"
    needed = [actor_path, diff_path, plain_path]
    if any(x in arms for x in ("CQL_F_H0", "IDQL_exp90")):
        needed.append(cql_path if "CQL_F_H0" in arms else actor_path)
    for x in needed:
        if not x.exists():
            raise FileNotFoundError(x)
    ckpt_paths = [actor_path, diff_path, plain_path]
    if cql_path.exists():
        ckpt_paths.append(cql_path)
    hashes = {x.name: digest(x) for x in ckpt_paths}
    actor, _ = load_actor(a.repo, a.seed, "iql", actor_path)
    proposal = load_diff(diff_path)
    fqe_plain = load_fqe_ensemble(plain_path, device="cpu")
    fqe_cql = load_fqe_ensemble(cql_path, device="cpu") if cql_path.exists() else fqe_plain
    env = D4RLAntMazeEnv(task)
    max_steps = a.max_steps or MAX_EPISODE_STEPS[task]
    begin = 650000 + a.resets_per_part * part
    n_resets = 1 if a.smoke else a.resets_per_part
    t_start = time.monotonic()
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp, "xt") as f:
        for reset in range(begin, begin + n_resets):
            if a.start_mode == "early":
                start = int(np.random.default_rng([114, reset]).integers(5, 25))
            else:
                start = int(np.random.default_rng([114, reset, 136]).integers(50, 150))
            noise = np.random.default_rng([a.seed, reset]).integers(0, np.iinfo(np.int64).max, 1000)
            rows = [run_episode(env, actor, proposal, fqe_plain, fqe_cql, actor,
                                reset, start, noise, arm, a.protocol, max_steps)
                    for arm in arms]
            prefix_vals = [r["prefix"] for r in rows]
            assert max(prefix_vals) - min(prefix_vals) < 1e-6, (reset, prefix_vals)
            f.write(json.dumps(dict(task=task, seed=a.seed, reset=reset, start=start,
                                    protocol=a.protocol, start_mode=a.start_mode,
                                    rows=rows), separators=(",", ":"), allow_nan=False) + "\n")
            print(name, reset, round(time.monotonic() - t_start, 1), flush=True)
    env.close()
    meta = dict(name=name, index=a.index, task=task, protocol=a.protocol,
                start_mode=a.start_mode, arms=arms, seed=a.seed,
                resets_per_part=a.resets_per_part, max_steps=max_steps,
                cql_tag=a.cql_tag, sha256=hashes, code=digest(Path(__file__)),
                smoke=a.smoke, seconds=time.monotonic() - t_start,
                torch=str(torch.__version__))
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    tmp.rename(path)


if __name__ == "__main__":
    main()
