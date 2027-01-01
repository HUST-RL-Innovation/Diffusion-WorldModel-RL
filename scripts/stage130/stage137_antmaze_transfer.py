"""Stage 13.7. Post-3B paired transfer with replay checks and unconditional motion."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

ARMS = ("B", "F_H0", "F_H0_s5", "CQL_F_H0_s5", "L_H0", "CQL_L_H0",
        "L_H0_lcb2", "CQL_L_H0_lcb2")
TASKS = ("umaze", "medium_diverse")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def motion(points):
    """Post-action xy sequence, identical indexing to the proposed closure analysis."""
    xy = np.asarray(points, dtype=np.float64)
    radius = np.linalg.norm(xy - xy[0], axis=1)
    move = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    window = np.linalg.norm(xy[20:] - xy[:-20], axis=1)
    return dict(max_dist_from_start=float(radius.max()),
                dist_from_start_t150=float(radius[min(150, len(radius)-1)]),
                mean_step_speed=float(move.mean()) if move.size else 0.0,
                immobile_step_frac=float((window < .25).mean()) if window.size else 0.0,
                windows20=len(window), t150_observed=int(len(xy)>150))


def search(obs, anchor, proposal, fqe, arm, seed):
    torch.manual_seed(int(seed))
    state = torch.as_tensor(obs, dtype=torch.float32).view(1, -1)
    orig = torch.as_tensor(anchor, dtype=torch.float32).view(1, -1)
    pool = proposal.sample_many(state, num_samples=32)[0]
    assert pool.shape == (32, orig.shape[-1]) and torch.isfinite(pool).all()
    local = "L_H0" in arm.removeprefix("CQL_")
    lcb = arm.endswith("_lcb2")
    if local:
        ids = torch.argsort((pool-orig).square().sum(1), stable=True)[:4]
    # The plain L_H0 reference in 3B scores 32, then restricts argmax to four.
    # Preserve that exact batching for both local mean-Q arms.
    cand = pool[ids] if lcb else pool
    qm, qs, _ = fqe.q_stats(state.repeat(len(cand), 1), cand)
    assert torch.isfinite(qm).all() and torch.isfinite(qs).all()
    if lcb:
        m, s, _ = fqe.q_stats(state, orig)
        base = m[0] - 2.0*s[0]
        assert torch.isfinite(base)
        score = qm - 2.0*qs
        best = int(score.argmax())
        if not float(score[best]) > float(base):
            return anchor, 0
    else:
        best = int(ids[qm[ids].argmax()]) if local else int(qm.argmax())
    return cand[best].numpy(), 1


@torch.inference_mode()
def episode(env, models, reset, start, noise, arm, horizon):
    actor, proposal, plain, margin = models
    fqe = margin if arm.startswith("CQL_") else plain
    stride = 5 if arm.endswith("_s5") else 1
    ob, _ = env.reset(seed=reset)
    obs = env.policy_obs(ob)
    goal = np.array(env.d4rl_goal(), dtype=np.float64)
    pos, first_flip = [], None
    flips = calls = executed = 0
    decision_s = 0.0
    success = False
    for t in range(horizon):
        action = np.asarray(actor.act(obs), dtype=np.float32)
        if arm != "B" and t >= start and (t-start) % stride == 0:
            tic = time.perf_counter()
            action, took = search(obs, action, proposal, fqe, arm, noise[t])
            calls += 1
            executed += took
            decision_s += time.perf_counter()-tic
        ob, rew, term, trunc, info = env.step(action)
        obs = env.policy_obs(ob)
        assert np.isfinite(obs).all()
        pos.append(np.array(obs[:2], dtype=np.float64))
        qx, qy = float(obs[4]), float(obs[5])
        if 1.0-2.0*(qx*qx+qy*qy) < 0 or float(obs[2]) < .30:
            flips += 1
            if first_flip is None:
                first_flip = t
        success = success or bool(info.get("success", False) or rew > .5)
        if term or trunc:
            break
    n = len(pos)
    closest = float(np.linalg.norm(np.asarray(pos)-goal, axis=1).min())
    assert success == (closest <= .5)
    assert calls == (len(range(start,n,stride)) if arm != "B" else 0)
    return dict(arm=arm, success=int(success), length=n, calls=calls, executed=executed,
                override_rate=executed/calls if calls else 0.0, overrides_per_step=executed/n,
                decision_ms_total=decision_s*1000, min_goal_dist=closest,
                first_flip_step=first_flip, flip_frac=flips/n, **motion(pos))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--index", type=int, required=True, choices=range(128))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    from rats_eval import setup
    setup(Path(__file__).resolve().parents[2])
    from stage105_walker_audit import load_diff
    from train_fqe_twin import load_actor
    from train_fqe_ensemble import load_fqe_ensemble
    from antmaze_d4rl_env import D4RLAntMazeEnv, MAX_EPISODE_STEPS
    torch.set_num_threads(1)
    i, part = divmod(args.index, 8)
    task, seed = TASKS[i % 2], 135 + i//2
    folder = args.root/"checkpoints/stage136_antmaze"
    paths = {key: folder/key/f"{name}_antmaze_{task}_s{seed}.pt" for key, name in
             [("iql","iql"),("diff","diff"),("plain","fqe"),("margin_a0.005","fqe")]}
    hashes = {str(v.relative_to(args.root)): digest(v) for v in paths.values()}
    ref = args.root/"runs/stage136_antmaze/probes_3b/raw"/(
        f"antmaze_dense1_early_{task}_s{seed}_p{part//2}.jsonl.gz")
    old_sha = json.loads(ref.with_suffix(".meta.json").read_text())["sha256"]
    for key in ("iql", "diff", "margin_a0.005"):
        assert old_sha[paths[key].name] == hashes[str(paths[key].relative_to(args.root))]
    with gzip.open(ref,"rt") as f:
        rows = [json.loads(line) for line in f]
    old = {x["reset"]:x for x in rows}
    assert len(old) == 16
    out = args.out/("smoke" if args.smoke else "raw")
    out.mkdir(parents=True, exist_ok=True)
    path = out/f"{task}_s{seed}_p{part}.jsonl.gz"
    meta = dict(task=task, seed=seed, part=part, index=args.index, code=digest(Path(__file__)),
                sha256=hashes, reference=digest(ref), smoke=args.smoke, torch=str(torch.__version__))
    meta_path = path.with_suffix(".meta.json")
    if path.exists():
        previous = json.loads(meta_path.read_text())
        assert all(previous[k] == v for k,v in meta.items()) and digest(path)==previous["raw_sha256"]
        print("verified existing",path)
        return
    repo = Path(__file__).resolve().parents[2]
    actor, _ = load_actor(repo, seed, "iql", paths["iql"])
    models = (actor, load_diff(paths["diff"]), load_fqe_ensemble(paths["plain"], device="cpu"),
              load_fqe_ensemble(paths["margin_a0.005"], device="cpu"))
    env = D4RLAntMazeEnv(task)
    begin = 650000 + 8*part
    tic = time.monotonic()
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp,"wt") as f:
        for reset in range(begin, begin+(1 if args.smoke else 8)):
            start = int(np.random.default_rng([114,reset]).integers(5,25))
            noise = np.random.default_rng([seed,reset]).integers(0,np.iinfo(np.int64).max,1000)
            assert old[reset]["start"] == start
            reference = {row["arm"]:row for row in old[reset]["rows"]}
            values = []
            for arm in ARMS:
                row = episode(env,models,reset,start,noise,arm,MAX_EPISODE_STEPS[task])
                if arm in reference:
                    for k in ("success","length","first_flip_step","calls","executed","flip_frac","min_goal_dist"):
                        a,b = row[k], reference[arm][k]
                        assert a==b or (isinstance(a,float) and abs(a-b)<1e-7), (reset,arm,k,a,b)
                values.append(row)
            f.write(json.dumps(dict(task=task,seed=seed,reset=reset,start=start,rows=values),
                               allow_nan=False,separators=(",",":"))+"\n")
            print(path.name,reset,round(time.monotonic()-tic,1),flush=True)
    env.close()
    meta.update(seconds=time.monotonic()-tic,raw_sha256=digest(tmp))
    meta_path.write_text(json.dumps(meta,indent=2))
    tmp.rename(path)


if __name__ == "__main__":
    main()
