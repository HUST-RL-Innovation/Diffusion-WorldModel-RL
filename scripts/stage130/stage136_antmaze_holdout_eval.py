"""Stage 13.6 Phase 3B AntMaze unseen-seed probe launcher.

Uses the hash-locked `antmaze_causal_probes.run_episode` core unchanged; this
wrapper only maps array indices to (seed, task, part), uses the new-seed model
paths, and writes to the 3B raw directory.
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


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    p.add_argument("--seed-start", type=int, default=135)
    p.add_argument("--n-seeds", type=int, default=8)
    p.add_argument("--resets-per-part", type=int, default=16)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--cql-tag", default="margin_a0.005")
    p.add_argument("--plain-dir", default="checkpoints/stage136_antmaze/plain")
    p.add_argument("--diff-path", default=None)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    tasks = [x for x in a.tasks.split(",") if x]
    arms = [x for x in (a.arms.split(",") if a.arms else
                        (["B", "R16", "F1", "F16", "A16", "G4_true4", "L16", "F16s5", "Burst"]
                         if a.protocol == "short" else
                         ["B", "F_H0", "L_H0", "CQL_F_H0", "IDQL_exp90"])) if x]
    n_parts = 64 // a.resets_per_part
    assert 64 % a.resets_per_part == 0
    per_seed = len(tasks) * n_parts
    assert 0 <= a.index < a.n_seeds * per_seed
    seed_idx = a.index // per_seed
    local = a.index % per_seed
    seed = a.seed_start + seed_idx
    task = tasks[local // n_parts]
    part = local % n_parts
    name = f"antmaze_{a.protocol}_{a.start_mode}_{task}_s{seed}_p{part}.jsonl.gz"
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
    from antmaze_causal_probes import run_episode
    torch.set_num_threads(1)
    actor_path = a.root / f"checkpoints/stage136_antmaze/iql/iql_antmaze_{task}_s{seed}.pt"
    diff_path = (a.root / a.diff_path if a.diff_path else
                 a.root / f"checkpoints/stage136_antmaze/diff/diff_antmaze_{task}_s{seed}.pt")
    plain_path = a.root / a.plain_dir / f"fqe_antmaze_{task}_s{seed}.pt"
    cql_path = a.root / "checkpoints/stage136_antmaze" / a.cql_tag / f"fqe_antmaze_{task}_s{seed}.pt"
    needed = [actor_path, diff_path, plain_path]
    if "CQL_F_H0" in arms:
        needed.append(cql_path)
    for x in needed:
        if not x.exists():
            raise FileNotFoundError(x)
    ckpt_paths = [actor_path, diff_path, plain_path]
    if cql_path.exists():
        ckpt_paths.append(cql_path)
    hashes = {x.name: digest(x) for x in ckpt_paths}
    actor, _ = load_actor(a.repo, seed, "iql", actor_path)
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
            noise = np.random.default_rng([seed, reset]).integers(0, np.iinfo(np.int64).max, 1000)
            rows = [run_episode(env, actor, proposal, fqe_plain, fqe_cql, actor,
                                reset, start, noise, arm, a.protocol, max_steps)
                    for arm in arms]
            pv = [r["prefix"] for r in rows]
            assert max(pv) - min(pv) < 1e-6, (reset, pv)
            f.write(json.dumps(dict(task=task, seed=seed, reset=reset, start=start,
                                    protocol=a.protocol, start_mode=a.start_mode,
                                    rows=rows), separators=(",", ":"), allow_nan=False) + "\n")
            print(name, reset, round(time.monotonic() - t_start, 1), flush=True)
    env.close()
    meta = dict(name=name, index=a.index, task=task, seed=seed,
                seed_start=a.seed_start, n_seeds=a.n_seeds, protocol=a.protocol,
                start_mode=a.start_mode, arms=arms, resets_per_part=a.resets_per_part,
                max_steps=max_steps, cql_tag=a.cql_tag, sha256=hashes,
                code=digest(Path(__file__)), smoke=a.smoke,
                seconds=time.monotonic() - t_start, torch=str(torch.__version__))
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    tmp.rename(path)


if __name__ == "__main__":
    main()
