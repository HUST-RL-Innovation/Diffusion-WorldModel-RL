"""Stage 13.6 Phase 2 dense1 CQL Holdout evaluation (3 tasks, 96-107).

Reuses Stage 13.6 Phase 1A `run_arm` (same dense1 arm definitions) but with
Holdout model paths.  B is run once per reset and shared by plain/CQL tags.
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


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--seed-base", type=int, default=96)
    p.add_argument("--half", type=int, default=12)
    p.add_argument("--n-parts", type=int, default=4)
    p.add_argument("--resets-per-part", type=int, default=16)
    p.add_argument("--arms", required=True, help="comma list, must include B")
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
    name = f"holdout_cqlcomp_{task}_s{seed}_sh{part}.jsonl.gz"
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / name
    if path.exists() and not a.smoke:
        print("skip existing", name, flush=True)
        return
    t_start = time.monotonic()
    sys.path.insert(0, str(a.repo / "scripts/stage130"))
    from rats_eval import setup, Store
    from train_fqe_ensemble import load_fqe_ensemble
    from stage136_cql_complementarity import run_arm
    setup(a.repo); torch.set_num_threads(1)
    md_name = "stage130_holdout" if task in ("hopper", "walker") else "stage132_holdout_hc"
    plain_qd_name = "stage130_ens_holdout" if task in ("hopper", "walker") else "stage132_holdout_hc_ens"
    cql_qd_name = f"stage136_cql/{a.cql_tag}"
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
    env = gym.make(ENVS[task])
    begin = 650000 + a.resets_per_part * part
    n_resets = 1 if a.smoke else a.resets_per_part
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp, "xt") as f:
        for reset in range(begin, begin + n_resets):
            start = int(np.random.default_rng([114, reset]).integers(5, 25))
            noise = np.random.default_rng([seed, reset]).integers(0, np.iinfo(np.int64).max, 1000)
            model.fqe = plain_fqe
            b_row = run_arm(env, model, reset, start, noise, "B", 1000)
            rows = []
            for tag, fqe in (("plain", plain_fqe), (a.cql_tag, cql_fqe)):
                model.fqe = fqe
                b = dict(b_row); b["tag"] = tag; rows.append(b)
                for arm in arms:
                    if arm == "B":
                        continue
                    r = run_arm(env, model, reset, start, noise, arm, 1000)
                    r["tag"] = tag; rows.append(r)
            pv = [r["prefix"] for r in rows]
            assert max(pv) - min(pv) < 1e-6, pv
            f.write(json.dumps(dict(task=task, policy="iql", seed=seed, reset=reset,
                                    start=start, protocol="dense1", cql_tag=a.cql_tag, rows=rows),
                               separators=(",", ":"), allow_nan=False) + "\n")
            print(name, reset, round(time.monotonic() - t_start, 1), flush=True)
    env.close()
    meta = dict(name=name, index=a.index, task=task, seed_base=a.seed_base, half=a.half,
                n_parts=a.n_parts, resets_per_part=a.resets_per_part, arms=arms,
                cql_tag=a.cql_tag, sha256=hashes, code=digest(Path(__file__)),
                smoke=a.smoke, seconds=time.monotonic() - t_start,
                torch=str(torch.__version__), gym=str(gym.__version__))
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    tmp.rename(path)


if __name__ == "__main__":
    main()
