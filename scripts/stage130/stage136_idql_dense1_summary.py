"""Summarise Stage 13.6 Phase 1B IDQL/SfBC dense1 holdout."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

TASKS = ["hopper", "walker", "halfcheetah"]
ARMS = ["B", "IDQL_exp70_N32", "IDQL_exp90_N32", "IDQL_greedy_N32",
        "SfBC_b0.5", "SfBC_b2.0", "SfBC_b5.0"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--raw-dir", default="runs/stage136_idql_sfbc_dense1/raw")
    p.add_argument("--seed-base", type=int, default=96)
    p.add_argument("--n-seeds", type=int, default=12)
    p.add_argument("--n-resets", type=int, default=64)
    p.add_argument("--bootstrap", type=int, default=20000)
    p.add_argument("--boot-seed", type=int, default=13602)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    z = defaultdict(lambda: defaultdict(dict))
    raw = a.root / a.raw_dir
    files = sorted(raw.glob("idql_dense1_*.jsonl.gz"))
    if not files:
        raise FileNotFoundError(raw)
    for path in files:
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                if r.get("protocol") != "dense1":
                    continue
                for x in r["rows"]:
                    z[r["task"]][x["arm"]][(int(r["seed"]), int(r["reset"]))] = x
    grid = [(s, r) for s in range(a.seed_base, a.seed_base + a.n_seeds)
            for r in range(650000, 650000 + a.n_resets)]
    for task in TASKS:
        for arm in ARMS:
            assert set(z[task][arm]) == set(grid), (task, arm, len(z[task][arm]))
    rng = np.random.default_rng(a.boot_seed)
    mw = np.empty((a.bootstrap, a.n_seeds)); rw = np.empty((a.bootstrap, a.n_resets))
    for i in range(a.bootstrap):
        mw[i] = np.bincount(rng.integers(a.n_seeds, size=a.n_seeds), minlength=a.n_seeds) / a.n_seeds
        rw[i] = np.bincount(rng.integers(a.n_resets, size=a.n_resets), minlength=a.n_resets) / a.n_resets
    rows = []; per_seed = []
    for task in TASKS:
        B = np.array([z[task]["B"][k]["ret"] for k in grid], dtype=float).reshape(a.n_seeds, a.n_resets)
        for arm in ARMS:
            X = np.array([z[task][arm][k]["ret"] for k in grid], dtype=float).reshape(a.n_seeds, a.n_resets)
            d = X - B
            boot = (mw @ d * rw).sum(1)
            lo, hi = np.quantile(boot, [.025, .975])
            seed_d = d.mean(1)
            rows.append({
                "task": task, "arm": arm, "B": float(B.mean()), "mean": float(X.mean()),
                "delta_vs_B": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                "wins": int((seed_d > 0).sum()), "n": int(len(grid)),
                "worst_seed_delta": float(seed_d.min()),
                "n_seed_below_-100": int((seed_d < -100).sum()),
                "n_seed_below_-500": int((seed_d < -500).sum()),
            })
            for si in range(a.n_seeds):
                per_seed.append({"task": task, "arm": arm, "seed": a.seed_base + si,
                                 "mean": float(X[si].mean()), "B": float(B[si].mean()),
                                 "delta_vs_B": float(seed_d[si])})
    with (a.out / "idql_sfbc_dense1.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (a.out / "per_seed.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed[0])); w.writeheader(); w.writerows(per_seed)
    for r in rows:
        print(r["task"], r["arm"], "mean", round(r["mean"], 1),
              "d", round(r["delta_vs_B"], 1),
              [round(r["ci_lo"], 1), round(r["ci_hi"], 1)],
              "wins", r["wins"], "worst_seed", round(r["worst_seed_delta"], 1))


if __name__ == "__main__":
    main()
