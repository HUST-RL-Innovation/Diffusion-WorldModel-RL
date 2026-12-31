"""Summarise Stage 13.6 Phase 2 3-task dense1 CQL Holdout results."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from stage136_stats import boot_pvalue

TASKS = ["hopper", "walker", "halfcheetah"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--raw-dir", default="runs/stage136_cql_holdout_dense1/raw")
    p.add_argument("--cql-tag", default="margin_a0.01")
    p.add_argument("--arms", required=True, help="comma list including B")
    p.add_argument("--seed-base", type=int, default=96)
    p.add_argument("--n-seeds", type=int, default=12)
    p.add_argument("--n-resets", type=int, default=64)
    p.add_argument("--bootstrap", type=int, default=20000)
    p.add_argument("--boot-seed", type=int, default=13605)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    arms = [x for x in a.arms.split(",") if x]
    tags = ["plain", a.cql_tag]
    z = defaultdict(lambda: defaultdict(dict))
    raw = a.root / a.raw_dir
    for path in sorted(raw.glob("holdout_cqlcomp_*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                if r.get("protocol") != "dense1":
                    continue
                for x in r["rows"]:
                    z[(r["task"], x["tag"])][x["arm"]][(int(r["seed"]), int(r["reset"]))] = x
    grid = [(s, r) for s in range(a.seed_base, a.seed_base + a.n_seeds)
            for r in range(650000, 650000 + a.n_resets)]
    for task in TASKS:
        for tag in tags:
            for arm in arms:
                got = set(z[(task, tag)][arm])
                assert got == set(grid), (task, tag, arm, len(got))
    for task in TASKS:
        for k in grid:
            assert abs(z[(task, "plain")]["B"][k]["ret"] - z[(task, a.cql_tag)]["B"][k]["ret"]) < 1e-9
    rng = np.random.default_rng(a.boot_seed)
    mw = np.empty((a.bootstrap, a.n_seeds)); rw = np.empty((a.bootstrap, a.n_resets))
    for i in range(a.bootstrap):
        mw[i] = np.bincount(rng.integers(a.n_seeds, size=a.n_seeds), minlength=a.n_seeds) / a.n_seeds
        rw[i] = np.bincount(rng.integers(a.n_resets, size=a.n_resets), minlength=a.n_resets) / a.n_resets
    def arr(task, tag, arm):
        return np.array([z[(task, tag)][arm][k]["ret"] for k in grid], dtype=float).reshape(
            a.n_seeds, a.n_resets)
    rows = []
    for task in TASKS:
        B = arr(task, "plain", "B")
        for tag in tags:
            Bt = arr(task, tag, "B")
            for arm in arms:
                X = arr(task, tag, arm); d = X - Bt
                boot = (mw @ d * rw).sum(1); lo, hi = np.quantile(boot, [.025, .975])
                sd = d.mean(1)
                rows.append({"task": task, "tag": tag, "contrast": "vs_B", "arm": arm,
                             "B": float(Bt.mean()), "mean": float(X.mean()),
                             "delta": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                             "wins": int((sd > 0).sum()), "n": int(len(grid)),
                             "p_boot": boot_pvalue(boot),
                             "worst_seed_delta": float(sd.min()),
                             "n_seed_below_-100": int((sd < -100).sum())})
        for arm in arms:
            P = arr(task, "plain", arm); C = arr(task, a.cql_tag, arm); d = C - P
            boot = (mw @ d * rw).sum(1); lo, hi = np.quantile(boot, [.025, .975])
            sd = d.mean(1)
            rows.append({"task": task, "tag": a.cql_tag, "contrast": "cql_minus_plain", "arm": arm,
                         "B": float(P.mean()), "mean": float(C.mean()),
                         "delta": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                         "wins": int((sd > 0).sum()), "n": int(len(grid)),
                         "p_boot": boot_pvalue(boot),
                         "worst_seed_delta": float(sd.min()),
                         "n_seed_below_-100": int((sd < -100).sum())})
        for arm in arms:
            if arm in ("B", "F_H0"):
                continue
            X = arr(task, a.cql_tag, arm); F = arr(task, a.cql_tag, "F_H0")
            d = X - F
            boot = (mw @ d * rw).sum(1); lo, hi = np.quantile(boot, [.025, .975])
            sd = d.mean(1)
            rows.append({"task": task, "tag": a.cql_tag, "contrast": "arm_minus_cql_f_h0",
                         "arm": arm, "B": float(F.mean()), "mean": float(X.mean()),
                         "delta": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                         "wins": int((sd > 0).sum()), "n": int(len(grid)),
                         "p_boot": boot_pvalue(boot),
                         "worst_seed_delta": float(sd.min()),
                         "n_seed_below_-100": int((sd < -100).sum())})
    with (a.out / "cql_holdout_dense1.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        if r["contrast"] == "vs_B" and r["tag"] == a.cql_tag:
            print(r["task"], r["arm"], "mean", round(r["mean"], 1),
                  "d", round(r["delta"], 1),
                  [round(r["ci_lo"], 1), round(r["ci_hi"], 1)],
                  "wins", r["wins"], "p", round(r["p_boot"], 5))
    print("--- CQL - plain")
    for r in rows:
        if r["contrast"] == "cql_minus_plain" and r["arm"] != "B":
            print(r["task"], r["arm"], "d", round(r["delta"], 1),
                  [round(r["ci_lo"], 1), round(r["ci_hi"], 1)],
                  "wins", r["wins"], "p", round(r["p_boot"], 5))


if __name__ == "__main__":
    main()
