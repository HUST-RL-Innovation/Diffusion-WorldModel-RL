"""Summarise Stage 13.6 Phase 1A CQL x structural dense1 complementarity."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

TASKS = ["hopper", "walker", "halfcheetah"]
DEFAULT_ARMS = ["B", "F_H0", "G4_H0", "L_H0", "F_H0_s5",
                "A_H0_lcb2", "L_H0_lcb2", "TR16", "RATSB2"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--raw-dir", default="runs/stage136_cql_complementarity/raw")
    p.add_argument("--cql-tag", default="margin_a0.01")
    p.add_argument("--seed-base", type=int, default=84)
    p.add_argument("--n-seeds", type=int, default=6)
    p.add_argument("--n-resets", type=int, default=64)
    p.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    p.add_argument("--bootstrap", type=int, default=20000)
    p.add_argument("--boot-seed", type=int, default=13601)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    arms = [x for x in a.arms.split(",") if x]
    tags = ["plain", a.cql_tag]
    z = defaultdict(lambda: defaultdict(dict))
    raw = a.root / a.raw_dir
    files = sorted(raw.glob("cqlcomp_*.jsonl.gz"))
    if not files:
        raise FileNotFoundError(raw)
    for path in files:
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
    # B is identical under both tags by construction.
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

    rows = []; per_seed = []
    for task in TASKS:
        B = arr(task, "plain", "B")
        for tag in tags:
            Bt = arr(task, tag, "B")
            for arm in arms:
                X = arr(task, tag, arm)
                d = X - Bt
                boot = (mw @ d * rw).sum(1)
                lo, hi = np.quantile(boot, [.025, .975])
                seed_d = d.mean(1)
                rows.append({
                    "task": task, "tag": tag, "contrast": "vs_B", "arm": arm,
                    "B": float(Bt.mean()), "mean": float(X.mean()),
                    "delta": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                    "wins": int((seed_d > 0).sum()), "n": int(len(grid)),
                    "worst_seed_delta": float(seed_d.min()),
                    "n_seed_below_-100": int((seed_d < -100).sum()),
                    "n_seed_below_-500": int((seed_d < -500).sum()),
                })
                for si in range(a.n_seeds):
                    per_seed.append({
                        "task": task, "tag": tag, "arm": arm,
                        "seed": a.seed_base + si, "mean": float(X[si].mean()),
                        "B": float(Bt[si].mean()), "delta_vs_B": float(seed_d[si]),
                    })
        for arm in arms:
            P = arr(task, "plain", arm)
            C = arr(task, a.cql_tag, arm)
            d = C - P
            boot = (mw @ d * rw).sum(1)
            lo, hi = np.quantile(boot, [.025, .975])
            seed_d = d.mean(1)
            rows.append({
                "task": task, "tag": a.cql_tag, "contrast": "cql_minus_plain", "arm": arm,
                "B": float(P.mean()), "mean": float(C.mean()),
                "delta": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                "wins": int((seed_d > 0).sum()), "n": int(len(grid)),
                "worst_seed_delta": float(seed_d.min()),
                "n_seed_below_-100": int((seed_d < -100).sum()),
                "n_seed_below_-500": int((seed_d < -500).sum()),
            })
    with (a.out / "cql_complementarity.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (a.out / "per_seed.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed[0])); w.writeheader(); w.writerows(per_seed)
    for r in rows:
        if r["contrast"] == "vs_B" and r["tag"] == a.cql_tag:
            print(r["task"], r["arm"], "mean", round(r["mean"], 1),
                  "d", round(r["delta"], 1),
                  [round(r["ci_lo"], 1), round(r["ci_hi"], 1)],
                  "wins", r["wins"], "worst_seed", round(r["worst_seed_delta"], 1),
                  "seed<-100", r["n_seed_below_-100"])
    print("--- CQL minus plain (dense1)")
    for r in rows:
        if r["contrast"] == "cql_minus_plain" and r["arm"] != "B":
            print(r["task"], r["arm"], "d", round(r["delta"], 1),
                  [round(r["ci_lo"], 1), round(r["ci_hi"], 1)],
                  "wins", r["wins"])


if __name__ == "__main__":
    main()
