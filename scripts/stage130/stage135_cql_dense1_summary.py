"""Summarise Stage 13.5 dense1 F_H0 plain vs calibrated-CQL results."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = ["B", "F_H0"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", required=True, help="comma-separated tag=raw_dir")
    p.add_argument("--tags", required=True, help="comma-separated CQL tags")
    p.add_argument("--tasks", default="hopper,walker,halfcheetah")
    p.add_argument("--seed-base", type=int, default=84)
    p.add_argument("--n-seeds", type=int, default=6)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    tags = [x for x in a.tags.split(",") if x]
    tasks = [x for x in a.tasks.split(",") if x]
    runs = {}
    for spec in a.runs.split(","):
        tag, path = spec.split("=", 1)
        runs[tag] = a.root / path
    z = defaultdict(lambda: defaultdict(dict))
    for tag, raw in runs.items():
        for path in sorted(raw.glob("baseline_dense1_*.jsonl.gz")):
            with gzip.open(path, "rt") as f:
                for line in f:
                    r = json.loads(line)
                    z[(r["task"], tag)][r["variant"]][(int(r["seed"]), int(r["reset"]))] = r
    grid = [(s, r) for s in range(a.seed_base, a.seed_base + a.n_seeds) for r in range(650000, 650064)]
    for task in tasks:
        for tag in ["plain"] + tags:
            for arm in ARMS:
                assert set(z[(task, tag)][arm]) == set(grid), (task, tag, arm, len(z[(task, tag)][arm]))
    rng = np.random.default_rng(13504)
    mw = np.empty((20000, a.n_seeds)); rw = np.empty((20000, 64))
    for i in range(20000):
        mw[i] = np.bincount(rng.integers(a.n_seeds, size=a.n_seeds), minlength=a.n_seeds) / a.n_seeds
        rw[i] = np.bincount(rng.integers(64, size=64), minlength=64) / 64
    rows = []
    for task in tasks:
        for tag in ["plain"] + tags:
            B = np.array([z[(task, tag)]["B"][k]["return"] for k in grid]).reshape(a.n_seeds, 64)
            for arm in ARMS:
                X = np.array([z[(task, tag)][arm][k]["return"] for k in grid]).reshape(a.n_seeds, 64)
                d = X - B; boot = (mw @ d * rw).sum(1); lo, hi = np.quantile(boot, [.025, .975])
                rows.append({"task": task, "tag": tag, "contrast": "vs_B", "arm": arm,
                             "B": float(B.mean()), "mean": float(X.mean()),
                             "delta": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                             "wins": int((d.mean(1) > 0).sum()), "n": int(len(grid))})
        for tag in tags:
            for arm in ARMS:
                P = np.array([z[(task, "plain")][arm][k]["return"] for k in grid]).reshape(a.n_seeds, 64)
                C = np.array([z[(task, tag)][arm][k]["return"] for k in grid]).reshape(a.n_seeds, 64)
                d = C - P; boot = (mw @ d * rw).sum(1); lo, hi = np.quantile(boot, [.025, .975])
                rows.append({"task": task, "tag": tag, "contrast": "cql_minus_plain", "arm": arm,
                             "B": float(P.mean()), "mean": float(C.mean()),
                             "delta": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                             "wins": int((d.mean(1) > 0).sum()), "n": int(len(grid))})
    with (a.out / "cql_dense1.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        if r["arm"] == "F_H0" and r["contrast"] == "vs_B":
            print(r["task"], r["tag"], "F_H0", round(r["mean"], 1), "d", round(r["delta"], 1),
                  [round(r["ci_lo"], 1), round(r["ci_hi"], 1)], "wins", r["wins"])


if __name__ == "__main__":
    main()
