"""Summarize CQL alpha pilot on dev Hopper 84-85."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

TAGS = ["plain", "alpha01", "alpha1", "alpha5"]
ARMS = ["B", "F16_mean", "F16_minQ", "F16_lcb2", "A16_lcb2", "F16_soft", "F16_iqlQ"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-boot", type=int, default=20000)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1340); mw = np.empty((a.n_boot, 2)); rw = np.empty((a.n_boot, 64))
    for i in range(a.n_boot):
        mw[i] = np.bincount(rng.integers(2, size=2), minlength=2) / 2
        rw[i] = np.bincount(rng.integers(64, size=64), minlength=64) / 64
    z = defaultdict(lambda: defaultdict(dict))
    for path in sorted((a.run / "raw").glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line); key = (r["seed"], r["reset"])
                for x in r["rows"]: z[r["tag"]][x["arm"]][key] = x
    grid = [(s, r) for s in range(84, 86) for r in range(650000, 650064)]
    rows = []
    for tag in TAGS:
        for arm in ARMS:
            assert set(z[tag][arm]) == set(grid), (tag, arm, len(z[tag][arm]))
        B = np.array([z[tag]["B"][k]["ret"] for k in grid]).reshape(2, 64)
        for arm in ARMS:
            X = np.array([z[tag][arm][k]["ret"] for k in grid]).reshape(2, 64)
            d = X - B; boot = (mw @ d * rw).sum(1); lo, hi = np.quantile(boot, [.025, .975])
            rows.append({"tag": tag, "arm": arm, "mean": float(X.mean()), "B": float(B.mean()),
                         "delta": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                         "wins": int((d.mean(1) > 0).sum())})
    with (a.out / "cql_alpha_pilot.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for tag in TAGS:
        print("===", tag, "B", round(float(np.mean([z[tag]["B"][k]["ret"] for k in grid])), 1))
        for r in rows:
            if r["tag"] == tag and r["arm"] in ("F16_mean", "F16_minQ", "F16_lcb2", "A16_lcb2", "F16_soft"):
                print(f" {r['arm']:8s} {r['mean']:.1f} d={r['delta']:.1f} [{r['ci_lo']:.1f},{r['ci_hi']:.1f}]")


if __name__ == "__main__":
    main()
