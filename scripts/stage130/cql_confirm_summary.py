"""Summarise CQL alpha0.1 vs plain FQE on Hopper dev 84-89."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

TAGS = ["plain", "alpha01"]
ARMS = ["B", "F16_mean", "F16_minQ", "F16_lcb2", "A16_lcb2", "F16_soft", "F16_iqlQ"]


def main():
    p = argparse.ArgumentParser(); p.add_argument("--run", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(13401); mw = np.empty((20000, 6)); rw = np.empty((20000, 64))
    for i in range(20000):
        mw[i] = np.bincount(rng.integers(6, size=6), minlength=6) / 6
        rw[i] = np.bincount(rng.integers(64, size=64), minlength=64) / 64
    z = defaultdict(lambda: defaultdict(dict))
    for path in sorted((a.run / "raw").glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                for x in r["rows"]: z[r["tag"]][x["arm"]][(r["seed"], r["reset"])] = x
    grid = [(s, r) for s in range(84, 90) for r in range(650000, 650064)]
    rows = []
    for tag in TAGS:
        for arm in ARMS: assert set(z[tag][arm]) == set(grid), (tag, arm, len(z[tag][arm]))
        B = np.array([z[tag]["B"][k]["ret"] for k in grid]).reshape(6, 64)
        for arm in ARMS:
            X = np.array([z[tag][arm][k]["ret"] for k in grid]).reshape(6, 64)
            d = X - B; boot = (mw @ d * rw).sum(1); lo, hi = np.quantile(boot, [.025, .975])
            rows.append({"tag": tag, "arm": arm, "mean": float(X.mean()), "B": float(B.mean()),
                         "delta": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                         "wins": int((d.mean(1) > 0).sum())})
    with (a.out / "cql_confirm.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for tag in TAGS:
        print("===", tag, "B", round(float(np.mean([z[tag]["B"][k]["ret"] for k in grid])), 1))
        for r in rows:
            if r["tag"] == tag and r["arm"] in ("F16_mean", "F16_minQ", "F16_lcb2", "A16_lcb2", "F16_soft"):
                print(f" {r['arm']:8s} {r['mean']:.1f} d={r['delta']:.1f} [{r['ci_lo']:.1f},{r['ci_hi']:.1f}] wins={r['wins']}/6")


if __name__ == "__main__":
    main()
