"""Summarise CQL Holdout Hopper vs plain FQE (Step1.1) with paired bootstrap."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = ["B", "F16_mean", "F16_minQ", "F16_lcb2", "A16_lcb2", "F16_soft", "F16_iqlQ", "R16"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cql-run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    z = {t: defaultdict(dict) for t in ("plain", "cql")}
    # plain from Step1.1 raw
    for path in sorted((a.root / "runs/stage133_scorer/raw").glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                if r["task"] == "hopper" and r["policy"] == "iql":
                    for x in r["rows"]: z["plain"][x["arm"]][(r["seed"], r["reset"])] = x
    for path in sorted((a.cql_run / "raw").glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                for x in r["rows"]: z["cql"][x["arm"]][(r["seed"], r["reset"])] = x
    grid = [(s, r) for s in range(96, 108) for r in range(650000, 650064)]
    for t in z:
        for arm in ARMS: assert set(z[t][arm]) == set(grid), (t, arm, len(z[t][arm]))
    rng = np.random.default_rng(13490); mw = np.empty((20000, 12)); rw = np.empty((20000, 64))
    for i in range(20000):
        mw[i] = np.bincount(rng.integers(12, size=12), minlength=12) / 12
        rw[i] = np.bincount(rng.integers(64, size=64), minlength=64) / 64
    rows = []
    for arm in ARMS:
        for tag in ("plain", "cql"):
            X = np.array([z[tag][arm][k]["ret"] for k in grid]).reshape(12, 64)
            B = np.array([z[tag]["B"][k]["ret"] for k in grid]).reshape(12, 64)
            d = X - B; boot = (mw @ d * rw).sum(1); lo, hi = np.quantile(boot, [.025, .975])
            rows.append({"tag": tag, "arm": arm, "B": float(B.mean()), "mean": float(X.mean()),
                         "delta_vs_B": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                         "wins": int((d.mean(1) > 0).sum())})
    # direct cql - plain difference per arm (paired resets)
    for arm in ARMS:
        P = np.array([z["plain"][arm][k]["ret"] for k in grid]).reshape(12, 64)
        C = np.array([z["cql"][arm][k]["ret"] for k in grid]).reshape(12, 64)
        d = C - P; boot = (mw @ d * rw).sum(1); lo, hi = np.quantile(boot, [.025, .975])
        rows.append({"tag": "cql_minus_plain", "arm": arm, "B": None, "mean": float(C.mean()),
                     "delta_vs_B": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                     "wins": int((d.mean(1) > 0).sum())})
    with (a.out / "cql_holdout.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r["tag"], r["arm"], "mean", round(r["mean"], 1), "d", round(r["delta_vs_B"], 1),
              [round(r["ci_lo"], 1), round(r["ci_hi"], 1)], "wins", r["wins"])


if __name__ == "__main__":
    main()
