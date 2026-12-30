"""Summarise Stage 13.5 short-window plain vs calibrated-CQL scorer results."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = ["B", "F16_mean", "F16_minQ", "F16_lcb2", "A16_lcb2", "F16_soft"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cql-tags", required=True)
    p.add_argument("--tasks", default="hopper,walker,halfcheetah")
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    tags = [x for x in a.cql_tags.split(",") if x]
    tasks = [x for x in a.tasks.split(",") if x]
    z = defaultdict(lambda: defaultdict(dict))
    for path in sorted((a.root / "runs/stage135_cql_short/raw").glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                for x in r["rows"]:
                    z[(r["task"], r["tag"])][x["arm"]][(r["seed"], r["reset"])] = x
    grid = [(s, r) for s in range(84, 90) for r in range(650000, 650064)]
    for task in tasks:
        for tag in ["plain"] + tags:
            for arm in ARMS:
                assert set(z[(task, tag)][arm]) == set(grid), (task, tag, arm, len(z[(task, tag)][arm]))
    rng = np.random.default_rng(13503); mw = np.empty((20000, 6)); rw = np.empty((20000, 64))
    for i in range(20000):
        mw[i] = np.bincount(rng.integers(6, size=6), minlength=6) / 6
        rw[i] = np.bincount(rng.integers(64, size=64), minlength=64) / 64
    rows = []
    for task in tasks:
        for tag in ["plain"] + tags:
            B = np.array([z[(task, tag)]["B"][k]["ret"] for k in grid]).reshape(6, 64)
            for arm in ARMS:
                X = np.array([z[(task, tag)][arm][k]["ret"] for k in grid]).reshape(6, 64)
                d = X - B; boot = (mw @ d * rw).sum(1); lo, hi = np.quantile(boot, [.025, .975])
                rows.append({"task": task, "tag": tag, "contrast": "vs_B", "arm": arm,
                             "B": float(B.mean()), "mean": float(X.mean()),
                             "delta": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                             "wins": int((d.mean(1) > 0).sum()), "n": 384})
        P_B = np.array([z[(task, "plain")]["B"][k]["ret"] for k in grid]).reshape(6, 64)
        C_B = np.array([z[(task, "plain")]["B"][k]["ret"] for k in grid]).reshape(6, 64)
        assert np.allclose(P_B, C_B)
        for tag in tags:
            for arm in ARMS:
                P = np.array([z[(task, "plain")][arm][k]["ret"] for k in grid]).reshape(6, 64)
                C = np.array([z[(task, tag)][arm][k]["ret"] for k in grid]).reshape(6, 64)
                d = C - P; boot = (mw @ d * rw).sum(1); lo, hi = np.quantile(boot, [.025, .975])
                rows.append({"task": task, "tag": tag, "contrast": "cql_minus_plain", "arm": arm,
                             "B": float(P_B.mean()), "mean": float(C.mean()),
                             "delta": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                             "wins": int((d.mean(1) > 0).sum()), "n": 384})
    with (a.out / "cql_short.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        if r["arm"] in ("F16_mean", "F16_lcb2") and (r["tag"] == "plain" or r["contrast"] == "cql_minus_plain"):
            print(r["task"], r["tag"], r["contrast"], r["arm"], "mean", round(r["mean"], 1),
                  "d", round(r["delta"], 1), [round(r["ci_lo"], 1), round(r["ci_hi"], 1)], "wins", r["wins"])


if __name__ == "__main__":
    main()
