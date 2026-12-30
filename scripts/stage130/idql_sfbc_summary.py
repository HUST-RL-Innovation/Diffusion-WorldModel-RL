"""Summarise Stage 13.5 IDQL/SfBC Holdout arms with paired two-level bootstrap."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CELLS = ["hopper", "walker", "halfcheetah"]
NEW_RUN = "stage135_idql_sfbc"


def load_run(raw_dir: Path, tasks=CELLS):
    z = {t: defaultdict(dict) for t in tasks}
    for path in sorted(raw_dir.glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                if r.get("policy") == "iql" and r["task"] in z:
                    for x in r["rows"]:
                        z[r["task"]][x["arm"]][(r["seed"], r["reset"])] = x
    return z


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    new = load_run(a.root / f"runs/{NEW_RUN}/raw")
    old = load_run(a.root / "runs/stage133_scorer/raw")
    grid = [(s, r) for s in range(96, 108) for r in range(650000, 650064)]
    new_arms = ["B", "R16", "IDQL_exp70_N32", "IDQL_exp90_N32", "IDQL_exp70_N4",
                "IDQL_greedy_N4", "IDQL_greedy_N32", "SfBC_b0.5", "SfBC_b2.0", "SfBC_b5.0"]
    ref_arms = ["F16_mean"]
    for task in CELLS:
        for arm in new_arms:
            assert set(new[task][arm]) == set(grid), (task, arm, len(new[task][arm]))
        for arm in ref_arms + ["B", "R16", "F16_iqlQ"]:
            assert set(old[task][arm]) == set(grid), (task, arm, len(old[task][arm]))
    # B and R16 must be identical across the Stage 13.3 and Stage 13.5 runs.
    for task in CELLS:
        for arm in ("B", "R16"):
            d = max(abs(new[task][arm][k]["ret"] - old[task][arm][k]["ret"]) for k in grid)
            assert d < 1e-9, (task, arm, d)
    rng = np.random.default_rng(13502); mw = np.empty((20000, 12)); rw = np.empty((20000, 64))
    for i in range(20000):
        mw[i] = np.bincount(rng.integers(12, size=12), minlength=12) / 12
        rw[i] = np.bincount(rng.integers(64, size=64), minlength=64) / 64
    rows = []
    for task in CELLS:
        B = np.array([new[task]["B"][k]["ret"] for k in grid]).reshape(12, 64)
        for arm in new_arms:
            X = np.array([new[task][arm][k]["ret"] for k in grid]).reshape(12, 64)
            d = X - B; boot = (mw @ d * rw).sum(1); lo, hi = np.quantile(boot, [.025, .975])
            rows.append({"cell": task, "tag": "stage135", "arm": arm, "B": float(B.mean()),
                         "mean": float(X.mean()), "delta_vs_B": float(d.mean()),
                         "ci_lo": float(lo), "ci_hi": float(hi),
                         "wins": int((d.mean(1) > 0).sum()), "n": 768})
        for arm in ref_arms + ["F16_iqlQ"]:
            X = np.array([old[task][arm][k]["ret"] for k in grid]).reshape(12, 64)
            d = X - B; boot = (mw @ d * rw).sum(1); lo, hi = np.quantile(boot, [.025, .975])
            tag = "stage133_ref" if arm != "F16_iqlQ" else "stage133_old_randomQ_invalid"
            rows.append({"cell": task, "tag": tag, "arm": arm, "B": float(B.mean()),
                         "mean": float(X.mean()), "delta_vs_B": float(d.mean()),
                         "ci_lo": float(lo), "ci_hi": float(hi),
                         "wins": int((d.mean(1) > 0).sum()), "n": 768})
    with (a.out / "idql_sfbc_holdout.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        if r["tag"] in ("stage135",):
            print(r["cell"], r["arm"], "mean", round(r["mean"], 1),
                  "d", round(r["delta_vs_B"], 1), [round(r["ci_lo"], 1), round(r["ci_hi"], 1)],
                  "wins", r["wins"])
    # audit of the old F16_iqlQ arm
    print("--- old F16_iqlQ (random q1/q2 in actor-only loader) vs new IDQL_greedy_N32 (full IQL):")
    for task in CELLS:
        oldq = np.array([old[task]["F16_iqlQ"][k]["ret"] for k in grid])
        newq = np.array([new[task]["IDQL_greedy_N32"][k]["ret"] for k in grid])
        print(task, "old", round(float(oldq.mean()), 1), "new_fullIQL", round(float(newq.mean()), 1))


if __name__ == "__main__":
    main()
