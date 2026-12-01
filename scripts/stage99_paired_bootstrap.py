"""Paired bootstrap CIs for K=4 vs K=32 and 2x2 conditions."""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_rows(pattern):
    out = []
    for p in glob.glob(str(ROOT / pattern), recursive=True):
        with open(p, newline="", encoding="utf-8") as f:
            out.extend(csv.DictReader(f))
    return out


def paired_ci(rows_a, rows_b, n_boot=10000, seed=123):
    """rows are dicts with seed/reset_seed/return; pair on (seed,reset_seed)."""
    def key(r): return (int(float(r["seed"])), int(float(r["reset_seed"])))
    a = {key(r): float(r["return"]) for r in rows_a}
    b = {key(r): float(r["return"]) for r in rows_b}
    keys = sorted(set(a) & set(b))
    d = np.asarray([b[k] - a[k] for k in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = np.asarray([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return len(d), float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def group_episodes(rows, fields):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[f] for f in fields)].append(r)
    return groups


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="runs/stage99/paired_bootstrap.csv")
    args = p.parse_args(argv)
    out = []
    # Stage9.7 2x2: source x trust x gravity, K4 vs K32
    rows97 = load_rows("runs/stage97/proposal_trust/**/episodes.csv")
    for key, grp in sorted(group_episodes(rows97, ["source", "trust", "gravity"]).items()):
        a = [r for r in grp if int(float(r["candidates"])) == 4]
        b = [r for r in grp if int(float(r["candidates"])) == 32]
        n, diff, lo, hi = paired_ci(a, b)
        out.append({"stage": "9.7", "condition": "|".join(key), "comparison": "K32-K4",
                    "n_pairs": n, "mean_diff": round(diff, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
    # Stage9.8 diffusion no trust: K4 vs K32
    a = load_rows("runs/stage98/no_trust_K4/**/episodes.csv")
    b = load_rows("runs/stage98/no_trust_K32/**/episodes.csv")
    n, diff, lo, hi = paired_ci(a, b)
    out.append({"stage": "9.8", "condition": "diffusion|none", "comparison": "K32-K4",
                "n_pairs": n, "mean_diff": round(diff, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
    # Stage8.3 closed-loop Pendulum K4 vs K32
    rows83 = load_rows("runs/stage83/closed_loop_k/**/episodes.csv")
    for key, grp in sorted(group_episodes(rows83, ["gravity"]).items()):
        a = [r for r in grp if int(float(r["candidates"])) == 4]
        b = [r for r in grp if int(float(r["candidates"])) == 32]
        n, diff, lo, hi = paired_ci(a, b)
        out.append({"stage": "8.3", "condition": "gravity|" + key[0], "comparison": "K32-K4",
                    "n_pairs": n, "mean_diff": round(diff, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
    # Stage8.2 audit: state-level K4 vs K32 long_gain (unpaired state bootstrap)
    rows82 = load_rows("runs/stage82/candidate_audit_hep0.csv")
    for group in ("validation", "visited_nominal", "visited_gravity"):
        vals4 = [float(r["long_gain"]) for r in rows82 if r["group"] == group and r["k"] == "4" and r["radius"] == "none"]
        vals32 = [float(r["long_gain"]) for r in rows82 if r["group"] == group and r["k"] == "32" and r["radius"] == "none"]
        rng = np.random.default_rng(123)
        diffs = []
        for _ in range(10000):
            diffs.append(np.mean(rng.choice(vals32, len(vals32), replace=True)) - np.mean(rng.choice(vals4, len(vals4), replace=True)))
        out.append({"stage": "8.2", "condition": "group|" + group, "comparison": "K32-K4 (state bootstrap)",
                    "n_pairs": min(len(vals4), len(vals32)),
                    "mean_diff": round(float(np.mean(vals32) - np.mean(vals4)), 3),
                    "ci_low": round(float(np.quantile(diffs, 0.025)), 3),
                    "ci_high": round(float(np.quantile(diffs, 0.975)), 3)})
    out_path = ROOT / args.out; out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    for row in out:
        print(row)
    print("wrote", out_path.relative_to(ROOT))


if __name__ == "__main__":
    main()

