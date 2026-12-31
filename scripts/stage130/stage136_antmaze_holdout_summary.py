"""Stage 13.6 Phase 3B AntMaze holdout summary with two-level bootstrap + Holm.

Reads 3B probe raw files, validates the full 8-seed ×2-task ×64-reset grid,
computes paired two-level bootstrap contrasts (seeds and resets) and applies
the pre-registered 18-test Holm family.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

SHORT = ["B", "R16", "F1", "F16", "A16", "G4_true4", "L16", "F16s5", "Burst"]
DENSE = ["B", "F_H0", "L_H0", "CQL_F_H0", "IDQL_exp90"]
METRIC = {
    "success": lambda r: float(r["success"]),
    "flip_frac": lambda r: float(r["flip_frac"]),
    "stall_all_rate": lambda r: float(r["stalled"]),
    "return": lambda r: float(r["ret"]),
    "length": lambda r: float(r["length"]),
    "min_goal_dist": lambda r: float(r["min_goal_dist"]) if r["min_goal_dist"] is not None else np.nan,
}


def wilson(k, n, z=1.959963984540054):
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return center - half, center + half


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--raw-dir", default="runs/stage136_antmaze/probes_3b/raw")
    p.add_argument("--family", type=Path, required=True)
    p.add_argument("--family-sha256", default=None)
    p.add_argument("--seed-start", type=int, default=135)
    p.add_argument("--n-seeds", type=int, default=8)
    p.add_argument("--n-resets", type=int, default=64)
    p.add_argument("--bootstrap", type=int, default=20000)
    p.add_argument("--boot-seed", type=int, default=13606)
    p.add_argument("--alpha", type=float, default=0.05)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    fam_bytes = a.family.read_bytes()
    if a.family_sha256 is not None:
        got = hashlib.sha256(fam_bytes).hexdigest()
        if got != a.family_sha256.lower():
            raise ValueError(f"family hash mismatch: {got}")
    family = json.loads(fam_bytes)
    raw = a.root / a.raw_dir
    z = defaultdict(lambda: defaultdict(dict))
    for path in sorted(raw.glob("antmaze_*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                for x in r["rows"]:
                    z[(r["task"], r["protocol"], r["start_mode"], int(r["seed"]))][x["arm"]][int(r["reset"])] = x
    seeds = list(range(a.seed_start, a.seed_start + a.n_seeds))
    tasks = ["umaze", "medium_diverse"]
    grid = list(range(650000, 650000 + a.n_resets))
    # Validate the full primary grid (early start) for both protocols and all arms.
    for task in tasks:
        for protocol, arms in (("short", SHORT), ("dense1", DENSE)):
            for seed in seeds:
                for arm in arms:
                    got = set(z[(task, protocol, "early", seed)][arm])
                    assert got == set(grid), (task, protocol, seed, arm, len(got))
    S, R, B = len(seeds), a.n_resets, a.bootstrap
    rng = np.random.default_rng(a.boot_seed)
    mw = np.empty((B, S)); rw = np.empty((B, R))
    for i in range(B):
        mw[i] = np.bincount(rng.integers(S, size=S), minlength=S) / S
        rw[i] = np.bincount(rng.integers(R, size=R), minlength=R) / R

    def matrix(task, protocol, mode, arm, metric):
        f = METRIC[metric]
        return np.array([[f(z[(task, protocol, mode, s)][arm][r]) for r in grid]
                         for s in seeds], dtype=float)

    def contrast(task, protocol, mode, arm, ref, metric):
        D = matrix(task, protocol, mode, arm, metric) - matrix(task, protocol, mode, ref, metric)
        boot = np.einsum("bs,sr,br->b", mw, D, rw)
        lo, hi = np.quantile(boot, [.025, .975])
        pb = 2.0 * min(float((boot <= 0).mean()), float((boot >= 0).mean()))
        pb = min(1.0, max(pb, 1.0 / B))
        sd = np.nanmean(D, axis=1)
        return {"delta": float(np.nanmean(D)), "ci_lo": float(lo), "ci_hi": float(hi),
                "p_boot": pb, "wins": int((sd > 0).sum())}

    # Family
    selected = []
    for sel in family:
        task, protocol, metric, arm, ref = sel["task"], sel["protocol"], sel["metric"], sel["arm"], sel["ref"]
        res = contrast(task, protocol, "early", arm, ref, metric)
        selected.append({**sel, **res})
    m = len(selected)
    order = sorted(range(m), key=lambda j: selected[j]["p_boot"])
    p_holm = [None] * m
    running = 0.0
    for rank, j in enumerate(order):
        adj = min(1.0, max(running, (m - rank) * selected[j]["p_boot"]))
        running = adj
        p_holm[j] = adj
    for j, r in enumerate(selected):
        r["p_holm"] = p_holm[j]
        r["holm_sig"] = int(p_holm[j] < a.alpha)
    with (a.out / "holm_family.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(selected[0])); w.writeheader(); w.writerows(selected)
    print(f"Holm family m={m} alpha={a.alpha}")
    for j in order:
        r = selected[j]
        print(f"{r['hypothesis']} {r['task']:14s} {r['protocol']:6s} {r['metric']:14s} "
              f"{r['arm']}-{r['ref']} d={r['delta']:+.4f} "
              f"[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] p={r['p_boot']:.5f} "
              f"p_holm={r['p_holm']:.5f} sig={bool(r['holm_sig'])}")

    # Arm summary and descriptive contrasts (all tasks, protocols, early mode).
    arm_rows = []; per_seed_rows = []; desc = []
    for task in tasks:
        for protocol, arms in (("short", SHORT), ("dense1", DENSE)):
            for mode in sorted({k[2] for k in z if k[0] == task and k[1] == protocol}):
                for arm in arms:
                    if not all(arm in z[(task, protocol, mode, s)] for s in seeds):
                        continue
                    succ = matrix(task, protocol, mode, arm, "success")
                    ret = matrix(task, protocol, mode, arm, "return")
                    flip = matrix(task, protocol, mode, arm, "flip_frac")
                    stall = matrix(task, protocol, mode, arm, "stall_all_rate")
                    length = matrix(task, protocol, mode, arm, "length")
                    mgd = matrix(task, protocol, mode, arm, "min_goal_dist")
                    k = int(succ.sum()); n = succ.size
                    lo, hi = wilson(k, n)
                    arm_rows.append({
                        "task": task, "protocol": protocol, "start_mode": mode,
                        "arm": arm, "n_seeds": S, "n_resets": R, "n": n,
                        "success_rate": float(succ.mean()), "success_ci_lo": lo,
                        "success_ci_hi": hi, "mean_return": float(ret.mean()),
                        "mean_length": float(length.mean()), "flip_frac": float(flip.mean()),
                        "stall_all_rate": float(stall.mean()),
                        "mean_min_goal_dist": float(np.nanmean(mgd)),
                    })
                    for si, seed in enumerate(seeds):
                        per_seed_rows.append({
                            "task": task, "protocol": protocol, "start_mode": mode,
                            "seed": seed, "arm": arm,
                            "success_rate": float(succ[si].mean()),
                            "mean_return": float(ret[si].mean()),
                            "flip_frac": float(flip[si].mean()),
                            "stall_all_rate": float(stall[si].mean()),
                        })
                    if arm != "B":
                        for metric in ("success", "flip_frac", "stall_all_rate", "return", "length"):
                            res = contrast(task, protocol, mode, arm, "B", metric)
                            desc.append({"task": task, "protocol": protocol, "start_mode": mode,
                                         "metric": metric, "arm": arm, "ref": "B", **res})
    with (a.out / "arm_summary.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(arm_rows[0])); w.writeheader(); w.writerows(arm_rows)
    with (a.out / "per_seed.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0])); w.writeheader(); w.writerows(per_seed_rows)
    with (a.out / "contrasts_descriptive.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(desc[0])); w.writeheader(); w.writerows(desc)
    print("wrote arm_summary.csv, per_seed.csv, contrasts_descriptive.csv, holm_family.csv")


if __name__ == "__main__":
    main()
