"""Summarise Stage 13.6 AntMaze causal/物理 probes with paired reset bootstrap."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

SHORT_ORDER = ["B", "R16", "F1", "F16", "A16", "G4_true4", "L16", "F16s5", "Burst"]
DENSE_ORDER = ["B", "F_H0", "L_H0", "CQL_F_H0", "IDQL_exp90"]
ORDER = {"short": SHORT_ORDER, "dense1": DENSE_ORDER}


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return center - half, center + half


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--raw-dir", default="runs/stage136_antmaze/probes/raw")
    p.add_argument("--bootstrap", type=int, default=20000)
    p.add_argument("--boot-seed", type=int, default=13603)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    z = defaultdict(lambda: defaultdict(dict))
    raw = a.root / a.raw_dir
    files = sorted(raw.glob("antmaze_*.jsonl.gz"))
    if not files:
        raise FileNotFoundError(raw)
    for path in files:
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                key = (r["task"], r["protocol"], r["start_mode"])
                for x in r["rows"]:
                    z[key][x["arm"]][int(r["reset"])] = x
    rows = []
    rng = np.random.default_rng(a.boot_seed)
    for (task, protocol, start_mode), arms in sorted(z.items()):
        order = ORDER[protocol]
        present = [arm for arm in order if arm in arms]
        if "B" not in arms:
            continue
        grid = sorted(arms["B"])
        n = len(grid)
        idx = np.arange(n)
        boot_idx = rng.integers(0, n, size=(a.bootstrap, n))
        base = arms["B"]
        out = {}
        for arm in present:
            X = arms[arm]
            if set(X) != set(grid):
                raise AssertionError((task, protocol, start_mode, arm))
            succ = np.array([X[r]["success"] for r in grid], dtype=float)
            ret = np.array([X[r]["ret"] for r in grid], dtype=float)
            flip = np.array([X[r]["flip_frac"] for r in grid], dtype=float)
            ever = np.array([X[r]["flipped_steps"] > 0 for r in grid], dtype=float)
            stalled = np.array([X[r]["stalled"] for r in grid], dtype=float)
            length = np.array([X[r]["length"] for r in grid], dtype=float)
            mgd = np.array([X[r]["min_goal_dist"] if X[r]["min_goal_dist"] is not None else np.nan
                            for r in grid], dtype=float)
            unfinished = (succ == 0)
            stall_unfinished = float(stalled[unfinished].mean()) if unfinished.any() else None
            lo, hi = wilson(float(succ.sum()), n)
            out[arm] = dict(succ=succ, ret=ret, flip=flip, ever=ever, stalled=stalled,
                            length=length, mgd=mgd)
            row = {
                "task": task, "protocol": protocol, "start_mode": start_mode,
                "arm": arm, "n": n,
                "success_rate": float(succ.mean()), "success_ci_lo": lo, "success_ci_hi": hi,
                "mean_return": float(ret.mean()), "mean_length": float(length.mean()),
                "flip_frac": float(flip.mean()), "ever_flip_rate": float(ever.mean()),
                "stall_all_rate": float(stalled.mean()),
                "stall_unfinished_rate": stall_unfinished,
                "mean_min_goal_dist": float(np.nanmean(mgd)) if np.isfinite(mgd).any() else None,
            }
            if arm != "B":
                B = out["B"]
                ds = boot_idx.shape
                def boot_diff(x, b):
                    d = x - b
                    return d[boot_idx].mean(1)
                for field, x, b in [("success", succ, B["succ"]), ("return", ret, B["ret"]),
                                    ("flip_frac", flip, B["flip"]),
                                    ("stall_all", stalled, B["stalled"]),
                                    ("length", length, B["length"])]:
                    bd = boot_diff(x, b)
                    row[f"d_{field}"] = float((x - b).mean())
                    row[f"d_{field}_lo"] = float(np.quantile(bd, .025))
                    row[f"d_{field}_hi"] = float(np.quantile(bd, .975))
            rows.append(row)
        print(f"=== {task} / {protocol} / {start_mode} (n={n})")
        for arm in present:
            rr = next(r for r in rows if r["task"] == task and r["protocol"] == protocol
                      and r["start_mode"] == start_mode and r["arm"] == arm)
            extra = ""
            if arm != "B":
                extra = (f" dSucc {rr['d_success']:+.3f} [{rr['d_success_lo']:+.3f},"
                         f"{rr['d_success_hi']:+.3f}] dRet {rr['d_return']:+.1f}")
            print(f"{arm:11s} succ {rr['success_rate']*100:5.1f}% [{rr['success_ci_lo']*100:4.1f},"
                  f"{rr['success_ci_hi']*100:4.1f}] ret {rr['mean_return']:6.1f} "
                  f"len {rr['mean_length']:5.1f} flip {rr['flip_frac']:.3f} "
                  f"stall {rr['stall_all_rate']:.3f}{extra}")
    fieldnames = list(rows[0])
    for r in rows[1:]:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with (a.out / "antmaze_probe_summary.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
