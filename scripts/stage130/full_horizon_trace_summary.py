"""Summarise Stage 13.5 full-horizon survival/posture traces."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(mode: str, raw: Path):
    data = defaultdict(list)
    for path in sorted(raw.glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                data[(r["task"], r["seed"])].append(r)
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    rows_curve, rows_a3, rows_summary = [], [], []
    for mode, arms in (("holdout", ["B", "R16", "F16_mean", "F16_lcb2", "A16_lcb2"]),
                       ("a3", ["B", "F1", "F16", "A16", "G4_true4", "L16", "F16s5", "Burst"])):
        data = load(mode, a.root / f"runs/stage135_trace/{mode}/raw")
        cells = sorted({k[0] for k in data})
        for task in cells:
            n_total = sum(len(data[(task, s)]) for s in range(96, 108) if (task, s) in data) if mode == "holdout" else sum(len(data[(task, s)]) for s in range(84, 90) if (task, s) in data)
            for arm in arms:
                eps, starts = [], []
                for (t, s), recs in data.items():
                    if t != task:
                        continue
                    for r in recs:
                        for x in r["rows"]:
                            if x["arm"] == arm:
                                eps.append(x)
                                starts.append(int(r["start"]))
                assert eps, (mode, task, arm)
                lengths = np.array([x["length"] for x in eps], dtype=float)
                firsts = np.array([x["first_unhealthy"] for x in eps], dtype=object)
                ever = np.array([u is not None for u in firsts])
                unhealth = np.array([x["unhealthy_count"] for x in eps], dtype=float)
                terms = np.array([x["terminated"] for x in eps], dtype=float)
                first_vals = np.array([u for u in firsts if u is not None], dtype=float)
                rows_summary.append({
                    "mode": mode, "cell": task, "arm": arm, "n_total": n_total,
                    "mean_length": float(lengths.mean()), "term_frac": float(terms.mean()),
                    "ever_unhealthy_frac": float(ever.mean()),
                    "mean_unhealthy_count": float(unhealth.mean()),
                    "mean_first_unhealthy": float(first_vals.mean()) if first_vals.size else None,
                    "median_first_unhealthy": float(np.median(first_vals)) if first_vals.size else None,
                    "p90_first_unhealthy": float(np.quantile(first_vals, 0.9)) if first_vals.size else None,
                })
                # trace grid
                grid = sorted({int(v[0]) for x in eps for v in x["trace"]})
                for k in grid:
                    vals = np.array([v for x in eps for v in x["trace"] if int(v[0]) == k], dtype=float)
                    if vals.size == 0:
                        continue
                    if mode == "holdout":
                        alive = int(sum(1 for L, s in zip(lengths, starts) if L > s + k))
                        rows_curve.append({
                            "cell": task, "arm": arm, "k": k, "n_total": n_total,
                            "n_alive": alive, "survival": float(alive / n_total),
                            "n_trace": int(vals.shape[0]),
                            "p90_abs_angle": float(np.quantile(np.abs(vals[:, 2]), 0.9)),
                            "p10_height": float(np.quantile(vals[:, 1], 0.1)),
                            "mean_height": float(vals[:, 1].mean()),
                        })
                    else:
                        hs = float(np.mean([u is None or u > k for u in firsts]))
                        rows_a3.append({
                            "cell": task, "arm": arm, "k": k, "n_total": n_total,
                            "health_survival": hs, "n_trace": int(vals.shape[0]),
                            "p90_abs_angle": float(np.quantile(np.abs(vals[:, 2]), 0.9)),
                            "p10_height": float(np.quantile(vals[:, 1], 0.1)),
                            "mean_height": float(vals[:, 1].mean()),
                        })
    def save(name, rows):
        with (a.out / name).open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(name, len(rows))
    save("full_horizon_holdout_curves.csv", rows_curve)
    save("full_horizon_a3_curves.csv", rows_a3)
    save("full_horizon_summary.csv", rows_summary)
    for r in rows_summary:
        print(r["mode"], r["cell"], r["arm"], "len", round(r["mean_length"], 1),
              "term", round(r["term_frac"], 2), "ever_unhealthy", round(r["ever_unhealthy_frac"], 3),
              "mean_unhealthy", round(r["mean_unhealthy_count"], 1),
              "med_first", r["median_first_unhealthy"])


if __name__ == "__main__":
    main()
