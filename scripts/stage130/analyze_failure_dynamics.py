"""Stage 13.3 Step 1.3: per-step failure dynamics + first-decision overestimation.

Reads existing Stage 13.2 Family A raw traces (5-cell Holdout) and A3
no-termination counterfactual traces. No new simulation.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = ["B", "F1", "F16", "A16", "G4_true4", "L16", "F16s5", "Burst"]
CELL_FILES = {
    "hopper_iql": ("hopper_iql", "dose_gate4b"),
    "walker_iql": ("walker_iql", "dose_gate4b"),
    "hopper_td3bc": ("hopper_td3bc", "dose_gate4b"),
    "walker_td3bc": ("walker_td3bc", "dose_gate4b"),
    "halfcheetah_iql": ("halfcheetah_iql", "dose_gate4b"),
}


def read_family_a(root: Path):
    # raw dir contains 120 shards across 5 cells; group by cell from record
    out = defaultdict(list)
    raw = root / "runs/stage132_gate4b/family_a/raw"
    for path in sorted(raw.glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                out[f"{r['task']}_{r['policy']}"].append(r)
    return out


def read_a3(root: Path):
    out = defaultdict(list)
    raw = root / "runs/stage132_a3/counterfactual/raw"
    for path in sorted(raw.glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                out[r["task"]].append(r)
    return out


def save(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    fam = read_family_a(a.root); a3 = read_a3(a.root)
    assert set(fam) == set(CELL_FILES), set(fam)
    dyn = []
    for cell, rows in sorted(fam.items()):
        # map row by (seed, reset)
        by = defaultdict(dict)
        for r in rows:
            for x in r["rows"]:
                by[x["arm"]][(r["seed"], r["reset"])] = (r, x)
        keys = sorted(by["B"])
        for arm in ARMS:
            for k in range(26):
                vals = [x["trace"][k] for (_, x) in (by[arm].get(key) for key in keys)
                        if x.get("trace") and len(x["trace"]) > k]
                alive = len(vals)
                rec = {"cell": cell, "arm": arm, "k": k, "n_total": len(keys), "n_alive": alive,
                       "survival": alive / len(keys)}
                if vals:
                    v = np.array(vals, dtype=float)
                    rec.update({"p90_abs_angle": float(np.quantile(np.abs(v[:, 2]), 0.9)),
                                "p10_height": float(np.quantile(v[:, 1], 0.1))})
                # paired deviations vs B
                if arm != "B":
                    dz, da, early, safe = [], [], [], []
                    for key in keys:
                        if key not in by[arm] or key not in by["B"]: continue
                        ra, xa = by[arm][key]; rb, xb = by["B"][key]
                        if not xa.get("trace") or not xb.get("trace") or len(xa["trace"]) <= k or len(xb["trace"]) <= k:
                            continue
                        dz.append(abs(xa["trace"][k][1] - xb["trace"][k][1]))
                        da.append(abs(xa["trace"][k][2] - xb["trace"][k][2]))
                        if xa.get("early100", 0): early.append(len(da)-1)
                        else: safe.append(len(da)-1)
                    rec["paired_deviation"] = float(np.mean(da) + np.mean(dz)) if da else None
                    rec["mean_abs_angle_diff"] = float(np.mean(da)) if da else None
                    rec["mean_abs_height_diff"] = float(np.mean(dz)) if dz else None
                    rec["paired_deviation_early"] = float(np.mean([da[i] for i in early]) + np.mean([dz[i] for i in early])) if early else None
                    rec["paired_deviation_safe"] = float(np.mean([da[i] for i in safe]) + np.mean([dz[i] for i in safe])) if safe else None
                    rec["n_early"] = len(early); rec["n_safe"] = len(safe)
                dyn.append(rec)
    save(a.out / "family_a_dynamics.csv", dyn)
    # first-decision overestimation on first F1 decision (5 cells)
    over = []
    for cell, rows in sorted(fam.items()):
        by = {}
        for r in rows:
            rr = {x["arm"]: x for x in r["rows"]}
            by[(r["seed"], r["reset"])] = (r, rr)
        pred, obs, first, obs_first, pos = [], [], [], [], 0
        for key, (r, rr) in by.items():
            f1, b = rr.get("F1"), rr.get("B")
            if not f1 or not b or not f1["actions"]: continue
            pred.append(float(f1["actions"][0]["pred_gain"]))
            obs.append(float(f1["discounted"] - b["discounted"]))
            first.append(float(f1["first"] - b["first"]))
        pred = np.array(pred); obs = np.array(obs); first = np.array(first)
        pos = pred > 0
        over.append({"cell": cell, "n_with_F1": len(pred), "pred_gain_mean": float(pred.mean()),
                     "observed_discounted_gain_mean": float(obs.mean()),
                     "observed_first_gain_mean": float(first.mean()),
                     "pred_positive": int(pos.sum()), "pred_positive_frac": float(pos.mean()),
                     "observed_negative_among_pred_positive": int((obs[pos] < 0).sum()),
                     "observed_negative_frac_among_pred_positive": float((obs[pos] < 0).mean()) if pos.any() else None,
                     "pred_gain_mean_among_pred_positive": float(pred[pos].mean()) if pos.any() else None,
                     "observed_gain_mean_among_pred_positive": float(obs[pos].mean()) if pos.any() else None})
    save(a.out / "first_decision_overestimation.csv", over)
    # A3 no-termination health survival
    health = []
    for task, rows in sorted(a3.items()):
        for arm in ARMS:
            for k in range(26):
                first = [x["first_unhealthy"] for r in rows for x in r["rows"] if x["arm"] == arm]
                n = len(first); alive = sum(1 for u in first if u is None or u > k)
                vals = [x["trace"][k] for r in rows for x in r["rows"] if x["arm"] == arm and x.get("trace") and len(x["trace"]) > k]
                rec = {"task": task, "arm": arm, "k": k, "n_total": n, "health_survival": alive / n if n else None,
                       "ever_unhealthy_frac": float(np.mean([u is not None for u in first])) if n else None,
                       "mean_unhealthy_count": float(np.mean([x["unhealthy_count"] for r in rows for x in r["rows"] if x["arm"] == arm])) if n else None}
                if vals:
                    v = np.array(vals, dtype=float)
                    rec.update({"p90_abs_angle": float(np.quantile(np.abs(v[:, 2]), 0.9)),
                                "p10_height": float(np.quantile(v[:, 1], 0.1))})
                health.append(rec)
    save(a.out / "a3_health_survival.csv", health)
    print("wrote", len(dyn), len(over), len(health), "rows")


if __name__ == "__main__":
    main()
