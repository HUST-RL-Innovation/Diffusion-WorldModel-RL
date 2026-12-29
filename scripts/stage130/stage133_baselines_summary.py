"""Stage 13.3 Step 1.2: consolidate 5-cell Holdout dense1 baselines."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CELLS = ["hopper_iql", "walker_iql", "hopper_td3bc", "walker_td3bc", "halfcheetah_iql"]
GRID = [(s, r) for s in range(96, 108) for r in range(650000, 650064)]
MODES = ["F_H0", "F_H2", "L_H0", "L_H2"]
TR16_DIRS = {
    "hopper_iql": "stage132_gate4b/iql_hopper_tr16_dense1",
    "walker_iql": "stage132_gate4b/iql_walker_tr16_dense1",
    "hopper_td3bc": "stage132_gate4b/td3_hopper_tr16_dense1",
    "walker_td3bc": "stage132_gate4b/td3_walker_tr16_dense1",
    "halfcheetah_iql": "stage133_baselines/halfcheetah_iql_tr16_dense1",
}
HC_FH0_DIR = "stage132_gate4b/hc_iql_f_h0_dense1"


def load_dir(path: Path, variants=None):
    z = defaultdict(dict)
    for p in sorted(path.glob("*.jsonl.gz")):
        with gzip.open(p, "rt") as f:
            for line in f:
                r = json.loads(line)
                if variants is None or r["variant"] in variants:
                    z[r["variant"]][(r["seed"], r["reset"])] = r
    return z


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-boot", type=int, default=20000)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(133012)
    mw = np.empty((a.n_boot, 12)); rw = np.empty((a.n_boot, 64))
    for i in range(a.n_boot):
        mw[i] = np.bincount(rng.integers(12, size=12), minlength=12) / 12
        rw[i] = np.bincount(rng.integers(64, size=64), minlength=64) / 64
    rows = []; arms = []
    for cell in CELLS:
        base = defaultdict(dict)
        for mode in MODES:
            sub = "F_H0" if (cell == "halfcheetah_iql" and mode == "F_H0") else mode
            if cell == "halfcheetah_iql" and mode == "F_H0":
                d = a.root / HC_FH0_DIR / "raw"
            else:
                d = a.root / "stage133_baselines" / f"{cell}_{mode}_dense1" / "raw"
            z = load_dir(d, {"B", mode})
            if mode == "F_H0" and cell == "halfcheetah_iql":
                z = load_dir(d, {"B", "F_H0"})
            for v in ("B", mode):
                assert set(z[v]) == set(GRID), (cell, mode, v, len(z[v]))
            for k in GRID:
                base["B"][k] = z["B"][k]
                base[mode][k] = z[mode][k]
        tr = load_dir(a.root / TR16_DIRS[cell] / "raw", {"B", "TR16_b0.6"})
        assert set(tr["B"]) == set(GRID) and set(tr["TR16_b0.6"]) == set(GRID)
        for k in GRID:
            base["B"][k] = tr["B"][k]
            base["TR16"][k] = tr["TR16_b0.6"][k]
        B = np.array([base["B"][k]["return"] for k in GRID], dtype=float).reshape(12, 64)
        for mode in ["F_H0", "F_H2", "L_H0", "L_H2", "TR16"]:
            X = np.array([base[mode][k]["return"] for k in GRID], dtype=float).reshape(12, 64)
            d = X - B; boot = (mw @ d * rw).sum(1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append({"cell": cell, "mode": mode, "B_mean": float(B.mean()),
                         "mean": float(X.mean()), "delta": float(d.mean()),
                         "ci_lo": float(lo), "ci_hi": float(hi),
                         "wins": int((d.mean(1) > 0).sum()),
                         "worst_model_delta": float(d.mean(1).min())})
            arms.append({"cell": cell, "mode": mode,
                         "models": list(map(float, X.mean(1)))})
    with (a.out / "stage133_dense1_baselines.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (a.out / "stage133_dense1_models.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(arms[0])); w.writeheader(); w.writerows(arms)
    for cell in CELLS:
        print("===", cell)
        for r in rows:
            if r["cell"] == cell:
                print(f"  {r['mode']:5s} {r['mean']:.1f} d={r['delta']:.1f} [{r['ci_lo']:.1f},{r['ci_hi']:.1f}] wins={r['wins']}/12")


if __name__ == "__main__":
    main()
