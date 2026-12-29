"""Gate 4B Family B: 5-cell HR-Search vs B dense1, paired bootstrap + Holm."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

CELLS = {
    "hc_iql_200k": ("hc_iql_f_h0_dense1", "F_H0", "halfcheetah"),
    "hopper_td3_200k": ("td3_hopper_tr16_dense1", "TR16_b0.6", "hopper"),
    "walker_td3_200k": ("td3_walker_tr16_dense1", "TR16_b0.6", "walker"),
    "hopper_iql_200k": ("iql_hopper_tr16_dense1", "TR16_b0.6", "hopper"),
    "walker_iql_200k": ("iql_walker_tr16_dense1", "TR16_b0.6", "walker"),
}
GRID = [(s, r) for s in range(96, 108) for r in range(650000, 650064)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-boot", type=int, default=20000)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(132129)
    mw = np.empty((a.n_boot, 12)); rw = np.empty((a.n_boot, 64))
    for i in range(a.n_boot):
        mw[i] = np.bincount(rng.integers(12, size=12), minlength=12) / 12
        rw[i] = np.bincount(rng.integers(64, size=64), minlength=64) / 64
    rows, integrity = [], []
    for name, (subdir, variant, task) in CELLS.items():
        z = {}
        for path in sorted((a.root / subdir / "raw").glob("*.jsonl.gz")):
            with gzip.open(path, "rt") as f:
                for line in f:
                    r = json.loads(line)
                    if r["variant"] in ("B", variant):
                        z.setdefault(r["variant"], {})[(r["seed"], r["reset"])] = r
        for v in ("B", variant):
            assert set(z[v]) == set(GRID), (name, v, len(z[v]))
        B = np.array([z["B"][k]["return"] for k in GRID], dtype=float).reshape(12, 64)
        H = np.array([[z[variant][k]["return"] for k in GRID]], dtype=float)
        H = np.array([z[variant][k]["return"] for k in GRID], dtype=float).reshape(12, 64)
        d = H - B
        boot = (mw @ d * rw).sum(1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        pval = max(2.0 * min(float((boot <= 0).mean()), float((boot >= 0).mean())), 1.0 / a.n_boot)
        rows.append({"cell": name, "task": task, "variant": variant,
                     "B_mean": float(B.mean()), "HR_mean": float(H.mean()),
                     "delta": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                     "p_boot": pval, "wins": int((d.mean(1) > 0).sum()), "n_models": 12,
                     "safe_ci_gt_minus100": bool(lo > -100),
                     "worst_model_delta": float(d.mean(1).min())})
        integrity.append({"cell": name, "n": int(B.size), "n_seeds": 12,
                          "B_models": list(map(float, B.mean(1))),
                          "HR_models": list(map(float, H.mean(1)))})
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p_boot"])
    m = len(rows); running = 0.0; reject = True
    for rank, idx in enumerate(order, 1):
        adj = min(1.0, rows[idx]["p_boot"] * (m - rank + 1))
        running = max(running, adj)
        rows[idx]["holm_rank"] = rank; rows[idx]["holm_p"] = running
        rows[idx]["holm_alpha"] = 0.05 / (m - rank + 1)
        rows[idx]["holm_sig"] = bool(running <= 0.05 and reject)
        if not (running <= 0.05 and reject): reject = False
    for r in rows:
        r["safety_ok"] = bool(r["safe_ci_gt_minus100"] and r["worst_model_delta"] > -500)
    for fn, data in [("endpoints.csv", rows), ("integrity.csv", integrity)]:
        with (a.out / fn).open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    for r in sorted(rows, key=lambda x: x["holm_rank"]):
        print(r["cell"], f"B={r['B_mean']:.1f} HR={r['HR_mean']:.1f}",
              f"d={r['delta']:.1f} [{r['ci_lo']:.1f},{r['ci_hi']:.1f}]",
              f"p={r['p_boot']:.4g} holm={r['holm_p']:.4g} sig={r['holm_sig']}",
              f"wins={r['wins']}/12 worst={r['worst_model_delta']:.1f} safety={r['safety_ok']}")


if __name__ == "__main__":
    main()
