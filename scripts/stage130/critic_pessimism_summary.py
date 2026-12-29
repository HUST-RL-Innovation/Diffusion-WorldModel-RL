"""Stage 13.3 Step 1.1 summary: pessimism/soft-scoring + R16 on 5-cell Holdout."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CELLS = ["hopper_iql", "walker_iql", "hopper_td3bc", "walker_td3bc", "halfcheetah_iql"]
IQL_CELLS = {"hopper_iql", "walker_iql", "halfcheetah_iql"}
EXPECTED = {"B", "R16", "F16_mean", "F16_minQ", "F16_lcb2", "A16_lcb2", "F16_soft", "F16_iqlQ"}
PRIMARY_BASE = [("F16_mean", "B"), ("F16_minQ", "B"), ("F16_lcb2", "B"),
                ("A16_lcb2", "B"), ("F16_soft", "B"), ("R16", "B")]
DESC = [("F16_minQ", "F16_mean"), ("F16_lcb2", "F16_mean"), ("A16_lcb2", "F16_mean"),
        ("F16_soft", "F16_mean"), ("F16_iqlQ", "F16_mean"), ("R16", "F16_mean"),
        ("F16_iqlQ", "B"), ("A16_lcb2", "B"), ("F16_soft", "B")]
GRID = [(s, r) for s in range(96, 108) for r in range(650000, 650064)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-boot", type=int, default=20000)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(133011)
    mw = np.empty((a.n_boot, 12)); rw = np.empty((a.n_boot, 64))
    for i in range(a.n_boot):
        mw[i] = np.bincount(rng.integers(12, size=12), minlength=12) / 12
        rw[i] = np.bincount(rng.integers(64, size=64), minlength=64) / 64
    z = defaultdict(lambda: defaultdict(dict)); integrity = []
    raw = a.run / "raw"
    files = sorted(raw.glob("*.jsonl.gz"))
    assert files and not list(raw.glob("*.partial"))
    for path in files:
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        assert not meta["smoke"]
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                key = (r["seed"], r["reset"]); cell = f"{r['task']}_{r['policy']}"
                for x in r["rows"]:
                    z[cell][x["arm"]][key] = x
                integrity.append({"cell": cell, "seed": r["seed"], "reset": r["reset"]})
    assert set(z) == set(CELLS), set(z)
    for cell in CELLS:
        exp = EXPECTED if cell in IQL_CELLS else EXPECTED - {"F16_iqlQ"}
        assert set(z[cell]) == exp, (cell, set(z[cell]))
        for arm in exp:
            assert set(z[cell][arm]) == set(GRID), (cell, arm, len(z[cell][arm]))

    def field(cell, arm, key="ret"):
        arr = np.array([z[cell][arm][k][key] for k in GRID], dtype=float).reshape(12, 64)
        assert np.isfinite(arr).all()
        return arr

    def boot_p(d):
        boot = (mw @ d * rw).sum(1)
        return max(2.0 * min(float((boot <= 0).mean()), float((boot >= 0).mean())), 1.0 / a.n_boot)

    def row(cell, x, y, pval=None):
        d = field(cell, x) - field(cell, y)
        boot = (mw @ d * rw).sum(1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        r = {"cell": cell, "contrast": f"{x}-{y}", "A": x, "B": y,
             "mean_A": float(field(cell, x).mean()), "mean_B": float(field(cell, y).mean()),
             "delta": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
             "wins": int((d.mean(1) > 0).sum()), "n_models": 12}
        if pval is not None:
            r["p_boot"] = pval
        return r, d

    primary = []
    for cell in CELLS:
        for x, y in PRIMARY_BASE:
            primary.append((cell, x, y, boot_p(field(cell, x) - field(cell, y))))
        if cell in IQL_CELLS:
            primary.append((cell, "F16_iqlQ", "B", boot_p(field(cell, "F16_iqlQ") - field(cell, "B"))))
    order = sorted(range(len(primary)), key=lambda i: primary[i][3])
    m = len(primary); running = 0.0; reject = True; holm = {}
    for rank, idx in enumerate(order, 1):
        adj = min(1.0, primary[idx][3] * (m - rank + 1)); running = max(running, adj)
        holm[idx] = {"holm_rank": rank, "holm_p": running, "holm_alpha": 0.05 / (m - rank + 1),
                     "holm_sig": bool(running <= 0.05 and reject)}
        if not (running <= 0.05 and reject): reject = False
    ep = []
    for i, (cell, x, y, pval) in enumerate(primary):
        r, d = row(cell, x, y, pval); r.update(holm[i])
        r["safety_gt_minus100"] = bool(r["ci_lo"] > -100)
        r["worst_model_delta"] = float(d.mean(1).min())
        ep.append(r)
    contrasts = []
    for cell in CELLS:
        for x, y in DESC:
            if x == "F16_iqlQ" and cell not in IQL_CELLS: continue
            r, d = row(cell, x, y); contrasts.append(r)
    for fn, data in [("endpoints.csv", ep), ("contrasts.csv", contrasts), ("integrity.csv", integrity)]:
        with (a.out / fn).open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    for r in sorted(ep, key=lambda x: x["holm_rank"]):
        print(r["cell"], r["contrast"], f"{r['delta']:.1f} [{r['ci_lo']:.1f},{r['ci_hi']:.1f}]",
              f"wins={r['wins']}/12 p={r['p_boot']:.4g} holm={r['holm_p']:.4g} sig={r['holm_sig']}")
    print("--- key descriptive contrasts ---")
    for r in contrasts:
        if r["contrast"] in ("F16_minQ-F16_mean", "F16_lcb2-F16_mean", "F16_soft-F16_mean",
                             "F16_iqlQ-F16_mean", "A16_lcb2-F16_mean", "R16-F16_mean"):
            print(r["cell"], r["contrast"], f"{r['delta']:.1f} [{r['ci_lo']:.1f},{r['ci_hi']:.1f}]")


if __name__ == "__main__":
    main()
