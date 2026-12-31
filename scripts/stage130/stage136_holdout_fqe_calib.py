"""Check Stage 13.6 Phase 2 Holdout FQE calibration (24 new models)."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def last_row(path: Path):
    rows = list(csv.DictReader(path.open()))
    return rows[-1] if rows else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cql-tag", default="margin_a0.01")
    p.add_argument("--include-hopper", action="store_true")
    a = p.parse_args(); a.out.parent.mkdir(parents=True, exist_ok=True)
    cells = [("walker", "stage130_ens_holdout"), ("halfcheetah", "stage132_holdout_hc_ens")]
    if a.include_hopper:
        cells = [("hopper", "stage130_ens_holdout")] + cells
    rows = []
    for task, plain_dir in cells:
        for seed in range(96, 108):
            pp = a.root / "checkpoints" / plain_dir / f"fqe_{task}_s{seed}.csv"
            cp = a.root / "checkpoints/stage136_cql" / a.cql_tag / f"fqe_{task}_s{seed}.csv"
            pr = last_row(pp); cr = last_row(cp)
            if pr is None or cr is None:
                rows.append({"task": task, "seed": seed, "present": False,
                             "pass": False, "note": "missing csv"})
                continue
            qp = float(pr["val_q_mean"]); qc = float(cr["val_q_mean"])
            tdp = float(pr["val_td_rmse"]); tdc = float(cr["val_td_rmse"])
            gap = float(cr["ood_gap"])
            finite = all(abs(x) < 1e12 for x in (qp, qc, tdp, tdc, gap))
            ratio = qc / qp if qp else float("nan")
            ok = finite and qc <= 1.05 * qp and tdc <= 15.0 and gap > 0.0
            rows.append({
                "task": task, "seed": seed, "present": True,
                "plain_q_mean": qp, "cql_q_mean": qc, "q_ratio": ratio,
                "plain_td_rmse": tdp, "cql_td_rmse": tdc, "ood_gap": gap,
                "checks": f"finite={finite};q<=1.05plain={qc <= 1.05 * qp};"
                          f"td<=15={tdc <= 15.0};gap>0={gap > 0.0}",
                "pass": bool(ok),
            })
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader(); w.writerows(rows)
    npass = sum(bool(r["pass"]) for r in rows)
    print(f"calibration rows={len(rows)} pass={npass}/{len(rows)}")
    for r in rows:
        if r.get("present"):
            print(f"{r['task']:11s} s{r['seed']} q={r['plain_q_mean']:.1f}->{r['cql_q_mean']:.1f} "
                  f"ratio={r['q_ratio']:.3f} td={r['plain_td_rmse']:.2f}->{r['cql_td_rmse']:.2f} "
                  f"gap={r['ood_gap']:.1f} pass={r['pass']}")
        else:
            print(r)


if __name__ == "__main__":
    main()
