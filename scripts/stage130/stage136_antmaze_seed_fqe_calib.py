"""Check Phase 3B AntMaze 15k plain / CQL alpha=0.005 FQE calibration gate."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def last(path: Path):
    rows = list(csv.DictReader(path.open()))
    return rows[-1] if rows else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed-start", type=int, default=135)
    p.add_argument("--n-seeds", type=int, default=8)
    p.add_argument("--cql-tag", default="margin_a0.005")
    a = p.parse_args(); a.out.parent.mkdir(parents=True, exist_ok=True)
    bands = {"umaze": (-75.0, -35.0), "medium_diverse": (-100.0, -50.0)}
    rows = []
    for task in ("umaze", "medium_diverse"):
        for seed in range(a.seed_start, a.seed_start + a.n_seeds):
            pp = a.root / "checkpoints/stage136_antmaze/plain" / f"fqe_antmaze_{task}_s{seed}.csv"
            cp = a.root / "checkpoints/stage136_antmaze" / a.cql_tag / f"fqe_antmaze_{task}_s{seed}.csv"
            pr, cr = last(pp), last(cp)
            pt = a.root / "checkpoints/stage136_antmaze/plain" / f"fqe_antmaze_{task}_s{seed}.pt"
            ct = a.root / "checkpoints/stage136_antmaze" / a.cql_tag / f"fqe_antmaze_{task}_s{seed}.pt"
            if pr is None or cr is None or not pt.exists() or not ct.exists():
                rows.append({"task": task, "seed": seed, "present": False, "pass": False})
                continue
            qp, qc = float(pr["val_q_mean"]), float(cr["val_q_mean"])
            tdp, tdc = float(pr["val_td_rmse"]), float(cr["val_td_rmse"])
            gap = float(cr["ood_gap"]); ratio = qc / qp if qp else float("nan")
            finite = all(abs(x) < 1e12 for x in (qp, qc, tdp, tdc, gap))
            plain_ok = finite and (bands[task][0] <= qp <= bands[task][1]) and tdp < 5.0
            cql_ok = finite and tdc < 5.0 and 0.75 <= ratio <= 1.05 and gap > 0.0
            rows.append({"task": task, "seed": seed, "present": True,
                         "plain_q": qp, "cql_q": qc, "q_ratio": ratio,
                         "plain_td": tdp, "cql_td": tdc, "ood_gap": gap,
                         "plain_ok": plain_ok, "cql_ok": cql_ok,
                         "pass": bool(plain_ok and cql_ok)})
    fields = sorted({k for r in rows for k in r})
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    npass = sum(bool(r["pass"]) for r in rows)
    print(f"3B FQE calibration pass={npass}/{len(rows)}")
    for r in rows:
        if r.get("present"):
            print(f"{r['task']:14s} s{r['seed']} q {r['plain_q']:.1f}->{r['cql_q']:.1f} "
                  f"ratio {r['q_ratio']:.3f} td {r['plain_td']:.2f}->{r['cql_td']:.2f} "
                  f"gap {r['ood_gap']:.1f} plain={r['plain_ok']} cql={r['cql_ok']} pass={r['pass']}")
        else:
            print(r)
    raise SystemExit(0 if npass == len(rows) else 1)


if __name__ == "__main__":
    main()
