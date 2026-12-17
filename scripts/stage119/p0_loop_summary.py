"""Summarize P0 closed-loop shards."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args(argv)
    run = Path(args.run_dir)
    out = Path(args.out_dir) if args.out_dir else run / "summary"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(out.glob("loop_e*_k*.csv")):
        with path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append({"evaluator": int(r["evaluator"]), "K": int(r["K"]),
                             "reset": int(r["reset"]), "return": float(r["return"]),
                             "length": int(r["length"]),
                             "terminated": r["terminated"].strip().lower() == "true",
                             "truncated": r["truncated"].strip().lower() == "true",
                             "calls": int(r["calls"])})
    assert rows, "no loop shards"
    by_eval = []
    for e in range(5):
        for k in (4, 8, 16, 32):
            rs = [r for r in rows if r["evaluator"] == e and r["K"] == k]
            assert len(rs) == 16, (e, k, len(rs))
            by_eval.append({
                "evaluator": e, "K": k, "episodes": len(rs),
                "mean_return": float(np.mean([r["return"] for r in rs])),
                "mean_length": float(np.mean([r["length"] for r in rs])),
                "termination_rate": float(np.mean([r["terminated"] for r in rs])),
                "truncation_rate": float(np.mean([r["truncated"] for r in rs])),
                "mean_calls": float(np.mean([r["calls"] for r in rs])),
            })
    summary = []
    for k in (4, 8, 16, 32):
        rs = [r for r in rows if r["K"] == k]
        ev = [z for z in by_eval if z["K"] == k]
        summary.append({
            "K": k, "evaluators": 5, "episodes": len(rs),
            "mean_return": float(np.mean([r["return"] for r in rs])),
            "eval_return_min": float(min(z["mean_return"] for z in ev)),
            "eval_return_max": float(max(z["mean_return"] for z in ev)),
            "mean_length": float(np.mean([r["length"] for r in rs])),
            "termination_rate": float(np.mean([r["terminated"] for r in rs])),
            "truncation_rate": float(np.mean([r["truncated"] for r in rs])),
            "mean_calls": float(np.mean([r["calls"] for r in rs])),
        })
    # Paired per-reset average over evaluators, K compared with K=4.
    delta = []
    for k in (8, 16, 32):
        per_reset = []
        for reset in range(604000, 604016):
            a = [r["return"] for r in rows if r["K"] == k and r["reset"] == reset]
            b = [r["return"] for r in rows if r["K"] == 4 and r["reset"] == reset]
            per_reset.append(np.mean(a) - np.mean(b))
        arr = np.asarray(per_reset)
        rng = np.random.default_rng(119120)
        boot = arr[rng.integers(0, len(arr), (20000, len(arr)))].mean(1)
        delta.append({"K": k, "mean_delta_vs_K4": float(arr.mean()),
                      "lo": float(np.quantile(boot, 0.025)),
                      "hi": float(np.quantile(boot, 0.975))})
    for name, data in (("p0_loop_by_evaluator.csv", by_eval),
                       ("p0_loop_summary.csv", summary),
                       ("p0_loop_delta_k4.csv", delta)):
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    print(summary)


if __name__ == "__main__":
    main()
