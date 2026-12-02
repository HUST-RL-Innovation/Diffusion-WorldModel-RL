"""Bootstrap statistics for the Walker2d corrected audit and IQL/TD3BC baselines."""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def boot_ci(vals, n=10000, seed=123):
    vals = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    bs = np.asarray([vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(n)])
    return float(vals.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="runs/stage108/walker_stats.csv")
    args = p.parse_args(argv)
    rows = []
    for path in sorted(glob.glob(str(ROOT / "runs/stage105/walker_audit_s*.csv"))):
        seed = int(Path(path).stem.split("_s")[-1])
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["seed"] = seed; rows.append(r)
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    out = []
    for group, grp in sorted(groups.items()):
        for field in ("pred4_vs_baseline", "pred32_vs_baseline", "trueq_vs_baseline",
                      "oracle_vs_baseline", "pred4_vs_iql", "pred32_vs_iql",
                      "trueq_vs_iql", "oracle_vs_iql"):
            mean, lo, hi = boot_ci([float(r[field]) for r in grp])
            out.append({"group": group, "metric": field, "n": len(grp),
                        "mean": round(mean, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
        diff = [float(r["pred32_vs_baseline"]) - float(r["pred4_vs_baseline"]) for r in grp]
        mean, lo, hi = boot_ci(diff)
        out.append({"group": group, "metric": "K32_minus_K4_vs_td3bc", "n": len(grp),
                    "mean": round(mean, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
    path = ROOT / args.out; path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    for r in out: print(r)
    print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
