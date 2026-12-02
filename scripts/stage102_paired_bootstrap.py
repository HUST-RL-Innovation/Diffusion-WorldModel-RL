"""Paired bootstrap for Protocol v2 nested K=4 vs K=32 cells."""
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


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="runs/stage102/paired_bootstrap.csv")
    args = p.parse_args(argv)
    rows = []
    for path in glob.glob(str(ROOT / "runs/stage102/protocol_v2_primary/**/episodes.csv"), recursive=True):
        with open(path, newline="", encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    groups = defaultdict(list)
    for r in rows:
        groups[(r["source"], r["trust"], r["gravity"])].append(r)
    out = []
    for key, grp in sorted(groups.items()):
        a = {(int(r["seed"]), int(r["reset_seed"])): float(r["return"]) for r in grp if int(float(r["candidates"])) == 4}
        b = {(int(r["seed"]), int(r["reset_seed"])): float(r["return"]) for r in grp if int(float(r["candidates"])) == 32}
        keys = sorted(set(a) & set(b))
        d = np.asarray([b[k] - a[k] for k in keys])
        rng = np.random.default_rng(123)
        boots = np.asarray([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
        out.append({"source": key[0], "trust": key[1], "gravity": key[2], "n_pairs": len(d),
                    "mean_diff": round(float(d.mean()), 3),
                    "ci_low": round(float(np.quantile(boots, 0.025)), 3),
                    "ci_high": round(float(np.quantile(boots, 0.975)), 3)})
    path = ROOT / args.out; path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    for r in out: print(r)
    print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
