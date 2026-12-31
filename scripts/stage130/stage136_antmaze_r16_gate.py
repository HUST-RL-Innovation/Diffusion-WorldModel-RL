"""Quick Phase 3B DDPM sanity gate from B/R16-only probe raw files."""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def wilson(k, n, z=1.959963984540054):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return c - h, c + h


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--raw-dir", default="runs/stage136_antmaze/probes_3b_r16/raw")
    p.add_argument("--seed-start", type=int, default=135)
    p.add_argument("--n-seeds", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    raw = a.root / a.raw_dir
    vals = defaultdict(lambda: defaultdict(list))
    for path in sorted(raw.glob("antmaze_short_early_*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                if int(r["seed"]) < a.seed_start or int(r["seed"]) >= a.seed_start + a.n_seeds:
                    continue
                for x in r["rows"]:
                    if x["arm"] in ("B", "R16"):
                        vals[r["task"]][x["arm"]].append(int(x["success"]))
    res = {}
    for task in ("umaze", "medium_diverse"):
        for arm in ("B", "R16"):
            k = int(np.sum(vals[task][arm])); n = len(vals[task][arm])
            lo, hi = wilson(k, n)
            res[f"{task}/{arm}"] = {"success": k / n if n else None, "n": n,
                                     "ci_lo": lo, "ci_hi": hi}
    b = res.get("umaze/B", {}).get("success")
    r = res.get("umaze/R16", {}).get("success")
    res["gate_pass"] = bool(b is not None and r is not None and b >= 0.75 and r >= 0.10)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["gate_pass"] else 1)


if __name__ == "__main__":
    main()
