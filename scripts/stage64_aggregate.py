"""Aggregate the Stage6.4 task/data/evaluation matrix.

Outputs:
  runs/stage64/analysis/summary.csv
  runs/stage64/analysis/ood_degradation.csv
  runs/stage64/analysis/README.md
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

T_CRIT = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}


def mean_ci(values: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(arr.mean())
    if len(arr) == 1:
        return mean, mean, mean
    sd = float(arr.std(ddof=1))
    half = T_CRIT.get(len(arr), 1.96) * sd / math.sqrt(len(arr))
    return mean, mean - half, mean + half


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="runs/stage64/eval")
    p.add_argument("--out", default="runs/stage64/analysis")
    args = p.parse_args(argv)
    root = ROOT / args.root
    out = ROOT / args.out
    if (out / "summary.csv").exists():
        raise FileExistsError(f"refusing to overwrite {out / 'summary.csv'}")
    out.mkdir(parents=True, exist_ok=True)

    per_seed, grouped = [], {}
    for path in sorted(root.glob("*/*/s*/summary.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        per_seed.append(data)
        grouped.setdefault((data["task"], data["policy"]), []).append(data)
    if not per_seed:
        raise FileNotFoundError(f"no Stage6.4 summaries under {root}")

    rows = []
    for (task, policy), items in sorted(grouped.items()):
        means = [float(x["mean_return"]) for x in items]
        medians = [float(x["median_return"]) for x in items]
        tails = [int(x["lt_minus_500"]) for x in items]
        successes = [x["success_rate"] for x in items if x["success_rate"] is not None]
        mean, lo, hi = mean_ci(means)
        rows.append(
            {
                "task": task,
                "policy": policy,
                "n_seeds": len(items),
                "mean_of_seed_means": mean,
                "sd_across_seeds": float(np.std(means, ddof=1)) if len(means) > 1 else 0.0,
                "ci95_low": lo,
                "ci95_high": hi,
                "mean_median": float(np.mean(medians)),
                "mean_lt_minus_500": float(np.mean(tails)),
                "success_rate": float(np.mean(successes)) if successes else "",
            }
        )
    with (out / "summary.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # OOD degradation relative to the nominal task, per policy.
    nominal = {(r["policy"]): r for r in rows if r["task"] == "pendulum"}
    deg = []
    for row in rows:
        if row["task"] == "pendulum" or row["task"] == "mountaincar":
            continue
        base = nominal.get(row["policy"])
        if not base:
            continue
        deg.append(
            {
                "task": row["task"],
                "policy": row["policy"],
                "nominal": base["mean_of_seed_means"],
                "ood": row["mean_of_seed_means"],
                "delta_vs_nominal": row["mean_of_seed_means"] - base["mean_of_seed_means"],
            }
        )
    with (out / "ood_degradation.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(deg[0]) if deg else ["task"])
        writer.writeheader()
        writer.writerows(deg)

    lines = ["# Stage6.4 task/data/evaluation snapshot", ""]
    lines.append("| task | policy | mean | median | tail<-500 | success |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for row in rows:
        lines.append(
            f"| {row['task']} | {row['policy']} | {row['mean_of_seed_means']:.1f} | "
            f"{row['mean_median']:.1f} | {row['mean_lt_minus_500']:.1f} | {row['success_rate']} |"
        )
    lines += ["", "OOD degradation vs nominal (same policy, same reset seeds):", ""]
    lines.append("| task | policy | delta vs nominal |")
    lines.append("|---|---|---:|")
    for row in deg:
        lines.append(f"| {row['task']} | {row['policy']} | {row['delta_vs_nominal']:+.1f} |")
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[stage64] wrote {out.relative_to(ROOT)} ({len(rows)} task/policy rows)")


if __name__ == "__main__":
    main()
