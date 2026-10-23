"""Aggregate Stage6.7 CQL baseline and policy data-quantity results."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

POLICIES = ("diffusion_rl_ddpm", "wm_diffusion_rl")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="runs/stage67/analysis")
    args = p.parse_args(argv)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    # CQL-inspired baseline
    cql = []
    for path in sorted((ROOT / "runs/stage67/eval_cql/pendulum").glob("*/s*/summary.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        cql.append(d)
    if cql:
        means = [float(x["mean_return"]) for x in cql]
        with (out / "cql.csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["policy", "n_seeds", "mean", "sd"])
            writer.writeheader()
            writer.writerow({"policy": "cql_inspired", "n_seeds": len(means),
                             "mean": float(np.mean(means)), "sd": float(np.std(means, ddof=1))})
    # data quality
    rows = []
    for quality in ("quality_100", "quality_050", "quality_025"):
        if quality == "quality_100":
            path = ROOT / "runs/stage63/a/anchor_only/s43/evaluation_summary.json"
            # fall back to the Stage6.3 aggregate for the three-seed mean
            agg = ROOT / "runs/stage63/analysis/a_aggregate.csv"
            if agg.exists():
                for r in csv.DictReader(agg.open(newline="", encoding="utf-8")):
                    if r["variant"] == "anchor_only" and r["policy"] in POLICIES:
                        rows.append({"quality": quality, "policy": r["policy"],
                                     "n_seeds": r["n_seeds"], "mean": float(r["mean_of_seed_means"]),
                                     "sd": float(r["sd_across_seeds"])})
            continue
        for policy in POLICIES:
            vals = []
            for path in sorted((ROOT / f"runs/stage67/data_quality/{quality}").glob("s*/evaluation_summary.json")):
                d = json.loads(path.read_text(encoding="utf-8"))
                vals.append(float(d["summary"][policy]["mean"]))
            if vals:
                rows.append({"quality": quality, "policy": policy, "n_seeds": len(vals),
                             "mean": float(np.mean(vals)),
                             "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0})
    if rows:
        with (out / "policy_data_quality.csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    lines = ["# Stage6.7 extras", ""]
    if cql:
        lines += ["CQL-inspired offline SAC: mean return %.1f (3 seeds)." % np.mean([x["mean_return"] for x in cql]), ""]
    lines += ["| quality | policy | mean |", "|---|---|---:|"]
    for r in rows:
        lines.append(f"| {r['quality']} | {r['policy']} | {r['mean']:.1f} |")
    (out / "extras.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
