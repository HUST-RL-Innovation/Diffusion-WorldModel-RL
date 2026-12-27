"""Summarize RATS evaluations: returns, bootstrap vs B, Z-score distribution."""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

TASKS = ("walker", "hopper", "halfcheetah")


def read(raw: Path):
    recs = defaultdict(list)
    for p in sorted(list(raw.glob("rats_*.jsonl.gz")) + list(raw.glob("baseline_*.jsonl.gz"))):
        with gzip.open(p, "rt") as f:
            for line in f:
                z = json.loads(line)
                recs[(z["task"], int(z["seed"]), z["variant"])].append(z)
    return recs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    args = p.parse_args()
    recs = read(args.raw_dir); args.out_dir.mkdir(parents=True, exist_ok=True)
    variants = sorted({v for (_, _, v) in recs})
    summary = {"variants": variants, "tasks": {}}
    for task in TASKS:
        summary["tasks"][task] = {}
        base = {}
        for seed in sorted({s for (t, s, v) in recs if t == task and v == "B"}):
            rr = [z for (t, s, v), zs in recs.items() if t == task and s == seed and v == "B" for z in zs]
            if rr:
                base[seed] = {int(z["reset"]): float(z["return"]) for z in rr}
        # per-variant model means and paired bootstrap over models x resets
        for v in variants:
            models = []
            all_z = []
            for seed in sorted(base):
                rr = [z for (t, s, vv), zs in recs.items() if t == task and s == seed and vv == v for z in zs]
                if not rr:
                    continue
                d = {int(z["reset"]): float(z["return"]) for z in rr}
                keys = sorted(set(d) & set(base[seed]))
                if not keys:
                    continue
                models.append({"seed": seed, "return": float(np.mean([d[k] for k in keys])),
                               "B": float(np.mean([base[seed][k] for k in keys])),
                               "delta": float(np.mean([d[k] - base[seed][k] for k in keys]))})
                for z in rr:
                    if z.get("z_vals"):
                        all_z.extend(z["z_vals"])
            if not models:
                continue
            deltas = np.array([m["delta"] for m in models])
            all_rr = [z for (t, s, vv), zs in recs.items() if t == task and vv == v for z in zs]
            # paired bootstrap over models and resets
            seeds = [m["seed"] for m in models]
            arr = np.array([[float(z["return"]) - base[seeds[i]][int(z["reset"])]
                             for z in recs[(task, seeds[i], v)]] for i in range(len(seeds))])
            rng = np.random.default_rng(119120)
            boot = []
            for _ in range(20000):
                mi = rng.integers(0, arr.shape[0], arr.shape[0])
                ri = rng.integers(0, arr.shape[1], arr.shape[1])
                boot.append(float(np.mean(arr[mi][:, ri])))
            zarr = np.array(all_z) if all_z else np.array([])
            summary["tasks"][task][v] = {
                "n_models": len(models),
                "mean_return": float(np.mean([m["return"] for m in models])),
                "B_return": float(np.mean([m["B"] for m in models])),
                "delta_vs_B": float(deltas.mean()),
                "delta_ci": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                "wins_vs_B": int(np.sum(deltas > 0)),
                "override_rate": float(np.mean([z["override_rate"] for z in all_rr])) if all_rr else None,
                "cooldown_skipped": float(np.mean([z["cooldown_skipped"] for z in all_rr])) if all_rr else None,
                "calls": float(np.mean([z["calls"] for z in all_rr])) if all_rr else None,
                "z_mean": float(zarr.mean()) if len(zarr) else None,
                "z_p90": float(np.quantile(zarr, .90)) if len(zarr) else None,
                "z_frac_gt1": float(np.mean(zarr > 1.0)) if len(zarr) else None,
                "z_frac_gt1p5": float(np.mean(zarr > 1.5)) if len(zarr) else None,
                "z_frac_gt2": float(np.mean(zarr > 2.0)) if len(zarr) else None,
                "models": models,
            }
    (args.out_dir / "rats_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for task in TASKS:
        print(f"=== {task} ===")
        for v, s in summary["tasks"][task].items():
            print(f"{v:12s} ret={s['mean_return']:.1f} B={s['B_return']:.1f} d={s['delta_vs_B']:.1f} "
                  f"CI=[{s['delta_ci'][0]:.1f},{s['delta_ci'][1]:.1f}] wins={s['wins_vs_B']}/{s['n_models']} "
                  f"zmean={s['z_mean']} z>1={s['z_frac_gt1']} z>1.5={s['z_frac_gt1p5']}")


if __name__ == "__main__":
    main()
