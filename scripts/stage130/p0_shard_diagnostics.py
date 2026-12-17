"""P0-1: survival and early-termination diagnostics on frozen R07 deployment shards.

Reads R07 raw test shards (B/L/F/P4), compares F vs L for each model and start,
and decomposes F-L return into a length component and a per-step reward component.
Zero simulator calls.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_pairs(raw_dir: Path):
    rows = []
    seen = set()
    for path in sorted(raw_dir.glob("test_*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                z = json.loads(line)
                task, seed, reset = z["task"], int(z["seed"]), int(z["reset"])
                key = (task, seed, reset)
                assert key not in seen, key
                seen.add(key)
                L, F = z["arms"]["L"], z["arms"]["F"]
                assert L["arm"] == "L" and F["arm"] == "F"
                lf, ll = float(F["return"]), float(L["return"])
                nf, nl = int(F["length"]), int(L["length"])
                assert nf > 0 and nl > 0
                rf, rl = lf / nf, ll / nl
                # Exact decomposition of return difference:
                # (retF-retL) = (lenF-lenL)*avg_rate + avg_len*(rateF-rateL)
                length_comp = (nf - nl) * ((rf + rl) / 2.0)
                rate_comp = ((nf + nl) / 2.0) * (rf - rl)
                assert abs(length_comp + rate_comp - (lf - ll)) < 1e-7
                rows.append({
                    "task": task, "seed": seed, "reset": reset,
                    "F_return": lf, "L_return": ll, "F_minus_L": lf - ll,
                    "F_length": nf, "L_length": nl, "delta_length": nf - nl,
                    "F_rate": rf, "L_rate": rl, "delta_rate": rf - rl,
                    "F_terminated": int(F["terminated"]), "L_terminated": int(L["terminated"]),
                    "F_truncated": int(F["truncated"]), "L_truncated": int(L["truncated"]),
                    "length_component": length_comp, "rate_component": rate_comp,
                })
    assert len(seen) == 6144, len(seen)
    return rows


def model_table(rows):
    out = []
    for task in ("hopper", "walker"):
        for seed in range(60, 84):
            rr = [r for r in rows if r["task"] == task and r["seed"] == seed]
            assert len(rr) == 128, (task, seed, len(rr))
            m = {
                "task": task, "seed": seed, "n_starts": len(rr),
                "F_return": float(np.mean([r["F_return"] for r in rr])),
                "L_return": float(np.mean([r["L_return"] for r in rr])),
                "F_minus_L": float(np.mean([r["F_minus_L"] for r in rr])),
                "F_length": float(np.mean([r["F_length"] for r in rr])),
                "L_length": float(np.mean([r["L_length"] for r in rr])),
                "delta_length": float(np.mean([r["delta_length"] for r in rr])),
                "F_term_rate": float(np.mean([r["F_terminated"] for r in rr])),
                "L_term_rate": float(np.mean([r["L_terminated"] for r in rr])),
                "delta_term": float(np.mean([r["F_terminated"] - r["L_terminated"] for r in rr])),
                "F_trunc_rate": float(np.mean([r["F_truncated"] for r in rr])),
                "L_trunc_rate": float(np.mean([r["L_truncated"] for r in rr])),
                "F_rate": float(np.mean([r["F_rate"] for r in rr])),
                "L_rate": float(np.mean([r["L_rate"] for r in rr])),
                "delta_rate": float(np.mean([r["delta_rate"] for r in rr])),
                "length_component": float(np.mean([r["length_component"] for r in rr])),
                "rate_component": float(np.mean([r["rate_component"] for r in rr])),
            }
            m["F_wins"] = int(m["F_minus_L"] > 0)
            out.append(m)
    return out


def bootstrap_mean(values, n=20000, seed=119120):
    a = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    means = a[idx].mean(1)
    return float(a.mean()), float(np.quantile(means, .025)), float(np.quantile(means, .975))


def summary_task(rows, models):
    out = {}
    mm = [m for m in models if m["task"] == rows[0]["task"]]
    # models passed here are already task-specific in caller; keep generic below
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args(argv)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = load_pairs(Path(args.raw_dir))
    models = model_table(rows)
    with (out / "p0_model_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(models[0])); w.writeheader(); w.writerows(models)
    with (out / "p0_pairs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    summary = {}
    for task in ("hopper", "walker"):
        mm = [m for m in models if m["task"] == task]
        rr = [r for r in rows if r["task"] == task]
        # Resample models; each model contributes its mean over 128 starts.
        def clust(vals):
            return bootstrap_mean(vals)
        all_stats = {}
        for k in ("F_minus_L", "length_component", "rate_component", "delta_length", "delta_term", "delta_rate"):
            all_stats[k] = dict(zip(("mean", "lo", "hi"), clust([m[k] for m in mm])))
        model_sorted = sorted(mm, key=lambda m: m["F_minus_L"])
        top = model_sorted[-6:]
        bottom = model_sorted[:6]
        def agg(ms, key):
            return float(np.mean([m[key] for m in ms]))
        summary[task] = {
            "n_models": len(mm), "n_pairs": len(rr),
            "F_wins_models": int(sum(m["F_wins"] for m in mm)),
            "F_minus_L": float(np.mean([m["F_minus_L"] for m in mm])),
            "length_component": all_stats["length_component"],
            "rate_component": all_stats["rate_component"],
            "delta_return_bootstrap": all_stats["F_minus_L"],
            "delta_length": all_stats["delta_length"],
            "delta_term": all_stats["delta_term"],
            "delta_rate": all_stats["delta_rate"],
            "F_length_mean": agg(mm, "F_length"), "L_length_mean": agg(mm, "L_length"),
            "F_term_rate_mean": agg(mm, "F_term_rate"), "L_term_rate_mean": agg(mm, "L_term_rate"),
            "F_trunc_rate_mean": agg(mm, "F_trunc_rate"), "L_trunc_rate_mean": agg(mm, "L_trunc_rate"),
            "F_rate_mean": agg(mm, "F_rate"), "L_rate_mean": agg(mm, "L_rate"),
            "top6_seeds": [m["seed"] for m in top],
            "top6": {k: agg(top, k) for k in ("F_minus_L", "F_return", "L_return", "F_length", "L_length",
                                               "F_term_rate", "L_term_rate", "F_rate", "L_rate",
                                               "length_component", "rate_component")},
            "bottom6_seeds": [m["seed"] for m in bottom],
            "bottom6": {k: agg(bottom, k) for k in ("F_minus_L", "F_return", "L_return", "F_length", "L_length",
                                                     "F_term_rate", "L_term_rate", "F_rate", "L_rate",
                                                     "length_component", "rate_component")},
            "correlations_across_models": {
                "return_vs_delta_length": float(np.corrcoef([m["F_minus_L"] for m in mm], [m["delta_length"] for m in mm])[0, 1]),
                "return_vs_delta_term": float(np.corrcoef([m["F_minus_L"] for m in mm], [m["delta_term"] for m in mm])[0, 1]),
                "return_vs_delta_rate": float(np.corrcoef([m["F_minus_L"] for m in mm], [m["delta_rate"] for m in mm])[0, 1]),
                "length_component_share": float(np.mean([m["length_component"] for m in mm]) / np.mean([m["F_minus_L"] for m in mm])) if abs(np.mean([m["F_minus_L"] for m in mm])) > 1e-9 else None,
            },
        }
    (out / "p0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
