"""Summarize paired Stage 11.3 branch outcomes using shared reset blocks."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def collect(paths):
    states = defaultdict(dict)
    for path in paths:
        with path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                key = (row.get("split") or "stage112", row["continuation"], row["group"],
                       int(row["seed"]), int(row["reset_seed"]), int(row["step"]))
                method = row["method"]
                if method in states[key]:
                    raise ValueError(f"Duplicate method {method} at {key}")
                gain = float(row["gain_80"])
                if not np.isfinite(gain):
                    raise ValueError(f"Nonfinite gain for {method} at {key}")
                selected = row.get("selected_index", "")
                intervention = float(int(selected) >= 0) if selected else 1.0
                states[key][method] = (gain, intervention)
    if not states:
        raise ValueError("No state rows loaded")
    return states


def summarize(states, draws, original_method, nearest_method):
    buckets = defaultdict(list)
    for (split, continuation, group, seed, reset, _), methods in sorted(states.items()):
        buckets[split, continuation, group].append((seed, reset, methods))
        buckets[split, continuation, "all_visited"].append((seed, reset, methods))
    for (split, continuation, group), rows in sorted(buckets.items()):
        seeds = sorted({seed for seed, _, _ in rows})
        resets = sorted({reset for _, reset, _ in rows})
        seed_index = {value: index for index, value in enumerate(seeds)}
        reset_index = {value: index for index, value in enumerate(resets)}
        methods = sorted(rows[0][2])
        if original_method not in methods or nearest_method not in methods:
            raise ValueError(f"Missing reference methods in {methods}")
        if any(sorted(values) != methods for _, _, values in rows):
            raise ValueError(f"Unmatched methods for {split}/{continuation}/{group}")

        counts = np.zeros((len(seeds), len(resets)))
        sums = np.zeros((*counts.shape, len(methods), 2))
        for seed, reset, values in rows:
            i, j = seed_index[seed], reset_index[reset]
            counts[i, j] += 1
            sums[i, j] += [values[method] for method in methods]
        seed_means = sums.sum(axis=1) / counts.sum(axis=1)[:, None, None]
        means = seed_means.mean(axis=0)
        ref_original = methods.index(original_method)
        ref_nearest = methods.index(nearest_method)

        samples = None
        if len(resets) >= 2:
            rng = np.random.default_rng(113)
            weights = rng.multinomial(len(resets), np.full(len(resets), 1 / len(resets)), size=draws)
            denominators = weights @ counts.T
            valid = (denominators > 0).all(axis=1)
            if valid.any():
                totals = np.einsum("br,srmd->bsmd", weights[valid], sums)
                samples = (totals / denominators[valid, :, None, None]).mean(axis=1)

        def bounds(values):
            return tuple(np.quantile(values, [0.025, 0.975])) if values is not None else ("", "")

        for i, method in enumerate(methods):
            gain, intervention = means[i]
            lo, hi = bounds(None if samples is None else samples[:, i, 0])
            orig_lo, orig_hi = bounds(None if samples is None else samples[:, i, 0] - samples[:, ref_original, 0])
            near_lo, near_hi = bounds(None if samples is None else samples[:, i, 0] - samples[:, ref_nearest, 0])
            yield {
                "split": split, "continuation": continuation, "group": group, "method": method,
                "states": len(rows), "model_seeds": len(seeds), "reset_blocks": len(resets),
                "mean_gain_80": gain, "gain_ci_low": lo, "gain_ci_high": hi,
                "delta_vs_original": gain - means[ref_original, 0], "delta_vs_original_ci_low": orig_lo,
                "delta_vs_original_ci_high": orig_hi,
                "delta_vs_nearest": gain - means[ref_nearest, 0], "delta_vs_nearest_ci_low": near_lo,
                "delta_vs_nearest_ci_high": near_hi,
                "intervention_rate": intervention,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_paths", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--original-method", default="original")
    parser.add_argument("--nearest-method", default="nearest_own_actor")
    parser.add_argument("--draws", type=int, default=20000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    rows = list(summarize(collect(args.csv_paths), args.draws, args.original_method, args.nearest_method))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["group"] == "all_visited":
            print(f"{row['split']} {row['continuation']} {row['method']:<27} "
                  f"gain {row['mean_gain_80']:+7.2f}; "
                  f"vs original {row['delta_vs_original']:+7.2f}; "
                  f"vs nearest {row['delta_vs_nearest']:+7.2f}; "
                  f"intervene {row['intervention_rate']:.1%}")


if __name__ == "__main__":
    main()
