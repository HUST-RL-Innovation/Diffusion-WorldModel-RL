"""Summarize paired Walker2d episode returns with shared reset blocks."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def load_episodes(paths):
    episodes = {}
    for path in paths:
        with path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                key = (int(row["seed"]), int(row["reset_seed"]), row["mode"])
                if key in episodes:
                    raise ValueError(f"Duplicate episode {key} in {path}")
                if int(row["capped_by_runner"]):
                    raise ValueError(f"Capped episode {key} belongs to a smoke run")
                reward = float(row["return"])
                if not np.isfinite(reward):
                    raise ValueError(f"Nonfinite return in episode {key}")
                episodes[key] = reward, int(row["length"])
    if not episodes:
        raise ValueError("No episodes found")
    return episodes


def summarize(episodes, draws=20000):
    modes = sorted({mode for _, _, mode in episodes})
    seeds = sorted({seed for seed, _, _ in episodes})
    resets = sorted({reset for _, reset, _ in episodes})
    if len(resets) < 2 or "direct_iql" not in modes or "original_plan" not in modes:
        raise ValueError("Paired evaluation needs at least two resets, direct IQL, and the original planner")
    expected = {(seed, reset, mode) for seed in seeds for reset in resets for mode in modes}
    missing = expected - episodes.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} episodes, including {sorted(missing)[:4]}")

    rng = np.random.default_rng(20261212)
    shared = rng.integers(len(resets), size=(draws, len(resets)))
    by_mode = {
        mode: np.array([[episodes[seed, reset, mode] for reset in resets] for seed in seeds])
        for mode in modes
    }
    direct = by_mode["direct_iql"][:, :, 0]
    original = by_mode["original_plan"][:, :, 0]
    for mode, values in by_mode.items():
        returns, lengths = values[:, :, 0], values[:, :, 1]
        row = {
            "mode": mode,
            "episodes": returns.size,
            "model_seeds": len(seeds),
            "reset_blocks": len(resets),
            "return_mean": returns.mean(),
            "length_mean": lengths.mean(),
        }
        for label, reference in (("direct_iql", direct), ("original_plan", original)):
            delta = returns - reference
            samples = delta.mean(axis=0)[shared].mean(axis=1)
            lower, upper = np.percentile(samples, [2.5, 97.5])
            row[f"delta_vs_{label}"] = delta.mean()
            row[f"lower_vs_{label}"] = lower
            row[f"upper_vs_{label}"] = upper
        for index, seed in enumerate(seeds):
            row[f"return_seed_{seed}"] = returns[index].mean()
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", metavar="CSV", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(summarize(load_episodes(args.paths)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            f"{row['mode']:<20} return {row['return_mean']:7.2f}; "
            f"vs direct IQL {row['delta_vs_direct_iql']:+.2f} "
            f"[{row['lower_vs_direct_iql']:+.2f}, {row['upper_vs_direct_iql']:+.2f}]; "
            f"vs original {row['delta_vs_original_plan']:+.2f} "
            f"[{row['lower_vs_original_plan']:+.2f}, {row['upper_vs_original_plan']:+.2f}]"
        )


if __name__ == "__main__":
    main()
