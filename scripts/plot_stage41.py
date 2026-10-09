"""Plot Stage4.1 learning curves; reads evaluate_stage41.py output."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", default="runs/stage41/evaluation/aggregate_curves.csv")
    p.add_argument("--output", default="runs/stage41/evaluation/learning_curves.png")
    args = p.parse_args()
    with Path(args.csv).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("No curves to plot")
    plt.figure(figsize=(9, 5))
    for variant in sorted(set(row["variant"] for row in rows)):
        rr = sorted((r for r in rows if r["variant"] == variant), key=lambda r: int(r["step"]))
        x = np.asarray([int(r["step"]) for r in rr])
        y = np.asarray([float(r["mean_return"]) for r in rr])
        plt.plot(x, y, marker="o", linewidth=1.6, label=variant)
        if all(r["ci95_halfwidth_online_seeds"] for r in rr):
            ci = np.asarray([float(r["ci95_halfwidth_online_seeds"]) for r in rr])
            plt.fill_between(x, y - ci, y + ci, alpha=.10)
    plt.xlabel("New online training environment steps")
    plt.ylabel("Mean episode return (higher is better)")
    plt.title("Stage4.1 Offline-to-Online SAC Ablations")
    plt.grid(True, alpha=.2)
    plt.legend(fontsize=8)
    plt.tight_layout()
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=180)
    plt.close()
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
