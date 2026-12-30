"""Plot Stage 13.5 full-horizon survival and posture-divergence curves."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HOLD_ARMS = ["B", "R16", "F16_mean", "F16_lcb2", "A16_lcb2"]
A3_ARMS = ["B", "F16", "G4_true4", "L16", "F16s5", "Burst"]
COLORS = {
    "B": "black", "R16": "#1f77b4", "F16_mean": "#d62728", "F16_lcb2": "#ff7f0e",
    "A16_lcb2": "#2ca02c", "F16": "#d62728", "G4_true4": "#9467bd",
    "L16": "#2ca02c", "F16s5": "#8c564b", "Burst": "#e377c2",
}


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def curves(rows, cell, arm, key):
    rr = [r for r in rows if r["cell"] == cell and r["arm"] == arm]
    return np.array([int(r["k"]) for r in rr]), np.array([float(r[key]) for r in rr])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    hold = read_csv(a.summary / "full_horizon_holdout_curves.csv")
    a3 = read_csv(a.summary / "full_horizon_a3_curves.csv")
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 7.4), sharex=False)
    cells = [("hopper", "Hopper"), ("walker", "Walker")]
    for col, (cell, label) in enumerate(cells):
        # Row 0: Holdout survival and p90 |angle|
        ax = axes[0, 2 * col]
        for arm in HOLD_ARMS:
            x, y = curves(hold, cell, arm, "survival")
            ax.plot(x, y, label=arm, color=COLORS[arm], lw=1.6)
        ax.axvline(25, color="0.6", ls="--", lw=1)
        ax.set_title(f"Holdout {label}: survival")
        ax.set_ylabel("episode survival")
        ax.set_ylim(-0.02, 1.03)
        ax.legend(fontsize=7, loc="lower left")
        ax = axes[0, 2 * col + 1]
        for arm in HOLD_ARMS:
            x, y = curves(hold, cell, arm, "p90_abs_angle")
            ax.plot(x, y, label=arm, color=COLORS[arm], lw=1.5)
        ax.axvline(25, color="0.6", ls="--", lw=1)
        ax.set_title(f"Holdout {label}: posture")
        ax.set_ylabel("p90 |angle| (rad)")
        # Row 1: A3 no-termination health survival and p90 |angle|
        ax = axes[1, 2 * col]
        for arm in A3_ARMS:
            x, y = curves(a3, cell, arm, "health_survival")
            ax.plot(x, y, label=arm, color=COLORS[arm], lw=1.5)
        ax.axvline(25, color="0.6", ls="--", lw=1)
        ax.set_title(f"A3 no-terminate {label}: health survival")
        ax.set_xlabel("steps after intervention start")
        ax.set_ylabel("health survival")
        ax.set_ylim(-0.02, 1.03)
        ax.legend(fontsize=7, loc="lower left")
        ax = axes[1, 2 * col + 1]
        for arm in A3_ARMS:
            x, y = curves(a3, cell, arm, "p90_abs_angle")
            ax.plot(x, y, label=arm, color=COLORS[arm], lw=1.4)
        ax.axvline(25, color="0.6", ls="--", lw=1)
        ax.set_title(f"A3 no-terminate {label}: posture")
        ax.set_xlabel("steps after intervention start")
        ax.set_ylabel("p90 |angle| (rad)")
    fig.suptitle("Stage 13.5 full-horizon trace (dashed line: old k=25 cutoff)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=220)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
