"""Render the prespecified complete-episode effects and their model heterogeneity."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    args = p.parse_args()
    with (args.results / "contrasts.csv").open(encoding="utf-8", newline="") as f:
        values = {(r["task"], r["contrast"]): r for r in csv.DictReader(f)}
    rows = (("local_minus_iql", "vs. direct IQL"),
            ("local_minus_local_random", "vs. uniform among nearest 4"),
            ("local_minus_prefix_fqe", "vs. FQE among first 4"),
            ("ranking_interaction", "Ranking × locality"))
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
    fig.subplots_adjust(left=.216, right=.985, bottom=.23, top=.77, wspace=.21)
    fig.text(.025, .91, "Local FQE on newly trained policies", weight="bold", fontsize=15, color="#172c42")
    fig.text(.025, .842, "Change in undiscounted episode return    ·    144 paired resets per target policy",
             color="#40536b", fontsize=10.5)
    for ax, (task, label, color) in zip(axes, [("walker", "Walker2d-v5", "#126864"),
                                             ("hopper", "Hopper-v5", "#6241a2")]):
        ax.set_title(label, loc="left", pad=7, fontsize=11, weight="bold", color=color)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dfe6ee", linewidth=.8)
        ax.axvline(0, color="#657782", lw=1.1, zorder=1)
        ax.set_ylim(-.52, 3.55)
        for index, (key, caption) in enumerate(rows):
            r = values[task, key]
            y = 3 - index
            mean, low, high = [float(r[k]) for k in ("delta", "lo", "hi")]
            ax.plot([low, high], [y, y], lw=2.2, color=color, solid_capstyle="round")
            ax.scatter(mean, y, s=38, color=color, edgecolor="white", linewidth=.65, zorder=3)
            for seed, marker in zip((46, 47, 48), ("o", "^", "s")):
                ax.scatter(float(r[f"delta_s{seed}"]), y - .21, marker=marker, s=24,
                           edgecolor="#536576", facecolor="white", linewidth=1.1, zorder=3)
            ax.annotate(f"{mean:+.0f}", (mean, y), xytext=(0, 6), textcoords="offset points",
                        ha="center", color=color, weight="bold", fontsize=9)
        ax.set_yticks([3, 2, 1, 0], [caption for _, caption in rows] if task == "walker" else [])
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors="#30455b", labelsize=9)
        ax.margins(x=.09)
    keys = [Line2D([0], [0], color="#34485d", lw=2, marker="o", label="Mean and adjusted 99.375% interval")]
    for seed, marker in zip((46, 47, 48), ("o", "^", "s")):
        keys.append(Line2D([0], [0], marker=marker, color="#536576", markerfacecolor="white",
                           lw=0, label=f"Seed {seed}"))
    fig.legend(handles=keys, loc="lower center", bbox_to_anchor=(.5, .072),
               ncol=4, frameon=False, fontsize=9)
    fig.text(.025, .032, "Ranking × locality = (FQE − uniform) among nearest 4 minus (FQE − uniform) among first 4. "
             "Intervals condition on the three trained policies.", fontsize=8.6, color="#40536b")
    for suffix in ("png", "pdf"):
        fig.savefig(args.results / f"local_ranking.{suffix}", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    main()
