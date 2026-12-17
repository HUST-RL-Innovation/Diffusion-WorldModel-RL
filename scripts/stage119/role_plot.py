"""Plot per-pair and pooled role effects for Stage 11.9."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EFFECTS = ["E", "H", "C", "Q", "ExH", "CxQ"]
LABELS = ["E", "H", "C", "Q", "E×H", "C×Q"]
ESTIMANDS = ["F-L", "F-P4", "P4-L"]
PAIRS = ["52-53", "54-55", "56-57", "58-59"]
COLORS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--task", choices=["hopper", "walker"], default="hopper")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    run = Path(args.run_dir)
    out = Path(args.out) if args.out else run / "summary" / "role_effects"
    eff = read(run / "summary/role_effects.csv")
    pe = read(run / "summary/role_pair_effects.csv")
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 7.4), sharex=True)
    x = np.arange(len(EFFECTS))
    for col, est in enumerate(ESTIMANDS):
        ax_i = axes[0, col]
        ax_d = axes[1, col]
        for j, pair in enumerate(PAIRS):
            vals = []
            raw = []
            for e in EFFECTS:
                z = next(r for r in pe if r["estimand"] == est and r["effect"] == e and r["pair"] == pair)
                vals.append(float(z["I"])); raw.append(float(z["raw_mean_d"]))
            ax_i.scatter(x, vals, color=COLORS[j], s=22, label=pair, zorder=3)
            ax_d.scatter(x, raw, color=COLORS[j], s=22, label=pair, zorder=3)
        for e_i, e in enumerate(EFFECTS):
            z = next(r for r in eff if r["estimand"] == est and r["effect"] == e)
            ax_i.errorbar([e_i + 0.12], [float(z["I"])],
                          yerr=[[float(z["I"]) - float(z["boot_lo"])],
                                [float(z["boot_hi"]) - float(z["I"])]],
                          color="black", marker="D", ms=4, capsize=3, lw=1, zorder=4)
            ax_d.scatter([e_i + 0.12], [float(z["raw_mean_d"])],
                         color="black", marker="D", s=22, zorder=4)
        ax_i.set_yscale("symlog", linthresh=1000)
        ax_d.set_yscale("symlog", linthresh=50)
        ax_i.axhline(0, color="0.5", lw=0.7)
        ax_d.axhline(0, color="0.5", lw=0.7)
        ax_i.set_title(est, fontsize=11)
        ax_d.set_title("")
        ax_i.grid(axis="y", alpha=0.25)
        ax_d.grid(axis="y", alpha=0.25)
        if col == 0:
            ax_i.set_ylabel("I = mean(d0 × d1)")
            ax_d.set_ylabel("raw mean d")
        ax_d.set_xticks(x); ax_d.set_xticklabels(LABELS)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, title="seed pair", fontsize=8, ncol=4,
               frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(f"{args.task.capitalize()} four-role exchanges: per-pair and pooled effects (black diamond; 95% bootstrap interval)", fontsize=12)
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=180)
    fig.savefig(out.with_suffix(".pdf"))
    print(out.with_suffix(".png"))


if __name__ == "__main__":
    main()
