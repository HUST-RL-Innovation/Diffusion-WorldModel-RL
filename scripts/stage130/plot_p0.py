"""P0 diagnostics figure: survival/rate decomposition and equal-exposure front/back."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    base = Path("docs/results")
    models = list(csv.DictReader((base / "stage130_p0_shards/p0_model_summary.csv").open(encoding="utf-8")))
    p0 = json.loads((base / "stage130_p0_shards/p0_summary.json").read_text())
    p0b = json.loads((base / "stage130_p0b_frontback/p0b_effects.json").read_text())
    fig = plt.figure(figsize=(12.6, 3.9))
    ax1 = fig.add_axes([.055, .19, .25, .68])
    ax2 = fig.add_axes([.37, .19, .25, .68])
    ax3 = fig.add_axes([.69, .19, .26, .68])
    for ax, task, title in [(ax1, "hopper", "Hopper"), (ax2, "walker", "Walker2d")]:
        mm = [m for m in models if m["task"] == task]
        x = np.array([float(m["delta_length"]) for m in mm])
        y = np.array([float(m["delta_rate"]) for m in mm])
        c = np.array([float(m["F_minus_L"]) for m in mm])
        vmax = max(abs(c.min()), abs(c.max()), 1.0)
        sc = ax.scatter(x, y, c=c, cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=34,
                        edgecolor="white", linewidth=.5, zorder=3)
        ax.axhline(0, color="#9AA5B1", lw=.7, zorder=1); ax.axvline(0, color="#9AA5B1", lw=.7, zorder=1)
        ax.set_title(title, fontsize=11, fontweight="bold", color="#1C2E40")
        ax.set_xlabel("Δ length (F − L)", fontsize=8.5)
        if task == "hopper":
            ax.set_ylabel("Δ per-step reward (F − L)", fontsize=8.5)
        for m in mm:
            if abs(float(m["F_minus_L"])) > 600:
                ax.annotate(f"s{m['seed']}", (float(m["delta_length"]), float(m["delta_rate"])),
                            fontsize=6, color="#283747", xytext=(3, 3), textcoords="offset points")
        ax.grid(alpha=.18, lw=.5)
    cb = fig.colorbar(sc, ax=[ax1, ax2], fraction=.025, pad=.015)
    cb.set_label("F − L return", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    # front/back panel
    labels = ["front 8", "back 8", "interaction"]
    vals = [p0b["weighted"]["4batch"][k]["est"] for k in ("front", "back", "interaction")]
    lo = [p0b["weighted"]["4batch"][k]["lo"] for k in ("front", "back", "interaction")]
    hi = [p0b["weighted"]["4batch"][k]["hi"] for k in ("front", "back", "interaction")]
    colors = ["#8C97A8", "#0F7266", "#C45313"]
    xx = np.arange(3)
    ax3.bar(xx, vals, color=colors, width=.62, zorder=2)
    ax3.errorbar(xx, vals, yerr=[np.array(vals) - np.array(lo), np.array(hi) - np.array(vals)],
                 fmt="none", ecolor="#283747", elinewidth=1.2, capsize=3, zorder=4)
    ax3.axhline(0, color="#283747", lw=.8)
    ax3.set_xticks(xx, labels, fontsize=8)
    ax3.set_ylabel("Weighted F − L return", fontsize=8.5)
    ax3.set_title("Equal-exposure 8 vs 8", fontsize=11, fontweight="bold", color="#1C2E40")
    ax3.grid(axis="y", alpha=.18, lw=.5)
    for i, v in enumerate(vals):
        ax3.text(i, v + (18 if v >= 0 else -28), f"{v:+.0f}", ha="center", fontsize=8, color="#1C2E40")
    for ax in (ax1, ax2, ax3):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    out = base / "stage130_p0_shards"
    fig.savefig(out / "p0_survival_frontback.png", dpi=180, bbox_inches="tight")
    fig.savefig(out / "p0_survival_frontback.pdf", bbox_inches="tight")
    print("saved", out / "p0_survival_frontback.png")


if __name__ == "__main__":
    main()
