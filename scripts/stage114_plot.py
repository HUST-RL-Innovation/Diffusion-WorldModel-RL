"""Draw the two disjoint Walker2d cohorts. Requires matplotlib and a CJK font."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator


def read(root, name):
    with (root / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    root = args.results
    available = {font.name for font in font_manager.fontManager.ttflist}
    family = next((s for s in ["Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei"]
                   if s in available), None)
    if not family:
        parser.error("Install a Simplified Chinese font such as Noto Sans CJK SC.")
    ink, dim, teal, orange, slate, grid = "#142E44", "#475F70", "#00796E", "#B35028", "#527799", "#DCE6E9"
    plt.rcParams.update({"font.family": family, "font.size": 11, "axes.unicode_minus": False,
                         "axes.labelcolor": dim, "xtick.color": dim, "ytick.color": dim, "text.color": ink})
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 5.45), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=.069, right=.955, bottom=.22, top=.73, wspace=.45)
    fig.text(.045, .923, "Walker2d   /   介入频率与候选动作范围", weight="bold", fontsize=18)
    fig.text(.045, .86, "冻结 IQL 策略   ·   3 个模型种子   ·   32 个扩散候选   ·   两批独立初始条件",
             fontsize=11, color=dim)
    data = {(r["method"], int(r["period"])): float(r["mean_return"]) for r in read(root, "summary.csv")}
    for panel in [a, b]:
        for spine in panel.spines.values():
            spine.set_visible(False)
        panel.tick_params(length=0, pad=7)
        panel.set_axisbelow(True)
    a.set_title("A    不同介入频率的平均回合回报", loc="left", fontsize=13, pad=14, weight="bold")
    a.grid(axis="y", color=grid)
    a.set_xticks(range(4), ["仅一次", "每 80 步", "每 20 步", "每 5 步"])
    a.set_ylim(0, max(data.values()) * 1.13)
    a.set_xlim(-.15, 3.15)
    a.axhline(data["iql", -1], color=ink, ls=(0, (4, 3)), label="直接 IQL", lw=1.4)
    for key, title, color, marker in [("fqe", "全池 FQE", orange, "o"), ("local_random", "近邻随机", slate, "s"),
                                     ("local_fqe", "近邻 FQE", teal, "D")]:
        a.plot(range(4), [data[key, p] for p in [0, 80, 20, 5]], color=color, label=title, lw=2.1,
               marker=marker, ms=6, markeredgecolor="white", markeredgewidth=.7)
    a.legend(loc="lower left", bbox_to_anchor=(0, .025), ncol=2, frameon=False, fontsize=10)
    b.set_title("B    复验中近邻 FQE 相对各对照的回报差", loc="left", fontsize=13, pad=14, weight="bold")
    contrasts = {r["reference"]: r for r in read(root, "confirm_contrasts.csv")}
    labels = {"iql": "直接 IQL", "nearest": "最近动作", "local_random": "近邻随机",
              "fqe": "全池 FQE", "other_mean": "其他评分器均值"}
    b.grid(axis="x", color=grid)
    b.axvline(0, color=dim, lw=1.2)
    b.set_yticks(range(5), list(labels.values()))
    b.set_ylim(4.5, -.8)
    b.xaxis.set_major_locator(MaxNLocator(nbins=5))
    limits = [0]
    for i, key in enumerate(labels):
        lo, y, hi = (float(contrasts[key][k]) for k in ("lo99", "delta", "hi99"))
        limits += [lo, hi]
        color = teal if lo > 0 else (orange if hi < 0 else slate)
        b.errorbar(y, i, xerr=[[y-lo], [hi-y]], color=color, marker="o", lw=2.2, capsize=4, ms=6)
        b.text(y, i-.19, f"{y:+.1f}", va="bottom", ha="center", color=color, fontsize=10, weight="bold")
    pad = (max(limits) - min(limits)) * .09
    b.set_xlim(min(limits)-pad, max(limits)+pad)
    fig.text(.069, .065, "探索组每种方法 288 回合。近邻取距离 IQL 动作最近的 4 个候选。", fontsize=9.5, color=dim)
    fig.text(.557, .065, "复验组每种方法 864 回合。横线为配对 99% 区间，每 5 步介入。", fontsize=9.5, color=dim)
    path = root / "stage114.png"
    if path.exists():
        parser.error(f"Output already exists: {path}")
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
