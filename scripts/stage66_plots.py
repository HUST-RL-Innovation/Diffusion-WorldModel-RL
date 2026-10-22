"""Generate the final report figures from Stage6.3/6.4/6.5/6.6 CSV results."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "docs/results/figures"
TASKS = ["pendulum", "pendulum_mass15", "pendulum_length08", "pendulum_gravity12", "pendulum_noise005", "pendulum_delay1"]
LABELS = ["Nominal", "Mass 1.5", "Length 0.8", "Gravity 12", "Noise 0.05", "Delay 1"]


def read_csv(path):
    with (ROOT / path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_ood():
    base = {(r["task"], r["policy"]): float(r["mean_of_seed_means"]) for r in read_csv("runs/stage64/analysis/summary.csv")}
    safe = {(r["task"], r["policy"]): float(r["mean"]) for r in read_csv("runs/stage66/analysis_final/final_by_task.csv")}
    series = [
        ("SAC", [base[(t, "sac")] for t in TASKS], "#555555"),
        ("MLP BC", [base[(t, "mlp_bc")] for t in TASKS], "#1f77b4"),
        ("Diffusion RL", [base[(t, "diffusion_rl")] for t in TASKS], "#9467bd"),
        ("Trust planner", [base[(t, "planner")] for t in TASKS], "#ff7f0e"),
        ("Safe fallback", [safe[(t, "safe_0.002")] for t in TASKS], "#2ca02c"),
    ]
    x = np.arange(len(TASKS))
    width = 0.16
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, (name, vals, color) in enumerate(series):
        ax.bar(x + (i - 2) * width, vals, width, label=name, color=color, alpha=0.9)
    ax.set_xticks(x, LABELS)
    ax.set_ylabel("Mean return (higher is better)")
    ax.set_title("Pendulum nominal and OOD: planner degradation and safe fallback")
    ax.legend(ncol=5, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.25))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig_ood.png", dpi=160)
    plt.close(fig)


def plot_attribution():
    rows = {(r["variant"], r["policy"]): float(r["mean_of_seed_means"]) for r in read_csv("runs/stage63/analysis/a_aggregate.csv")}
    variants = ["full_retrain", "anchor_only", "no_q", "no_imagine", "no_anchor", "bc_only"]
    labels = ["Full", "Anchor only", "No Q", "No Imagine", "No anchor", "BC only"]
    d = [rows[(v, "diffusion_rl_ddpm")] for v in variants]
    w = [rows[(v, "wm_diffusion_rl")] for v in variants]
    x = np.arange(len(variants))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(x - 0.2, d, 0.4, label="Diffusion RL", color="#9467bd")
    ax.bar(x + 0.2, w, 0.4, label="WM + trust", color="#ff7f0e")
    ax.set_xticks(x, labels, rotation=15)
    ax.set_ylabel("Mean return")
    ax.set_title("Matched training ablation: anchor is the active ingredient")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig_attribution.png", dpi=160)
    plt.close(fig)


def plot_rssm():
    rows = read_csv("runs/stage65_v2/analysis/summary.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    for quality, color in (("quality_100", "#1f77b4"), ("quality_050", "#ff7f0e"), ("quality_025", "#2ca02c")):
        sub = [r for r in rows if r["quality"] == quality and r["model"] == "rssm"]
        sub.sort(key=lambda r: int(r["horizon"]))
        ax.plot([int(r["horizon"]) for r in sub], [float(r["obs_mse_mean"]) for r in sub],
                marker="o", label=quality, color=color)
    ens = [r for r in rows if r["model"] == "ensemble"]
    ens.sort(key=lambda r: int(r["horizon"]))
    ax.plot([int(r["horizon"]) for r in ens], [float(r["obs_mse_mean"]) for r in ens],
            marker="s", linestyle="--", label="obs ensemble", color="#555555")
    ax.set_yscale("log")
    ax.set_xlabel("Open-loop horizon")
    ax.set_ylabel("Observation MSE (log)")
    ax.set_title("Latent RSSM prior rollout vs observation ensemble")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig_rssm.png", dpi=160)
    plt.close(fig)


def plot_latency():
    rows = read_csv("runs/stage66/latency/latency.csv")
    names = [r["policy"] for r in rows]
    med = [float(r["median_ms"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(names, med, color="#4c72b0")
    ax.set_ylabel("Median latency per action (ms, CPU)")
    ax.set_title("Inference latency at batch size 1")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig_latency.png", dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plot_ood()
    plot_attribution()
    plot_rssm()
    plot_latency()
    print("figures written", OUT)


if __name__ == "__main__":
    main()
