"""Plot held-out evaluation returns against counted online training interactions."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def read_evals(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return [float(r["online_step"]) for r in rows], [float(r["eval_mean"]) for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", default="runs/hybrid")
    parser.add_argument("--labels", nargs="+", default=["offline", "hybrid", "online_only"])
    parser.add_argument("--output", default="runs/hybrid/learning_curve.png")
    args = parser.parse_args()
    root = Path(args.runs_dir)
    if not root.is_absolute():
        root = ROOT / root
    found = 0
    plt.figure(figsize=(8, 4.5))
    for label in args.labels:
        path = root / f"{label}_evaluations.csv"
        if not path.exists():
            print(f"Skipping {label}: missing {path}")
            continue
        x, y = read_evals(path)
        if not x:
            continue
        if label == "offline":
            plt.scatter(x, y, label="offline-only (0 online steps)")
        else:
            plt.plot(x, y, marker="o", label=label)
        found += 1
    if found == 0:
        raise FileNotFoundError("No evaluation files found")
    plt.xlabel("New online TRAINING environment steps (evaluation excluded)")
    plt.ylabel("Mean deterministic evaluation return")
    plt.title("Offline pretraining and online fine-tuning")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    dest = Path(args.output)
    if not dest.is_absolute():
        dest = ROOT / dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(dest, dpi=170)
    plt.close()
    print(f"Saved {dest}")


if __name__ == "__main__":
    main()
