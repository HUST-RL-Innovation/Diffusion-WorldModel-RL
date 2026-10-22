"""Aggregate Stage6.5 RSSM open-loop metrics across data qualities/seeds."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="runs/stage65/eval")
    p.add_argument("--out", default="runs/stage65/analysis")
    args = p.parse_args(argv)
    root = ROOT / args.root
    out = ROOT / args.out
    if (out / "summary.csv").exists():
        raise FileExistsError(f"refusing to overwrite {out / 'summary.csv'}")
    out.mkdir(parents=True, exist_ok=True)
    grouped = {}
    for path in sorted(root.glob("*/s*/metrics.csv")):
        for row in csv.DictReader(path.open(newline="", encoding="utf-8")):
            key = (row["quality"], row["model"], int(row["horizon"]))
            grouped.setdefault(key, []).append((float(row["obs_mse"]), float(row["reward_mse"])))
    if not grouped:
        raise FileNotFoundError(f"no metrics under {root}")
    rows = []
    for (quality, model, horizon), vals in sorted(grouped.items()):
        obs = np.asarray([v[0] for v in vals])
        rew = np.asarray([v[1] for v in vals])
        rows.append(
            {
                "quality": quality,
                "model": model,
                "horizon": horizon,
                "n_seeds": len(vals),
                "obs_mse_mean": float(obs.mean()),
                "obs_mse_sd": float(obs.std(ddof=1)) if len(obs) > 1 else 0.0,
                "reward_mse_mean": float(rew.mean()),
                "reward_mse_sd": float(rew.std(ddof=1)) if len(rew) > 1 else 0.0,
            }
        )
    with (out / "summary.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = ["# Stage6.5 latent RSSM snapshot", "", "| quality | model | H | obs MSE | reward MSE |", "|---|---|---:|---:|---:|"]
    for row in rows:
        lines.append(
            f"| {row['quality']} | {row['model']} | {row['horizon']} | "
            f"{row['obs_mse_mean']:.3e} | {row['reward_mse_mean']:.3e} |"
        )
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[stage65] wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
