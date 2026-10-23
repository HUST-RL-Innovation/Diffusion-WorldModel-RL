"""Aggregate Stage6.7 second-task and latent-policy results."""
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

from envs.task_registry import PENDULUM_OOD_TASKS


def load_summaries(root: Path):
    data = {}
    for path in sorted(root.glob("**/summary.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        key = (d.get("task", ""), d.get("policy", ""))
        data.setdefault(key, []).append(d)
    return data


def agg(data):
    rows = []
    for (task, policy), items in sorted(data.items()):
        means = [float(x["mean_return"]) for x in items]
        rows.append({
            "task": task, "policy": policy, "n_seeds": len(means),
            "mean": float(np.mean(means)),
            "sd": float(np.std(means, ddof=1)) if len(means) > 1 else 0.0,
            "median": float(np.mean([x.get("median_return", x["mean_return"]) for x in items])),
            "tail500": float(np.mean([x.get("lt_minus_500", 0) for x in items])),
        })
    return rows


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="runs/stage67/analysis")
    args = p.parse_args(argv)
    out = ROOT / args.out
    if (out / "latent_by_task.csv").exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    out.mkdir(parents=True, exist_ok=True)
    latent = load_summaries(ROOT / "runs/stage67/latent_eval")
    mc = load_summaries(ROOT / "runs/stage67/eval")
    lrows = agg(latent)
    mrows = agg(mc)
    with (out / "latent_by_task.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(lrows[0]))
        writer.writeheader(); writer.writerows(lrows)
    with (out / "mountaincar_by_policy.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(mrows[0]))
        writer.writeheader(); writer.writerows(mrows)

    # Compare latent BC with Stage6.4 SAC/MLP BC on the same tasks.
    stage64 = {}
    for path in (ROOT / "runs/stage64/eval").glob("*/*/s*/summary.json"):
        d = json.loads(path.read_text(encoding="utf-8"))
        stage64.setdefault((d["task"], d["policy"]), []).append(d)
    base = {k: float(np.mean([x["mean_return"] for x in v])) for k, v in stage64.items()}
    lines = ["# Stage6.7 second task + latent policy", "", "## Latent BC (RSSM h+z)", "", "| task | latent BC | SAC | MLP BC |", "|---|---:|---:|---:|"]
    lmap = {r["task"]: r for r in lrows}
    for task in ("pendulum",) + PENDULUM_OOD_TASKS:
        r = lmap.get(task)
        if not r:
            continue
        lines.append(f"| {task} | {r['mean']:.1f} | {base.get((task,'sac'), float('nan')):.1f} | {base.get((task,'mlp_bc'), float('nan')):.1f} |")
    lines += ["", "## MountainCar expert BC", "", "| policy | mean | median | tail<-500 |", "|---|---:|---:|---:|"]
    for r in mrows:
        lines.append(f"| {r['policy']} | {r['mean']:.1f} | {r['median']:.1f} | {r['tail500']:.1f} |")
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
