"""Aggregate Stage7 Dreamer and MountainCar closed-loop results."""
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
    out = {}
    for path in sorted(root.glob("**/summary.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        out.setdefault((d["task"], d["policy"]), []).append(d)
    return out


def agg(data):
    rows = []
    for (task, policy), items in sorted(data.items()):
        means = [float(x["mean_return"]) for x in items]
        succ = [float(x.get("success_rate", 0.0)) for x in items]
        rows.append({"task": task, "policy": policy, "n_seeds": len(means),
                     "mean": float(np.mean(means)),
                     "sd": float(np.std(means, ddof=1)) if len(means) > 1 else 0.0,
                     "success_rate": float(np.mean(succ))})
    return rows


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="runs/stage68/analysis")
    args = p.parse_args(argv)
    out = ROOT / args.out
    if (out / "dreamer_by_task.csv").exists():
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    dreamer = agg(load_summaries(ROOT / "runs/stage68/eval_final"))
    mc = agg(load_summaries(ROOT / "runs/stage68/mc_eval_final"))
    with (out / "dreamer_by_task.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dreamer[0])); writer.writeheader(); writer.writerows(dreamer)
    with (out / "mc_by_policy.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(mc[0])); writer.writeheader(); writer.writerows(mc)
    base = {}
    for path in (ROOT / "runs/stage64/eval").glob("*/*/s*/summary.json"):
        d = json.loads(path.read_text(encoding="utf-8"))
        base.setdefault((d["task"], d["policy"]), []).append(d)
    base_mean = {k: float(np.mean([x["mean_return"] for x in v])) for k, v in base.items()}
    lines = ["# Stage7 Dreamer + MountainCar closed loop", "", "## DreamerV1-lite (RSSM + latent BC prior)", "",
             "| task | Dreamer | SAC | MLP BC |", "|---|---:|---:|---:|"]
    for r in dreamer:
        task = r["task"]
        lines.append(f"| {task} | {r['mean']:.1f} | {base_mean.get((task,'sac'), float('nan')):.1f} | "
                     f"{base_mean.get((task,'mlp_bc'), float('nan')):.1f} |")
    lines += ["", "## MountainCar closed loop", "", "| policy | mean | success |", "|---|---:|---:|"]
    for r in mc:
        lines.append(f"| {r['policy']} | {r['mean']:.1f} | {r['success_rate']:.0%} |")
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
