"""Aggregate Stage7.1 corrected latent-BC and Dreamer experiments."""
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


def agg(root: Path, policy: str, task_filter: str | None = None):
    rows = []
    for path in sorted(root.glob("**/summary.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        if task_filter and d.get("task") != task_filter:
            continue
        rows.append(d)
    out = {}
    for d in rows:
        out.setdefault(d["task"], []).append(float(d["mean_return"]))
    return [{"task": task, "policy": policy, "n_seeds": len(v),
             "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
            for task, v in sorted(out.items())]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="runs/stage71/analysis")
    args = p.parse_args(argv)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    latent = agg(ROOT / "runs/stage71/latent_eval", "latent_bc_val")
    dbc = agg(ROOT / "runs/stage71/eval_bc", "dreamer_bc_fixed")
    dno = agg(ROOT / "runs/stage71/eval_nobc", "dreamer_nobc_fixed")
    for name, rows in (("latent_bc.csv", latent), ("dreamer_bc.csv", dbc), ("dreamer_nobc.csv", dno)):
        if not rows:
            continue
        with (out / name).open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    lines = ["# Stage7.1 corrected experiments", "", "## Latent BC (val-selected, test independent)", "",
             "| task | mean |", "|---|---:|"]
    for r in latent:
        lines.append(f"| {r['task']} | {r['mean']:.1f} |")
    lines += ["", "## Dreamer corrected critic", "", "| task | with BC prior | without BC prior |", "|---|---:|---:|"]
    b = {r["task"]: r["mean"] for r in dbc}
    n = {r["task"]: r["mean"] for r in dno}
    for task in ("pendulum",) + PENDULUM_OOD_TASKS:
        if task in b or task in n:
            lines.append(f"| {task} | {b.get(task, float('nan')):.1f} | {n.get(task, float('nan')):.1f} |")
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
