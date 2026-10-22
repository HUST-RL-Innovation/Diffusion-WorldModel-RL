"""Aggregate Stage6.6 safe-planner dev/final results."""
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

TASKS = ("pendulum",) + PENDULUM_OOD_TASKS


def load(root: Path):
    data = {}
    for path in sorted(root.glob("*/*/s*/summary.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        label = d["policy"]
        if label == "safe" and d.get("threshold") is not None:
            label = f"safe_{float(d['threshold']):g}"
        data.setdefault((d["task"], label), []).append(d)
    return data


def aggregate(data):
    rows = []
    for (task, policy), items in sorted(data.items()):
        means = [float(x["mean_return"]) for x in items]
        rows.append(
            {
                "task": task,
                "policy": policy,
                "n_seeds": len(means),
                "mean": float(np.mean(means)),
                "sd": float(np.std(means, ddof=1)) if len(means) > 1 else 0.0,
                "median": float(np.mean([x["median_return"] for x in items])),
                "tail500": float(np.mean([x["lt_minus_500"] for x in items])),
                "fallback": float(np.mean([x.get("fallback_rate", 0.0) for x in items])),
            }
        )
    return rows


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev-root", default="runs/stage66/dev")
    p.add_argument("--final-root", default="runs/stage66/final")
    p.add_argument("--selected", default=None)
    p.add_argument("--out", default="runs/stage66/analysis")
    args = p.parse_args(argv)
    out = ROOT / args.out
    if (out / "dev_policy_summary.csv").exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    out.mkdir(parents=True, exist_ok=True)
    dev = load(ROOT / args.dev_root)
    if not dev:
        raise FileNotFoundError("no dev summaries")
    rows = aggregate(dev)
    with (out / "dev_by_task.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    policies = sorted({r["policy"] for r in rows})
    summary = []
    for policy in policies:
        sub = {r["task"]: r for r in rows if r["policy"] == policy}
        nominal = sub.get("pendulum", {}).get("mean", float("nan"))
        ood_means = [sub[t]["mean"] for t in PENDULUM_OOD_TASKS if t in sub]
        ood_tail = [sub[t]["tail500"] for t in PENDULUM_OOD_TASKS if t in sub]
        summary.append(
            {
                "policy": policy,
                "nominal": nominal,
                "ood_mean": float(np.mean(ood_means)) if ood_means else float("nan"),
                "ood_tail500": float(np.mean(ood_tail)) if ood_tail else float("nan"),
                "fallback": float(np.mean([sub[t]["fallback"] for t in sub])),
            }
        )
    with (out / "dev_policy_summary.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    best = max(summary, key=lambda r: r["ood_mean"])
    lines = ["# Stage6.6 dev threshold sweep", "", "| policy | nominal | OOD mean | OOD tail<-500 | fallback |", "|---|---:|---:|---:|---:|"]
    for r in summary:
        lines.append(
            f"| {r['policy']} | {r['nominal']:.1f} | {r['ood_mean']:.1f} | {r['ood_tail500']:.2f} | {r['fallback']:.4f} |"
        )
    lines += ["", f"**Selected by OOD mean: `{best['policy']}`** (dev OOD mean {best['ood_mean']:.1f})."]
    (out / "dev_selection.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    final_root = ROOT / args.final_root
    if not final_root.exists():
        return
    selected = args.selected or best["policy"]
    fdata = load(final_root)
    if not fdata:
        return
    frows = aggregate(fdata)
    with (out / "final_by_task.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(frows[0]))
        writer.writeheader()
        writer.writerows(frows)

    fsummary = []
    for policy in sorted({r["policy"] for r in frows}):
        sub = {r["task"]: r for r in frows if r["policy"] == policy}
        nominal = sub.get("pendulum", {}).get("mean", float("nan"))
        ood = [sub[t]["mean"] for t in PENDULUM_OOD_TASKS if t in sub]
        tail = [sub[t]["tail500"] for t in PENDULUM_OOD_TASKS if t in sub]
        fsummary.append(
            {
                "policy": policy,
                "nominal": nominal,
                "ood_mean": float(np.mean(ood)) if ood else float("nan"),
                "ood_tail500": float(np.mean(tail)) if tail else float("nan"),
                "fallback": float(np.mean([sub[t]["fallback"] for t in sub])),
            }
        )
    with (out / "final_policy_summary.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fsummary[0]))
        writer.writeheader()
        writer.writerows(fsummary)

    def read_eps(task: str, policy: str, seed: int):
        path = final_root / task / policy / f"s{seed}" / "episodes.csv"
        if not path.is_file():
            return {}
        return {int(r["reset_seed"]): float(r["return"]) for r in csv.DictReader(path.open(newline="", encoding="utf-8"))}

    paired_rows = []
    for task in TASKS:
        for comparator in ("planner", "sac"):
            effects = []
            for seed in (43, 44, 45):
                a = read_eps(task, selected, seed)
                b = read_eps(task, comparator, seed)
                common = sorted(set(a) & set(b))
                if not common:
                    continue
                effects.append(float(np.mean([a[i] - b[i] for i in common])))
            if effects:
                paired_rows.append(
                    {
                        "task": task,
                        "comparison": f"{selected}_minus_{comparator}",
                        "n_seeds": len(effects),
                        "mean_delta": float(np.mean(effects)),
                        "per_seed": ";".join(f"{x:.1f}" for x in effects),
                    }
                )
    with (out / "final_paired.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(paired_rows[0]))
        writer.writeheader()
        writer.writerows(paired_rows)

    lines = ["# Stage6.6 final safe-planner result", "", f"Selected from dev: `{selected}`", "", "| task | policy | mean | median | tail<-500 | fallback |", "|---|---|---:|---:|---:|---:|"]
    for row in frows:
        lines.append(
            f"| {row['task']} | {row['policy']} | {row['mean']:.1f} | {row['median']:.1f} | {row['tail500']:.1f} | {row['fallback']:.3f} |"
        )
    lines += ["", "Paired deltas (same reset seeds):", "", "| task | comparison | delta | seeds |", "|---|---|---:|---|"]
    for row in paired_rows:
        lines.append(f"| {row['task']} | {row['comparison']} | {row['mean_delta']:+.1f} | {row['per_seed']} |")
    (out / "final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
