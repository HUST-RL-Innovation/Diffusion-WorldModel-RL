"""Evaluate Stage4.1 learning curves and paired differences across online seeds.

Two uncertainty levels are kept separate:
 - evaluation episodes (same reset seeds for all policy checkpoints)
 - ONLINE training seeds (offline checkpoint shared; NOT full RL-training seeds)

Examples:
 python scripts/evaluate_stage41.py --manifest runs/stage41/manifest.json --episodes 50
 python scripts/evaluate_stage41.py --manifest runs/stage41/manifest.json --episodes 5 --steps 0,2000,10000
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.sac import build_sac_agent_from_checkpoint
from scripts.compare_hybrid import evaluate_one
from utils import load_config


def ci_half_width_from_seeds(values: list[float]) -> float | None:
    """Approximate 95% t CI across independently varied ONLINE RNG seeds."""
    n = len(values)
    if n < 2:
        return None
    # t_{0.975,df} for df=1..9; normal approximation for larger samples.
    criticals = (12.706, 4.303, 3.182, 2.776, 2.571,
                 2.447, 2.365, 2.306, 2.262)
    critical = criticals[n - 2] if n <= 10 else 1.96
    return float(critical * np.std(values, ddof=1) / np.sqrt(n))


def aggregate_seed_curves(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["variant"], int(row["step"]))].append(row)
    curves = []
    by_key = {}
    for (variant, step), group in sorted(groups.items()):
        values = [float(x["mean_return"]) for x in group]
        item = {"variant": variant, "step": step, "n_online_seeds": len(values),
                "mean_return": float(np.mean(values)),
                "std_across_online_seeds": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                "ci95_halfwidth_online_seeds": ci_half_width_from_seeds(values)}
        curves.append(item)
        for row in group:
            key = (variant, step, int(row["training_seed"]))
            if key in by_key:
                raise ValueError(f"Duplicate training seed in result: {key}")
            by_key[key] = float(row["mean_return"])
    comparisons = []
    for variant, step in sorted(groups):
        if variant == "baseline":
            continue
        differences = []
        for row in groups[(variant, step)]:
            seed = int(row["training_seed"])
            key = ("baseline", step, seed)
            if key in by_key:
                differences.append(float(row["mean_return"]) - by_key[key])
        if differences:
            comparisons.append({"variant": variant, "reference": "baseline", "step": step,
                                "n_online_seeds": len(differences),
                                "mean_paired_delta": float(np.mean(differences)),
                                "paired_ci95_halfwidth": ci_half_width_from_seeds(differences)})
    return curves, comparisons


def write_csv(path: Path, rows: list[dict], fields: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="runs/stage41/manifest.json")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=30000,
                   help="Fixed evaluation seed used for EVERY policy/online seed")
    p.add_argument("--steps", default="all", help="Comma-separated checkpoints, or all")
    p.add_argument("--device", default="cpu")
    p.add_argument("--output-root", default=None)
    args = p.parse_args()
    if args.episodes < 2:
        p.error("Use >=2 evaluation episodes")
    allowed_steps = (None if args.steps == "all" else
                     {int(x.strip()) for x in args.steps.split(",")})
    manifest_path = (ROOT / args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cfg = load_config(manifest["base_config"])
    root = Path(args.output_root).resolve() if args.output_root else manifest_path.parent / "evaluation"
    root.mkdir(parents=True, exist_ok=True)
    result_path = root / "episode_returns.csv"
    per_seed_path = root / "per_seed_curves.csv"
    aggregated_path = root / "aggregate_curves.csv"
    comparisons_path = root / "paired_vs_baseline.csv"
    episodes_rows = []
    seed_rows = []
    eval_steps_total = 0
    for experiment in manifest["experiments"]:
        summary_path = Path(experiment["summary"])
        if not summary_path.exists():
            print(f"[SKIP missing summary] {experiment['run_id']}", flush=True)
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        checkpoints = summary.get("eval_checkpoints", {})
        if not checkpoints:
            raise RuntimeError(f"No eval checkpoints in {summary_path}: "
                               "rerun with online.save_eval_checkpoints=true")
        for step_str, filename in sorted(checkpoints.items(), key=lambda x: int(x[0])):
            step = int(step_str)
            if allowed_steps is not None and step not in allowed_steps:
                continue
            agent, payload = build_sac_agent_from_checkpoint(filename, device=args.device,
                                                             load_critics=False)
            if payload.get("config", {}).get("env", {}).get("id") != cfg["env"]["id"]:
                raise ValueError("Checkpoint environment mismatch")
            returns, cost = evaluate_one(agent, cfg["env"], args.episodes, args.seed)
            eval_steps_total += cost
            row = {"variant": experiment["variant"], "training_seed": experiment["training_seed"],
                   "step": step, "mean_return": float(np.mean(returns)),
                   "std_episodes": float(np.std(returns, ddof=1)),
                   "evaluation_env_steps": int(cost), "checkpoint": filename}
            seed_rows.append(row)
            for i, value in enumerate(returns):
                episodes_rows.append({"variant": row["variant"],
                                      "training_seed": row["training_seed"],
                                      "step": step, "episode": i, "reset_seed": args.seed + i,
                                      "return": float(value)})
            print(f"{row['variant']:12} online_seed={row['training_seed']} "
                  f"step={step:5d} return={row['mean_return']:9.3f}", flush=True)
    if not seed_rows:
        p.error("No checkpoints found for evaluation. Check --steps and manifest")
    curves, comparisons = aggregate_seed_curves(seed_rows)
    write_csv(result_path, episodes_rows,
              ["variant", "training_seed", "step", "episode", "reset_seed", "return"])
    write_csv(per_seed_path, seed_rows,
              ["variant", "training_seed", "step", "mean_return", "std_episodes", "evaluation_env_steps", "checkpoint"])
    write_csv(aggregated_path, curves,
              ["variant", "step", "n_online_seeds", "mean_return", "std_across_online_seeds", "ci95_halfwidth_online_seeds"])
    write_csv(comparisons_path, comparisons,
              ["variant", "reference", "step", "n_online_seeds", "mean_paired_delta", "paired_ci95_halfwidth"])
    (root / "evaluation_summary.json").write_text(json.dumps({
        "evaluation_episodes_per_policy": args.episodes,
        "evaluation_reset_seed": args.seed,
        "evaluation_env_steps": eval_steps_total,
        "offline_checkpoint_shared": bool(manifest.get("offline_pretraining_seed_shared")),
        "caution": "CIs are across ONLINE training RNG seeds only, not independent offline-pretraining seeds.",
        "aggregate": curves, "paired": comparisons,
    }, indent=2), encoding="utf-8")
    print(f"Saved Stage4.1 report: {root}")


if __name__ == "__main__":
    main()
