"""Aggregate Stage6.3 attribution experiments A/B/C.

Usage:
  python scripts/stage63_aggregate.py --experiment a
  python scripts/stage63_aggregate.py --experiment b
  python scripts/stage63_aggregate.py --experiment c
  python scripts/stage63_aggregate.py --experiment all

Outputs live under runs/stage63/analysis/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEDS = (43, 44, 45)
A_VARIANTS = ("full_retrain", "bc_only", "anchor_only", "no_anchor", "no_q", "no_imagine")
A_POLICIES = ("sac", "diffusion_bc_ddpm", "diffusion_rl_ddpm", "wm_diffusion_rl")
B_CELLS = (
    "diffusion__world_full__trustnone",
    "diffusion__world_full__trust1.00",
    "diffusion__q_only__trustnone",
    "diffusion__q_only__trust1.00",
    "diffusion__reward_only__trustnone",
    "diffusion__reward_only__trust1.00",
    "diffusion__random__trustnone",
    "diffusion__random__trust1.00",
    "diffusion__first__trustnone",
    "sac__world_full__trustnone",
    "sac__world_full__trust1.00",
    "sac__q_only__trustnone",
    "sac__q_only__trust1.00",
    "sac__reward_only__trustnone",
    "sac__reward_only__trust1.00",
    "sac__random__trustnone",
    "sac__random__trust1.00",
    "warm__world_full__trust1.00",
)

T_CRIT = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}


def tcrit(n: int) -> float:
    return T_CRIT.get(n, 1.96)


def mean_ci(values: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(arr.mean())
    if len(arr) == 1:
        return mean, 0.0, 0.0
    sd = float(arr.std(ddof=1))
    half = tcrit(len(arr)) * sd / math.sqrt(len(arr))
    return mean, mean - half, mean + half


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    if not rows:
        raise ValueError(f"no rows for {path}")
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[aggregate] wrote {path.relative_to(ROOT)}")


# --------------------------------------------------------------------------- A


def aggregate_a() -> None:
    base = ROOT / "runs/stage63/a"
    per_seed, means = [], {}
    episodes: dict[tuple[str, int, str], dict[int, float]] = {}
    for variant in A_VARIANTS:
        for seed in SEEDS:
            path = base / variant / f"s{seed}" / "evaluation_episodes.csv"
            if not path.is_file():
                print(f"[A] missing {path.relative_to(ROOT)}; skip")
                continue
            rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
            by_policy: dict[str, dict[int, float]] = {p: {} for p in A_POLICIES}
            for row in rows:
                policy = row["policy"]
                if policy not in by_policy:
                    continue
                by_policy[policy][int(row["reset_seed"])] = float(row["return"])
            for policy, values in by_policy.items():
                if not values:
                    continue
                arr = np.asarray(list(values.values()), dtype=np.float64)
                episodes[(variant, seed, policy)] = values
                per_seed.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "policy": policy,
                        "n_episodes": len(arr),
                        "mean_return": float(arr.mean()),
                        "std_episode_return": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                        "median_return": float(np.median(arr)),
                        "lt_minus_500": int((arr < -500).sum()),
                    }
                )
                means.setdefault((variant, policy), []).append(float(arr.mean()))
    write_csv(ROOT / "runs/stage63/analysis/a_per_seed.csv", per_seed)

    agg = []
    for (variant, policy), vals in means.items():
        mean, lo, hi = mean_ci(vals)
        agg.append(
            {
                "variant": variant,
                "policy": policy,
                "n_seeds": len(vals),
                "mean_of_seed_means": mean,
                "sd_across_seeds": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "ci95_low": lo,
                "ci95_high": hi,
            }
        )
    write_csv(ROOT / "runs/stage63/analysis/a_aggregate.csv", agg)

    paired_rows, paired_agg = [], []
    for variant in A_VARIANTS[1:]:
        for policy in A_POLICIES:
            effects = []
            for seed in SEEDS:
                new = episodes.get((variant, seed, policy))
                old = episodes.get(("full_retrain", seed, policy))
                if not new or not old:
                    continue
                common = sorted(set(new) & set(old))
                if not common:
                    continue
                diffs = np.asarray([new[i] - old[i] for i in common], dtype=np.float64)
                effects.append(float(diffs.mean()))
                paired_rows.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "policy": policy,
                        "reference": "full_retrain",
                        "paired_mean_delta": float(diffs.mean()),
                        "paired_episode_sd": float(diffs.std(ddof=1)) if len(diffs) > 1 else 0.0,
                        "n_pairs": len(diffs),
                    }
                )
            if effects:
                mean, lo, hi = mean_ci(effects)
                paired_agg.append(
                    {
                        "variant": variant,
                        "policy": policy,
                        "reference": "full_retrain",
                        "n_seeds": len(effects),
                        "mean_delta": mean,
                        "sd_across_seeds": float(np.std(effects, ddof=1)) if len(effects) > 1 else 0.0,
                        "ci95_low": lo,
                        "ci95_high": hi,
                    }
                )
    write_csv(ROOT / "runs/stage63/analysis/a_paired_vs_full.csv", paired_rows)
    write_csv(ROOT / "runs/stage63/analysis/a_paired_aggregate.csv", paired_agg)

    lines = ["# Stage6.3-A matched training ablation", ""]
    lines.append("| variant | diffusion RL | WM+trust planner |")
    lines.append("|---|---:|---:|")
    table = {(r["variant"], r["policy"]): r for r in agg}
    for variant in A_VARIANTS:
        d = table.get((variant, "diffusion_rl_ddpm"))
        w = table.get((variant, "wm_diffusion_rl"))
        if d and w:
            lines.append(f"| {variant} | {d['mean_of_seed_means']:.2f} | {w['mean_of_seed_means']:.2f} |")
    lines += ["", "Paired deltas vs matched full_retrain (3 seeds, 100 paired episodes):", ""]
    lines.append("| variant | policy | delta | 95% CI |")
    lines.append("|---|---|---:|---|")
    for row in paired_agg:
        lines.append(
            f"| {row['variant']} | {row['policy']} | {row['mean_delta']:.2f} | "
            f"[{row['ci95_low']:.2f}, {row['ci95_high']:.2f}] |"
        )
    (ROOT / "runs/stage63/analysis/a_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[A] wrote summary")


# --------------------------------------------------------------------------- B


def read_b_cell(seed: int, cell: str) -> tuple[dict[int, float], dict]:
    base = ROOT / f"runs/stage63/b/s{seed}"
    csv_path = base / f"episodes_{cell}.csv"
    json_path = base / f"summary_{cell}.json"
    if not csv_path.is_file() or not json_path.is_file():
        return {}, {}
    rows = list(csv.DictReader(csv_path.open(newline="", encoding="utf-8")))
    values = {int(r["reset_seed"]): float(r["return"]) for r in rows}
    summary = json.loads(json_path.read_text(encoding="utf-8"))
    return values, summary


def aggregate_b() -> None:
    per_seed, summary_by_cell = [], {}
    for seed in SEEDS:
        for cell in B_CELLS:
            values, summary = read_b_cell(seed, cell)
            if not values:
                continue
            arr = np.asarray(list(values.values()), dtype=np.float64)
            per_seed.append(
                {
                    "cell": cell,
                    "seed": seed,
                    "n_episodes": len(arr),
                    "mean_return": float(arr.mean()),
                    "median_return": float(np.median(arr)),
                    "std_return": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                    "lt_minus_500": int((arr < -500).sum()),
                    "lt_minus_1000": int((arr < -1000).sum()),
                }
            )
            summary_by_cell.setdefault(cell, []).append(summary)
    if not per_seed:
        raise FileNotFoundError("no Stage6.3-B cell results found")
    write_csv(ROOT / "runs/stage63/analysis/b_per_seed.csv", per_seed)

    agg = []
    for cell, summaries in summary_by_cell.items():
        means = [float(s["mean_return"]) for s in summaries]
        medians = [float(s["median_return"]) for s in summaries]
        tails = [int(s["lt_minus_500"]) for s in summaries]
        mean, lo, hi = mean_ci(means)
        agg.append(
            {
                "cell": cell,
                "n_seeds": len(means),
                "mean_of_seed_means": mean,
                "sd_across_seeds": float(np.std(means, ddof=1)) if len(means) > 1 else 0.0,
                "ci95_low": lo,
                "ci95_high": hi,
                "mean_median": float(np.mean(medians)),
                "mean_lt_minus_500": float(np.mean(tails)),
            }
        )
    write_csv(ROOT / "runs/stage63/analysis/b_aggregate.csv", agg)

    comparisons = [
        ("diffusion__world_full__trust1.00", "diffusion__world_full__trustnone", "trust effect on world_full/diffusion"),
        ("diffusion__random__trust1.00", "diffusion__random__trustnone", "trust effect on random/diffusion"),
        ("diffusion__world_full__trust1.00", "diffusion__random__trust1.00", "score effect: world_full vs random under trust"),
        ("diffusion__world_full__trust1.00", "diffusion__q_only__trust1.00", "score effect: world_full vs q_only under trust"),
        ("diffusion__world_full__trust1.00", "diffusion__reward_only__trust1.00", "score effect: world_full vs reward_only under trust"),
        ("sac__world_full__trust1.00", "sac__world_full__trustnone", "trust effect on world_full/SAC"),
        ("warm__world_full__trust1.00", "diffusion__world_full__trust1.00", "warm-start diffusion vs source diffusion"),
    ]
    paired_rows, paired_agg = [], []
    for new, old, label in comparisons:
        effects = []
        for seed in SEEDS:
            a, _ = read_b_cell(seed, new)
            b, _ = read_b_cell(seed, old)
            if not a or not b:
                continue
            common = sorted(set(a) & set(b))
            if not common:
                continue
            diffs = np.asarray([a[i] - b[i] for i in common], dtype=np.float64)
            effects.append(float(diffs.mean()))
            paired_rows.append(
                {
                    "comparison": label,
                    "new": new,
                    "old": old,
                    "seed": seed,
                    "paired_mean_delta": float(diffs.mean()),
                    "paired_episode_sd": float(diffs.std(ddof=1)) if len(diffs) > 1 else 0.0,
                    "n_pairs": len(common),
                }
            )
        if effects:
            mean, lo, hi = mean_ci(effects)
            paired_agg.append(
                {
                    "comparison": label,
                    "new": new,
                    "old": old,
                    "n_seeds": len(effects),
                    "mean_delta": mean,
                    "sd_across_seeds": float(np.std(effects, ddof=1)) if len(effects) > 1 else 0.0,
                    "ci95_low": lo,
                    "ci95_high": hi,
                }
            )
    write_csv(ROOT / "runs/stage63/analysis/b_paired.csv", paired_rows)
    write_csv(ROOT / "runs/stage63/analysis/b_paired_aggregate.csv", paired_agg)

    lines = ["# Stage6.3-B planner factorial", "", "| cell | mean | median | tail<-500 |", "|---|---:|---:|---:|"]
    table = {r["cell"]: r for r in agg}
    for cell in B_CELLS:
        r = table.get(cell)
        if r:
            lines.append(
                f"| {cell} | {r['mean_of_seed_means']:.2f} | {r['mean_median']:.1f} | {r['mean_lt_minus_500']:.1f} |"
            )
    lines += ["", "Paired effects (3 seeds):", "", "| comparison | delta | 95% CI |", "|---|---:|---|"]
    for row in paired_agg:
        lines.append(
            f"| {row['comparison']} | {row['mean_delta']:.2f} | [{row['ci95_low']:.2f}, {row['ci95_high']:.2f}] |"
        )
    (ROOT / "runs/stage63/analysis/b_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[B] wrote summary")


# --------------------------------------------------------------------------- C


def read_eval(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def aggregate_c() -> None:
    per_seed, values = [], {}
    for seed in SEEDS:
        c = read_eval(ROOT / f"runs/stage63/c_qnorm/s{seed}/evaluation/evaluation_summary.json")
        if not c:
            print(f"[C] missing qnorm eval for s{seed}")
            continue
        old = read_eval(ROOT / f"runs/stage61/conservative_full/s{seed}/evaluation/evaluation_summary.json")
        for metric, value in c.get("means", {}).items():
            per_seed.append({"suite": "qnorm_normal_lr", "seed": seed, "metric": metric, "value": float(value)})
            values.setdefault(("qnorm_normal_lr", metric), []).append(float(value))
        for metric, payload in c.get("paired", {}).items():
            per_seed.append(
                {"suite": "qnorm_normal_lr", "seed": seed, "metric": "paired:" + metric, "value": float(payload["mean"])}
            )
            values.setdefault(("qnorm_normal_lr", "paired:" + metric), []).append(float(payload["mean"]))
        for metric, value in old.get("means", {}).items():
            per_seed.append({"suite": "stage61_low_lr", "seed": seed, "metric": metric, "value": float(value)})
            values.setdefault(("stage61_low_lr", metric), []).append(float(value))
        for metric, payload in old.get("paired", {}).items():
            per_seed.append(
                {"suite": "stage61_low_lr", "seed": seed, "metric": "paired:" + metric, "value": float(payload["mean"])}
            )
            values.setdefault(("stage61_low_lr", "paired:" + metric), []).append(float(payload["mean"]))
    if not per_seed:
        raise FileNotFoundError("no Stage6.3-C results found")
    write_csv(ROOT / "runs/stage63/analysis/c_per_seed.csv", per_seed)
    agg = []
    for (suite, metric), vals in values.items():
        mean, lo, hi = mean_ci(vals)
        agg.append(
            {
                "suite": suite,
                "metric": metric,
                "n_seeds": len(vals),
                "mean": mean,
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "ci95_low": lo,
                "ci95_high": hi,
            }
        )
    write_csv(ROOT / "runs/stage63/analysis/c_aggregate.csv", agg)

    # Side-by-side deltas vs the near-no-op Stage6.1 run.
    table = {(r["suite"], r["metric"]): r for r in agg}
    rows = []
    for metric in sorted({m for s, m in table if s == "qnorm_normal_lr"}):
        a = table.get(("qnorm_normal_lr", metric))
        b = table.get(("stage61_low_lr", metric))
        if not a or not b:
            continue
        rows.append(
            {
                "metric": metric,
                "qnorm_mean": a["mean"],
                "stage61_mean": b["mean"],
                "delta_qnorm_minus_stage61": a["mean"] - b["mean"],
            }
        )
    write_csv(ROOT / "runs/stage63/analysis/c_vs_stage61.csv", rows)
    lines = ["# Stage6.3-C normal-LR q_norm online update vs Stage6.1 near-no-op", "", "| metric | q_norm | Stage6.1 low-LR | delta |", "|---|---:|---:|---:|"]
    for row in rows:
        lines.append(
            f"| {row['metric']} | {row['qnorm_mean']:.2f} | {row['stage61_mean']:.2f} | {row['delta_qnorm_minus_stage61']:+.2f} |"
        )
    (ROOT / "runs/stage63/analysis/c_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[C] wrote summary")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", choices=("a", "b", "c", "all"), default="all")
    args = p.parse_args(argv)
    (ROOT / "runs/stage63/analysis").mkdir(parents=True, exist_ok=True)
    if args.experiment in ("a", "all"):
        aggregate_a()
    if args.experiment in ("b", "all"):
        aggregate_b()
    if args.experiment in ("c", "all"):
        aggregate_c()


if __name__ == "__main__":
    main()
