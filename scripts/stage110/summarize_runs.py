"""Summarize complete Stage 110 jobs and preserve model-seed pairing."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    runs = sorted(path for path in args.directory.glob("s[0-9]*") if (path / "complete.json").exists())
    if not runs:
        parser.error("No completed sNN jobs")
    episode_rows, audit_rows = {}, {}
    support = {}
    for run in runs:
        meta = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        support[run.name] = {"train": meta["train_support"], "val": meta["val_support"]}
        for row in read_rows(run / "episodes.csv"):
            key = (row["variant"], int(row["k"]))
            episode_rows.setdefault(key, {}).setdefault(run.name, []).append(row)
        for row in read_rows(run / "branches.csv"):
            key = (row["group"], row["variant"], int(row["k"]))
            audit_rows.setdefault(key, {}).setdefault(run.name, []).append(row)

    reports = []
    for (variant, k), by_seed in sorted(episode_rows.items()):
        seed_returns = {seed: mean(float(r["episode_return"]) for r in rows)
                        for seed, rows in by_seed.items()}
        row = {"variant": variant, "k": k, "seeds": len(by_seed),
               "episodes": sum(len(rows) for rows in by_seed.values()),
               "mean_return": mean(seed_returns.values()),
               "seed_returns": json.dumps(seed_returns)}
        for metric in ("goal_ever", "goal_final"):
            row[metric] = mean(mean(float(r[metric]) for r in rows) for rows in by_seed.values())
        pair = episode_rows.get((variant, 4))
        if k == 32 and pair:
            diffs = {}
            for seed, rows in by_seed.items():
                baseline = {r["reset_seed"]: float(r["episode_return"]) for r in pair[seed]}
                if set(baseline) != {r["reset_seed"] for r in rows}:
                    raise ValueError("Missing paired reset seeds")
                diffs[seed] = mean(float(r["episode_return"]) - baseline[r["reset_seed"]] for r in rows)
            row["k32_minus_k4_by_seed"] = json.dumps(diffs)
        else:
            row["k32_minus_k4_by_seed"] = ""
        reports.append(row)
    table(args.directory / "closed_loop_summary.csv", reports)

    reports = []
    for (group, variant, k), by_seed in sorted(audit_rows.items()):
        row = {"group": group, "variant": variant, "k": k, "seeds": len(by_seed),
               "rows": sum(len(rows) for rows in by_seed.values())}
        for metric in ("oracle_gain", "selected_gain", "regret"):
            row[metric] = mean(mean(float(r[metric]) for r in rows) for rows in by_seed.values())
        reports.append(row)
    table(args.directory / "audit_summary.csv", reports)
    (args.directory / "support_by_seed.json").write_text(json.dumps(support, indent=2), encoding="utf-8")
    print(f"Summarized {len(runs)} completed jobs")


if __name__ == "__main__":
    main()
