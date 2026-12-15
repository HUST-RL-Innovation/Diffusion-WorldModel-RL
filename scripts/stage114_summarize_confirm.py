"""Validate a held-out Stage 11.4 cohort and compute prespecified paired contrasts."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from stage114_summarize import SEEDS, DRAWS, require, check_pool, write_csv

RESETS = range(270000, 270288)
ARMS = ("iql", "fqe", "nearest", "local_random", "local_fqe", "next", "prev")
CONTROLS = ("iql", "nearest", "local_random", "fqe", "other_mean")
BLOCKS = [(s, r) for s in SEEDS for r in RESETS]


def load(raw, blocks=BLOCKS):
    data, first = {}, {}
    for path in sorted(raw.glob("confirm_s*_r*.csv")):
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                for col in ("seed", "reset", "period", "length", "start", "terminated", "truncated",
                            "first_index", "count", "window_steps", "critic"):
                    row[col] = int(row[col])
                for col in ("total", "window", "distance_sum"):
                    row[col] = float(row[col])
                    require(np.isfinite(row[col]), f"Nonfinite {col} in {path}")
                key = ((row["seed"], row["reset"]), row["method"])
                require(key not in data, f"Duplicate episode {key}")
                data[key] = row
        with path.with_suffix(".jsonl").open(encoding="utf-8") as f:
            for line in f:
                pool = json.loads(line)
                key = pool["seed"], pool["reset"]
                require(key not in first, f"Duplicate pool {key}")
                first[key] = pool
    require(set(data) == {(b, m) for b in blocks for m in ARMS}, "Wrong episode grid")
    require(set(first) == set(blocks), "Wrong pool grid")
    return data, first


def validate(data, first, blocks=BLOCKS):
    reached = 0
    for b in blocks:
        seed, reset = b
        ref = data[b, "iql"]
        start = int(np.random.default_rng([114, reset]).integers(5, 25))
        pool = first[b]["data"]
        require((ref["length"] > start) == (pool is not None) and first[b]["start"] == start,
                f"Wrong first event {b}")
        crit = dict(fqe=seed, local_fqe=seed, next=43 + (seed-43+1) % 3, prev=43 + (seed-43+2) % 3)
        indices = {}
        if pool is not None:
            reached += 1
            scores = first[b]["scores"]
            require(set(scores) == set(map(str, SEEDS)), f"Missing critic {b}")
            chosen = {s: check_pool(b, dict(pool, q=scores[str(s)]), start) for s in SEEDS}
            indices = chosen[seed].copy()
            for key in ("next", "prev"):
                indices[key] = chosen[crit[key]]["local_fqe"]
        for arm in ARMS:
            row = data[b, arm]
            n = row["length"]
            require(row["prefix_hash"] == ref["prefix_hash"] and row["start"] == start, f"Prefix {b}")
            require(row["period"] == (-1 if arm == "iql" else 5), f"Period {b}")
            require(1 <= n <= 1000 and row["terminated"] in (0, 1) and row["truncated"] == int(n == 1000)
                    and (row["terminated"] or row["truncated"]), f"End {b}")
            require(row["window_steps"] == max(0, min(80, n - start)), f"Window {b}")
            require(row["critic"] == crit.get(arm, -1), f"Critic mismatch {b} {arm}")
            count = 0 if arm == "iql" or n <= start else (n - start + 4) // 5
            require(row["count"] == count and row["first_index"] == indices.get(arm, -1),
                    f"Intervention mismatch {b} {arm}")
            if not count:
                require(row["total"] == ref["total"] and row["distance_sum"] == 0, f"Control {b}")
    return reached


def summarize(data, out):
    def matrix(method, key="total"):
        return np.array([data[b, method][key] for b in BLOCKS]).reshape(len(SEEDS), -1)

    def compare(diff):
        draws = weights @ diff.mean(axis=0)
        lo99, lo95, hi95, hi99 = np.quantile(draws, [0.005, 0.025, 0.975, 0.995])
        return dict(delta=diff.mean(), lo95=lo95, hi95=hi95, lo99=lo99, hi99=hi99,
                    **{f"delta_s{seed}": diff[i].mean() for i, seed in enumerate(SEEDS)})

    rng = np.random.default_rng(114270)
    weights = rng.multinomial(len(RESETS), np.full(len(RESETS), 1 / len(RESETS)), size=DRAWS)
    weights = weights.astype(float) / len(RESETS)
    totals = {m: matrix(m) for m in ARMS}
    totals["other_mean"] = (totals["next"] + totals["prev"]) / 2.0
    results, by_seed, contrasts = [], [], []
    for m in ARMS:
        length, counts = matrix(m, "length"), matrix(m, "count")
        results.append(dict(method=m, episodes=length.size, mean_return=totals[m].mean(),
                            mean_length=length.mean(), total_count=counts.sum(),
                            rate=counts.sum()/length.sum(),
                            mean_l2=matrix(m, "distance_sum").sum()/max(1, counts.sum()),
                            time_limits=matrix(m, "truncated").sum()))
        for i, seed in enumerate(SEEDS):
            by_seed.append(dict(seed=seed, method=m, critic=data[(seed, RESETS[0]), m]["critic"],
                                episodes=len(RESETS), mean_return=totals[m][i].mean(),
                                mean_length=length[i].mean(), delta_iql=(totals[m][i]-totals["iql"][i]).mean()))
    for m in CONTROLS:
        contrasts.append(dict(method="local_fqe", reference=m, ref_mean=totals[m].mean(),
                              **compare(totals["local_fqe"] - totals[m])))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("confirm_summary", results), ("confirm_by_seed", by_seed),
                       ("confirm_contrasts", contrasts)]:
        write_csv(out / (name + ".csv"), rows)
    for r in contrasts:
        print(f"vs {r['reference']:15} {r['delta']:+.2f} simultaneous family (99% per interval) "
              f"[{r['lo99']:.2f}, {r['hi99']:.2f}]")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data, first = load(args.raw)
    reached = validate(data, first)
    print(f"Validated {len(data)} complete paired episodes, {reached} initial pools")
    summarize(data, args.out)


if __name__ == "__main__":
    main()
