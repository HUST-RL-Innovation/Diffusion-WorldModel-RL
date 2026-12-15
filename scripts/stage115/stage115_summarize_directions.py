"""Validate first choices and summarize the fresh matched-radius follow-up."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from stage115_summarize import TARGETS, check, paired, weights

ARMS = ("iql", "local_fqe", "local_random", "sphere_fqe", "sphere_random")


def validate(record):
    seed, reset = record["target"], record["reset"]
    start = int(np.random.default_rng([114, reset]).integers(5, 25))
    first, rows = record["first"], record["results"]
    check(set(rows) == set(ARMS) and start == record["start"], "Incorrect grid")
    ref = rows["iql"]
    check((ref["length"] > start) == (first is not None), "Unmatched start")
    if first:
        base, pool, sphere = (np.asarray(first[k]) for k in ("baseline", "pool", "sphere"))
        near = np.asarray(first["near"])
        radii = np.linalg.norm(pool - base, axis=1)
        check(pool.shape == (32, base.size) and sphere.shape == (4, base.size), "Invalid action shapes")
        check(np.max(np.abs(sphere)) <= 1 and np.max(np.abs(pool)) <= 1, "Infeasible action")
        check(len(set(near)) == 4 and np.allclose(radii[near], np.sort(radii)[:4]), "Invalid near set")
        check(np.max(np.abs(radii[near] - np.linalg.norm(sphere - base, axis=1))) < 1e-5,
              "Unmatched radii")
        rank = int(np.random.default_rng([seed, reset, 114]).integers(32, size=1000)[start] % 4)
        check(first["rank"] == rank, "Unexpected random rank")
        for kind in ("local", "sphere"):
            scores = first[f"{kind}_q"]
            check(len(scores) == 4 and np.isfinite(scores).all(), "Invalid scores")
            check(rows[f"{kind}_fqe"]["choices"][0] == np.argmax(scores), "FQE choice")
            check(rows[f"{kind}_random"]["choices"][0] == rank, "Uniform choice")
    for method, row in rows.items():
        n = row["length"]
        check(1 <= n <= 1000 and row["truncated"] == (n == 1000)
              and (row["terminated"] or row["truncated"]), "Missing episode ending")
        expected = 0 if method == "iql" else max(0, (n - start + 4) // 5)
        check(row["prefix"] == ref["prefix"] and 0 <= row["max_error"] < 1e-5, "Prefix or radius")
        check(len(row["choices"]) == len(row["distances"]) == expected, "Intervention frequency")
        check(all(0 <= x < 4 for x in row["choices"]) and np.isfinite([row["total"], *row["distances"]]).all(),
              "Invalid rollout")
        if first is None:
            check(row["total"] == ref["total"], "Early return mismatch")
        elif method != "iql":
            check(np.isclose(row["distances"][0], radii[near[row["choices"][0]]]), "Choice distance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    means, comparisons = [], []
    for task, base in (("walker", 310000), ("hopper", 320000)):
        entries = {}
        paths = sorted(args.raw.glob(f"direction_evaluate_{task}_*.jsonl.gz"))
        check(len(paths) == 24, f"Wrong shard count in {task}")
        for path in paths:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    entry = json.loads(line)
                    key = entry["target"], entry["reset"]
                    check(key not in entries, f"Repeated {key}")
                    validate(entry)
                    entries[key] = entry
        keys = [(s, r) for s in TARGETS for r in range(base, base + 96)]
        check(set(entries) == set(keys), "Wrong coverage")
        totals = {}
        for method in ARMS:
            rows = [entries[k]["results"][method] for k in keys]
            values = np.array([r["total"] for r in rows]).reshape(len(TARGETS), 96)
            totals[method] = values
            means.append(dict(task=task, method=method, episodes=values.size,
                              reached=sum(entries[k]["first"] is not None for k in keys),
                              mean_return=values.mean(), mean_length=np.mean([r["length"] for r in rows]),
                              max_radius_error=max(r["max_error"] for r in rows),
                              **{f"return_s{s}": v.mean() for s, v in zip(TARGETS, values)}))
        fqe = totals["local_fqe"] - totals["sphere_fqe"]
        uniform = totals["local_random"] - totals["sphere_random"]
        samples = weights(96, base + 115)
        for name, delta in {
            "direction_fqe": fqe, "direction_random": uniform, "direction_interaction": fqe - uniform,
            "local_minus_iql": totals["local_fqe"] - totals["iql"]
        }.items():
            comparisons.append(paired(task, name, delta, samples, "direction", 8))
        comparisons.append(paired(task, "sphere_minus_iql", totals["sphere_fqe"] - totals["iql"],
                                  samples, "descriptive", 1))
        print(f"Verified {task}: {len(entries) * len(ARMS)} complete matched-radius episodes")
    args.out.mkdir(exist_ok=True, parents=True)
    for name, rows in (("direction_means", means), ("direction_contrasts", comparisons)):
        with (args.out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
