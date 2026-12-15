"""Check the Stage 11.5 raw grids and regenerate paired tables using NumPy only."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

TARGETS = (46, 47, 48)
BASE = {"walker": 290000, "hopper": 300000}
CORE = ("iql", "nearest", "prefix_random", "local_random", "prefix_fqe", "full_fqe", "local_fqe")
REFITS = tuple(f"refit_s{source}_f{seed}" for source in (43, 44, 45) for seed in (101, 102, 103))
N = 144
DRAWS = 20000


def check(condition, error):
    if not condition:
        raise ValueError(error)


def read_grid(raw, task, prefix):
    data = {}
    paths = sorted(raw.glob(f"{prefix}_{task}_s*_r*.jsonl.gz"))
    check(len(paths) == 36, f"Wrong shard count for {task}/{prefix}")
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line)
                key = (entry["target"], entry["reset"])
                check(key not in data, f"Duplicate {key}")
                data[key] = entry
    return data


def check_record(task, key, entry, arms):
    seed, reset = key
    start = int(np.random.default_rng([114, reset]).integers(5, 25))
    check(entry["start"] == start, f"Start {key}")
    results, first = entry["results"], entry["first"]
    check(set(results) == set(arms), f"Arms {key}")
    control = results["iql"]
    check((control["length"] > start) == (first is not None), f"Coverage {key}")
    choices = {}
    if first:
        saved = first["inputs"]
        pool = np.asarray(saved["pool"], dtype=np.float32)
        base = np.asarray(saved["baseline"], dtype=np.float32)
        dim = 6 if task == "walker" else 3
        check(pool.shape == (32, dim) and base.shape == (dim,), f"Action shape {key}")
        check(np.isfinite(base).all() and (np.abs(pool) <= 1).all(), f"Action bounds {key}")
        d2 = np.square(pool - base).sum(axis=1)
        near = np.asarray(saved["near"])
        check(near.shape == (4,) and len(set(near)) == 4 and np.all((0 <= near) & (near < 32))
              and np.allclose(d2[near], np.sort(d2)[:4], rtol=1e-6, atol=1e-8), f"Local set {key}")
        rank = int(np.random.default_rng([seed, reset, 114]).integers(32, size=1000)[start] % 4)
        noise = np.random.default_rng([seed, reset]).integers(0, np.iinfo(np.int64).max, 1000)[start]
        check(saved["rank"] == rank and saved["noise"] == noise, f"Noise {key}")
        choices.update(nearest=near[0], prefix_random=rank, local_random=near[rank])
        check(set(first["scores"]) == {"matched", *set(arms).difference(CORE)}, f"Scorers {key}")
        for name, values in first["scores"].items():
            values = np.asarray(values)
            check(values.shape == (32,) and np.isfinite(values).all(), f"Q {key}")
            if name == "matched":
                choices.update(prefix_fqe=values[:4].argmax(), full_fqe=values.argmax(),
                               local_fqe=near[values[near].argmax()])
            else:
                choices[name] = near[values[near].argmax()]
    for name, row in results.items():
        length = row["length"]
        check(1 <= length <= 1000 and (row["terminated"] or row["truncated"])
              and row["truncated"] == (length == 1000), f"Episode ending {key}/{name}")
        check(row["prefix"] == control["prefix"] and len(row["prefix"]) == 64, f"Prefix {key}")
        count = 0 if name == "iql" else max(0, (length - start + 4) // 5)
        indices, distances = row["indices"], row["distances"]
        check(count == len(indices) == len(distances) and all(0 <= i < 32 for i in indices),
              f"Interventions {key}/{name}")
        check(np.isfinite([row["total"], row["window"], *distances]).all()
              and all(d >= 0 for d in distances), f"Invalid values {key}/{name}")
        if name != "iql" and first:
            check(count > 0 and indices[0] == choices[name]
                  and np.isclose(distances[0] ** 2, d2[indices[0]]), f"First action {key}/{name}")
        if not first:
            check(row["total"] == control["total"], f"Early termination {key}")


def weights(size, seed):
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(size, np.full(size, 1 / size), size=DRAWS)
    return draws.astype(float) / size


def paired(task, name, diff, samples, family, tests, targets=TARGETS):
    avg = diff.mean(axis=0)
    draws = samples @ avg
    q = 0.025 / tests
    low, high, lo95, hi95 = np.quantile(draws, [q, 1 - q, 0.025, 0.975])
    return dict(task=task, contrast=name, family=family, resets=len(avg), delta=avg.mean(),
                lo95=lo95, hi95=hi95, interval=1 - 2 * q, lo=low, hi=high,
                **{f"delta_s{s}": row.mean() for s, row in zip(targets, diff)})


def summarize(task, arms, data, keys, tables):
    totals = {}
    for method in arms:
        rows = [data[k]["results"][method] for k in keys]
        values = np.array([row["total"] for row in rows]).reshape(len(TARGETS), N)
        totals[method] = values
        lengths = np.array([row["length"] for row in rows])
        counts = np.array([len(row["indices"]) for row in rows])
        tables["summary"].append(dict(
            task=task, method=method, episodes=values.size, mean_return=values.mean(),
            mean_length=lengths.mean(), intervention_rate=counts.sum()/lengths.sum(),
            mean_l2=sum(sum(row["distances"]) for row in rows) / max(1, counts.sum())))
        for i, seed in enumerate(TARGETS):
            delta = values[i] - totals["iql"][i]
            tables["by_seed"].append(dict(
                task=task, target=seed, method=method, n=N, mean_return=values[i].mean(),
                delta_iql=delta.mean(), wins=int((delta > 0).sum()), ties=int((delta == 0).sum()),
                median_delta=np.median(delta)))
    local = totals["local_fqe"]
    gain = local - totals["local_random"]
    samples = weights(N, BASE[task] + 115)
    main = {
        "local_minus_local_random": gain,
        "local_minus_prefix_fqe": local - totals["prefix_fqe"],
        "local_minus_iql": local - totals["iql"],
        "ranking_interaction": gain - (totals["prefix_fqe"] - totals["prefix_random"]),
    }
    for name, diff in main.items():
        tables["contrasts"].append(paired(task, name, diff, samples, "primary", 8))
    for name, diff in {
        "local_minus_nearest": local - totals["nearest"],
        "local_minus_full": local - totals["full_fqe"],
        "full_minus_prefix_fqe": totals["full_fqe"] - totals["prefix_fqe"],
        "local_random_minus_prefix_random": totals["local_random"] - totals["prefix_random"],
    }.items():
        tables["contrasts"].append(paired(task, name, diff, samples, "descriptive", 1))
    if task == "walker":
        historical = totals["historical45"]
        source45 = np.mean([totals[m] for m in REFITS if "s45_" in m], axis=0)
        others = np.mean([totals[m] for m in REFITS if "s45_" not in m], axis=0)
        for name, diff in {
            "historical45_minus_iql": historical - totals["iql"],
            "historical45_minus_local": historical - local,
            "refit45_minus_other_refits": source45 - others,
            "historical45_minus_refit45": historical - source45,
        }.items():
            tables["transfer"].append(paired(task, name, diff, samples, "transfer", 4))


def diagnostic(values, scores, indices):
    returns, q = values[indices], scores[indices]
    left, right = np.triu_indices(len(indices), 1)
    comparable = returns[left] != returns[right]
    order = np.sign(returns[left] - returns[right]) * np.sign(q[left] - q[right])
    agreement = np.mean((1.0 + order[comparable]) / 2.0) if comparable.any() else np.nan
    return [returns.mean(), returns[q.argmax()], returns.max(), agreement]


def summarize_branches(task, data, branches, keys, tables):
    reached = {k for k in keys if data[k]["first"] is not None}
    check(set(branches) == reached, f"Incomplete branch grid for {task}")
    resets = [r for r in range(BASE[task], BASE[task] + N) if all((s, r) in reached for s in TARGETS)]
    check(len(resets) > 0, "No complete reset block")
    metrics = {"near": [], "prefix": [], "full": []}
    for seed, reset in sorted(reached):
        first = data[seed, reset]["first"]
        branch = branches[seed, reset]
        returns = np.array(branch["returns"]) - branch["baseline"]
        check(returns.shape == (32,) and np.isfinite(returns).all(), "Invalid branch returns")
        if reset not in resets:
            continue
        scores = np.array(first["scores"]["matched"])
        for label, indices in (("near", first["inputs"]["near"]), ("prefix", np.arange(4)),
                               ("full", np.arange(32))):
            metrics[label].append(diagnostic(returns, scores, indices))
    samples = weights(len(resets), BASE[task] + 1150)
    arrays = {}
    for label, rows in metrics.items():
        values = np.asarray(rows).reshape(len(TARGETS), len(resets), 4)
        arrays[label] = values
        uniform, selected, oracle, accuracy = np.moveaxis(values, 2, 0)
        tables["branch_means"].append(dict(
            task=task, candidates=label, reached=len(reached), complete_blocks=len(resets),
            uniform_vs_iql=uniform.mean(), selected_vs_iql=selected.mean(),
            oracle_vs_iql=oracle.mean(), headroom=(oracle - uniform).mean(),
            ranking_gain=(selected - uniform).mean(), pairwise_accuracy=np.nanmean(accuracy),
            states_with_pairs=int(np.isfinite(accuracy).sum())))
        tables["branch_contrasts"].append(paired(task, f"{label}_ranking_gain", selected - uniform,
                                                   samples, "diagnostic", 1))
    diff = arrays["near"] - arrays["prefix"]
    for name, delta in {"uniform_effect": diff[:, :, 0], "selected_effect": diff[:, :, 1],
                        "ranking_interaction": diff[:, :, 1] - diff[:, :, 0]}.items():
        tables["branch_contrasts"].append(paired(task, name, delta, samples, "diagnostic", 1))
    print(f"{task}: {len(reached)} first pools, {len(reached) * 33} branches, {len(resets)} complete blocks")


def version_sensitivity(raw, walker, tables):
    arms = CORE + ("historical45",)
    records = {"v4": {}, "v5": walker.copy()}
    paths = sorted(raw.glob("version_evaluate_*.jsonl.gz"))
    check(len(paths) == 84, "Wrong version shard count")
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line)
                version = entry["version"]
                key = entry["target"], entry["reset"]
                check(key not in records[version], f"Repeated version row {version}/{key}")
                check_record("walker", key, entry, arms)
                records[version][key] = entry
    resets = range(BASE["walker"], BASE["walker"] + N)
    expected = {(s, r) for s in (43, 44, *TARGETS) for r in resets}
    for grid in records.values():
        check(set(grid) == expected, "Incomplete version grid")
    samples = weights(N, 115400)
    for cohort, targets in (("original", (43, 44)), ("fresh", TARGETS)):
        effects = {}
        for version, grid in records.items():
            values = {}
            for name in arms:
                values[name] = np.array([[grid[s, r]["results"][name]["total"] for r in resets]
                                         for s in targets])
                tables["version_means"].append(dict(cohort=cohort, version=version, method=name,
                                                    episodes=values[name].size, mean_return=values[name].mean()))
            effects[version] = {
                "historical45_minus_iql": values["historical45"] - values["iql"],
                "historical45_minus_local": values["historical45"] - values["local_fqe"],
                "local_minus_iql": values["local_fqe"] - values["iql"],
                "local_minus_local_random": values["local_fqe"] - values["local_random"],
            }
        effects["v5_minus_v4"] = {name: value - effects["v4"][name] for name, value in effects["v5"].items()}
        for version, contrasts in effects.items():
            for name, delta in contrasts.items():
                result = paired(f"walker_{version}", name, delta, samples, "sensitivity", 1, targets)
                tables["versions"].append(dict(cohort=cohort, **result))
    print(f"Verified {len(paths) * 12 * len(arms)} supplemental version episodes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tables = {name: [] for name in ("summary", "by_seed", "contrasts", "transfer",
                                    "branch_means", "branch_contrasts", "versions", "version_means")}
    for task, base in BASE.items():
        arms = CORE + (("historical45",) + REFITS if task == "walker" else ())
        data = read_grid(args.raw, task, "evaluate")
        keys = [(s, r) for s in TARGETS for r in range(base, base + N)]
        check(set(data) == set(keys), f"Wrong episode grid for {task}")
        for key in keys:
            check_record(task, key, data[key], arms)
        print(f"{task}: verified {len(keys) * len(arms)} full episodes")
        summarize(task, arms, data, keys, tables)
        branches = read_grid(args.raw, task, "branches_evaluate")
        summarize_branches(task, data, branches, keys, tables)
        if task == "walker":
            version_sensitivity(args.raw, data, tables)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (args.out / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            fields = dict.fromkeys(key for row in rows for key in row)
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
