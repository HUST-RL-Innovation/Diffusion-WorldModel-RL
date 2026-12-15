"""Summarize the matched Walker2d audit using paired shared-reset blocks."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


GROUPS = {"td3bc_visited", "planner_visited"}
CONTINUATIONS = {"td3bc", "iql"}
METRICS = (
    "oracle_k4_minus_baseline", "oracle_k32_minus_baseline",
    "selected_k4_minus_baseline", "selected_k32_minus_baseline",
    "oracle_k4_minus_selected_k4", "oracle_k32_minus_selected_k32",
    "selected_k32_minus_selected_k4",
)


def require(condition, description):
    if not condition:
        raise ValueError(description)


def read_states(paths):
    states = defaultdict(dict)
    for path in paths:
        with path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                key = (row["group"], int(row["seed"]), int(row["reset_seed"]), int(row["step"]))
                name = row["continuation"]
                branches = states[key].setdefault(name, {})
                candidate = int(row["candidate_index"])
                require(candidate not in branches, f"Duplicate branch at {key}, {name}, {candidate}")
                branches[candidate] = row
    require(states, "No branch records were loaded")
    return states


def summarize_state(key, by_continuation):
    require(set(by_continuation) == CONTINUATIONS, f"Missing matched policy at {key}")
    for branches in by_continuation.values():
        require(set(branches) == {-1, *range(32)}, f"Incomplete candidate pool at {key}")
    first = by_continuation["td3bc"]
    second = by_continuation["iql"]
    for c in range(32):
        for field in ("first_action", "score", "picked_k4", "picked_k32", "trajectory_id", "state"):
            require(first[c][field] == second[c][field], f"Unmatched {field} at {key}, candidate {c}")
    scores = np.asarray([float(first[c]["score"]) for c in range(32)])
    p4, p32 = int(scores[:4].argmax()), int(scores.argmax())
    for k, chosen in ((4, p4), (32, p32)):
        require([c for c in range(32) if first[c][f"picked_k{k}"] == "1"] == [chosen],
                f"Recorded K={k} candidate does not match score at {key}")
    group, seed, reset, step = key
    for name, branches in sorted(by_continuation.items()):
        ref = float(branches[-1]["return_80"])
        values = np.asarray([float(branches[c]["return_80"]) for c in range(32)])
        require(np.isfinite(ref) and np.isfinite(values).all() and np.isfinite(scores).all(),
                f"Nonfinite reward or score at {key}")
        oracle4, oracle32 = float(values[:4].max()), float(values.max())
        selected4, selected32 = float(values[p4]), float(values[p32])
        yield {
            "group": group, "seed": seed, "reset_seed": reset, "step": step,
            "trajectory_id": branches[-1]["trajectory_id"], "continuation": name,
            "baseline_return": ref,
            "oracle_k4_minus_baseline": oracle4 - ref,
            "oracle_k32_minus_baseline": oracle32 - ref,
            "selected_k4_minus_baseline": selected4 - ref,
            "selected_k32_minus_baseline": selected32 - ref,
            "oracle_k4_minus_selected_k4": oracle4 - selected4,
            "oracle_k32_minus_selected_k32": oracle32 - selected32,
            "selected_k32_minus_selected_k4": selected32 - selected4,
        }


def paired_reset_interval(rows, n_boot, seed):
    """Keep all model seeds and resample common reset seeds jointly."""
    model_seeds = sorted({r["seed"] for r in rows})
    reset_seeds = sorted({r["reset_seed"] for r in rows})
    model_index = {x: i for i, x in enumerate(model_seeds)}
    reset_index = {x: i for i, x in enumerate(reset_seeds)}
    reward_sum = np.zeros((len(model_seeds), len(reset_seeds), len(METRICS)))
    state_count = np.zeros(reward_sum.shape[:2], dtype=int)
    for row in rows:
        i, j = model_index[row["seed"]], reset_index[row["reset_seed"]]
        reward_sum[i, j] += [row[m] for m in METRICS]
        state_count[i, j] += 1
    seed_means = reward_sum.sum(axis=1) / state_count.sum(axis=1)[:, None]
    if len(reset_seeds) < 2:
        available = np.full((2, len(METRICS)), np.nan)
        return seed_means, available, model_seeds, reset_seeds, state_count, 0
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(reset_seeds), [1 / len(reset_seeds)] * len(reset_seeds), size=n_boot)
    denominators = weights @ state_count.T
    valid = (denominators > 0).all(axis=1)
    require(valid.any(), "No bootstrap sample contains states for every fixed model seed")
    means = np.einsum("br,mrd->bmd", weights[valid], reward_sum)
    means /= denominators[valid, :, None]
    interval = np.quantile(means.mean(axis=1), (0.025, 0.975), axis=0)
    return seed_means, interval, model_seeds, reset_seeds, state_count, int(valid.sum())


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=20000)
    parser.add_argument("--bootstrap-seed", type=int, default=114)
    args = parser.parse_args()
    if args.resamples < 1:
        parser.error("--resamples must be positive")
    states = read_states(args.inputs)
    state_rows = [row for key, values in sorted(states.items()) for row in summarize_state(key, values)]
    by_condition = defaultdict(list)
    for row in state_rows:
        by_condition[row["group"], row["continuation"]].append(row)
    require({group for group, _ in by_condition} == GROUPS, "Missing or unexpected audit groups")
    summary = []
    seed_summary = []
    for (group, continuation), rows in sorted(by_condition.items()):
        means, ci, seeds, resets, counts, valid = paired_reset_interval(rows, args.resamples, args.bootstrap_seed)
        for i, metric in enumerate(METRICS):
            summary.append({
                "group": group, "continuation": continuation, "metric": metric,
                "n_states": len(rows), "n_model_seeds": len(seeds), "n_shared_reset_blocks": len(resets),
                "n_model_seed_trajectories": int((counts > 0).sum()), "bootstrap_draws_retained": valid,
                "mean": float(means[:, i].mean()),
                "ci_low": float(ci[0, i]) if valid else "", "ci_high": float(ci[1, i]) if valid else "",
            })
            for j, seed in enumerate(seeds):
                seed_summary.append({
                    "group": group, "continuation": continuation, "metric": metric,
                    "seed": seed, "n_states": int(counts[j].sum()), "n_trajectories": int((counts[j] > 0).sum()),
                    "mean": float(means[j, i]),
                })
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "matched_summary.csv", summary)
    write_csv(args.out_dir / "seed_summary.csv", seed_summary)
    write_csv(args.out_dir / "state_summary.csv", state_rows)
    print(f"Summarized {len(states)} matched states and {len(by_condition)} group-policy conditions into {args.out_dir}")


if __name__ == "__main__":
    main()
