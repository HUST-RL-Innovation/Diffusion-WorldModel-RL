"""Summarize same-pool Walker2d scoring with paired shared-reset intervals."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


POOL_SIZE = 32
CONTINUATIONS = ("td3bc", "iql")
SCORE_COLUMNS = {
    "original": "score_td3bc_td3bc",
    "td3bc_actor_iql_q": "score_td3bc_iql",
    "iql_actor_td3bc_q": "score_iql_td3bc",
    "iql_actor_iql_q": "score_iql_iql",
    "td3bc_q_only": "score_q_td3bc",
    "iql_q_only": "score_q_iql",
}
MATCHED_WORLD = {"td3bc": "original", "iql": "iql_actor_iql_q"}
MATCHED_Q = {"td3bc": "td3bc_q_only", "iql": "iql_q_only"}
METHODS = (*SCORE_COLUMNS, "nearest_own_actor", "uniform", "pool_oracle", "direct_control",
           "matched_world_abstain", "matched_q_abstain")
METRICS = ("gain_80", "delta_vs_original_80", "pool_oracle_minus_selected_80",
           "positive_gain_rate", "intervention_rate", "differs_from_original_rate")
CONTRASTS = ("iql_actor_at_td3bc_q", "iql_q_at_td3bc_actor", "iql_actor_at_iql_q", "iql_q_at_iql_actor",
             "iql_actor_and_q", "actor_q_interaction")


def read_states(paths):
    states = defaultdict(dict)
    for path in paths:
        with path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                key = (row.get("split") or "fresh", row["group"], int(row["seed"]),
                       int(row["reset_seed"]), int(row["step"]))
                arm = states[key].setdefault(row["continuation"], {})
                index = int(row["candidate_index"])
                if index in arm:
                    raise ValueError(f"Duplicate candidate {index} for {key}, {row['continuation']}")
                arm[index] = row
    if not states:
        raise ValueError("No branch records were loaded")
    return states


def parse_pool(key, by_continuation):
    if set(by_continuation) != set(CONTINUATIONS):
        raise ValueError(f"Missing or unexpected continuation at {key}")
    for arm in by_continuation.values():
        if set(arm) != {-1, *range(POOL_SIZE)}:
            raise ValueError(f"Incomplete or unexpected candidate pool at {key}")
    first, other = (by_continuation[p] for p in CONTINUATIONS)
    shared_fields = ("first_action", *SCORE_COLUMNS.values())
    for index in range(POOL_SIZE):
        for field in shared_fields:
            if first[index][field] != other[index][field]:
                raise ValueError(f"Unmatched {field} at {key}, candidate {index}")
    actions = np.asarray([json.loads(first[index]["first_action"]) for index in range(POOL_SIZE)], dtype=float)
    scores = {method: np.asarray([float(first[index][column]) for index in range(POOL_SIZE)])
              for method, column in SCORE_COLUMNS.items()}
    if actions.ndim != 2 or not np.isfinite(actions).all() or not all(np.isfinite(x).all() for x in scores.values()):
        raise ValueError(f"Malformed actions or nonfinite candidate scores at {key}")
    return actions, scores


def evaluate_arm(key, continuation, k, arm, actions, scores):
    baseline = float(arm[-1]["return_80"])
    baseline_action = np.asarray(json.loads(arm[-1]["first_action"]), dtype=float)
    gains = np.asarray([float(arm[i]["return_80"]) for i in range(k)]) - baseline
    if baseline_action.shape != actions.shape[1:] or not np.isfinite(baseline_action).all() or not np.isfinite(gains).all():
        raise ValueError(f"Invalid branch returns or baseline action at {key}, {continuation}")
    picked = {method: int(score[:k].argmax()) for method, score in scores.items()}
    original = picked["original"]
    oracle = int(gains.argmax())
    picked.update(nearest_own_actor=int(np.linalg.norm(actions[:k] - baseline_action, axis=1).argmin()),
                  uniform=None, pool_oracle=oracle, direct_control=-1)
    gate_methods = {"matched_world_abstain": MATCHED_WORLD[continuation],
                    "matched_q_abstain": MATCHED_Q[continuation]}
    for gated, scorer in gate_methods.items():
        candidate = picked[scorer]
        baseline_score = float(arm[-1][SCORE_COLUMNS[scorer]])
        if not np.isfinite(baseline_score):
            raise ValueError(f"Invalid {scorer} baseline score at {key}, {continuation}")
        picked[gated] = candidate if scores[scorer][candidate] > baseline_score else -1

    records = []
    for method in METHODS:
        index = picked[method]
        if index is None:
            gain, positive = float(gains.mean()), float(np.mean(gains > 0))
            intervention, changed = 1.0, 1.0 - 1.0 / k
        else:
            gain = float(gains[index]) if index >= 0 else 0.0
            positive, intervention, changed = float(gain > 0), float(index >= 0), float(index != original)
        records.append({
            "method": method, "selected_index": "" if index is None else index, "baseline_return_80": baseline,
            "gain_80": gain, "delta_vs_original_80": gain - float(gains[original]),
            "pool_oracle_minus_selected_80": float(gains[oracle]) - gain, "positive_gain_rate": positive,
            "intervention_rate": intervention, "differs_from_original_rate": changed,
        })

    control = float(gains[original])
    critic_only = float(gains[picked["td3bc_actor_iql_q"]])
    actor_only = float(gains[picked["iql_actor_td3bc_q"]])
    joint = float(gains[picked["iql_actor_iql_q"]])
    contrasts = (actor_only - control, critic_only - control, joint - critic_only, joint - actor_only,
                 joint - control, joint - critic_only - actor_only + control)
    return records, contrasts


def bootstrap_records(metadata, observations, resamples, bootstrap_seed):
    """Keep model checkpoints fixed and weight all states in each resampled reset together."""
    seeds = sorted({row["seed"] for row in metadata})
    resets = sorted({row["reset_seed"] for row in metadata})
    model_index = {value: i for i, value in enumerate(seeds)}
    reset_index = {value: i for i, value in enumerate(resets)}
    counts = np.zeros((len(seeds), len(resets)), dtype=int)
    sums = np.zeros((*counts.shape, observations.shape[1]))
    for row, values in zip(metadata, observations):
        i, j = model_index[row["seed"]], reset_index[row["reset_seed"]]
        counts[i, j] += 1
        sums[i, j] += values
    seed_means = sums.sum(axis=1) / counts.sum(axis=1)[:, None]
    if len(resets) < 2:
        return seed_means, None, seeds, resets, counts
    rng = np.random.default_rng(bootstrap_seed)
    weights = rng.multinomial(len(resets), [1.0 / len(resets)] * len(resets), size=resamples)
    denominators = weights @ counts.T
    valid = (denominators > 0).all(axis=1)
    if not valid.any():
        return seed_means, None, seeds, resets, counts
    means = np.einsum("br,mrd->bmd", weights[valid], sums)
    means /= denominators[valid, :, None]
    return seed_means, means.mean(axis=1), seeds, resets, counts


def interval(samples):
    return tuple(float(q) for q in np.quantile(samples, (0.025, 0.975))) if samples is not None and len(samples) else ("", "")


def summarize_bucket(bucket, label, resamples, bootstrap_seed):
    metadata, records, contrasts = zip(*bucket)
    method_metrics = np.asarray([[[record[metric] for metric in METRICS] for record in state] for state in records])
    observed = np.column_stack((method_metrics.reshape(len(bucket), -1), contrasts))
    means, draws, seeds, resets, counts = bootstrap_records(metadata, observed, resamples, bootstrap_seed)
    method_count = len(METHODS) * len(METRICS)
    mean_methods = means[:, :method_count].reshape(len(seeds), len(METHODS), len(METRICS))
    mean_original_regret = float(mean_methods[:, 0, METRICS.index("pool_oracle_minus_selected_80")].mean())
    context = {**label, "n_states": len(bucket), "n_model_seeds": len(seeds),
               "n_shared_reset_blocks": len(resets), "bootstrap_draws_retained": 0 if draws is None else len(draws)}

    summary = []
    seed_summary = []
    for i, method in enumerate(METHODS):
        for j, metric in enumerate(METRICS):
            col = i * len(METRICS) + j
            low, high = interval(None if draws is None else draws[:, col])
            summary.append({**context, "method": method, "metric": metric,
                            "mean": float(means[:, col].mean()), "ci_low": low, "ci_high": high})
            for model, seed in enumerate(seeds):
                seed_summary.append({**label, "method": method, "metric": metric, "seed": seed,
                                     "n_states": int(counts[model].sum()),
                                     "n_reset_blocks": int(np.count_nonzero(counts[model])), "mean": float(means[model, col])})
        if mean_original_regret > 1e-8:
            gain_col = i * len(METRICS) + METRICS.index("delta_vs_original_80")
            values = None
            if draws is not None:
                original_regret = draws[:, METRICS.index("pool_oracle_minus_selected_80")]
                valid = original_regret > 1e-8
                values = draws[valid, gain_col] / original_regret[valid]
            low, high = interval(values)
            summary.append({**context, "method": method, "metric": "fraction_original_pool_gap_closed",
                            "mean": float(means[:, gain_col].mean()) / mean_original_regret, "ci_low": low, "ci_high": high})

    paired = []
    for i, contrast in enumerate(CONTRASTS):
        col = method_count + i
        low, high = interval(None if draws is None else draws[:, col])
        paired.append({**context, "contrast": contrast, "mean_delta_80": float(means[:, col].mean()),
                       "ci_low": low, "ci_high": high})
    return summary, seed_summary, paired


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_primary(summary):
    for row in summary:
        if row["group"] != "all_visited" or row["continuation"] != "iql" or row["k"] != POOL_SIZE:
            continue
        if (row["method"], row["metric"]) not in {
            ("original", "gain_80"), ("iql_actor_iql_q", "gain_80"),
            ("iql_actor_iql_q", "delta_vs_original_80"), ("iql_actor_iql_q", "fraction_original_pool_gap_closed"),
            ("iql_q_only", "gain_80"), ("nearest_own_actor", "gain_80"), ("pool_oracle", "gain_80"),
            ("matched_world_abstain", "gain_80"), ("matched_world_abstain", "intervention_rate"),
            ("matched_q_abstain", "gain_80"), ("matched_q_abstain", "intervention_rate"),
        }:
            continue
        ci = f" [{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]" if row["ci_low"] != "" else ""
        print(f"{row['split']} IQL K={row['k']} {row['method']} {row['metric']}: {row['mean']:+.3f}{ci}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Resampling conditions on fixed model checkpoints. IQL scores use its native expectile-trained critics. "
        "They are distinct from independent fitted Q evaluation of the deployed IQL policy. "
        "Abstention selects the direct-control branch unless predicted candidate score is strictly higher. "
        "Uniform selection uses its exact expectation over the same pool. The pool oracle excludes the direct action."))
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--candidate-counts", nargs="+", type=int, default=[POOL_SIZE], choices=(4, POOL_SIZE))
    parser.add_argument("--resamples", type=int, default=20000)
    parser.add_argument("--bootstrap-seed", type=int, default=112)
    args = parser.parse_args()
    if args.resamples < 1:
        parser.error("--resamples must be positive")

    states = read_states(args.inputs)
    non_initial = {split for split, _, _, _, step in states if step > 0}
    buckets = defaultdict(list)
    state_rows = []
    for key, arms in sorted(states.items()):
        split, group, seed, reset_seed, step = key
        actions, scores = parse_pool(key, arms)
        metadata = {"seed": seed, "reset_seed": reset_seed, "step": step}
        for continuation, arm in sorted(arms.items()):
            for k in sorted(set(args.candidate_counts)):
                records, contrasts = evaluate_arm(key, continuation, k, arm, actions, scores)
                buckets[split, group, continuation, k].append((metadata, records, contrasts))
                if step > 0 or split not in non_initial:
                    buckets[split, "all_visited", continuation, k].append((metadata, records, contrasts))
                for record in records:
                    state_rows.append({"split": split, "group": group, "continuation": continuation, "k": k,
                                       **metadata, **record})

    summary, seed_summary, contrasts = [], [], []
    for (split, group, continuation, k), bucket in sorted(buckets.items()):
        label = {"split": split, "group": group, "continuation": continuation, "k": k}
        group_summary, seeds, paired = summarize_bucket(bucket, label, args.resamples, args.bootstrap_seed)
        summary.extend(group_summary)
        seed_summary.extend(seeds)
        contrasts.extend(paired)
    names = {"matched_summary.csv": summary, "seed_summary.csv": seed_summary, "state_summary.csv": state_rows,
             "contrasts.csv": contrasts}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if any((args.out_dir / name).exists() for name in names):
        raise FileExistsError(f"Summary files already exist in {args.out_dir}")
    for name, rows in names.items():
        write_csv(args.out_dir / name, rows)
    print(f"Summarized {len(states)} matched states in {len(buckets)} conditions into {args.out_dir}")
    print_primary(summary)


if __name__ == "__main__":
    main()
