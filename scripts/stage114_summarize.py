"""Validate, pair and summarize the full Stage 11.4 experiment with NumPy."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import numpy as np

SEEDS = (43, 44, 45)
RESETS = range(260000, 260096)
RULES = ("fqe", "original", "uniform", "nearest", "local_fqe", "local_random")
PERIODS = (0, 80, 20, 5)
REF = ("iql", -1)
ARMS = [REF] + [(rule, p) for p in PERIODS for rule in RULES]
BLOCKS = [(s, r) for s in SEEDS for r in RESETS]
DRAWS = 20000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_runs(raw):
    data, pools = {}, {}
    for path in sorted(raw.glob("sparse_s*_r*.csv")):
        with path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                for col in ("seed", "reset", "period", "length", "start", "terminated", "truncated",
                            "first_index", "count", "window_steps"):
                    row[col] = int(row[col])
                for col in ("total", "window", "distance_sum"):
                    row[col] = float(row[col])
                    require(np.isfinite(row[col]), f"Nonfinite {col} in {path}")
                key = ((row["seed"], row["reset"]), (row["method"], row["period"]))
                require(key not in data, f"Duplicate episode {key}")
                data[key] = row
        with path.with_suffix(".jsonl").open(encoding="utf-8") as file:
            for line in file:
                obj = json.loads(line)
                key = obj["seed"], obj["reset"]
                require(key not in pools, f"Duplicate pool {key}")
                pools[key] = obj
    require(set(data) == {(block, arm) for block in BLOCKS for arm in ARMS}, "Wrong episode grid")
    require(set(pools) == set(BLOCKS), "Wrong first pools")
    return data, pools


def check_pool(block, pool, start):
    seed, reset = block
    scores, actions, actor, orig, dist = [np.array(pool[key]) for key in
                                         ("q", "pool", "baseline", "original", "sq_dist")]
    require(scores.shape == (33,) and actions.shape == (32, 6) and actor.shape == (6,)
            and orig.shape == dist.shape == (32,), f"Wrong candidate shapes {block}")
    require(all(np.isfinite(x).all() for x in [scores, actions, actor, orig, dist, pool["state"]]
                if isinstance(x, (list, np.ndarray))), f"Nonfinite pool {block}")
    require(np.allclose(dist, np.square(actions - actor).sum(1), rtol=1e-6, atol=1e-7),
            f"Distance mismatch {block}")
    rank = int(np.random.default_rng([seed, reset, 114]).integers(32, size=1000)[start])
    noise = int(np.random.default_rng([seed, reset]).integers(0, np.iinfo(np.int64).max, 1000)[start])
    require(rank == pool["rank"] and noise == pool["noise"], f"Unmatched noise {block}")
    near = np.argsort(dist, kind="stable")[:4]
    return dict(fqe=int(scores[:-1].argmax()), original=int(orig.argmax()), uniform=rank,
                nearest=int(near[0]), local_fqe=int(near[scores[near].argmax()]),
                local_random=int(near[rank % 4]))


def validate(data, pools):
    first = []
    for block in BLOCKS:
        seed, reset = block
        base = data[block, REF]
        start = int(np.random.default_rng([114, reset]).integers(5, 25))
        pool = pools[block]["data"]
        require((base["length"] > start) == (pool is not None) and pools[block]["start"] == start,
                f"Invalid starting time {block}")
        chosen = check_pool(block, pool, start) if pool else {}
        for arm in ARMS:
            rule, p = arm
            row = data[block, arm]
            n = row["length"]
            require(row["prefix_hash"] == base["prefix_hash"] and row["start"] == start,
                    f"Different prefix {block} {arm}")
            require(1 <= n <= 1000 and row["terminated"] in [0, 1] and row["truncated"] == int(n == 1000)
                    and (row["terminated"] or row["truncated"]), f"Invalid end {block} {arm}")
            require(row["window_steps"] == max(0, min(80, n - start)), f"Window {block} {arm}")
            expected = 0 if arm == REF or n <= start else 1 + ((n - start - 1) // p if p else 0)
            require(row["count"] == expected and row["first_index"] == chosen.get(rule, -1),
                    f"Intervention mismatch {block} {arm}")
            if not expected:
                require(row["total"] == base["total"] and row["distance_sum"] == 0, "Control mismatch")
            if p == 80:
                once = data[block, (rule, 0)]
                require(all(row[k] == once[k] for k in ["window", "window_steps", "window_hash"]),
                        f"Unpaired 80-step window {block} {arm}")
                if once["length"] <= start + 80:
                    require(once["total"] == row["total"], "Different returns before repeat")
            if p == 0 and pool:
                idx = chosen[rule]
                distance = float(np.sqrt(pool["sq_dist"][idx]))
                require(abs(distance - row["distance_sum"]) < 1e-6, f"Wrong action distance {block} {rule}")
                first.append(dict(seed=seed, reset=reset, start=start, method=rule, index=idx,
                                  distance=distance, predicted_gain=pool["q"][idx] - pool["q"][-1],
                                  delta_80=row["window"] - base["window"],
                                  delta_total=row["total"] - base["total"],
                                  steps_80=row["window_steps"], ref_steps_80=base["window_steps"]))
    return first


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def summarize(data, first, out):
    # The same reset draw applies jointly to all model seeds and paired methods.
    rng = np.random.default_rng(114260)
    weights = rng.multinomial(len(RESETS), np.full(len(RESETS), 1 / len(RESETS)), size=DRAWS)
    weights = weights.astype(float) / len(RESETS)

    def values(arm, col):
        return np.array([data[block, arm][col] for block in BLOCKS]).reshape(len(SEEDS), -1)

    def estimate(diff, primary=False):
        draws = weights @ diff.mean(0)
        lo, hi = np.quantile(draws, [0.025, 0.975])
        result = dict(delta=diff.mean(), lo95=lo, hi95=hi)
        if primary:
            result["lo9875"], result["hi9875"] = np.quantile(draws, [0.00625, 0.99375])
        else:
            result.update(lo9875="", hi9875="")
        return result

    runs, contrasts, seed_rows, windows = [], [], [], []
    for arm in ARMS:
        rule, p = arm
        total, lengths, count = [values(arm, col) for col in ("total", "length", "count")]
        delta = total - values(REF, "total")
        runs.append(dict(method=rule, period=p, episodes=total.size, mean_return=total.mean(),
                         mean_length=lengths.mean(), interventions=count.sum(),
                         rate=count.sum() / lengths.sum(),
                         mean_l2=values(arm, "distance_sum").sum() / max(1, count.sum()),
                         win_iql=(delta > 0).mean(), loss_iql=(delta < 0).mean(),
                         **estimate(delta, rule == "fqe" and p in (0, 80))))
        for i, seed in enumerate(SEEDS):
            seed_rows.append(dict(seed=seed, method=rule, period=p, episodes=len(RESETS),
                                  mean_return=total[i].mean(), delta_iql=delta[i].mean(),
                                  mean_length=lengths[i].mean()))
        if arm == REF:
            continue
        controls = [REF, ("original", p), ("nearest", p), ("uniform", p)]
        if rule == "local_fqe":
            controls.append(("local_random", p))
        if p:
            controls.append((rule, 0))
        for ref in controls:
            if arm == ref:
                continue
            primary = rule == "fqe" and p in (0, 80) and ref[0] in ("iql", "original")
            contrasts.append(dict(method=rule, period=p, reference=ref[0], ref_period=ref[1],
                                  primary=int(primary), **estimate(total - values(ref, "total"), primary)))
        if p == 0:
            events = [r for r in first if r["method"] == rule]
            positive = [r for r in events if r["predicted_gain"] > 0]
            windows.append(dict(method=rule, reached=len(events), positive_q=len(positive),
                                loss_80_if_positive=sum(r["delta_80"] < 0 for r in positive),
                                loss_total_if_positive=sum(r["delta_total"] < 0 for r in positive),
                                short_windows=sum(r["steps_80"] < 80 for r in events),
                                short_ref=sum(r["ref_steps_80"] < 80 for r in events),
                                **estimate(values(arm, "window") - values(REF, "window"))))
    require(sum(r["primary"] for r in contrasts) == 4, "Primary family size")
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("summary", runs), ("contrasts", contrasts), ("by_seed", seed_rows),
                       ("first_windows", windows), ("first_decisions", first)]:
        write_csv(out / (name + ".csv"), rows)
    print(f"validated {len(data)} complete episodes, {len(first)} first selections")
    for row in contrasts:
        if row["primary"]:
            print(dict(row))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data, pools = load_runs(args.raw)
    first = validate(data, pools)
    summarize(data, first, args.out)


if __name__ == "__main__":
    main()
