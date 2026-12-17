"""R06: select LF32/M8/LF12/LF8/M32/Pool8 from calibration shards."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

TASKS = ("walker", "hopper")
CAL_BASE = {"walker": 610000, "hopper": 620000}
MODELS = list(range(60, 84))
N_BATCH = 8
RESETS_PER_BATCH = 32
ARMS = ("B", "L", "F")


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def pick(order, scores):
    best = None; best_arm = None
    for arm in order:
        v = float(scores[arm])
        if best is None or v > best + 1e-12:
            best, best_arm = v, arm
    return best_arm


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args(argv)
    run = Path(args.run_dir); out = Path(args.out_dir) if args.out_dir else run / "summary"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((run / "raw").glob("cal_*.jsonl.gz"))
    assert len(files) == 768, len(files)
    vals = {}
    seen = set()
    for path in files:
        with gzip.open(path, "rt") as f:
            for line in f:
                z = json.loads(line)
                task, seed, reset = z["task"], int(z["seed"]), int(z["reset"])
                assert task in TASKS and seed in MODELS
                b = (reset - CAL_BASE[task]) // RESETS_PER_BATCH
                assert 0 <= b < N_BATCH and CAL_BASE[task] + b * 32 <= reset < CAL_BASE[task] + (b + 1) * 32
                assert set(z["arms"]) == set(ARMS)
                key = (task, seed, reset)
                assert key not in seen, key
                seen.add(key)
                vals[key] = {a: float(z["arms"][a]["return"]) for a in ARMS}
    assert len(seen) == 24 * 2 * 256
    arr = {}
    for task in TASKS:
        for seed in MODELS:
            for b in range(N_BATCH):
                resets = sorted(r for (t, s, r) in seen if t == task and s == seed and CAL_BASE[t] + b * 32 <= r < CAL_BASE[t] + (b + 1) * 32)
                assert len(resets) == 32
                arr[(task, seed, b)] = {a: np.asarray([vals[(task, seed, r)][a] for r in resets]) for a in ARMS}
    rows, pool_rows, cal_rows = [], [], []
    for task in TASKS:
        for seed in MODELS:
            for b in range(N_BATCH):
                a = arr[(task, seed, b)]
                for n in (8, 12, 32):
                    for arm in ARMS:
                        cal_rows.append({"task": task, "seed": seed, "batch": b, "n": n,
                                         "arm": arm, "mean": float(a[arm][:n].mean())})
                n32 = {arm: a[arm][:32].mean() for arm in ARMS}
                n8 = {arm: a[arm][:8].mean() for arm in ARMS}
                n12 = {arm: a[arm][:12].mean() for arm in ARMS}
                chosen = {
                    "LF32": pick(("L", "F"), n32),
                    "M8": pick(("B", "L", "F"), n8),
                    "LF12": pick(("L", "F"), n12),
                    "LF8": pick(("L", "F"), n8),
                    "M32": pick(("B", "L", "F"), n32),
                }
                for sel, arm in chosen.items():
                    rows.append({"task": task, "seed": seed, "batch": b, "selector": sel,
                                 "chosen": arm})
        for b in range(N_BATCH):
            means = {arm: float(np.mean([arr[(task, s, b)][arm][:8].mean() for s in MODELS])) for arm in ARMS}
            arm = pick(("B", "L", "F"), means)
            pool_rows.append({"task": task, "batch": b, "chosen": arm, **{f"mean_{a}": means[a] for a in ARMS}})
    with (out / "choices.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["task", "seed", "batch", "selector", "chosen"]); w.writeheader(); w.writerows(rows)
    with (out / "pool8_choices.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pool_rows[0])); w.writeheader(); w.writerows(pool_rows)
    with (out / "calibration_means.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cal_rows[0])); w.writeheader(); w.writerows(cal_rows)
    summary = {"models_per_task": 24, "batches": 8, "resets_per_batch": 32,
               "calibration_episodes": 24 * 2 * 8 * 32 * 3,
               "selectors": ["LF32", "M8", "LF12", "LF8", "M32", "Pool8"],
               "tie_orders": {"LF32": "L,F", "M8": "B,L,F", "LF12": "L,F", "LF8": "L,F", "M32": "B,L,F"},
               "files": {"choices.csv": sha256(out / "choices.csv"),
                          "pool8_choices.csv": sha256(out / "pool8_choices.csv"),
                          "calibration_means.csv": sha256(out / "calibration_means.csv")},
               "code_sha256": sha256(Path(__file__))}
    (out / "selection_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "choices.sha256").write_text(
        f"{summary['files']['choices.csv']}  choices.csv\n"
        f"{summary['files']['pool8_choices.csv']}  pool8_choices.csv\n"
        f"{summary['files']['calibration_means.csv']}  calibration_means.csv\n"
        f"{summary['code_sha256']}  select.py\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
