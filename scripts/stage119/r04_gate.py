"""R04 old-group gate: chosen L/F assignment vs frequency-preserving shuffle."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

TASKS = ("hopper", "walker")
RANGES = {
    "walker": {"test": (500000, 500127), "deploy": (580000, 580127)},
    "hopper": {"test": (510000, 510127), "deploy": (590000, 590127)},
}


def read_batch(base: Path, task: str, batch: str):
    if batch == "test":
        files = sorted((base / "raw").glob("test_*.jsonl.gz"))
    else:
        files = sorted((base / "repeat/raw").glob("deploy_*.jsonl.gz"))
    lo, hi = RANGES[task][batch]
    out = {}
    for path in files:
        with gzip.open(path, "rt") as f:
            for line in f:
                z = json.loads(line)
                if z.get("task") != task or not (lo <= z["reset"] <= hi):
                    continue
                key = (int(z["seed"]), int(z["reset"]))
                arms = z.get("arms", {})
                if not all(a in arms for a in ("B", "L", "F")):
                    continue
                out[key] = {a: float(arms[a].get("value", arms[a].get("return"))) for a in ("B", "L", "F")}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-run", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args(argv)
    base = Path(args.base_run)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    preds = {}
    with open(args.predictions, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            preds.setdefault(row["task"], {})[int(row["seed"])] = row
    rows, gates = [], {}
    resets = {task: {b: list(range(RANGES[task][b][0], RANGES[task][b][1] + 1))
                     for b in ("test", "deploy")} for task in TASKS}
    for task in TASKS:
        choice = {int(s): p["choose_wq"] for s, p in preds[task].items()}
        assert len(choice) == 8
        for batch in ("test", "deploy"):
            data = read_batch(base, task, batch)
            values = {}
            for seed in range(52, 60):
                vals = [data[(seed, r)][choice[seed]] for r in resets[task][batch]]
                values[seed] = vals
            # Per seed means for each arm in this batch.
            arm_means = {}
            for seed in range(52, 60):
                for arm in ("L", "F"):
                    arm_means[(seed, arm)] = sum(data[(seed, r)][arm] for r in resets[task][batch]) / len(resets[task][batch])
            matched = sum(sum(values[s]) / len(values[s]) for s in range(52, 60)) / 8
            p_l = sum(1 for s in range(52, 60) if choice[s] == "L") / 8
            p_f = 1.0 - p_l
            mean_l = sum(arm_means[(s, "L")] for s in range(52, 60)) / 8
            mean_f = sum(arm_means[(s, "F")] for s in range(52, 60)) / 8
            shuffle = p_l * mean_l + p_f * mean_f
            delta = matched - shuffle
            row = {
                "task": task, "batch": batch, "n_resets": len(resets[task][batch]),
                "p_L": p_l, "p_F": p_f,
                "matched": matched, "shuffle": shuffle, "delta": delta,
                "mean_L": mean_l, "mean_F": mean_f,
                "choices": "".join(choice[s] for s in range(52, 60)),
            }
            rows.append(row)
            if task == "hopper":
                gates[batch] = {
                    "both_L_and_F": bool(0 < p_l < 1),
                    "delta_positive": bool(delta > 0),
                    "delta": delta,
                }
    with (out / "gate.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    hopper_gate = bool(all(gates[b]["both_L_and_F"] and gates[b]["delta_positive"] for b in ("test", "deploy")))
    result = {
        "rule": "Hopper: both L and F chosen and selection delta vs frequency-preserving shuffle > 0 on both old deployment grids",
        "hopper_gate_passed": hopper_gate,
        "hopper": gates,
        "walker_descriptive": {r["batch"]: r["delta"] for r in rows if r["task"] == "walker"},
        "batches": {"test": "first Stage 11.8 test grid", "deploy": "Stage 11.8 repeat deployment grid"},
    }
    (out / "gate.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
