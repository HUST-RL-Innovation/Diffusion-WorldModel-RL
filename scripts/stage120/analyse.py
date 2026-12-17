"""R08 primary, deployment and calibration-cost analysis for Stage 12.0."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

TASKS = ("walker", "hopper")
MODELS = list(range(60, 84))
TEST_BASE = {"walker": 630000, "hopper": 640000}
CAL_BASE = {"walker": 610000, "hopper": 620000}
ARMS = ("B", "L", "F", "P4")
ARM_IDX = {a: i for i, a in enumerate(ARMS)}
N_MODEL, N_BATCH, N_RESET = 24, 8, 16
SELECTORS = ("LF32", "M8", "LF12", "LF8", "M32", "Pool8", "T", "B", "L", "F", "P4")


def load_test(run_dir):
    J = np.full((2, N_MODEL, N_BATCH, N_RESET, 4), np.nan)
    lengths = np.full((2, N_MODEL, N_BATCH, N_RESET, 4), np.nan)
    for path in sorted((run_dir / "raw").glob("test_*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                z = json.loads(line)
                task = z["task"]; seed = int(z["seed"]); reset = int(z["reset"])
                t = TASKS.index(task); m = MODELS.index(seed)
                b = (reset - TEST_BASE[task]) // N_RESET
                r = (reset - TEST_BASE[task]) % N_RESET
                assert 0 <= b < N_BATCH and 0 <= r < N_RESET
                for arm, v in z["arms"].items():
                    assert arm in ARM_IDX
                    assert np.isnan(J[t, m, b, r, ARM_IDX[arm]])
                    J[t, m, b, r, ARM_IDX[arm]] = float(v["return"])
                    lengths[t, m, b, r, ARM_IDX[arm]] = int(v["length"])
    assert np.isfinite(J).all(), np.isnan(J).sum()
    assert (np.isfinite(lengths)).all()
    return J, lengths


def load_choices(select_dir):
    choices = {}
    with (select_dir / "choices.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            choices[(r["task"], int(r["seed"]), int(r["batch"]), r["selector"])] = r["chosen"]
    pool8 = {}
    with (select_dir / "pool8_choices.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pool8[(r["task"], int(r["batch"]))] = r["chosen"]
    cal = {}
    with (select_dir / "calibration_means.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cal[(r["task"], int(r["seed"]), int(r["batch"]), int(r["n"]), r["arm"])] = float(r["mean"])
    return choices, pool8, cal


def arm_choice(sel, task, m, b, choices, pool8):
    seed = MODELS[m]
    if sel in ("B", "L", "F", "P4"):
        return sel
    if sel == "T":
        return "F" if task == "hopper" else "L"
    if sel == "Pool8":
        return pool8[(task, b)]
    return choices[(task, seed, b, sel)]


def point_metrics(J, choices, pool8):
    """Return point estimates for one task (arrays are task-sliced)."""
    M, B, R, _ = J.shape
    out = {}
    for sel in SELECTORS:
        # deployment means per model/batch
        vals = np.empty((M, B))
        for m in range(M):
            for b in range(B):
                c = ARM_IDX[arm_choice(sel, "hopper" if J is HOPPER else "walker", m, b, choices, pool8)]
                vals[m, b] = J[m, b, :, c].mean()
        out[sel] = vals
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test-run", required=True)
    p.add_argument("--select-dir", required=True)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args(argv)
    test_run = Path(args.test_run); select_dir = Path(args.select_dir)
    out = Path(args.out_dir) if args.out_dir else Path(args.select_dir) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    J, lengths = load_test(test_run)
    choices, pool8, cal = load_choices(select_dir)
    # Point metrics per task.
    metrics = {t: {} for t in TASKS}
    for ti, task in enumerate(TASKS):
        Jt = J[ti]
        for sel in SELECTORS:
            vals = np.empty((N_MODEL, N_BATCH))
            for m in range(N_MODEL):
                for b in range(N_BATCH):
                    c = ARM_IDX[arm_choice(sel, task, m, b, choices, pool8)]
                    vals[m, b] = Jt[m, b, :, c].mean()
            metrics[task][sel] = vals
    rows = []
    for task in TASKS:
        def m(sel):
            return float(metrics[task][sel].mean())
        # Frequency-preserving shuffle for LF32 and M8.
        def shuffle(sel):
            vals = []
            for b in range(N_BATCH):
                arms = [arm_choice(sel, task, mi, b, choices, pool8) for mi in range(N_MODEL)]
                freq = {a: arms.count(a) / N_MODEL for a in ("B", "L", "F")}
                vals.append(sum(freq[a] * J[TASKS.index(task), :, b, :, ARM_IDX[a]].mean() for a in ("B", "L", "F")))
            return float(np.mean(vals))
        sh_lf = shuffle("LF32"); sh_m8 = shuffle("M8")
        # Net M8 - T.
        cal_m8 = np.empty((N_MODEL, N_BATCH))
        cal_t = np.empty((N_MODEL, N_BATCH))
        for mi, seed in enumerate(MODELS):
            for b in range(N_BATCH):
                c8 = [cal[(task, seed, b, 8, a)] for a in ("B", "L", "F")]
                tarm = "F" if task == "hopper" else "L"
                cal_m8[mi, b] = np.mean(c8)
                cal_t[mi, b] = cal[(task, seed, b, 8, tarm)]
        dep = {s: metrics[task][s] for s in SELECTORS}
        depdiff = dep["M8"] - dep["T"]
        net = (128 * depdiff + 24 * (cal_m8 - cal_t)) / 152
        base_rows = [
            ("primary_LF32_minus_ShuffleLF32", m("LF32") - sh_lf),
            ("M8_minus_B", m("M8") - m("B")),
            ("M8_minus_L", m("M8") - m("L")),
            ("M8_minus_F", m("M8") - m("F")),
            ("M8_minus_P4", m("M8") - m("P4")),
            ("M8_minus_Pool8", m("M8") - m("Pool8")),
            ("M8_minus_ShuffleM8", m("M8") - sh_m8),
            ("M8_minus_LF12", m("M8") - m("LF12")),
            ("NetM8_minus_T", float(net.mean())),
        ]
        for name, val in base_rows:
            rows.append({"task": task, "comparison": name, "estimate": val})
        rows.append({"task": task, "comparison": "LF32", "estimate": m("LF32")})
        rows.append({"task": task, "comparison": "ShuffleLF32", "estimate": sh_lf})
        rows.append({"task": task, "comparison": "M8", "estimate": m("M8")})
        rows.append({"task": task, "comparison": "ShuffleM8", "estimate": sh_m8})
        rows.append({"task": task, "comparison": "Pool8", "estimate": m("Pool8")})
        rows.append({"task": task, "comparison": "T", "estimate": m("T")})
        rows.append({"task": task, "comparison": "B", "estimate": m("B")})
        rows.append({"task": task, "comparison": "L", "estimate": m("L")})
        rows.append({"task": task, "comparison": "F", "estimate": m("F")})
        rows.append({"task": task, "comparison": "P4", "estimate": m("P4")})
        rows.append({"task": task, "comparison": "LF12", "estimate": m("LF12")})
        rows.append({"task": task, "comparison": "M32", "estimate": m("M32")})
    with (out / "point_estimates.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["task", "comparison", "estimate"]); w.writeheader(); w.writerows(rows)
    # Per-model deployment means.
    with (out / "per_model.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["task", "seed", "selector", "deployment_mean"])
        for task in TASKS:
            for mi, seed in enumerate(MODELS):
                for sel in SELECTORS:
                    w.writerow([task, seed, sel, float(metrics[task][sel][mi].mean())])
    print(json.dumps({r["task"] + ":" + r["comparison"]: round(r["estimate"], 3) for r in rows
                      if r["comparison"] in ("primary_LF32_minus_ShuffleLF32", "NetM8_minus_T",
                                             "M8_minus_LF12", "M8_minus_Pool8")}, indent=2))


if __name__ == "__main__":
    main()
