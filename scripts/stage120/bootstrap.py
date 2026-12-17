"""R08 bootstrap: primary LF32-Shuffle, M8 deployment and calibration net."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

TASKS = ("walker", "hopper")
MODELS = list(range(60, 84))
ARMS = ("B", "L", "F", "P4")
ARM_IDX = {a: i for i, a in enumerate(ARMS)}
SELECTORS = ("LF32", "M8", "LF12", "LF8", "M32", "Pool8", "T", "B", "L", "F", "P4")
N_MODEL, N_BATCH, N_RESET = 24, 8, 16
TEST_BASE = {"walker": 630000, "hopper": 640000}
PRIMARY = "LF32_minus_ShuffleLF32"
SECONDARY = ("M8_minus_B", "M8_minus_L", "M8_minus_F", "M8_minus_P4",
             "M8_minus_Pool8", "M8_minus_ShuffleM8", "M8_minus_LF12", "NetM8_minus_T")


def load_test(run_dir, J, lengths):
    for path in sorted((run_dir / "raw").glob("test_*.jsonl.gz")):
        with __import__("gzip").open(path, "rt") as f:
            for line in f:
                z = json.loads(line)
                task, seed, reset = z["task"], int(z["seed"]), int(z["reset"])
                t, m = TASKS.index(task), MODELS.index(seed)
                b = (reset - TEST_BASE[task]) // N_RESET
                r = (reset - TEST_BASE[task]) % N_RESET
                for arm, v in z["arms"].items():
                    J[t, m, b, r, ARM_IDX[arm]] = float(v["return"])
                    lengths[t, m, b, r, ARM_IDX[arm]] = int(v["length"])
    assert np.isfinite(J).all()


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
    if sel in ("B", "L", "F", "P4"):
        return sel
    if sel == "T":
        return "F" if task == "hopper" else "L"
    if sel == "Pool8":
        return pool8[(task, b)]
    return choices[(task, MODELS[m], b, sel)]


def selected_tables(J, choices, pool8):
    tables = {}
    for ti, task in enumerate(TASKS):
        A = np.empty((24, 8), dtype=np.int16)
        for sel in SELECTORS:
            for m in range(24):
                for b in range(8):
                    A[m, b] = ARM_IDX[arm_choice(sel, task, m, b, choices, pool8)]
            tables[(task, sel)] = A.copy()
    return tables


def dep_mean(D, m_idx, b_idx, r_idx):
    sub = D[m_idx][:, b_idx]
    x = np.take_along_axis(sub, r_idx[None, :, :], axis=2)
    return float(x.mean(axis=(0, 2)).mean())


def shuffle_mean(A, Jt, m_idx, b_idx, r_idx):
    arms = A[m_idx][:, b_idx]
    sub = Jt[m_idx][:, b_idx]
    x = np.take_along_axis(sub, r_idx[None, :, :, None], axis=2)
    means = x.mean(axis=(0, 2))  # [8,4]
    out = []
    for k in range(8):
        p = np.bincount(arms[:, k], minlength=4) / float(len(m_idx))
        out.append(float((p * means[k]).sum()))
    return float(np.mean(out))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test-run", required=True)
    p.add_argument("--select-dir", required=True)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--bootstrap", type=int, default=20000)
    args = p.parse_args(argv)
    test_run = Path(args.test_run); select_dir = Path(args.select_dir)
    out = Path(args.out_dir) if args.out_dir else select_dir / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    J = np.full((2, 24, 8, 16, 4), np.nan)
    lengths = np.full((2, 24, 8, 16, 4), np.nan)
    load_test(test_run, J, lengths)
    choices, pool8, cal = load_choices(select_dir)
    A = selected_tables(J, choices, pool8)
    D = {}
    for ti, task in enumerate(TASKS):
        for sel in SELECTORS:
            arms = A[(task, sel)]
            vals = np.empty((24, 8, 16))
            for m in range(24):
                for b in range(8):
                    vals[m, b] = J[ti, m, b, :, arms[m, b]]
            D[(task, sel)] = vals
    # Point estimates.
    m_idx = np.arange(24); b_idx = np.arange(8); r_idx = np.tile(np.arange(16), (8, 1))
    points = {t: {} for t in TASKS}
    for ti, task in enumerate(TASKS):
        for sel in SELECTORS:
            points[task][sel] = dep_mean(D[(task, sel)], m_idx, b_idx, r_idx)
        points[task]["ShuffleLF32"] = shuffle_mean(A[(task, "LF32")], J[ti], m_idx, b_idx, r_idx)
        points[task]["ShuffleM8"] = shuffle_mean(A[(task, "M8")], J[ti], m_idx, b_idx, r_idx)
        # Net M8-T.
        cal_m8 = np.empty((24, 8)); cal_t = np.empty((24, 8))
        tarm = "F" if task == "hopper" else "L"
        for mi, seed in enumerate(MODELS):
            for b in range(8):
                cal_m8[mi, b] = np.mean([cal[(task, seed, b, 8, a)] for a in ("B", "L", "F")])
                cal_t[mi, b] = cal[(task, seed, b, 8, tarm)]
        d8 = D[(task, "M8")][m_idx][:, b_idx].mean(axis=2)
        dt = D[(task, "T")][m_idx][:, b_idx].mean(axis=2)
        points[task]["NetM8_minus_T"] = float(((128 * (d8 - dt) + 24 * (cal_m8 - cal_t)) / 152).mean())
    # Bootstrap.
    rng = np.random.default_rng(119120)
    comp_keys = [PRIMARY] + list(SECONDARY)
    boot = {t: {k: [] for k in comp_keys} for t in TASKS}
    for _ in range(args.bootstrap):
        mi = rng.integers(0, 24, 24)
        bi = rng.integers(0, 8, 8)
        ri = rng.integers(0, 16, (8, 16))
        for ti, task in enumerate(TASKS):
            dep = {sel: dep_mean(D[(task, sel)], mi, bi, ri) for sel in SELECTORS}
            sh_lf = shuffle_mean(A[(task, "LF32")], J[ti], mi, bi, ri)
            sh_m8 = shuffle_mean(A[(task, "M8")], J[ti], mi, bi, ri)
            # net with resampled models/batches; calibration cost uses fixed first-8 means.
            d8 = D[(task, "M8")][mi][:, bi]
            dt = D[(task, "T")][mi][:, bi]
            x8 = np.take_along_axis(d8, ri[None, :, :], axis=2).mean(axis=2)
            xt = np.take_along_axis(dt, ri[None, :, :], axis=2).mean(axis=2)
            cm8 = np.array([[np.mean([cal[(task, MODELS[mi[i]], bi[k], 8, a)] for a in ("B", "L", "F")])
                             for k in range(8)] for i in range(24)])
            ct = np.array([[cal[(task, MODELS[mi[i]], bi[k], 8, "F" if task == "hopper" else "L")]
                            for k in range(8)] for i in range(24)])
            net = ((128 * (x8 - xt) + 24 * (cm8 - ct)) / 152).mean()
            vals = {
                PRIMARY: dep["LF32"] - sh_lf,
                "M8_minus_B": dep["M8"] - dep["B"],
                "M8_minus_L": dep["M8"] - dep["L"],
                "M8_minus_F": dep["M8"] - dep["F"],
                "M8_minus_P4": dep["M8"] - dep["P4"],
                "M8_minus_Pool8": dep["M8"] - dep["Pool8"],
                "M8_minus_ShuffleM8": dep["M8"] - sh_m8,
                "M8_minus_LF12": dep["M8"] - dep["LF12"],
                "NetM8_minus_T": float(net),
            }
            for k in comp_keys:
                boot[task][k].append(vals[k])
    # Primary + secondary tables.
    primary, secondary = [], []
    for task in TASKS:
        b = np.asarray(boot[task][PRIMARY])
        primary.append({"task": task, "comparison": PRIMARY,
                        "estimate": points[task]["LF32"] - points[task]["ShuffleLF32"],
                        "lo": float(np.quantile(b, 0.025)), "hi": float(np.quantile(b, 0.975)),
                        "n_boot": args.bootstrap})
        for k in SECONDARY:
            arr = np.asarray(boot[task][k])
            if k == "NetM8_minus_T":
                est = points[task]["NetM8_minus_T"]
            elif k == "M8_minus_ShuffleM8":
                est = points[task]["M8"] - points[task]["ShuffleM8"]
            else:
                est = points[task]["M8"] - points[task][k.split("_minus_")[1]]
            sec = {"task": task, "comparison": k,
                   "estimate": est,
                   "lo": float(np.quantile(arr, 0.025)), "hi": float(np.quantile(arr, 0.975)),
                   "adj_lo": float(np.quantile(arr, 0.025 / 8)),
                   "adj_hi": float(np.quantile(arr, 1 - 0.025 / 8))}
            secondary.append(sec)
    with (out / "primary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(primary[0])); w.writeheader(); w.writerows(primary)
    with (out / "secondary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(secondary[0])); w.writeheader(); w.writerows(secondary)
    with (out / "point_estimates.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["task", "key", "estimate"])
        for task in TASKS:
            for k, v in points[task].items():
                w.writerow([task, k, v])
    with (out / "per_model.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["task", "seed", "selector", "deployment_mean"])
        for task in TASKS:
            for mi, seed in enumerate(MODELS):
                for sel in SELECTORS:
                    w.writerow([task, seed, sel, float(D[(task, sel)][mi].mean())])
    summary = {"bootstrap": args.bootstrap, "seed": 119120,
               "primary": primary, "secondary": secondary,
               "point": {t: points[t] for t in TASKS},
               "note": "bootstrap resamples 24 models, 8 complete batches, 128 starts; arms/selectors share indices; net uses first-8 calibration means conditioned on sampled model/batch."}
    (out / "r08_analysis.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"primary": primary, "secondary": secondary}, indent=2))


if __name__ == "__main__":
    main()
