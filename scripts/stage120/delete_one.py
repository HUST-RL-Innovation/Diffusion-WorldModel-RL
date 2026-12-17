"""R08 leave-one-model-out sensitivity for primary and secondary contrasts."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import bootstrap as B


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test-run", required=True)
    p.add_argument("--select-dir", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args(argv)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    J = np.full((2, 24, 8, 16, 4), np.nan)
    L = np.full((2, 24, 8, 16, 4), np.nan)
    B.load_test(Path(args.test_run), J, L)
    choices, pool8, cal = B.load_choices(Path(args.select_dir))
    A = B.selected_tables(J, choices, pool8)
    D = {}
    for ti, task in enumerate(B.TASKS):
        for sel in B.SELECTORS:
            arms = A[(task, sel)]
            vals = np.empty((24, 8, 16))
            for m in range(24):
                for b in range(8):
                    vals[m, b] = J[ti, m, b, :, arms[m, b]]
            D[(task, sel)] = vals
    r_idx = np.tile(np.arange(16), (8, 1))
    rows = []
    for drop in range(24):
        keep = np.array([i for i in range(24) if i != drop])
        b_idx = np.arange(8)
        for ti, task in enumerate(B.TASKS):
            dep = {sel: B.dep_mean(D[(task, sel)], keep, b_idx, r_idx) for sel in B.SELECTORS}
            sh_lf = B.shuffle_mean(A[(task, "LF32")], J[ti], keep, b_idx, r_idx)
            sh_m8 = B.shuffle_mean(A[(task, "M8")], J[ti], keep, b_idx, r_idx)
            d8 = D[(task, "M8")][keep][:, b_idx].mean(axis=2)
            dt = D[(task, "T")][keep][:, b_idx].mean(axis=2)
            tarm = "F" if task == "hopper" else "L"
            cm8 = np.array([[np.mean([cal[(task, B.MODELS[m], b, 8, a)] for a in ("B", "L", "F")])
                             for b in range(8)] for m in keep])
            ct = np.array([[cal[(task, B.MODELS[m], b, 8, tarm)] for b in range(8)] for m in keep])
            net = ((128 * (d8 - dt) + 24 * (cm8 - ct)) / 152).mean()
            vals = {
                B.PRIMARY: dep["LF32"] - sh_lf,
                "M8_minus_B": dep["M8"] - dep["B"],
                "M8_minus_L": dep["M8"] - dep["L"],
                "M8_minus_F": dep["M8"] - dep["F"],
                "M8_minus_P4": dep["M8"] - dep["P4"],
                "M8_minus_Pool8": dep["M8"] - dep["Pool8"],
                "M8_minus_ShuffleM8": dep["M8"] - sh_m8,
                "M8_minus_LF12": dep["M8"] - dep["LF12"],
                "NetM8_minus_T": float(net),
            }
            for k, v in vals.items():
                rows.append({"task": task, "dropped_seed": B.MODELS[drop], "comparison": k,
                             "estimate": v})
    with (out / "delete_one.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["task", "dropped_seed", "comparison", "estimate"]); w.writeheader(); w.writerows(rows)
    # Summary min/max by task/contrast.
    summary = {}
    for task in B.TASKS:
        summary[task] = {}
        for k in (B.PRIMARY,) + B.SECONDARY:
            v = [r["estimate"] for r in rows if r["task"] == task and r["comparison"] == k]
            summary[task][k] = {"min": float(min(v)), "max": float(max(v)),
                                "all_positive": bool(min(v) > 0), "all_negative": bool(max(v) < 0)}
    (out / "delete_one_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
