"""Summarize Stage 13.0 Gate-1 evaluations.

Reads gate1_eval raw records and computes:
- per-model B/L/F means, F-L, F-wins, length/termination/calls;
- LF32 matching (if calibration records exist) and frequency-preserving shuffle;
- done vs no-done, and dense5 vs standard comparisons.
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

TASKS = ("walker", "hopper")
SEEDS = list(range(84, 96))


def read_dir(path: Path):
    out = defaultdict(dict)
    for p in sorted(path.glob("raw/*.jsonl.gz")):
        with gzip.open(p, "rt") as f:
            for line in f:
                z = json.loads(line)
                key = (z["task"], int(z["seed"]), int(z["reset"]))
                assert key not in out[z["protocol"]], key
                out[z["protocol"]][key] = z["arms"]
    return out


def model_means(data, tasks=TASKS):
    rows = []
    for task in tasks:
        for seed in SEEDS:
            rr = [v for (t, s, _), v in data.items() if t == task and s == seed]
            if not rr:
                continue
            # data is keyed by protocol; caller passes one protocol
            r = {arm: np.mean([x[arm]["return"] for x in rr]) for arm in ("B", "L", "F")}
            length = {arm: np.mean([x[arm]["length"] for x in rr]) for arm in ("B", "L", "F")}
            calls = {arm: np.mean([x[arm]["calls"] for x in rr]) for arm in ("B", "L", "F")}
            rows.append({"task": task, "seed": seed, "n": len(rr),
                         **{f"{a}_return": r[a] for a in ("B", "L", "F")},
                         "F_minus_L": r["F"] - r["L"],
                         "F_wins": int(r["F"] > r["L"]),
                         **{f"{a}_length": length[a] for a in ("B", "L", "F")},
                         **{f"{a}_calls": calls[a] for a in ("B", "L", "F")}})
    return rows


def choice_from_cal(cal, task, seed, start_key=0):
    rr = [v for (t, s, _), v in cal.items() if t == task and s == seed]
    # calibration file is standard only; 32 starts
    assert len(rr) == 32, (task, seed, len(rr))
    l = np.mean([x["L"]["return"] for x in rr]); f = np.mean([x["F"]["return"] for x in rr])
    return "F" if f > l else "L"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-root", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    args = p.parse_args(argv)
    root = args.eval_root; out = args.out_dir; out.mkdir(parents=True, exist_ok=True)
    # Standard done and calibration.
    test_done = read_dir(root / "test_standard_done")
    std_done = test_done.get("standard", {})
    cal = read_dir(root / "cal_standard_done").get("standard", {})
    rows_done = model_means(std_done)
    with (out / "test_standard_done_models.csv").open("w", newline="", encoding="utf-8") as f:
        import csv
        w = csv.DictWriter(f, fieldnames=list(rows_done[0])); w.writeheader(); w.writerows(rows_done)
    summary = {"standard_done": {}}
    for task in TASKS:
        mm = [r for r in rows_done if r["task"] == task]
        # LF32 on the same 64 starts; shuffle expectation over 12 models.
        choices = {r["seed"]: choice_from_cal(cal, task, r["seed"]) for r in mm}
        z = np.array([1.0 if choices[r["seed"]] == "F" else 0.0 for r in mm])
        p_f = z.mean()
        w = z - p_f
        fl = np.array([r["F_minus_L"] for r in mm])
        lf32 = np.mean([r[f"{choices[r['seed']]}_return"] for r in mm])
        shuffle = np.mean([p_f * r["F_return"] + (1 - p_f) * r["L_return"] for r in mm])
        rng = np.random.default_rng(119120)
        boot_match, boot_fl = [], []
        for _ in range(20000):
            idx = rng.integers(0, len(mm), len(mm))
            zz = z[idx]; pp = zz.mean(); ww = zz - pp
            boot_match.append(float(np.mean(ww * fl[idx])))
            boot_fl.append(float(np.mean(fl[idx])))
        summary["standard_done"][task] = {
            "n_models": len(mm), "F_wins": int(sum(r["F_wins"] for r in mm)),
            "F_minus_L_mean": float(fl.mean()),
            "F_minus_L_ci": [float(np.quantile(boot_fl, .025)), float(np.quantile(boot_fl, .975))],
            "F_return_mean": float(np.mean([r["F_return"] for r in mm])),
            "L_return_mean": float(np.mean([r["L_return"] for r in mm])),
            "B_return_mean": float(np.mean([r["B_return"] for r in mm])),
            "LF32_choice_F": int(z.sum()),
            "LF32": float(lf32), "ShuffleLF32": float(shuffle),
            "LF32_minus_ShuffleLF32": float(lf32 - shuffle),
            "LF32_minus_ShuffleLF32_ci": [float(np.quantile(boot_match, .025)), float(np.quantile(boot_match, .975))],
            "choices": {r["seed"]: choices[r["seed"]] for r in mm},
        }
    # done vs no-done (standard)
    nodone_path = root / "test_standard_nodone"
    if nodone_path.exists():
        nodone = read_dir(nodone_path).get("standard", {})
        rows_nd = { (r["task"], r["seed"]): r for r in model_means(nodone) }
        summary["done_vs_nodone"] = {}
        for task in TASKS:
            md = [(r, rows_nd[(r["task"], r["seed"])]) for r in rows_done if r["task"] == task and (r["task"], r["seed"]) in rows_nd]
            if not md:
                continue
            summary["done_vs_nodone"][task] = {
                "n": len(md),
                "done_F_minus_L": float(np.mean([d["F_minus_L"] for d, n in md])),
                "nodone_F_minus_L": float(np.mean([n["F_minus_L"] for d, n in md])),
                "done_F_wins": int(sum(d["F_wins"] for d, n in md)),
                "nodone_F_wins": int(sum(n["F_wins"] for d, n in md)),
                "done_F_return": float(np.mean([d["F_return"] for d, n in md])),
                "nodone_F_return": float(np.mean([n["F_return"] for d, n in md])),
                "done_L_return": float(np.mean([d["L_return"] for d, n in md])),
                "nodone_L_return": float(np.mean([n["L_return"] for d, n in md])),
                "done_B_return": float(np.mean([d["B_return"] for d, n in md])),
                "nodone_B_return": float(np.mean([n["B_return"] for d, n in md])),
            }
    # dense5 vs standard
    dense_path = root / "test_dense5_done"
    if dense_path.exists():
        dense = read_dir(dense_path).get("dense5", {})
        rows_d = {(r["task"], r["seed"]): r for r in model_means(dense)}
        summary["dense5_vs_standard"] = {}
        for task in TASKS:
            md = [(r, rows_d[(r["task"], r["seed"])]) for r in rows_done if r["task"] == task and (r["task"], r["seed"]) in rows_d]
            if not md:
                continue
            summary["dense5_vs_standard"][task] = {
                "n": len(md),
                "standard_F_minus_L": float(np.mean([s["F_minus_L"] for s, d in md])),
                "dense5_F_minus_L": float(np.mean([d["F_minus_L"] for s, d in md])),
                "standard_F_return": float(np.mean([s["F_return"] for s, d in md])),
                "dense5_F_return": float(np.mean([d["F_return"] for s, d in md])),
                "standard_L_return": float(np.mean([s["L_return"] for s, d in md])),
                "dense5_L_return": float(np.mean([d["L_return"] for s, d in md])),
                "standard_B_return": float(np.mean([s["B_return"] for s, d in md])),
                "dense5_B_return": float(np.mean([d["B_return"] for s, d in md])),
                "standard_calls": float(np.mean([s["F_calls"] for s, d in md])),
                "dense5_calls": float(np.mean([d["F_calls"] for s, d in md])),
                "standard_length": float(np.mean([s["F_length"] for s, d in md])),
                "dense5_length": float(np.mean([d["F_length"] for s, d in md])),
            }
    # dense1 6-seed pilot vs standard
    dense1_path = root / "test_dense1_done"
    if dense1_path.exists():
        dense1 = read_dir(dense1_path).get("dense1", {})
        rows_d1 = {(r["task"], r["seed"]): r for r in model_means(dense1)}
        summary["dense1_vs_standard"] = {}
        for task in TASKS:
            md = [(r, rows_d1[(r["task"], r["seed"])]) for r in rows_done
                  if r["task"] == task and (r["task"], r["seed"]) in rows_d1]
            if not md:
                continue
            summary["dense1_vs_standard"][task] = {
                "n": len(md),
                "standard_F_minus_L": float(np.mean([s["F_minus_L"] for s, d in md])),
                "dense1_F_minus_L": float(np.mean([d["F_minus_L"] for s, d in md])),
                "standard_F_wins": int(sum(s["F_wins"] for s, d in md)),
                "dense1_F_wins": int(sum(d["F_wins"] for s, d in md)),
                "standard_F_return": float(np.mean([s["F_return"] for s, d in md])),
                "dense1_F_return": float(np.mean([d["F_return"] for s, d in md])),
                "standard_L_return": float(np.mean([s["L_return"] for s, d in md])),
                "dense1_L_return": float(np.mean([d["L_return"] for s, d in md])),
                "standard_calls": float(np.mean([s["F_calls"] for s, d in md])),
                "dense1_calls": float(np.mean([d["F_calls"] for s, d in md])),
                "standard_length": float(np.mean([s["F_length"] for s, d in md])),
                "dense1_length": float(np.mean([d["F_length"] for s, d in md])),
            }
    (out / "gate1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
