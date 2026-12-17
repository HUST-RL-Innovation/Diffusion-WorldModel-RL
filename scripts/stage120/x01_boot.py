"""X01 exploratory bootstrap and leave-one-model diagnostics."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

MODELS = list(range(52, 60))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--stage118-run", required=True)
    p.add_argument("--bootstrap", type=int, default=20000)
    args = p.parse_args(argv)
    run = Path(args.run_dir)
    rows = list(csv.DictReader((run / "summary/x01_all.csv").open(encoding="utf-8")))
    vals = {k: np.full((8, 64), np.nan) for k in ("first", "later", "interaction", "total")}
    for r in rows:
        s = int(r["seed"]); reset = int(r["reset"])
        for k in vals:
            vals[k][s - 52, reset - 601000] = float(r[k])
    assert all(np.isfinite(v).all() for v in vals.values())
    choices = {}
    with (Path(args.stage118_run) / "repeat/summary/repeat_choices.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["task"] == "hopper":
                choices[int(r["seed"])] = r["chosen"]
    z = np.array([[int(choices[s][b] == "F") for b in range(4)] for s in MODELS])
    rng = np.random.default_rng(119120)

    def estimate(m_idx, b_idx, r_idx):
        out = {}
        # p per sampled batch from sampled models
        zs = z[m_idx][:, b_idx]  # [8,4]
        p = zs.mean(axis=0)
        w = zs - p[None, :]
        for metric, arr in vals.items():
            means = arr[m_idx][:, r_idx].mean(axis=1)  # model means over sampled starts
            out[metric] = float((w * means[:, None]).mean())
        return out

    base_idx_m = np.arange(8); base_idx_b = np.arange(4); base_idx_r = np.arange(64)
    point = estimate(base_idx_m, base_idx_b, base_idx_r)
    boot = {k: [] for k in point}
    for _ in range(args.bootstrap):
        m_idx = rng.integers(0, 8, 8)
        b_idx = rng.integers(0, 4, 4)
        r_idx = rng.integers(0, 64, 64)
        e = estimate(m_idx, b_idx, r_idx)
        for k in e:
            boot[k].append(e[k])
    effects = {}
    for k, v in point.items():
        B = np.asarray(boot[k])
        effects[k] = {"weighted": v, "lo": float(np.quantile(B, 0.025)),
                      "hi": float(np.quantile(B, 0.975))}
    loo = {}
    for drop in range(8):
        mi = np.array([i for i in range(8) if i != drop])
        loo[str(MODELS[drop])] = estimate(mi, base_idx_b, base_idx_r)
    result = {
        "design": "Hopper 8 models, 64 starts; weights = z-p from Stage 11.8 repeat LF32 choices (4 batches)",
        "n_boot": args.bootstrap, "bootstrap_seed": 119120,
        "effects": effects,
        "leave_one_model": loo,
        "verification": "first+later=total on every model-reset row; unweighted first/later/interaction/total from x01_effects.json",
    }
    (run / "summary/x01_bootstrap.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (run / "summary/x01_bootstrap.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["metric", "weighted", "lo", "hi"])
        for k, v in effects.items():
            w.writerow([k, v["weighted"], v["lo"], v["hi"]])
    print(json.dumps({"effects": effects}, indent=2))


if __name__ == "__main__":
    main()
