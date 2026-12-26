"""Paired model/start bootstrap for anchor-gated repair contrasts."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

TASKS = ("walker", "hopper")
VARIANTS = ("B", "G0_F", "G0_L", "G2_F", "G2_L")


def load(raw: Path):
    out = {}
    for p in sorted(raw.glob("repair_*.jsonl.gz")):
        with gzip.open(p, "rt") as f:
            for line in f:
                z = json.loads(line)
                out[(z["task"], int(z["seed"]), int(z["reset"]), z["variant"])] = float(z["return"])
    return out


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-dir", type=Path,
                   default=Path.home() / "workspace/Diffusion-WorldModel-RL/runs/stage130_repair")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--suffix", default="_cap2", help="condition directory suffix (e.g. _cap2 or empty)")
    args = p.parse_args()
    root = args.base_dir
    conditions = {
        "200k_standard": root / f"200k_standard{args.suffix}" / "raw",
        "200k_dense5": root / f"200k_dense5{args.suffix}" / "raw",
        "200k_dense1": root / f"200k_dense1{args.suffix}" / "raw",
        "12k_standard": root / f"12k_standard{args.suffix}" / "raw",
    }
    out = {}
    for name, raw in conditions.items():
        if not raw.exists():
            continue
        data = load(raw)
        out[name] = {}
        for task in TASKS:
            # model x start matrix per variant
            arr = {}
            for v in VARIANTS:
                seeds = sorted({s for (t, s, r, vv) in data if t == task and vv == v})
                resets = sorted({r for (t, s, r, vv) in data if t == task and vv == v})
                a = np.full((len(seeds), len(resets)), np.nan)
                for i, s in enumerate(seeds):
                    for j, r in enumerate(resets):
                        a[i, j] = data[(task, s, r, v)]
                arr[v] = a
            base = arr["B"]
            rng = np.random.default_rng(119120)
            boot = {v: [] for v in VARIANTS}
            for _ in range(20000):
                mi = rng.integers(0, base.shape[0], base.shape[0])
                ri = rng.integers(0, base.shape[1], base.shape[1])
                for v in VARIANTS:
                    boot[v].append(float(arr[v][mi][:, ri].mean() - base[mi][:, ri].mean()))
            out[name][task] = {}
            for v in VARIANTS:
                d = np.array(boot[v])
                out[name][task][v] = {"mean_delta_vs_B": float(np.mean(arr[v]) - np.mean(base)),
                                      "ci": [float(np.quantile(d, .025)), float(np.quantile(d, .975))],
                                      "mean": float(np.mean(arr[v])), "B": float(np.mean(base))}
    path = args.out or (root / "repair_bootstrap.json")
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
