"""Summarize the 12k/25k/50k/100k/200k convergence dose-response (seeds 84-89)."""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import numpy as np

TASKS = ("walker", "hopper")
SEEDS = list(range(84, 90))


def load(path: Path):
    out = {}
    if not path.exists():
        return out
    for p in sorted(path.glob("raw/*.jsonl.gz")):
        with gzip.open(p, "rt") as f:
            for line in f:
                z = json.loads(line)
                out[(z["task"], int(z["seed"]), int(z["reset"]))] = z["arms"]
    return out


def main():
    root = Path.home() / "workspace/Diffusion-WorldModel-RL/runs/stage130_eval"
    steps = {
        "12k": (root / "test_standard_12k", root / "cal_standard_12k"),
        "25k": (root / "test_standard_25k", root / "cal_standard_25k"),
        "50k": (root / "test_standard_50k", root / "cal_standard_50k"),
        "100k": (root / "test_standard_100k", root / "cal_standard_100k"),
        "200k": (root / "test_standard_done", root / "cal_standard_done"),
    }
    out = {}
    for label, (tp, cp) in steps.items():
        test = load(tp); cal = load(cp)
        if not test or not cal:
            continue
        out[label] = {}
        for task in TASKS:
            rr = {k: v for k, v in test.items() if k[0] == task and k[1] in SEEDS}
            cc = {k: v for k, v in cal.items() if k[0] == task and k[1] in SEEDS}
            models = []
            choices = {}
            for seed in SEEDS:
                mm = [v for (t, s, r), v in rr.items() if s == seed]
                cmm = [v for (t, s, r), v in cc.items() if s == seed]
                if not mm or not cmm:
                    continue
                b = float(np.mean([x["B"]["return"] for x in mm]))
                l = float(np.mean([x["L"]["return"] for x in mm]))
                f = float(np.mean([x["F"]["return"] for x in mm]))
                cl = float(np.mean([x["L"]["return"] for x in cmm]))
                cf = float(np.mean([x["F"]["return"] for x in cmm]))
                ch = "F" if cf > cl else "L"
                choices[seed] = ch
                models.append({"seed": seed, "B": b, "L": l, "F": f, "F_minus_L": f - l, "choice": ch})
            if not models:
                continue
            z = np.array([1.0 if m["choice"] == "F" else 0.0 for m in models])
            p = z.mean()
            lf32 = float(np.mean([m["F"] if m["choice"] == "F" else m["L"] for m in models]))
            shuf = float(p * np.mean([m["F"] for m in models]) + (1 - p) * np.mean([m["L"] for m in models]))
            out[label][task] = {
                "n_models": len(models),
                "B": float(np.mean([m["B"] for m in models])),
                "L": float(np.mean([m["L"] for m in models])),
                "F": float(np.mean([m["F"] for m in models])),
                "F_wins": int(sum(m["F"] > m["L"] for m in models)),
                "F_minus_L": float(np.mean([m["F_minus_L"] for m in models])),
                "LF32": lf32, "ShuffleLF32": shuf, "LF32_minus_Shuffle": lf32 - shuf,
                "choices": choices,
            }
    (Path.home() / "workspace/Diffusion-WorldModel-RL/runs/stage130_eval/dose_summary.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
