"""Summarize anchor-gated repair evaluations."""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

TASKS = ("walker", "hopper")
VARIANTS = ["B", "G0_F", "G0_L", "G2_F", "G2_L"]


def read(raw: Path):
    out = defaultdict(list)
    for p in sorted(raw.glob("repair_*.jsonl.gz")):
        with gzip.open(p, "rt") as f:
            for line in f:
                z = json.loads(line)
                out[(z["task"], int(z["seed"]), z["variant"])].append(z)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    args = p.parse_args(argv)
    data = read(args.raw_dir); out = args.out_dir; out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for task in TASKS:
        summary[task] = {}
        for v in VARIANTS:
            rr = [z for (t, s, vv), zs in data.items() if t == task and vv == v for z in zs]
            if not rr:
                continue
            models = []
            for seed in sorted({int(z["seed"]) for z in rr}):
                mm = [z for z in rr if int(z["seed"]) == seed]
                if not mm:
                    continue
                vals = {k: [z["stats"][k] for z in mm if z["stats"].get(k) is not None] for k in
                        ("gain", "spread_ratio", "qgap_ratio", "pd_diff", "dist", "gate_pass")}
                models.append({"seed": seed, "return": float(np.mean([z["return"] for z in mm])),
                               "term_rate": float(np.mean([z["terminated"] for z in mm])),
                               "calls": float(np.mean([z["calls"] for z in mm])),
                               "override_rate": float(np.mean([z.get("override_rate", 0.0) for z in mm])),
                               **{k: float(np.mean(vals[k])) if vals[k] else None for k in vals}})
            summary[task][v] = {
                "n_models": len(models),
                "return": float(np.mean([m["return"] for m in models])),
                "term_rate": float(np.mean([m["term_rate"] for m in models])),
                "calls": float(np.mean([m["calls"] for m in models])),
                "override_rate": float(np.mean([m["override_rate"] for m in models])),
                **{k: float(np.mean([m[k] for m in models if m[k] is not None])) if any(m[k] is not None for m in models) else None
                   for k in ("gain", "spread_ratio", "qgap_ratio", "pd_diff", "dist", "gate_pass")},
                "models": models,
            }
        b = summary[task].get("B", {}).get("return")
        for v in VARIANTS:
            if v in summary[task] and b is not None:
                summary[task][v]["minus_B"] = summary[task][v]["return"] - b
    (out / "repair_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for task in TASKS:
        print(f"=== {task} ===")
        for v in VARIANTS:
            if v in summary[task]:
                s = summary[task][v]
                print(v, round(s["return"], 1), "minus_B", round(s["minus_B"], 1) if s.get("minus_B") is not None else None,
                      "calls", round(s["calls"], 1), "override", round(s["override_rate"], 2),
                      "gate", round(s["gate_pass"], 2) if s["gate_pass"] is not None else None)


if __name__ == "__main__":
    main()
