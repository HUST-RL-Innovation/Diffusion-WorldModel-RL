"""Summarize Phase 2B-2a mechanism diagnostics."""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

TASKS = ("walker", "hopper")
VARIANTS = ["B", "FQE_H2_L", "FQE_H2_F", "FQE_H0_L", "FQE_H0_F",
            "IQL_H2_L", "IQL_H2_F", "IQL_H0_L", "IQL_H0_F", "FQE_H2_L_A", "FQE_H2_F_A"]


def read(raw: Path):
    recs = defaultdict(list)
    for p in sorted(raw.glob("mech_*.jsonl.gz")):
        with gzip.open(p, "rt") as f:
            for line in f:
                z = json.loads(line)
                recs[(z["task"], int(z["seed"]), z["variant"])].append(z)
    return recs


def ev_mean(events, key):
    return float(np.mean([e[key] for e in events])) if events else float("nan")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    args = p.parse_args(argv)
    recs = read(args.raw_dir); out = args.out_dir; out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for task in TASKS:
        summary[task] = {}
        for variant in VARIANTS:
            rr = [z for (t, s, v), zs in recs.items() if t == task and v == variant for z in zs]
            if not rr:
                continue
            models = []
            for seed in range(84, 90):
                mm = [z for z in rr if int(z["seed"]) == seed]
                if not mm:
                    continue
                events = [e for z in mm for e in z["events"]]
                models.append({
                    "seed": seed, "return": float(np.mean([z["return"] for z in mm])),
                    "length": float(np.mean([z["length"] for z in mm])),
                    "term_rate": float(np.mean([z["terminated"] for z in mm])),
                    "calls": float(np.mean([z["calls"] for z in mm])),
                    "override_rate": ev_mean(events, "override"),
                    "anchor_in_pool_rate": ev_mean(events, "anchor_in_pool"),
                    "selected_dist": ev_mean(events, "selected_dist"),
                    "min_pool_dist": ev_mean(events, "min_pool_dist"),
                    "q_gap_selected": ev_mean(events, "q_gap_selected"),
                    "q_gap_anchor": ev_mean(events, "q_gap_anchor"),
                    "wm_spread_selected": ev_mean(events, "wm_spread_selected"),
                    "wm_spread_anchor": ev_mean(events, "wm_spread_anchor"),
                    "p_done_selected": ev_mean(events, "p_done_selected"),
                    "p_done_anchor": ev_mean(events, "p_done_anchor"),
                    "score_gain": ev_mean(events, "score_gain"),
                })
            summary[task][variant] = {
                "n_models": len(models),
                "B_return": float(np.mean([z["return"] for z in rr if z["variant"] == "B"])) if variant == "B" else None,
                "return": float(np.mean([m["return"] for m in models])),
                "length": float(np.mean([m["length"] for m in models])),
                "term_rate": float(np.mean([m["term_rate"] for m in models])),
                "calls": float(np.mean([m["calls"] for m in models])),
                "F_wins": int(sum(m["return"] > 0 for m in models)) if False else None,
                **{k: float(np.mean([m[k] for m in models])) for k in
                   ("override_rate", "anchor_in_pool_rate", "selected_dist", "min_pool_dist",
                    "q_gap_selected", "q_gap_anchor", "wm_spread_selected", "wm_spread_anchor",
                    "p_done_selected", "p_done_anchor", "score_gain")},
                "models": models,
            }
        # Pairwise F-L and scorer/horizon contrasts over per-model returns.
        def mret(variant):
            return {m["seed"]: m["return"] for m in summary[task].get(variant, {}).get("models", [])}
        def contrast(a, b):
            ma, mb = mret(a), mret(b)
            keys = sorted(set(ma) & set(mb))
            if not keys:
                return None
            d = np.array([ma[k] - mb[k] for k in keys])
            return {"mean": float(d.mean()), "n": len(d)}
        summary[task]["contrasts"] = {
            "FQE_H2_F_minus_L": contrast("FQE_H2_F", "FQE_H2_L"),
            "FQE_H2_F_minus_B": contrast("FQE_H2_F", "B"),
            "FQE_H2_L_minus_B": contrast("FQE_H2_L", "B"),
            "FQE_H0_F_minus_L": contrast("FQE_H0_F", "FQE_H0_L"),
            "IQL_H2_F_minus_L": contrast("IQL_H2_F", "IQL_H2_L"),
            "IQL_H0_F_minus_L": contrast("IQL_H0_F", "IQL_H0_L"),
            "IQL_H2_F_minus_FQE_H2_F": contrast("IQL_H2_F", "FQE_H2_F"),
            "IQL_H2_L_minus_FQE_H2_L": contrast("IQL_H2_L", "FQE_H2_L"),
            "FQE_H2_F_minus_H0_F": contrast("FQE_H2_F", "FQE_H0_F"),
            "IQL_H2_F_minus_H0_F": contrast("IQL_H2_F", "IQL_H0_F"),
            "FQE_H2_F_A_minus_F": contrast("FQE_H2_F_A", "FQE_H2_F"),
            "FQE_H2_L_A_minus_L": contrast("FQE_H2_L_A", "FQE_H2_L"),
        }
    # Early-fall oracle: events in F variants, split by episode terminated/truncated.
    oracle = {}
    for task in TASKS:
        for variant in ("FQE_H2_F", "FQE_H2_L", "IQL_H2_F", "IQL_H0_F"):
            rr = [z for (t, s, v), zs in recs.items() if t == task and v == variant for z in zs]
            if not rr:
                continue
            groups = {"terminated": [], "truncated": []}
            for z in rr:
                groups["terminated" if z["terminated"] else "truncated"].extend(z["events"])
            oracle[f"{task}:{variant}"] = {
                g: {"n_events": len(es),
                    **{k: ev_mean(es, k) for k in ("q_gap_selected", "q_gap_anchor", "wm_spread_selected",
                                                   "wm_spread_anchor", "p_done_selected", "p_done_anchor",
                                                   "override", "selected_dist", "score_gain")}}
                for g, es in groups.items()
            }
    summary["oracle_early_fall"] = oracle
    (out / "mechanism_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Compact table
    rows = []
    for task in TASKS:
        for variant in VARIANTS:
            if variant in summary[task]:
                s = summary[task][variant]
                rows.append({"task": task, "variant": variant, "return": s["return"], "length": s["length"],
                             "term_rate": s["term_rate"], "calls": s["calls"],
                             "override_rate": s["override_rate"], "anchor_in_pool_rate": s["anchor_in_pool_rate"],
                             "selected_dist": s["selected_dist"], "q_gap_selected": s["q_gap_selected"],
                             "q_gap_anchor": s["q_gap_anchor"], "wm_spread_selected": s["wm_spread_selected"],
                             "wm_spread_anchor": s["wm_spread_anchor"], "p_done_selected": s["p_done_selected"],
                             "p_done_anchor": s["p_done_anchor"], "score_gain": s["score_gain"]})
    import csv
    with (out / "mechanism_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps({task: summary[task]["contrasts"] for task in TASKS}, indent=2))


if __name__ == "__main__":
    main()
