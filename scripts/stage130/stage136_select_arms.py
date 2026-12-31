"""Apply the pre-registered Phase 1A -> Phase 2 arm-selection rule."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

STRUCTURAL = ["G4_H0", "L_H0", "F_H0_s5", "A_H0_lcb2", "L_H0_lcb2", "TR16", "RATSB2"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cql-tag", default="margin_a0.01")
    a = p.parse_args()
    rows = list(csv.DictReader(a.summary.open()))
    def row(task, arm):
        for r in rows:
            if (r["task"] == task and r["tag"] == a.cql_tag and
                    r["contrast"] == "vs_B" and r["arm"] == arm):
                return r
        raise KeyError((task, arm))
    evidence = {}
    for arm in STRUCTURAL:
        ev = {}
        for task in ("hopper", "walker", "halfcheetah"):
            r = row(task, arm)
            ev[task] = {"mean": float(r["mean"]), "delta": float(r["delta"]),
                        "ci_lo": float(r["ci_lo"]), "ci_hi": float(r["ci_hi"]),
                        "wins": int(r["wins"]), "worst_seed_delta": float(r["worst_seed_delta"]),
                        "n_seed_below_-100": int(r["n_seed_below_-100"]),
                        "n_seed_below_-500": int(r["n_seed_below_-500"])}
        ev["safe_eligible"] = bool(
            all(ev[t]["delta"] > -100.0 and ev[t]["worst_seed_delta"] >= -500.0
                for t in ("hopper", "walker")))
        evidence[arm] = ev
    eligible = [arm for arm in STRUCTURAL if evidence[arm]["safe_eligible"]]
    if eligible:
        mode = "A_safe_complementarity"
        ranked = sorted(eligible, key=lambda arm: (-evidence[arm]["halfcheetah"]["delta"],
                                                   STRUCTURAL.index(arm)))
        selected = ranked[:2]
    else:
        mode = "B_light_constraint_falsification"
        ranked = sorted(STRUCTURAL, key=lambda arm: (
            -min(evidence[arm]["hopper"]["delta"], evidence[arm]["walker"]["delta"]),
            -evidence[arm]["halfcheetah"]["delta"], STRUCTURAL.index(arm)))
        selected = ranked[:2]
    out = {
        "mode": mode, "selected": selected, "ranked": ranked,
        "rule": "safe-eligible: Hopper and Walker mean delta vs B > -100 and no seed "
                "delta < -500; rank safe-eligible by HC delta. Else rank all structural "
                "arms by min(Hopper,Walker) delta, then HC delta.",
        "evidence": evidence,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("mode", "selected", "ranked")}, indent=2))
    for arm in STRUCTURAL:
        ev = evidence[arm]
        print(f"{arm:10s} safe={ev['safe_eligible']} "
              f"H {ev['hopper']['delta']:+7.1f} (worst {ev['hopper']['worst_seed_delta']:+7.1f}) "
              f"W {ev['walker']['delta']:+7.1f} (worst {ev['walker']['worst_seed_delta']:+7.1f}) "
              f"HC {ev['halfcheetah']['delta']:+7.1f}")


if __name__ == "__main__":
    main()
