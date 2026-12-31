"""Check Stage 13.6 Phase 3A AntMaze gates 1-3 from saved logs/summaries."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def last_row(path: Path):
    if not path.exists():
        return None
    rows = list(csv.DictReader(path.open()))
    return rows[-1] if rows else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cql-tag", default="margin_a0.01")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    bands = {"umaze": (-75.0, -35.0), "medium_diverse": (-100.0, -50.0)}
    res = {"gate1_fqe": {}, "gate2_ddpm": {}, "gate3_completeness": {}}
    g1_ok = True
    for task in ("umaze", "medium_diverse"):
        plain = last_row(a.root / "checkpoints/stage136_antmaze/plain" / f"fqe_antmaze_{task}_s134.csv")
        cql = last_row(a.root / "checkpoints/stage136_antmaze" / a.cql_tag / f"fqe_antmaze_{task}_s134.csv")
        item = {"plain": plain, "cql": cql, "bands": bands[task]}
        if plain is not None:
            q = float(plain["val_q_mean"]); td = float(plain["val_td_rmse"])
            item["plain_checks"] = {
                "finite": all(abs(float(x)) < 1e12 for x in (q, td)),
                "td_lt_5": td < 5.0,
                "q_in_band": bands[task][0] <= q <= bands[task][1],
            }
            item["plain_pass"] = all(item["plain_checks"].values())
        else:
            item["plain_pass"] = False
        if cql is not None and plain is not None:
            qp = float(plain["val_q_mean"]); qc = float(cql["val_q_mean"])
            ratio = qc / qp if qp != 0 else float("nan")
            item["cql_checks"] = {
                "finite": all(abs(float(x)) < 1e12 for x in (qc, float(cql["val_td_rmse"]))),
                "td_lt_5": float(cql["val_td_rmse"]) < 5.0,
                "ratio_in_[0.75,1.05]": 0.75 <= ratio <= 1.05,
                "ood_gap_gt_0": float(cql["ood_gap"]) > 0.0,
            }
            item["q_ratio"] = ratio
            item["cql_pass"] = all(item["cql_checks"].values())
        else:
            item["cql_pass"] = False
        item["pass"] = bool(item["plain_pass"] and item["cql_pass"])
        g1_ok = g1_ok and item["pass"]
        res["gate1_fqe"][task] = item
    res["gate1_pass"] = bool(g1_ok)

    summary_path = a.root / "runs/stage136_antmaze/probes/summary/antmaze_probe_summary.csv"
    if summary_path.exists():
        rows = list(csv.DictReader(summary_path.open()))
        def get(task, protocol, mode, arm):
            for r in rows:
                if (r["task"] == task and r["protocol"] == protocol and
                        r["start_mode"] == mode and r["arm"] == arm):
                    return r
            return None
        b = get("umaze", "short", "early", "B")
        r16 = get("umaze", "short", "early", "R16")
        g2 = {"B_umaze": b, "R16_umaze": r16}
        if b and r16:
            g2["B_reproduced_ge_0.75"] = float(b["success_rate"]) >= 0.75
            g2["R16_ge_0.10"] = float(r16["success_rate"]) >= 0.10
            g2["pass"] = bool(g2["B_reproduced_ge_0.75"] and g2["R16_ge_0.10"])
        else:
            g2["pass"] = False
        res["gate2_ddpm"] = g2
        # Gate 3 completeness: required arms present with n=64.
        req = {
            ("umaze", "short", "early"): ["B", "R16", "F1", "F16", "A16", "G4_true4", "L16", "F16s5", "Burst"],
            ("medium_diverse", "short", "early"): ["B", "R16", "F1", "F16", "A16", "G4_true4", "L16", "F16s5", "Burst"],
            ("umaze", "dense1", "early"): ["B", "F_H0", "L_H0", "CQL_F_H0", "IDQL_exp90"],
            ("medium_diverse", "dense1", "early"): ["B", "F_H0", "L_H0", "CQL_F_H0", "IDQL_exp90"],
        }
        for key, arms in req.items():
            for arm in arms:
                row = get(*key, arm)
                res["gate3_completeness"][f"{key[0]}/{key[1]}/{key[2]}/{arm}"] = bool(
                    row is not None and int(row["n"]) == 64)
        g3 = all(res["gate3_completeness"].values()) if res["gate3_completeness"] else False
        res["gate3_pass"] = bool(g3)
    else:
        res["gate2_ddpm"] = {"pass": False, "note": "probe summary not found"}
        res["gate3_completeness"] = {}
        res["gate3_pass"] = False
    res["all_pass"] = bool(res["gate1_pass"] and res["gate2_ddpm"].get("pass") and res["gate3_pass"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({k: res[k] if k != "gate1_fqe" else
                      {t: {kk: res[k][t][kk] for kk in ("plain_pass", "cql_pass", "pass", "q_ratio")}
                       for t in res[k]} for k in ("gate1_pass", "gate2_ddpm", "gate3_pass", "all_pass")}, indent=2))


if __name__ == "__main__":
    main()
