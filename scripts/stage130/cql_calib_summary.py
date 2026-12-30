"""Summarise Stage 13.5 Hopper s84 CQL numerical-calibration scan."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    plain = a.root / "checkpoints/stage130_ens_200k/fqe_hopper_s84.csv"
    rows_plain = list(csv.DictReader(plain.open()))
    plain30 = next(float(r["val_q_mean"]) for r in rows_plain if int(r["step"]) == 30000)
    plain100 = float(rows_plain[-1]["val_q_mean"])
    rows = []
    for d in sorted((a.root / "checkpoints/stage135_cql_calib").glob("*")):
        f = d / "fqe_hopper_s84.csv"
        if not f.exists():
            continue
        last = list(csv.DictReader(f.open()))[-1]
        q = float(last["val_q_mean"]); td = float(last["val_td_rmse"])
        qrand = float(last["val_q_rand_mean"]); gap = float(last["ood_gap"])
        rows.append({
            "tag": d.name, "steps": int(last["step"]), "val_td_rmse": td,
            "val_q_mean": q, "val_q_mean_over_plain100": q / plain100,
            "val_q_rand_mean": qrand, "ood_gap": gap,
            "plain_q30": plain30, "plain_q100": plain100,
            "quick_gate_385_td5": bool(q <= 385.0 and td <= 5.0),
            "final_gate_1p05plain_td5": bool(q <= 1.05 * plain100 and td <= 5.0),
        })
    with (a.out / "cql_calib.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['tag']:16s} q={r['val_q_mean']:.1f} td={r['val_td_rmse']:.2f} "
              f"gap={r['ood_gap']:.1f} quick={r['quick_gate_385_td5']} final={r['final_gate_1p05plain_td5']}")


if __name__ == "__main__":
    main()
