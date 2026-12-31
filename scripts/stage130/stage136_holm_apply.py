"""Apply a pre-registered Holm-Bonferroni family to Stage 13.6 summary rows."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", required=True, help="comma-separated summary CSVs")
    p.add_argument("--family", type=Path, required=True, help="JSON list of selectors")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--alpha", type=float, default=0.05)
    a = p.parse_args(); a.out_dir.mkdir(parents=True, exist_ok=True)
    family = json.loads(a.family.read_text())
    assert isinstance(family, list) and family
    paths = [Path(x) for x in a.inputs.split(",") if x]
    tables = {}
    index = {}
    for path in paths:
        rows = list(csv.DictReader(path.open()))
        tables[path] = rows
        for i, r in enumerate(rows):
            key = (r["task"], r["tag"], r["contrast"], r["arm"])
            if key in index:
                raise ValueError(f"duplicate selector in summary inputs: {key}")
            index[key] = (path, i, r)
    selected = []
    for sel in family:
        key = (sel["task"], sel["tag"], sel["contrast"], sel["arm"])
        if key not in index:
            raise KeyError(f"pre-registered family selector missing from summaries: {key}")
        path, i, r = index[key]
        selected.append((key, path, i, r, float(r["p_boot"])))
    m = len(selected)
    order = sorted(range(m), key=lambda j: selected[j][4])
    p_holm = [None] * m
    running = 0.0
    for rank, j in enumerate(order):
        adj = min(1.0, max(running, (m - rank) * selected[j][4]))
        running = adj
        p_holm[j] = adj
    family_out = []
    for j, (key, path, i, r, pval) in enumerate(selected):
        rr = dict(r)
        rr["family"] = a.family.name
        rr["p_holm"] = p_holm[j]
        rr["holm_sig"] = int(p_holm[j] < a.alpha)
        family_out.append(rr)
    with (a.out_dir / "holm_family.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(family_out[0])); w.writeheader(); w.writerows(family_out)
    # Write copies of all summary tables with Holm columns populated for family rows.
    holm_map = {}
    for j, (key, path, i, r, pval) in enumerate(selected):
        holm_map[(str(path), i)] = (a.family.name, p_holm[j], int(p_holm[j] < a.alpha))
    for path, rows in tables.items():
        out_rows = []
        for i, r in enumerate(rows):
            rr = dict(r)
            if (str(path), i) in holm_map:
                fam, ph, sig = holm_map[(str(path), i)]
                rr["family"] = fam; rr["p_holm"] = ph; rr["holm_sig"] = sig
            else:
                rr["family"] = ""; rr["p_holm"] = ""; rr["holm_sig"] = ""
            out_rows.append(rr)
        with (a.out_dir / path.name).open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0])); w.writeheader(); w.writerows(out_rows)
    print(f"Holm family={a.family.name} m={m} alpha={a.alpha}")
    for j in order:
        key, path, i, r, pval = selected[j]
        fam_row = family_out[j]
        print(f"{key[0]:11s} {key[2]:15s} {key[3]:14s} d={float(r['delta']):+8.1f} "
              f"CI=[{float(r['ci_lo']):+8.1f},{float(r['ci_hi']):+8.1f}] "
              f"p={pval:.5f} p_holm={fam_row['p_holm']:.5f} sig={bool(fam_row['holm_sig'])}")


if __name__ == "__main__":
    main()
