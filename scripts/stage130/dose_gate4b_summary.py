"""Summarise Stage 13.2 holdout dose-causal run with Holm-Bonferroni endpoints."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PRIMARY = [
    ("F16", "F1", "F16-F1 (exposure)"),
    ("A16", "B", "A16-B (anchor)"),
    ("G4_true4", "F16", "G4_true4-F16 (selection pressure)"),
    ("L16", "G4_true4", "L16-G4_true4 (locality)"),
    ("Burst", "F16s5", "Burst-F16s5 (spacing)"),
]
EXPECTED = {"B", "F1", "F16", "A16", "F16s5", "G4_true4", "L16", "Burst"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-terminate", action="store_true")
    p.add_argument("--seed-base", type=int, default=96)
    p.add_argument("--half", type=int, default=12)
    p.add_argument("--n-boot", type=int, default=20000)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1322026)
    mw = np.empty((a.n_boot, a.half)); rw = np.empty((a.n_boot, 64))
    for i in range(a.n_boot):
        mw[i] = np.bincount(rng.integers(a.half, size=a.half), minlength=a.half) / a.half
        rw[i] = np.bincount(rng.integers(64, size=64), minlength=64) / 64
    grid = [(s, r) for s in range(a.seed_base, a.seed_base + a.half) for r in range(650000, 650064)]
    z = defaultdict(lambda: defaultdict(dict)); quality = []
    raw = a.run / "raw"
    files = sorted(raw.glob("*.jsonl.gz"))
    assert not list(raw.glob("*.partial")), "partial files"
    for path in files:
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        assert not meta.get("smoke"), meta
        assert bool(meta.get("no_terminate")) == bool(a.no_terminate)
        with gzip.open(path, "rt") as f:
            for line in f:
                row = json.loads(line)
                key = (row["seed"], row["reset"])
                cell = (row["task"], row["policy"])
                assert len(row["rows"]) == len(EXPECTED)
                assert {x["arm"] for x in row["rows"]} == EXPECTED
                for x in row["rows"]:
                    assert key not in z[cell][x["arm"]], (cell, x["arm"], key)
                    z[cell][x["arm"]][key] = x
                quality.append({"task": row["task"], "policy": row["policy"], "seed": row["seed"],
                                "reset": row["reset"], "start": row["start"]})
    expected_cells = {("hopper", "iql"), ("walker", "iql"), ("hopper", "td3bc"),
                      ("walker", "td3bc"), ("halfcheetah", "iql")}
    assert set(z) == expected_cells, set(z)
    for cell, data in z.items():
        assert set(data) == EXPECTED
        for arm in data:
            assert set(data[arm]) == set(grid), (cell, arm, len(data[arm]))

    def field(group, key):
        arr = np.array([group[x][key] for x in grid], dtype=float).reshape(a.half, 64)
        assert np.isfinite(arr).all()
        return arr

    def stat(group, compare, key, d, p=None, holm=None):
        boot = (mw @ d * rw).sum(1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        row = {"group": group, "compare": compare, "metric": key,
               "mean": float(d.mean()), "lo": float(lo), "hi": float(hi),
               "positive_models": int((d.mean(1) > 0).sum()),
               "n_models": a.half}
        row.update({f"s{s}": float(v) for s, v in zip(range(a.seed_base, a.seed_base + a.half), d.mean(1))})
        if p is not None:
            row.update({"p_boot": float(p), **{k: v for k, v in (holm or {}).items()}})
        return row

    def boot_p(d):
        boot = (mw @ d * rw).sum(1)
        # two-sided bootstrap p-value; floor at 1/n_boot
        p = 2.0 * min(float((boot <= 0).mean()), float((boot >= 0).mean()))
        return max(p, 1.0 / a.n_boot)

    def save(name, rows):
        assert rows
        keys = []
        for r in rows:
            for k in r:
                if k not in keys: keys.append(k)
        with (a.out / name).open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)

    arms_rows, trace_rows, endpoint_rows = [], [], []
    primary_specs = []
    for (task, policy), data in sorted(z.items()):
        cell = f"{task}_{policy}"
        for arm in sorted(EXPECTED):
            x = data[arm]
            row = {"group": cell, "arm": arm}
            for k in ["ret", "length", "terminated", "truncated", "early100", "calls", "executed",
                      "discounted", "ret100", "decision_ms_total", "unhealthy_count"]:
                if k in x[next(iter(x))]:
                    row[k] = float(field(x, k).mean())
            row["decision_ms_per_call"] = (row["decision_ms_total"] / row["calls"]) if row["calls"] else 0.0
            row["recovered_rate"] = float(np.mean([x[k]["recovered"] for k in grid])) if "recovered" in x[next(iter(x))] else None
            arms_rows.append(row)
            # trace summaries
            traces = [x[k]["trace"] for k in grid if x[k].get("trace")]
            if traces:
                hs = [np.mean([t[1] for t in tr]) for tr in traces]
                ang = [np.mean([t[2] for t in tr]) for tr in traces]
                ma = [np.max(np.abs([t[2] for t in tr])) for tr in traces]
                dev = [np.mean([t[3] for t in tr]) for tr in traces]
                trace_rows.append({"group": cell, "arm": arm,
                                   "mean_height": float(np.mean(hs)),
                                   "mean_angle": float(np.mean(ang)),
                                   "max_abs_angle": float(np.mean(ma)),
                                   "mean_deviation": float(np.mean(dev)),
                                   "n_traces": len(traces)})
        for x, y, label in PRIMARY:
            d = field(data[x], "ret") - field(data[y], "ret")
            pval = boot_p(d)
            primary_specs.append((cell, label, x, y, field(data[x], "ret"), field(data[y], "ret"), d, pval))
    # Holm-Bonferroni over the full pre-registered family (2 tasks x 5 endpoints).
    order = sorted(range(len(primary_specs)), key=lambda i: primary_specs[i][7])
    m = len(primary_specs); running = 0.0; rejected_so_far = True
    holm = {}
    for rank, idx in enumerate(order, start=1):
        pval = primary_specs[idx][7]
        adj = min(1.0, pval * (m - rank + 1))
        running = max(running, adj)
        holm[idx] = {"holm_rank": rank, "holm_p": running,
                     "holm_alpha": 0.05 / (m - rank + 1),
                     "holm_sig": bool(running <= 0.05 and rejected_so_far)}
        if not (running <= 0.05 and rejected_so_far): rejected_so_far = False
    for i, (cell, label, x, y, xr, yr, d, pval) in enumerate(primary_specs):
        row = stat(cell, label, "ret", d, pval, holm[i])
        row.update({"arm_a": x, "arm_b": y, "mean_a": float(xr.mean()), "mean_b": float(yr.mean())})
        endpoint_rows.append(row)
    save("arms.csv", arms_rows)
    save("trace.csv", trace_rows or [{"group": "none"}])
    save("endpoints.csv", endpoint_rows)
    save("integrity.csv", quality)

    # Also emit all descriptive paired contrasts for the main table (not part of the 10-test family).
    desc = []
    for (task, policy), data in sorted(z.items()):
        cell = f"{task}_{policy}"
        pairs = [(x, y) for x, y, _ in PRIMARY] + [("F16", "B"), ("A16", "B"), ("F16s5", "F16"),
                                                    ("Burst", "F16"), ("G4_true4", "B"),
                                                    ("L16", "B"), ("L16", "F16")]
        seen = set()
        for x, y in pairs:
            if (x, y) in seen: continue
            seen.add((x, y))
            d = field(data[x], "ret") - field(data[y], "ret")
            desc.append(stat(cell, f"{x}-{y}", "ret", d))
    save("descriptive_paired.csv", desc)
    print(f"wrote {len(files)} shards; {len(endpoint_rows)} primary endpoints")
    for r in sorted(endpoint_rows, key=lambda r: (r["group"], r["holm_rank"])):
        print(r["group"], r["compare"], round(r["mean"], 1), [round(r["lo"], 1), round(r["hi"], 1)],
              "p=", round(r["p_boot"], 5), "holm_p=", round(r["holm_p"], 5), "sig=", r["holm_sig"])


if __name__ == "__main__":
    main()
