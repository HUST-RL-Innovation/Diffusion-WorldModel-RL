"""P0-2c: paired bootstrap for back-front = LF-FL in the equal-exposure design."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


def main():
    base = Path("docs/results")
    rows = list(csv.DictReader((base / "stage130_p0b_frontback/p0b_all.csv").open(encoding="utf-8")))
    assert len(rows) == 24 * 64
    choices = {}
    with (base / "stage120_r06/choices.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["task"] == "hopper" and r["selector"] == "LF32":
                choices[(int(r["seed"]), int(r["batch"]))] = r["chosen"]
    z = np.array([[int(choices[(s, b)] == "F") for b in range(8)] for s in range(60, 84)])
    by_seed = {s: [r for r in rows if int(r["seed"]) == s] for s in range(60, 84)}
    rng = np.random.default_rng(119120)
    out = {}
    for nb in (4, 8):
        zz = z[:, :nb]
        w = zz - zz.mean(0)[None, :]
        vals = np.array([float(r["LF"]) - float(r["FL"]) for r in rows])
        est = float(np.mean([w[i, b] * np.mean([float(r["LF"]) - float(r["FL"]) for r in by_seed[60 + i]])
                             for i in range(24) for b in range(nb)]))
        boot = []
        for _ in range(20000):
            mi = rng.integers(0, 24, 24); bi = rng.integers(0, nb, nb); ri = rng.integers(0, 64, 64)
            zs = zz[mi][:, bi]; ws = zs - zs.mean(0)[None, :]
            means = np.array([[np.mean([float(by_seed[60 + m][r]["LF"]) - float(by_seed[60 + m][r]["FL"])
                                        for r in ri]) for m in mi]])
            boot.append(float((ws * means.T).mean()))
        out[f"{nb}batch"] = {"estimate": est,
                             "ci": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]}
    out["unweighted"] = float(np.mean([float(r["LF"]) - float(r["FL"]) for r in rows]))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
