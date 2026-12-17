"""R02 role-effect statistics for the Hopper four-role separation."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

PAIRS = [(52, 53), (54, 55), (56, 57), (58, 59)]
RESETS_BY_TASK = {"hopper": list(range(601000, 601064)),
                  "walker": list(range(602000, 602064))}
ARMS = ("F", "P4", "L_Hleft", "L_Hright")
H_LEVELS = (0, 1)


def read_raw(run_dir: Path, task: str):
    rows = []
    resets = RESETS_BY_TASK[task]
    files = sorted((run_dir / "raw").glob(f"mechanism_{task}_*.jsonl.gz"))
    assert len(files) == 256, len(files)
    seen = set()
    indices = set()
    for path in files:
        with gzip.open(path, "rt") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                pair = tuple(r["pair"])
                assert pair in PAIRS
                assert 0 <= int(r["index"]) < 256
                indices.add(int(r["index"]))
                assert r["block"] in (0, 1) and r["block_seed"] == pair[r["block"]]
                assert r["E"] in pair and r["C"] in pair and r["Q"] in pair
                assert r["reset"] in resets
                assert r["noise_seed"] == pair[0]
                assert set(r["arms"]) == set(ARMS), set(r["arms"])
                key = (pair, r["block"], r["E"], r["C"], r["Q"], r["reset"])
                assert key not in seen, key
                seen.add(key)
                rows.append(r)
    assert len(rows) == 4096, len(rows)
    assert len(seen) == 4096
    assert indices == set(range(256)), len(indices)
    return rows


def validate_rows(rows):
    """Check formal-row invariants that must hold without using test outcomes."""
    for r in rows:
        arms = r["arms"]
        firsts = [arms[a]["first"] for a in ARMS]
        if any(x is None for x in firsts):
            assert all(x is None for x in firsts), r["index"]
        else:
            for a in ("obs", "exec", "pool_sha", "score_sha"):
                vals = [x[a] for x in firsts]
                assert all(v == vals[0] for v in vals), (r["index"], a)
            assert all(arms[a]["first"]["near"] is None for a in ("F", "P4"))
            assert arms["L_Hleft"]["first"]["near"] is not None
            assert arms["L_Hright"]["first"]["near"] is not None
        for a in ARMS:
            z = arms[a]
            assert 1 <= z["length"] <= 1000
            assert z["terminated"] or z["truncated"]
            assert z["calls"] == len(z["events"])
            assert z["calls"] <= 16
            assert all(0 <= e["k"] < 16 for e in z["events"])
            assert all(0 <= e["selected"] < 32 for e in z["events"])


def build_arrays(rows, task):
    # returns[p, block, E, C, Q, H, reset, kind] for kind F/P4/L
    R = np.full((4, 2, 2, 2, 2, 2, 64, 3), np.nan)
    for r in rows:
        p = PAIRS.index(tuple(r["pair"]))
        b = r["block"]
        e = int(r["E"] == r["pair"][1])
        c = int(r["C"] == r["pair"][1])
        q = int(r["Q"] == r["pair"][1])
        ri = r["reset"] - RESETS_BY_TASK[task][0]
        for h in (0, 1):
            R[p, b, e, c, q, h, ri, 0] = r["arms"]["F"]["return"]
            R[p, b, e, c, q, h, ri, 1] = r["arms"]["P4"]["return"]
            R[p, b, e, c, q, h, ri, 2] = r["arms"][f"L_H{'left' if h == 0 else 'right'}"]["return"]
    assert np.isfinite(R).all()
    return R


def half_means(X, idx0, idx1, half0, half1):
    """Mean over resampled starts in each half for array [..., 64, 3]."""
    a = X[..., half0, :][..., idx0, :].mean(axis=-2)
    b = X[..., half1, :][..., idx1, :].mean(axis=-2)
    return a, b


def effects_from_means(m0, m1):
    """Compute six role effects from half means [P,B,E,C,Q,H]."""
    out = {}
    # E
    d0 = m0[:, :, 1] - m0[:, :, 0]
    d1 = m1[:, :, 1] - m1[:, :, 0]
    out["E"] = (d0.mean(), d1.mean(), (d0 * d1).mean())
    # H
    d0 = m0[..., 1] - m0[..., 0]
    d1 = m1[..., 1] - m1[..., 0]
    out["H"] = (d0.mean(), d1.mean(), (d0 * d1).mean())
    # C
    d0 = m0[:, :, :, 1] - m0[:, :, :, 0]
    d1 = m1[:, :, :, 1] - m1[:, :, :, 0]
    out["C"] = (d0.mean(), d1.mean(), (d0 * d1).mean())
    # Q: subtract the Q axis (axis -2), keeping H.
    d0 = m0[:, :, :, :, 1, :] - m0[:, :, :, :, 0, :]
    d1 = m1[:, :, :, :, 1, :] - m1[:, :, :, :, 0, :]
    out["Q"] = (d0.mean(), d1.mean(), (d0 * d1).mean())
    # E x H: double difference over E and H
    dd0 = (m0[:, :, 1, :, :, 1] - m0[:, :, 0, :, :, 1]) - (
        m0[:, :, 1, :, :, 0] - m0[:, :, 0, :, :, 0])
    dd1 = (m1[:, :, 1, :, :, 1] - m1[:, :, 0, :, :, 1]) - (
        m1[:, :, 1, :, :, 0] - m1[:, :, 0, :, :, 0])
    out["ExH"] = (dd0.mean(), dd1.mean(), (dd0 * dd1).mean())
    # C x Q: double difference over C and Q, fixed E and H
    dd0 = (m0[:, :, :, 1, 1, :] - m0[:, :, :, 0, 1, :]) - (
        m0[:, :, :, 1, 0, :] - m0[:, :, :, 0, 0, :])
    dd1 = (m1[:, :, :, 1, 1, :] - m1[:, :, :, 0, 1, :]) - (
        m1[:, :, :, 1, 0, :] - m1[:, :, :, 0, 0, :])
    out["CxQ"] = (dd0.mean(), dd1.mean(), (dd0 * dd1).mean())
    return out


def effects_for_pair(m0, m1, pair_index):
    # Same formulas with the pair axis dropped.
    z0, z1 = m0[pair_index], m1[pair_index]
    out = {}
    for name, d0, d1 in (
        ("E", z0[:, 1] - z0[:, 0], z1[:, 1] - z1[:, 0]),
        ("H", z0[..., 1] - z0[..., 0], z1[..., 1] - z1[..., 0]),
        ("C", z0[:, :, 1] - z0[:, :, 0], z1[:, :, 1] - z1[:, :, 0]),
        ("Q", z0[:, :, :, 1, :] - z0[:, :, :, 0, :],
         z1[:, :, :, 1, :] - z1[:, :, :, 0, :]),
        ("ExH", (z0[:, 1, :, :, 1] - z0[:, 0, :, :, 1]) - (
            z0[:, 1, :, :, 0] - z0[:, 0, :, :, 0]),
         (z1[:, 1, :, :, 1] - z1[:, 0, :, :, 1]) - (
            z1[:, 1, :, :, 0] - z1[:, 0, :, :, 0])),
        ("CxQ", (z0[:, :, 1, 1, :] - z0[:, :, 0, 1, :]) - (
            z0[:, :, 1, 0, :] - z0[:, :, 0, 0, :]),
         (z1[:, :, 1, 1, :] - z1[:, :, 0, 1, :]) - (
            z1[:, :, 1, 0, :] - z1[:, :, 0, 0, :])),
    ):
        out[name] = (d0.mean(), d1.mean(), (d0 * d1).mean())
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--task", choices=["hopper", "walker"], default="hopper")
    p.add_argument("--bootstrap", type=int, default=20000)
    p.add_argument("--seed", type=int, default=119120)
    args = p.parse_args(argv)
    run_dir = Path(args.run_dir)
    out = Path(args.out_dir) if args.out_dir else run_dir / "summary"
    out.mkdir(parents=True, exist_ok=True)
    task = args.task
    rows = read_raw(run_dir, task)
    validate_rows(rows)
    R = build_arrays(rows, task)
    half0 = np.arange(0, 64, 2)
    half1 = np.arange(1, 64, 2)
    m0, m1 = half_means(R, np.arange(32), np.arange(32), half0, half1)
    # m shape P,B,E,C,Q,H,3; derive deltas on the fly.
    def deltas(m):
        F, P4, L = m[..., 0], m[..., 1], m[..., 2]
        return {"F-L": F - L, "F-P4": F - P4, "P4-L": P4 - L}
    d0 = deltas(m0); d1 = deltas(m1)
    effects = {k: effects_from_means(d0[k], d1[k]) for k in d0}
    # Pooled estimates and per-pair estimates.
    pair_effects = {}
    for estimand in d0:
        for j in range(4):
            pair_effects[(estimand, j)] = effects_for_pair(
                d0[estimand], d1[estimand], j)
    # Leave-one-pair-out pooled values.
    loo = {}
    for estimand in d0:
        for j in range(4):
            vals = {}
            for name in ("E", "H", "C", "Q", "ExH", "CxQ"):
                a = np.delete(d0[estimand], j, axis=0)
                b = np.delete(d1[estimand], j, axis=0)
                vals[name] = effects_from_means(a, b)[name]
            loo[(estimand, j)] = vals
    # Bootstrap resampling complete starts within each parity half.
    rng = np.random.default_rng(args.seed)
    R0 = R[..., half0, :]
    R1 = R[..., half1, :]
    boot = {est: {name: [] for name in ("E", "H", "C", "Q", "ExH", "CxQ")}
            for est in d0}
    for _ in range(args.bootstrap):
        idx0 = rng.integers(0, 32, 32)
        idx1 = rng.integers(0, 32, 32)
        rm0 = R0[..., idx0, :].mean(axis=-2)
        rm1 = R1[..., idx1, :].mean(axis=-2)
        bm0 = deltas(rm0); bm1 = deltas(rm1)
        for est in bm0:
            e = effects_from_means(bm0[est], bm1[est])
            for name in e:
                boot[est][name].append(e[name][2])
    effects_dir = out / "role_effects.csv"
    leave_dir = out / "role_leave_one_pair_out.csv"
    pair_dir = out / "role_pair_effects.csv"
    cells_dir = out / "role_cells.csv"
    names = ("E", "H", "C", "Q", "ExH", "CxQ")
    with effects_dir.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow([
            "task", "estimand", "effect", "I", "raw_mean_d", "raw_mean_d0", "raw_mean_d1",
            "boot_lo", "boot_hi", "bonferroni_lo", "bonferroni_hi", "bonferroni_m",
            "leave_one_pair_min", "stable_positive", "sign_consistency"])
        for est in ("F-L", "F-P4", "P4-L"):
            for name in names:
                d0m, d1m, I = effects[est][name]
                B = np.asarray(boot[est][name])
                lo, hi = np.quantile(B, [0.025, 0.975])
                blo, bhi = np.quantile(B, [0.025 / 6, 1 - 0.025 / 6])
                loo_vals = [loo[(est, j)][name][2] for j in range(4)]
                stable = bool(blo > 0 and min(loo_vals) > 0)
                # Sign consistency is descriptive: both halves' mean changes share a sign.
                sign = int(np.sign(d0m) == np.sign(d1m) and d0m != 0)
                w.writerow([task, est, name, I, (d0m + d1m) / 2, d0m, d1m,
                            lo, hi, blo, bhi, 6, min(loo_vals), stable, sign])
    with leave_dir.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["task", "estimand", "effect", "excluded_pair", "I", "raw_mean_d"])
        for est in ("F-L", "F-P4", "P4-L"):
            for name in names:
                for j in range(4):
                    w.writerow([task, est, name, f"{PAIRS[j][0]}-{PAIRS[j][1]}",
                                loo[(est, j)][name][2],
                                (loo[(est, j)][name][0] + loo[(est, j)][name][1]) / 2])
    with pair_dir.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["task", "estimand", "effect", "pair", "I", "raw_mean_d", "raw_d0", "raw_d1"])
        for est in ("F-L", "P4-L", "F-P4"):
            for name in names:
                for j in range(4):
                    a, b, I = pair_effects[(est, j)][name]
                    w.writerow([task, est, name, f"{PAIRS[j][0]}-{PAIRS[j][1]}", I,
                                (a + b) / 2, a, b])
    with cells_dir.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow([
            "task", "pair", "block", "block_seed", "E", "C", "Q", "H", "arm",
            "reset", "start", "return", "length", "terminated", "truncated", "calls"])
        for r in rows:
            for arm in ARMS:
                h = 0 if arm == "L_Hleft" else (1 if arm == "L_Hright" else "")
                z = r["arms"][arm]
                w.writerow([task, f"{r['pair'][0]}-{r['pair'][1]}", r["block"],
                            r["block_seed"], r["E"], r["C"], r["Q"], h, arm,
                            r["reset"], r["start"], z["return"], z["length"],
                            z["terminated"], z["truncated"], z["calls"]])
    # Compact JSON of all effects for plots/tables.
    (out / "role_effects.json").write_text(json.dumps({
        "effects": {est: {n: {"I": effects[est][n][2],
                               "raw_d0": effects[est][n][0],
                               "raw_d1": effects[est][n][1]} for n in names}
                    for est in effects},
        "pair_effects": {est: {n: {f"{PAIRS[j][0]}-{PAIRS[j][1]}": pair_effects[(est, j)][n][2]
                                    for j in range(4)} for n in names}
                         for est in effects},
        "bootstrap": {"replicates": args.bootstrap, "seed": args.seed},
        "counts": {"rows": len(rows), "episodes": len(rows) * 4, "pairs": 4,
                   "blocks": 2, "resets": 64},
    }, indent=2), encoding="utf-8")
    (out / "role_checks.json").write_text(json.dumps({
        "passed": True,
        "files": 256,
        "reset_rows": len(rows),
        "episodes": len(rows) * 4,
        "pairs": 4,
        "blocks": 2,
        "resets": 64,
        "arms": list(ARMS),
        "first_decision_obs_exec_pool_score_equal_across_arms": True,
        "F_P4_first_near_absent": True,
        "unique_keys": True,
        "unique_indices_0_255": True,
        "all_resets": True,
    }, indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
