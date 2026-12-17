"""X02-A: replicate the first/later crossover on the 24 new Hopper models."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def setup(repo: Path):
    prior = repo / "runs/stage115_local_rank_20261212"
    for p in reversed([str(repo), str(prior / "code"), str(repo / "scripts/stage115"), str(HERE)]):
        if p not in sys.path:
            sys.path.insert(0, p)


def load_r07(run_dir: Path):
    out = {}
    for path in sorted((run_dir / "raw").glob("test_*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                z = json.loads(line)
                if z["task"] != "hopper" or not (60 <= int(z["seed"]) <= 83):
                    continue
                reset = int(z["reset"])
                if not (640000 <= reset <= 640063):
                    continue
                out[(int(z["seed"]), reset)] = {"FF": z["arms"]["F"], "LL": z["arms"]["L"]}
    assert len(out) == 24 * 64, len(out)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--repo", required=True); r.add_argument("--run-dir", required=True)
    r.add_argument("--models-dir", required=True); r.add_argument("--index", type=int, required=True)
    q = sub.add_parser("qa"); q.add_argument("--repo", required=True); q.add_argument("--run-dir", required=True)
    q.add_argument("--models-dir", required=True); q.add_argument("--r07-run", required=True)
    a = sub.add_parser("analyze"); a.add_argument("--run-dir", required=True)
    a.add_argument("--r07-run", required=True); a.add_argument("--r06-dir", required=True)
    args = p.parse_args(argv)
    setup(Path(args.repo if hasattr(args, "repo") else "."))
    from x01 import load_models, run_rollout

    if args.cmd == "run":
        run = Path(args.run_dir)
        assert 0 <= args.index < 96
        seed = 60 + args.index // 4
        shard = args.index % 4
        actor, proposal, world, q = load_models(Path(args.models_dir), seed)
        env = gym.make("Hopper-v5"); torch.set_num_threads(1)
        dest = run / "raw" / f"x02a_{args.index:03d}.jsonl.gz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise FileExistsError(dest)
        with gzip.open(dest.with_suffix(".partial"), "xt", compresslevel=4) as f:
            for reset in range(640000 + shard * 16, 640000 + shard * 16 + 16):
                for first, later in (("F", "L"), ("L", "F")):
                    start = int(np.random.default_rng([114, reset]).integers(5, 25))
                    z = run_rollout(env, actor, proposal, world, q, reset, seed, start, first, later)
                    rec = {"seed": seed, "reset": reset, "start": start, "first_range": first,
                           "later_range": later, **z}
                    f.write(json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n")
        env.close(); dest.with_suffix(".partial").replace(dest)
        print(json.dumps({"index": args.index, "seed": seed, "shard": shard}))
    elif args.cmd == "qa":
        run = Path(args.run_dir); r07 = load_r07(Path(args.r07_run))
        env = gym.make("Hopper-v5"); torch.set_num_threads(1)
        rows = []
        for seed in (60, 61):
            actor, proposal, world, q = load_models(Path(args.models_dir), seed)
            for reset in (640000, 640001):
                start = int(np.random.default_rng([114, reset]).integers(5, 25))
                for first, later in (("F", "F"), ("L", "L")):
                    z = run_rollout(env, actor, proposal, world, q, reset, seed, start, first, later)
                    ref = r07[(seed, reset)]["FF" if first == "F" else "LL"]
                    ok = (abs(z["return"] - ref["return"]) <= 1e-5 and z["length"] == ref["length"]
                          and z["terminated"] == ref["terminated"] and z["truncated"] == ref["truncated"]
                          and [e["selected"] for e in z["events"]] == [e["selected"] for e in ref["events"]])
                    rows.append({"seed": seed, "reset": reset, "first": first, "later": later,
                                 "ok": ok, "return": z["return"], "ref_return": ref["return"]})
        env.close()
        passed = all(r["ok"] for r in rows)
        (run / "checks").mkdir(exist_ok=True)
        (run / "checks/x02a_qa.json").write_text(json.dumps({"passed": passed, "rows": rows}, indent=2), encoding="utf-8")
        print(json.dumps({"passed": passed, "episodes": len(rows)}))
        if not passed:
            raise SystemExit(1)
    else:
        run = Path(args.run_dir); r07 = load_r07(Path(args.r07_run))
        new = {}
        for p in sorted((run / "raw").glob("x02a_*.jsonl.gz")):
            with gzip.open(p, "rt") as f:
                for line in f:
                    z = json.loads(line)
                    new[(int(z["seed"]), int(z["reset"]), z["first_range"])] = z
        assert len(new) == 24 * 64 * 2, len(new)
        rows = []
        for seed in range(60, 84):
            for reset in range(640000, 640064):
                ff, ll = r07[(seed, reset)]["FF"], r07[(seed, reset)]["LL"]
                fl, lf = new[(seed, reset, "F")], new[(seed, reset, "L")]
                a = ((ff["return"] - lf["return"]) + (fl["return"] - ll["return"])) / 2
                b = ((ff["return"] - fl["return"]) + (lf["return"] - ll["return"])) / 2
                h = ff["return"] - fl["return"] - lf["return"] + ll["return"]
                assert abs((a + b) - (ff["return"] - ll["return"])) < 1e-8
                rows.append({"seed": seed, "reset": reset, "FF": ff["return"], "LL": ll["return"],
                             "FL": fl["return"], "LF": lf["return"], "first": a, "later": b,
                             "interaction": h, "total": ff["return"] - ll["return"]})
        # New LF32 weights from R06 choices, batches 0-3 (64 test starts).
        choices = {}
        with (Path(args.r06_dir) / "summary/choices.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["task"] == "hopper" and r["selector"] == "LF32":
                    choices[(int(r["seed"]), int(r["batch"]))] = r["chosen"]
        z = np.array([[int(choices[(s, b)] == "F") for b in range(4)] for s in range(60, 84)])
        p = z.mean(0); w = z - p[None, :]
        by_seed = {s: [r for r in rows if r["seed"] == s] for s in range(60, 84)}
        weighted = {k: float(np.mean([w[i, b] * np.mean([r[k] for r in by_seed[60 + i]]) for i in range(24) for b in range(4)]))
                    for k in ("first", "later", "interaction", "total")}
        unweighted = {k: float(np.mean([r[k] for r in rows])) for k in ("first", "later", "interaction", "total")}
        # Bootstrap over models, batches and starts (shared).
        rng = np.random.default_rng(119120)
        boot = {k: [] for k in unweighted}
        for _ in range(20000):
            mi = rng.integers(0, 24, 24); bi = rng.integers(0, 4, 4); ri = rng.integers(0, 64, 64)
            zs = z[mi][:, bi]; ps = zs.mean(0); ws = zs - ps[None, :]
            vals = {}
            for k in unweighted:
                means = np.array([[np.mean([by_seed[60 + m][r_idx_j][k] for r_idx_j in ri])
                                   for m in mi]])
                vals[k] = float((ws * means.T).mean())
                boot[k].append(vals[k])
        out = {"models": 24, "starts": 64, "unweighted": unweighted, "weighted_new_LF32": weighted,
               "bootstrap": {k: {"est": weighted[k], "lo": float(np.quantile(boot[k], .025)),
                                 "hi": float(np.quantile(boot[k], .975))} for k in boot}}
        (run / "summary").mkdir(exist_ok=True)
        with (run / "summary/x02a_all.csv").open("w", newline="", encoding="utf-8") as f:
            wtr = csv.DictWriter(f, fieldnames=list(rows[0])); wtr.writeheader(); wtr.writerows(rows)
        (run / "summary/x02a_effects.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
