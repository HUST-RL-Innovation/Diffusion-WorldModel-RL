"""X02-B: dose and spacing of subsequent searches after a fixed first search."""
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

ARMS = {
    "F0": ("F", set()),
    "FL4": ("F", {1, 2, 3, 4}),
    "FL8": ("F", set(range(1, 9))),
    "FL8s": ("F", {1, 3, 5, 7, 9, 11, 13, 15}),
    "L0": ("L", set()),
    "LF4": ("L", {1, 2, 3, 4}),
    "LF8": ("L", set(range(1, 9))),
}


def setup(repo: Path):
    prior = repo / "runs/stage115_local_rank_20261212"
    for p in reversed([str(repo), str(prior / "code"), str(repo / "scripts/stage115"), str(HERE)]):
        if p not in sys.path:
            sys.path.insert(0, p)


def seed_config(seed):
    pair = (52, 53) if seed in (52, 53) else ((54, 55) if seed in (54, 55) else
             ((56, 57) if seed in (56, 57) else (58, 59)))
    return pair


def run_arm(env, actor, proposal, world, q, reset, noise_seed, start, arm):
    from types import SimpleNamespace
    from scripts.stage105_walker_audit import TeacherAdapter
    from models.stage5.policy import imagined_value
    first, later_ks = ARMS[arm]
    adapter = SimpleNamespace(actor=TeacherAdapter(actor), q1=q.q1, q2=q.q2)
    obs, _ = env.reset(seed=reset)
    noise = np.random.default_rng([noise_seed, reset]).integers(0, np.iinfo(np.int64).max, 1000)
    events = []; first_rec = None; ret = 0.0; term = trunc = False
    for t in range(1000):
        a = np.asarray(actor.act(obs), dtype=np.float32)
        rel = t - start
        if 0 <= rel and rel % 5 == 0 and rel // 5 < 16:
            k = rel // 5
            if k == 0 or k in later_ks:
                mode = first if k == 0 else first  # placeholder, overwritten below
                if k == 0:
                    mode = first
                else:
                    mode = "L" if first == "F" else "F"
                torch.manual_seed(int(noise[t]))
                with torch.no_grad():
                    pool = proposal.sample_many(torch.as_tensor(obs, dtype=torch.float32).view(1, -1),
                                                num_samples=32)[0]
                anchor = np.asarray(actor.act(obs), dtype=np.float32)
                d2 = (pool - torch.as_tensor(anchor, dtype=torch.float32)).square().sum(1)
                near = torch.argsort(d2, stable=True)[:4].numpy()
                state = torch.as_tensor(obs, dtype=torch.float32).view(1, -1).repeat(32, 1)
                with torch.no_grad():
                    score, _ = imagined_value(state, pool, world, adapter, 0.99, 2, 1.0)
                idx = int(score.argmax()) if mode == "F" else int(near[int(score[near].argmax())])
                a = pool[idx].numpy()
                events.append({"k": k, "mode": mode, "selected": idx, "action": [float(x) for x in a]})
                if k == 0:
                    first_rec = {"k": 0, "mode": mode, "selected": idx,
                                 "obs": [float(x) for x in obs],
                                 "action": [float(x) for x in a],
                                 "pool_sha": __import__("hashlib").sha256(pool.numpy().tobytes()).hexdigest(),
                                 "score_sha": __import__("hashlib").sha256(score.numpy().tobytes()).hexdigest(),
                                 "near": [int(x) for x in near]}
        obs, r, term, trunc, _ = env.step(a)
        ret += float(r)
        if term or trunc:
            break
    return {"return": ret, "length": t + 1,
            "terminated": bool(term), "truncated": bool(trunc),
            "first": first_rec, "events": events}


def load_x01(run_dir):
    out = {}
    for r in csv.DictReader((run_dir / "summary/x01_all.csv").open(encoding="utf-8")):
        if int(r["seed"]) in range(52, 60):
            out[(int(r["seed"]), int(r["reset"]))] = r
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--repo", required=True); r.add_argument("--run-dir", required=True)
    r.add_argument("--models-dir", required=True); r.add_argument("--index", type=int, required=True)
    q = sub.add_parser("qa"); q.add_argument("--repo", required=True); q.add_argument("--run-dir", required=True)
    q.add_argument("--models-dir", required=True); q.add_argument("--x01-run", required=True)
    q.add_argument("--stage119-run", required=True)
    a = sub.add_parser("analyze"); a.add_argument("--run-dir", required=True); a.add_argument("--x01-run", required=True)
    args = p.parse_args(argv)
    setup(Path(args.repo if hasattr(args, "repo") else "."))
    from x01 import load_models
    if args.cmd == "run":
        run = Path(args.run_dir)
        assert 0 <= args.index < 32
        seed = 52 + args.index // 4
        shard = args.index % 4
        actor, proposal, world, q = load_models(Path(args.models_dir), seed)
        env = gym.make("Hopper-v5"); torch.set_num_threads(1)
        dest = run / "raw" / f"x02b_{args.index:03d}.jsonl.gz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise FileExistsError(dest)
        with gzip.open(dest.with_suffix(".partial"), "xt", compresslevel=4) as f:
            for reset in range(601000 + shard * 16, 601000 + shard * 16 + 16):
                start = int(np.random.default_rng([114, reset]).integers(5, 25))
                out = {}
                for arm in ARMS:
                    out[arm] = run_arm(env, actor, proposal, world, q, reset, seed_config(seed)[0], start, arm)
                f.write(json.dumps({"seed": seed, "reset": reset, "start": start, "arms": out},
                                   allow_nan=False, separators=(",", ":")) + "\n")
        env.close(); dest.with_suffix(".partial").replace(dest)
        print(json.dumps({"index": args.index, "seed": seed, "shard": shard}))
    elif args.cmd == "qa":
        from x01 import stage119_rows
        run = Path(args.run_dir); old = stage119_rows(Path(args.stage119_run))
        env = gym.make("Hopper-v5"); torch.set_num_threads(1)
        rows = []
        for seed in (52, 53):
            actor, proposal, world, q = load_models(Path(args.models_dir), seed)
            for reset in (601000, 601001):
                start = int(np.random.default_rng([114, reset]).integers(5, 25))
                for arm in ("F0", "L0"):
                    z = run_arm(env, actor, proposal, world, q, reset, seed_config(seed)[0], start, arm)
                    ref = old[(seed, reset)]["FF" if arm == "F0" else "LL"]
                    ok = (z["first"] is not None and ref["first"] is not None
                          and z["first"]["selected"] == ref["first"]["selected"]
                          and z["first"]["pool_sha"] == ref["first"]["pool_sha"])
                    rows.append({"seed": seed, "reset": reset, "arm": arm, "ok": ok})
        env.close()
        passed = all(r["ok"] for r in rows)
        (run / "checks").mkdir(exist_ok=True)
        (run / "checks/x02b_qa.json").write_text(json.dumps({"passed": passed, "rows": rows}, indent=2), encoding="utf-8")
        print(json.dumps({"passed": passed, "episodes": len(rows)}))
        if not passed:
            raise SystemExit(1)
    else:
        run = Path(args.run_dir); x01 = load_x01(Path(args.x01_run))
        new = {}
        for p in sorted((run / "raw").glob("x02b_*.jsonl.gz")):
            with gzip.open(p, "rt") as f:
                for line in f:
                    z = json.loads(line)
                    new[(int(z["seed"]), int(z["reset"]))] = z["arms"]
        assert len(new) == 512, len(new)
        rows = []
        for seed in range(52, 60):
            for reset in range(601000, 601064):
                r = x01[(seed, reset)]
                a = new[(seed, reset)]
                arm_vals = {"FF15": float(r["FF"]), "LL15": float(r["LL"]),
                            "FL15": float(r["FL"]), "LF15": float(r["LF"])}
                arm_vals.update({k: float(v["return"]) for k, v in a.items()})
                rows.append({"seed": seed, "reset": reset, **arm_vals})
        contrasts = {
            "FL4-F0": lambda r: r["FL4"] - r["F0"],
            "FL8-F0": lambda r: r["FL8"] - r["F0"],
            "FL15-F0": lambda r: r["FL15"] - r["F0"],
            "FF15-F0": lambda r: r["FF15"] - r["F0"],
            "FL15-FF15": lambda r: r["FL15"] - r["FF15"],
            "LF4-L0": lambda r: r["LF4"] - r["L0"],
            "LF8-L0": lambda r: r["LF8"] - r["L0"],
            "LF15-L0": lambda r: r["LF15"] - r["L0"],
            "LL15-L0": lambda r: r["LL15"] - r["L0"],
            "LF15-LL15": lambda r: r["LF15"] - r["LL15"],
            "FL8s-FL8": lambda r: r["FL8s"] - r["FL8"],
            "FL8-FL4": lambda r: r["FL8"] - r["FL4"],
            "FL15-FL8": lambda r: r["FL15"] - r["FL8"],
        }
        means = {}
        for k, f in contrasts.items():
            vals = [f(r) for r in rows]
            means[k] = float(np.mean(vals))
        arm_means = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("seed", "reset")}
        # Bootstrap over models and starts (unweighted, shared indices).
        rng = np.random.default_rng(119120)
        boot = {k: [] for k in contrasts}
        for _ in range(20000):
            mi = rng.integers(0, 8, 8); ri = rng.integers(0, 64, 64)
            rs = [rows[mi[i] * 64 + ri[j]] for i in range(8) for j in range(64)]
            for k, f in contrasts.items():
                boot[k].append(float(np.mean([f(r) for r in rs])))
        effects = {k: {"est": means[k], "lo": float(np.quantile(boot[k], .025)),
                       "hi": float(np.quantile(boot[k], .975))} for k in contrasts}
        out = {"n_models": 8, "n_starts": 64, "arm_means": arm_means,
               "contrasts": effects, "bootstrap": 20000}
        (run / "summary").mkdir(exist_ok=True)
        with (run / "summary/x02b_all.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        (run / "summary/x02b_effects.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
