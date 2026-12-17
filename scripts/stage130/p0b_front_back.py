"""P0-2: equal-exposure front-8 vs back-8 crossover on 24 new Hopper models.

FF/LL (all-16 F / all-16 L) are reused from R07 deployment.  Two new arms are
collected: FL = F for opportunities 0..7 then L for 8..15; LF = L for 0..7 then
F for 8..15.  Each new arm has 24 models x 64 starts = 1,536 episodes.
"""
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


def setup(repo: Path):
    for p in [str(repo / "scripts/stage120"), str(repo / "scripts/stage115"),
              str(repo / "runs/stage115_local_rank_20261212/code"), str(repo)]:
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


@torch.inference_mode()
def run_frontback(env, actor, proposal, world, q, reset, noise_seed, start, front, back):
    from types import SimpleNamespace
    from scripts.stage105_walker_audit import TeacherAdapter
    from models.stage5.policy import imagined_value
    adapter = SimpleNamespace(actor=TeacherAdapter(actor), q1=q.q1, q2=q.q2)
    obs, _ = env.reset(seed=reset)
    noise = np.random.default_rng([noise_seed, reset]).integers(0, np.iinfo(np.int64).max, 1000)
    events = []; first_rec = None; rewards = []; term = trunc = False
    for t in range(1000):
        act = np.asarray(actor.act(obs), dtype=np.float32)
        rel = t - start
        if 0 <= rel and rel % 5 == 0 and rel // 5 < 16:
            k = rel // 5
            mode = front if k < 8 else back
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
            act = pool[idx].numpy()
            ev = {"k": k, "mode": mode, "selected": idx, "action": [float(x) for x in act]}
            events.append(ev)
            if k == 0:
                first_rec = {"k": 0, "mode": mode, "selected": idx,
                             "action": [float(x) for x in act]}
        obs, r, term, trunc, _ = env.step(act)
        rewards.append(float(r))
        if term or trunc:
            break
    assert term or trunc
    return {"return": float(sum(rewards)), "length": len(rewards),
            "terminated": bool(term), "truncated": bool(trunc),
            "first": first_rec, "events": events}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--repo", required=True); r.add_argument("--run-dir", required=True)
    r.add_argument("--models-dir", required=True); r.add_argument("--index", type=int, required=True)
    q = sub.add_parser("qa"); q.add_argument("--repo", required=True); q.add_argument("--run-dir", required=True)
    q.add_argument("--models-dir", required=True); q.add_argument("--r07-run", required=True)
    a = sub.add_parser("analyze"); a.add_argument("--repo", required=True); a.add_argument("--run-dir", required=True)
    a.add_argument("--r07-run", required=True); a.add_argument("--r06-dir", required=True)
    args = p.parse_args(argv)
    setup(Path(args.repo))
    from x01 import load_models, run_rollout

    if args.cmd == "run":
        run = Path(args.run_dir)
        assert 0 <= args.index < 96
        seed = 60 + args.index // 4
        shard = args.index % 4
        actor, proposal, world, q = load_models(Path(args.models_dir), seed)
        env = gym.make("Hopper-v5"); torch.set_num_threads(1)
        dest = run / "raw" / f"p0b_{args.index:03d}.jsonl.gz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise FileExistsError(dest)
        with gzip.open(dest.with_suffix(".partial"), "xt", compresslevel=4) as f:
            for reset in range(640000 + shard * 16, 640000 + shard * 16 + 16):
                start = int(np.random.default_rng([114, reset]).integers(5, 25))
                for front, back in (("F", "L"), ("L", "F")):
                    z = run_frontback(env, actor, proposal, world, q, reset, seed, start, front, back)
                    rec = {"seed": seed, "reset": reset, "start": start,
                           "front_range": front, "back_range": back, **z}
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
                for first in ("F", "L"):
                    z = run_rollout(env, actor, proposal, world, q, reset, seed, start, first, first)
                    ref = r07[(seed, reset)]["FF" if first == "F" else "LL"]
                    ok = (abs(z["return"] - ref["return"]) <= 1e-5 and z["length"] == ref["length"]
                          and z["terminated"] == ref["terminated"] and z["truncated"] == ref["truncated"]
                          and [e["selected"] for e in z["events"]] == [e["selected"] for e in ref["events"]])
                    rows.append({"seed": seed, "reset": reset, "first": first, "ok": ok,
                                 "return": z["return"], "ref_return": ref["return"]})
        env.close()
        passed = all(r["ok"] for r in rows)
        (run / "checks").mkdir(exist_ok=True)
        (run / "checks/p0b_qa.json").write_text(json.dumps({"passed": passed, "rows": rows}, indent=2), encoding="utf-8")
        print(json.dumps({"passed": passed, "episodes": len(rows)}))
        if not passed:
            raise SystemExit(1)
    else:
        run = Path(args.run_dir); r07 = load_r07(Path(args.r07_run))
        new = {}
        for p in sorted((run / "raw").glob("p0b_*.jsonl.gz")):
            with gzip.open(p, "rt") as f:
                for line in f:
                    z = json.loads(line)
                    arm = "FL" if (z["front_range"], z["back_range"]) == ("F", "L") else "LF"
                    assert (z["front_range"], z["back_range"]) in (("F", "L"), ("L", "F"))
                    new[(int(z["seed"]), int(z["reset"]), arm)] = z
        assert len(new) == 24 * 64 * 2, len(new)
        rows = []
        for seed in range(60, 84):
            for reset in range(640000, 640064):
                ff, ll = r07[(seed, reset)]["FF"], r07[(seed, reset)]["LL"]
                fl, lf = new[(seed, reset, "FL")], new[(seed, reset, "LF")]
                front = ((ff["return"] - lf["return"]) + (fl["return"] - ll["return"])) / 2
                back = ((ff["return"] - fl["return"]) + (lf["return"] - ll["return"])) / 2
                inter = ff["return"] - fl["return"] - lf["return"] + ll["return"]
                total = ff["return"] - ll["return"]
                assert abs(front + back - total) < 1e-8
                rows.append({"seed": seed, "reset": reset, "FF": ff["return"], "LL": ll["return"],
                             "FL": fl["return"], "LF": lf["return"], "front": front, "back": back,
                             "interaction": inter, "total": total,
                             "FL_len": fl["length"], "LF_len": lf["length"],
                             "FL_calls": len(fl["events"]), "LF_calls": len(lf["events"]),
                             "FL_front_calls": sum(1 for e in fl["events"] if e["k"] < 8),
                             "FL_back_calls": sum(1 for e in fl["events"] if e["k"] >= 8),
                             "LF_front_calls": sum(1 for e in lf["events"] if e["k"] < 8),
                             "LF_back_calls": sum(1 for e in lf["events"] if e["k"] >= 8)})
        choices = {}
        with (Path(args.r06_dir) / "summary/choices.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["task"] == "hopper" and r["selector"] == "LF32":
                    choices[(int(r["seed"]), int(r["batch"]))] = r["chosen"]
        z = np.array([[int(choices[(s, b)] == "F") for b in range(8)] for s in range(60, 84)])
        by_seed = {s: [r for r in rows if r["seed"] == s] for s in range(60, 84)}
        keys = ("front", "back", "interaction", "total")
        unweighted = {k: float(np.mean([r[k] for r in rows])) for k in keys}
        weighted4 = {}
        rng = np.random.default_rng(119120)
        for n_batch in (4, 8):
            zz = z[:, :n_batch]
            # Evaluate the 64 starts under the corresponding choice subset.
            w = zz - zz.mean(0)[None, :]
            est = {k: float(np.mean([(w[i, b] * np.mean([r[k] for r in by_seed[60 + i]])) for i in range(24) for b in range(n_batch)])) for k in keys}
            boot = {k: [] for k in keys}
            for _ in range(20000):
                mi = rng.integers(0, 24, 24); bi = rng.integers(0, n_batch, n_batch); ri = rng.integers(0, 64, 64)
                zs = zz[mi][:, bi]; ws = zs - zs.mean(0)[None, :]
                for k in keys:
                    means = np.array([[np.mean([by_seed[60 + m][r][k] for r in ri]) for m in mi]])
                    boot[k].append(float((ws * means.T).mean()))
            weighted4[f"{n_batch}batch"] = {k: {"est": est[k], "lo": float(np.quantile(boot[k], .025)),
                                                  "hi": float(np.quantile(boot[k], .975))} for k in keys}
        out = {"models": 24, "starts": 64, "unweighted": unweighted, "weighted": weighted4,
               "mean_length": {"FL": float(np.mean([r["FL_len"] for r in rows])), "LF": float(np.mean([r["LF_len"] for r in rows]))},
               "mean_calls": {"FL": float(np.mean([r["FL_calls"] for r in rows])), "LF": float(np.mean([r["LF_calls"] for r in rows])),
                              "FL_front": float(np.mean([r["FL_front_calls"] for r in rows])), "FL_back": float(np.mean([r["FL_back_calls"] for r in rows])),
                              "LF_front": float(np.mean([r["LF_front_calls"] for r in rows])), "LF_back": float(np.mean([r["LF_back_calls"] for r in rows]))}}
        (run / "summary").mkdir(exist_ok=True)
        with (run / "summary/p0b_all.csv").open("w", newline="", encoding="utf-8") as f:
            wtr = csv.DictWriter(f, fieldnames=list(rows[0])); wtr.writeheader(); wtr.writerows(rows)
        (run / "summary/p0b_effects.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
