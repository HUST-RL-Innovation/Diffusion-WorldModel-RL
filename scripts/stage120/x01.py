"""X01: first-decision 脳 later-search crossover on old Hopper models.

FF and LL are reused from Stage 11.9; FL and LF are newly collected with the
same seed, proposal, WM, actor, noise stream and 64 starts.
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
sys.path.insert(0, str(HERE))


def setup(repo: Path):
    prior = repo / "runs/stage115_local_rank_20261212"
    for p in reversed([str(repo), str(prior / "code"), str(repo / "scripts/stage115"), str(HERE)]):
        if p not in sys.path:
            sys.path.insert(0, p)


def seed_config(seed):
    pair = (52, 53) if seed in (52, 53) else ((54, 55) if seed in (54, 55) else
             ((56, 57) if seed in (56, 57) else (58, 59)))
    block = 0 if seed == pair[0] else 1
    return pair, block


def load_models(models_dir: Path, seed: int):
    from scripts.stage105_walker_audit import TeacherAdapter, load_diff, load_iql
    from models.stage5 import ResidualWorldModelEnsemble
    from stage113_train_fqe import load_fqe
    label = f"hopper_s{seed}"
    actor = load_iql(models_dir / f"iql_{label}.pt")
    proposal = load_diff(models_dir / f"diff_{label}.pt")
    world = ResidualWorldModelEnsemble.from_checkpoint(str(models_dir / f"world_{label}.pt"), device="cpu")
    q = load_fqe(models_dir / f"fqe_{label}.pt")
    return actor, proposal, world, q


def run_rollout(env, actor, proposal, world, q, reset, noise_seed, start, first, later):
    """Run one episode. first/later are 'F' or 'L'."""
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
            mode = first if k == 0 else later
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
            ev = {"k": k, "t": t, "mode": mode, "selected": idx,
                  "action": [float(x) for x in act]}
            events.append(ev)
            if k == 0:
                first_rec = {"k": 0, "mode": mode, "selected": idx,
                             "obs": [float(x) for x in obs],
                             "action": [float(x) for x in act],
                             "pool_sha": __import__("hashlib").sha256(pool.numpy().tobytes()).hexdigest(),
                             "score_sha": __import__("hashlib").sha256(score.numpy().tobytes()).hexdigest(),
                             "near": [int(x) for x in near]}
        obs, r, term, trunc, _ = env.step(act)
        rewards.append(float(r))
        if term or trunc:
            break
    assert term or trunc
    return {"return": float(sum(rewards)), "length": len(rewards),
            "terminated": bool(term), "truncated": bool(trunc),
            "first": first_rec, "events": events}


@torch.inference_mode()
def do_run(args):
    setup(Path(args.repo))
    run_dir = Path(args.run_dir)
    rows = [r for r in csv.DictReader((run_dir / "X01.csv").open(encoding="utf-8"))
            if r["phase"] == "old_crossover"]
    row = [r for r in rows if int(r["index"]) == args.index]
    assert len(row) == 1, (args.index, len(row))
    row = row[0]
    seed = int(row["seed"]); noise_seed = int(row["noise_seed"])
    first, later = row["first_range"], row["later_range"]
    resets = list(range(int(row["reset_first"]), int(row["reset_last"]) + 1))
    assert len(resets) == 16
    actor, proposal, world, q = load_models(Path(args.models_dir), seed)
    env = gym.make("Hopper-v5")
    dest = run_dir / "raw" / f"x01_{args.index:03d}.jsonl.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    with gzip.open(dest.with_suffix(".partial"), "xt", compresslevel=4) as f:
        for reset in resets:
            start = int(np.random.default_rng([114, reset]).integers(5, 25))
            z = run_rollout(env, actor, proposal, world, q, reset, noise_seed, start, first, later)
            rec = {"index": args.index, "seed": seed, "noise_seed": noise_seed,
                   "reset": reset, "start": start, "first_range": first,
                   "later_range": later, **z}
            f.write(json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n")
    env.close()
    dest.with_suffix(".partial").replace(dest)
    print(json.dumps({"index": args.index, "seed": seed, "first": first, "later": later,
                      "resets": len(resets)}))


def stage119_rows(stage119_run: Path):
    """Return FF/LL arms from Stage 11.9 formal Hopper raw."""
    rows = {}
    for p in sorted((stage119_run / "raw").glob("mechanism_hopper_*.jsonl.gz")):
        with gzip.open(p, "rt") as f:
            for line in f:
                z = json.loads(line)
                pair = tuple(z["pair"])
                # Only matched diagonal E=C=Q=seed and H=seed.
                seed = None
                if z["E"] == z["C"] == z["Q"] and z["E"] in pair:
                    seed = z["E"]
                if seed is None:
                    continue
                block = z["block"]
                if block != (0 if seed == pair[0] else 1):
                    continue
                h_arm = "L_Hleft" if seed == pair[0] else "L_Hright"
                key = (seed, z["reset"])
                assert key not in rows
                rows[key] = {"FF": z["arms"]["F"], "LL": z["arms"][h_arm],
                             "pair": pair, "block": block}
    assert len(rows) == 512, len(rows)
    return rows


def qa(args):
    setup(Path(args.repo))
    run_dir = Path(args.run_dir)
    old = stage119_rows(Path(args.stage119_run))
    checks = run_dir / "checks"; checks.mkdir(exist_ok=True)
    env = gym.make("Hopper-v5")
    out = []
    for seed in (52, 53):
        actor, proposal, world, q = load_models(Path(args.models_dir), seed)
        for reset in (601000, 601001):
            start = int(np.random.default_rng([114, reset]).integers(5, 25))
            pair, block = seed_config(seed)
            for first, later in (("F", "F"), ("L", "L")):
                r = run_rollout(env, actor, proposal, world, q, reset, pair[0], start, first, later)
                ref = old[(seed, reset)]["FF" if first == "F" else "LL"]
                checks_ok = {
                    "return_abs_diff": abs(r["return"] - ref["return"]),
                    "length_equal": r["length"] == ref["length"],
                    "term_equal": r["terminated"] == ref["terminated"],
                    "trunc_equal": r["truncated"] == ref["truncated"],
                    "selected_equal": [e["selected"] for e in r["events"]] == [e["selected"] for e in ref["events"]],
                    "first_selected_equal": r["first"]["selected"] == ref["first"]["selected"],
                }
                out.append({"seed": seed, "reset": reset, "first": first, "later": later,
                            "checks": checks_ok, "return": r["return"], "ref_return": ref["return"]})
    env.close()
    passed = all(
        z["checks"]["return_abs_diff"] <= 1e-5
        and all(bool(v) for k, v in z["checks"].items() if k != "return_abs_diff")
        for z in out
    )
    (checks / "x01_qa.json").write_text(json.dumps({"passed": passed, "episodes": len(out), "rows": out},
                                                   indent=2), encoding="utf-8")
    print(json.dumps({"passed": passed, "episodes": len(out)}))
    if not passed:
        raise SystemExit(1)


def load_new(run_dir: Path):
    rows = {}
    for p in sorted((run_dir / "raw").glob("x01_*.jsonl.gz")):
        with gzip.open(p, "rt") as f:
            for line in f:
                z = json.loads(line)
                key = (z["seed"], z["reset"], z["first_range"], z["later_range"])
                rows[key] = z
    return rows


def analyze(args):
    run_dir = Path(args.run_dir)
    old = stage119_rows(Path(args.stage119_run))
    new = load_new(run_dir)
    models = list(range(52, 60))
    out_rows = []; model_rows = []
    for seed in models:
        for reset in range(601000, 601064):
            ref = old[(seed, reset)]
            ff, ll = ref["FF"], ref["LL"]
            fl = new[(seed, reset, "F", "L")]
            lf = new[(seed, reset, "L", "F")]
            a = ((ff["return"] - lf["return"]) + (fl["return"] - ll["return"])) / 2
            b = ((ff["return"] - fl["return"]) + (lf["return"] - ll["return"])) / 2
            h = ff["return"] - fl["return"] - lf["return"] + ll["return"]
            assert abs((a + b) - (ff["return"] - ll["return"])) < 1e-8
            if ff["first"] is not None:
                assert fl["first"] is not None
                assert fl["first"]["selected"] == ff["first"]["selected"], (seed, reset, "F")
                assert fl["first"]["pool_sha"] == ff["first"]["pool_sha"], (seed, reset, "F_pool")
            if ll["first"] is not None:
                assert lf["first"] is not None
                assert lf["first"]["selected"] == ll["first"]["selected"], (seed, reset, "L")
                assert lf["first"]["pool_sha"] == ll["first"]["pool_sha"], (seed, reset, "L_pool")
            out_rows.append({"seed": seed, "reset": reset, "FF": ff["return"], "LL": ll["return"],
                             "FL": fl["return"], "LF": lf["return"], "first": a, "later": b, "interaction": h,
                             "total": ff["return"] - ll["return"]})
    for seed in models:
        rs = [r for r in out_rows if r["seed"] == seed]
        model_rows.append({"seed": seed, "n": len(rs),
                           "first": float(np.mean([r["first"] for r in rs])),
                           "later": float(np.mean([r["later"] for r in rs])),
                           "interaction": float(np.mean([r["interaction"] for r in rs])),
                           "total": float(np.mean([r["total"] for r in rs]))})
    # Old LF32 weights from Stage 11.8 repeat calibration (four batches).
    choices = {}
    with (Path(args.stage118_run) / "repeat/summary/repeat_choices.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["task"] == "hopper":
                choices[int(r["seed"])] = r["chosen"]
    assert all(s in choices and len(choices[s]) == 4 for s in models), choices
    weights = []
    for batch in range(4):
        z = {s: int(choices[s][batch] == "F") for s in models}
        p = float(np.mean(list(z.values())))
        for s in models:
            weights.append((s, batch, z[s] - p))
    by_seed = {s: [r for r in out_rows if r["seed"] == s] for s in models}
    def weighted(field):
        vals = []
        for s, batch, w in weights:
            v = float(np.mean([r[field] for r in by_seed[s]]))
            vals.append(w * v)
        return float(np.mean(vals))
    result = {"n_models": 8, "n_resets_per_model": 64,
              "unweighted": {k: float(np.mean([r[k] for r in out_rows])) for k in
                             ("first", "later", "interaction", "total")},
              "weighted_by_old_LF32": {k: weighted(k) for k in
                                        ("first", "later", "interaction", "total")},
              "verification": "a+b=FF-LL for all 512 model-reset rows",
              "model_means": model_rows}
    (run_dir / "summary").mkdir(exist_ok=True)
    with (run_dir / "summary/x01_all.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0])); w.writeheader(); w.writerows(out_rows)
    with (run_dir / "summary/x01_models.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(model_rows[0])); w.writeheader(); w.writerows(model_rows)
    (run_dir / "summary/x01_effects.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--repo", required=True); r.add_argument("--run-dir", required=True)
    r.add_argument("--models-dir", required=True); r.add_argument("--index", type=int, required=True)
    r.set_defaults(func=do_run)
    q = sub.add_parser("qa"); q.add_argument("--repo", required=True); q.add_argument("--run-dir", required=True)
    q.add_argument("--models-dir", required=True); q.add_argument("--stage119-run", required=True)
    q.set_defaults(func=qa)
    a = sub.add_parser("analyze"); a.add_argument("--run-dir", required=True)
    a.add_argument("--stage119-run", required=True); a.add_argument("--stage118-run", required=True)
    a.set_defaults(func=analyze)
    args = p.parse_args(argv); args.func(args)


if __name__ == "__main__":
    main()
