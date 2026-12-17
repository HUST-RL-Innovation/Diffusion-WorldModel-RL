"""Stage 11.9 runner: R01 self-check and R02 formal four-role separation."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def setup(repo: Path):
    prior = repo / "runs/stage115_local_rank_20261212"
    paths = [str(repo), str(prior / "code"), str(repo / "scripts/stage115"), str(HERE)]
    for p in reversed(paths):
        if p not in sys.path:
            sys.path.insert(0, p)


def matrix_rows(path: Path, phase: str):
    with path.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["phase"] == phase]
    return rows


def row_for(path: Path, phase: str, index: int):
    rows = matrix_rows(path, phase)
    match = [r for r in rows if int(r["index"]) == int(index)]
    assert len(match) == 1, (phase, index, len(match))
    return match[0]


def atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def qa(args):
    setup(Path(args.repo))
    import roles
    torch.set_num_threads(1)
    task = args.task
    assert task in roles.ENV_NAMES
    run_dir = Path(args.run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    checks = run_dir / "checks"; checks.mkdir(exist_ok=True)
    store = roles.ModelStore(Path(args.repo), Path(args.models_dir), task)
    env = gym.make(roles.ENV_NAMES[task])
    assert env.spec.max_episode_steps == 1000
    pair = roles.PAIRS[task][0]
    qa_path = checks / f"qa_{task}.jsonl.gz"
    rows = []
    with gzip.open(qa_path.with_suffix(".partial"), "wt", compresslevel=4) as f:
        for block in (0, 1):
            block_seed = pair[block]
            for e in pair:
                for c in pair:
                    for q in pair:
                        for h in pair:
                            for reset in roles.QA_RESETS[task]:
                                arms = {}
                                for arm, h_seed in roles.qa_arm_specs(h):
                                    key = "L" if arm == "L" else arm
                                    arms[key] = roles.run_arm(
                                        env, store, pair, block, e, c, q, h_seed, arm,
                                        reset, noise_seed=pair[0])
                                rec = {
                                    "block": block, "block_seed": block_seed,
                                    "E": e, "C": c, "Q": q, "H": h, "reset": reset,
                                    "start": roles.start_for(reset), "noise_seed": pair[0],
                                    "arms": arms,
                                }
                                rows.append(rec)
                                f.write(json.dumps(rec, allow_nan=False,
                                                   separators=(",", ":")) + "\n")
    qa_path.with_suffix(".partial").replace(qa_path)
    assert len(rows) == 64, len(rows)
    # Index QA cells for invariant checks.
    cell = {(r["block"], r["E"], r["C"], r["Q"], r["H"], r["reset"]): r for r in rows}
    checks_out = {}

    def eq_path(a, b, fields):
        bad = []
        for fld in fields:
            if a.get(fld) != b.get(fld):
                bad.append(fld)
        return bad

    # H only: F/P4 full trajectories identical; L first state/pool/score same.
    h_bad = []
    for (block, e, c, q, h, reset), r in cell.items():
        if h != pair[0]:
            continue
        other = cell[(block, e, c, q, pair[1], reset)]
        for arm in ("F", "P4"):
            a, b = r["arms"][arm], other["arms"][arm]
            bad = eq_path(a, b, ["return", "length", "terminated", "truncated", "prefix",
                                 "reward_sha", "events", "first"])
            if bad:
                h_bad.append({"block": block, "E": e, "C": c, "Q": q, "reset": reset,
                              "arm": arm, "bad": bad})
        a, b = r["arms"]["L"], other["arms"]["L"]
        for fld in ("obs", "exec", "pool_sha", "score_sha", "token"):
            if a["first"][fld] != b["first"][fld]:
                h_bad.append({"block": block, "E": e, "C": c, "Q": q, "reset": reset,
                              "arm": "L_first", "bad": [fld]})
    checks_out["h_only"] = {"passed": not h_bad, "failures": h_bad[:20]}

    # C or Q only: first obs/pool and L near stay fixed.
    cq_bad = []
    for role in ("C", "Q"):
        for (block, e, c, q, h, reset), r in cell.items():
            if (c if role == "C" else q) != pair[0]:
                continue
            if role == "C":
                nxt = cell[(block, e, pair[1], q, h, reset)]
            else:
                nxt = cell[(block, e, c, pair[1], h, reset)]
            for arm in ("F", "P4", "L"):
                a, b = r["arms"][arm], nxt["arms"][arm]
                for fld in ("obs", "exec", "pool_sha"):
                    if a["first"][fld] != b["first"][fld]:
                        cq_bad.append({"role": role, "block": block, "E": e, "C": c,
                                       "Q": q, "H": h, "reset": reset, "arm": arm,
                                       "bad": [fld]})
                if arm == "L" and a["first"]["near"] != b["first"]["near"]:
                    cq_bad.append({"role": role, "block": block, "E": e, "C": c,
                                   "Q": q, "H": h, "reset": reset, "arm": arm,
                                   "bad": ["near"]})
    checks_out["cq_only"] = {"passed": not cq_bad, "failures": cq_bad[:20]}

    # Repeated identical invocation must match exactly.
    rep_bad = []
    reset = roles.QA_RESETS[task][0]
    for arm, h_seed in roles.qa_arm_specs(52):
        a = roles.run_arm(env, store, pair, 0, 52, 52, 52, h_seed, arm, reset, 52)
        b = roles.run_arm(env, store, pair, 0, 52, 52, 52, h_seed, arm, reset, 52)
        bad = eq_path(a, b, ["return", "length", "terminated", "truncated",
                             "prefix", "reward_sha", "events", "first"])
        if bad:
            rep_bad.append({"arm": arm, "bad": bad})
    checks_out["repeat"] = {"passed": not rep_bad, "failures": rep_bad}

    # Old Stage 11.8 deployment replay: first pair, first two old resets.
    old_resets = tuple(roles.OLD_REPLAY[task])
    old_rows = {}
    with gzip.open(args.old_raw, "rt") as f:
        for line in f:
            z = json.loads(line)
            if z.get("seed") == pair[0] and z.get("reset") in old_resets:
                old_rows[z["reset"]] = z
    replay = []
    for reset in old_resets:
        assert reset in old_rows, f"missing old row {reset}"
        old = old_rows[reset]
        new = {}
        for arm in ("B", "L", "F"):
            new[arm] = roles.run_arm(env, store, pair, 0, pair[0], pair[0], pair[0],
                                     pair[0], arm, reset, pair[0])
        entry = {"reset": reset, "old_cap": old.get("cap"), "arms": {}}
        for arm in ("B", "L", "F"):
            o, n = old["arms"][arm], new[arm]
            # Stage 11.8 log entries are
            # [k, token, nearest_index, full_index, w, q, selected_label].
            old_selected = [
                int(x[2] if x[-1] == "L" else x[3]) for x in o.get("log", [])
            ]
            new_selected = [int(x["selected"]) for x in n["events"]]
            old_k = [int(x[0]) for x in o.get("log", [])]
            new_k = [int(x["k"]) for x in n["events"]]
            old_prefix = o.get("prefix")
            cmp = {
                "return_abs_diff": abs(float(o["value"]) - float(n["return"])),
                "length_equal": int(o["n"]) == int(n["length"]),
                "term_equal": bool(o["term"]) == bool(n["terminated"]),
                "trunc_equal": bool(o["trunc"]) == bool(n["truncated"]),
                "prefix_equal": old_prefix == n["prefix"],
                "events_equal": (old_selected == new_selected and old_k == new_k),
            }
            entry["arms"][arm] = {
                "checks": cmp, "old_return": float(o["value"]),
                "new_return": float(n["return"]), "old_length": int(o["n"]),
                "new_length": int(n["length"]), "old_selected": old_selected,
                "new_selected": new_selected,
            }
        replay.append(entry)
    env.close()
    replay_bad = []
    for e in replay:
        for arm, z in e["arms"].items():
            c = z["checks"]
            if not (c["return_abs_diff"] <= 1e-5 and c["length_equal"]
                    and c["term_equal"] and c["trunc_equal"] and c["events_equal"]):
                replay_bad.append({"reset": e["reset"], "arm": arm, "checks": c})
    checks_out["old_replay"] = {"passed": not replay_bad, "failures": replay_bad,
                                "rows": replay}
    checks_out["qa_episodes"] = sum(len(r["arms"]) for r in rows)
    checks_out["qa_resets"] = roles.QA_RESETS[task]
    checks_out["task"] = task
    checks_out["passed"] = all(checks_out[k]["passed"] for k in
                               ("h_only", "cq_only", "repeat", "old_replay"))
    atomic_json(checks / f"invariants_{task}.json", checks_out)
    (checks / f"qa_passed_{task}.json").write_text(json.dumps({
        "passed": checks_out["passed"], "qa_episodes": checks_out["qa_episodes"],
        "old_replay": checks_out["old_replay"]["passed"],
    }, indent=2), encoding="utf-8")
    print(json.dumps({"passed": checks_out["passed"], "qa_episodes": checks_out["qa_episodes"],
                      "h_only": checks_out["h_only"]["passed"],
                      "cq_only": checks_out["cq_only"]["passed"],
                      "repeat": checks_out["repeat"]["passed"],
                      "old_replay": checks_out["old_replay"]["passed"]}, indent=2))
    if not checks_out["passed"]:
        raise SystemExit(1)


def run(args):
    setup(Path(args.repo))
    import roles
    torch.set_num_threads(1)
    run_dir = Path(args.run_dir); checks = run_dir / "checks"
    task = {"mechanism_hopper": "hopper", "mechanism_walker": "walker"}.get(args.phase)
    if task is None:
        raise SystemExit(f"unsupported phase {args.phase}")
    qa_gate = checks / f"qa_passed_{task}.json"
    if not qa_gate.exists() and task == "hopper":
        qa_gate = checks / "qa_passed.json"  # legacy R02 run
    if not qa_gate.exists():
        raise SystemExit("QA has not passed; run qa first")
    row = row_for(Path(args.matrix), args.phase, int(args.index))
    assert row["phase"] == args.phase and row["task"] == task
    pair = tuple(int(x) for x in row["seed_or_pair"].split("-"))
    assert (pair[0], pair[1]) in roles.PAIRS[task]
    block = 0 if int(row["joint_D_W"]) == pair[0] else 1
    assert int(row["joint_D_W"]) == pair[block]
    e, c, q = int(row["E"]), int(row["C"]), int(row["Q"])
    assert e in pair and c in pair and q in pair
    first, last = int(row["reset_first"]), int(row["reset_last"])
    assert last - first + 1 == 16
    dest = run_dir / "raw" / f"mechanism_{task}_{int(args.index):03d}.jsonl.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    store = roles.ModelStore(Path(args.repo), Path(args.models_dir), task)
    env = gym.make(roles.ENV_NAMES[task])
    assert env.spec.max_episode_steps == 1000
    n = 0
    with gzip.open(dest.with_suffix(".partial"), "xt", compresslevel=4) as f:
        for reset in range(first, last + 1):
            arms = {}
            for arm, h_seed in roles.formal_arm_specs(pair[0], pair[1]):
                arms[arm] = roles.run_arm(
                    env, store, pair, block, e, c, q, h_seed, arm, reset,
                    noise_seed=pair[0])
                n += 1
            rec = {
                "phase": args.phase, "index": int(args.index), "task": task,
                "pair": list(pair), "block": block, "block_seed": pair[block],
                "E": e, "C": c, "Q": q, "reset": reset,
                "start": roles.start_for(reset), "noise_seed": pair[0],
                "arms": arms,
            }
            f.write(json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n")
    env.close()
    assert n == 64
    dest.with_suffix(".partial").replace(dest)
    print(json.dumps({"index": int(args.index), "episodes": n, "file": str(dest)}))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("qa"); q.add_argument("--repo", required=True); q.add_argument("--run-dir", required=True)
    q.add_argument("--models-dir", required=True); q.add_argument("--old-raw", required=True)
    q.add_argument("--task", choices=["hopper", "walker"], default="hopper")
    q.set_defaults(func=qa)
    r = sub.add_parser("run"); r.add_argument("--repo", required=True); r.add_argument("--run-dir", required=True)
    r.add_argument("--models-dir", required=True); r.add_argument("--matrix", required=True)
    r.add_argument("--phase", required=True); r.add_argument("--index", type=int, required=True)
    r.set_defaults(func=run)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
