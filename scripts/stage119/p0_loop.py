"""P0 closed-loop: one fixed Hopper actor, five FQE evaluators, K=4..32."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def setup(repo: Path):
    prior = repo / "runs/stage115_local_rank_20261212"
    for p in reversed([str(repo), str(prior / "code"), str(repo / "scripts/stage115"), str(HERE)]):
        if p not in sys.path:
            sys.path.insert(0, p)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--models-dir", required=True)
    p.add_argument("--evaluator", type=int, required=True)
    p.add_argument("--k", type=int, choices=[4, 8, 16, 32], required=True)
    p.add_argument("--resets", type=int, default=16)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    setup(Path(args.repo))
    from scripts.stage105_walker_audit import TeacherAdapter, load_diff, load_iql
    from models.stage5 import ResidualWorldModelEnsemble
    from models.stage5.policy import imagined_value
    from stage113_train_fqe import load_fqe
    torch.set_num_threads(1)
    repo, run_dir, models_dir = Path(args.repo), Path(args.run_dir), Path(args.models_dir)
    label = "hopper_s52"
    actor = load_iql(models_dir / f"iql_{label}.pt")
    proposal = load_diff(models_dir / f"diff_{label}.pt")
    world = ResidualWorldModelEnsemble.from_checkpoint(str(models_dir / f"world_{label}.pt"), device="cpu")
    q = load_fqe(run_dir / "models" / f"fqe_p0_hopper_s52_f{13000 + args.evaluator}.pt")
    adapter = SimpleNamespace(actor=TeacherAdapter(actor), q1=q.q1, q2=q.q2)
    env = gym.make("Hopper-v5")
    rows = []
    for reset in range(604000, 604000 + args.resets):
        obs, _ = env.reset(seed=reset)
        start = int(np.random.default_rng([114, reset]).integers(5, 25))
        noise = np.random.default_rng([130, reset]).integers(0, np.iinfo(np.int64).max, 1000)
        ret = 0.0; events = []; term = trunc = False; t = 0
        for t in range(1000):
            act = np.asarray(actor.act(obs), dtype=np.float32)
            rel = t - start
            if rel >= 0 and rel % 5 == 0 and rel // 5 < 16:
                torch.manual_seed(int(noise[t]))
                with torch.no_grad():
                    pool = proposal.sample_many(torch.as_tensor(obs, dtype=torch.float32).view(1, -1),
                                                num_samples=32)[0]
                anchor = np.asarray(actor.act(obs), dtype=np.float32)
                d2 = (pool - torch.as_tensor(anchor, dtype=torch.float32)).square().sum(1)
                near = torch.argsort(d2, stable=True)[:args.k].numpy()
                state = torch.as_tensor(obs, dtype=torch.float32).view(1, -1).repeat(32, 1)
                with torch.no_grad():
                    score, _ = imagined_value(state, pool, world, adapter, 0.99, 2, 1.0)
                sel = int(near[int(score[near].argmax())])
                act = pool[sel].numpy()
                events.append({"t": t, "k": rel // 5, "selected": sel})
            obs, r, term, trunc, _ = env.step(act)
            ret += float(r)
            if term or trunc:
                break
        rows.append({"reset": reset, "start": start, "return": ret, "length": t + 1,
                     "terminated": bool(term), "truncated": bool(trunc), "calls": len(events),
                     "evaluator": args.evaluator, "K": args.k, "events": events})
    env.close()
    dest = Path(args.out); dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["reset", "start", "return", "length", "terminated",
                                          "truncated", "calls", "evaluator", "K", "events"])
        w.writeheader(); w.writerows(rows)
    print(json.dumps({"evaluator": args.evaluator, "K": args.k, "episodes": len(rows),
                      "mean": float(np.mean([r["return"] for r in rows]))}))


if __name__ == "__main__":
    main()
