"""No-retrain unconstrained search baselines for HC/TD3/MR (Stage 13.1).

Modes:
  F_H2: 32 DDPM proposals, 2-step WM imagined value (FQE mean as terminal),
        no gate, no anchor, no cooldown.
  F_H0: 32 DDPM proposals, direct mean-FQE score, no gate/anchor/cooldown.
  L_H2: nearest 4 DDPM proposals to a_B, 2-step WM imagined value.
  L_H0: nearest 4 DDPM proposals to a_B, direct mean-FQE score.
B is direct actor.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

TASKS = ["walker", "hopper", "halfcheetah"]
ENVS = {"walker": "Walker2d-v5", "hopper": "Hopper-v5", "halfcheetah": "HalfCheetah-v5"}
PROTOCOLS = {"standard": (5, 16), "dense5": (5, 200), "dense1": (1, 1000)}


def setup(repo):
    for p in [str(repo / "scripts/stage120"), str(repo / "scripts/stage130"), str(repo), str(repo / "scripts")]:
        if p not in sys.path: sys.path.insert(0, p)


class EnsCritic:
    def __init__(self, actor, fqe, teacher_cls):
        self.actor = teacher_cls(actor)
        self.fqe = fqe
    def q1(self, obs, act):
        return self.fqe.q_stats(obs, act)[0]
    q2 = q1


@torch.inference_mode()
def score_actions(mode, model, obs, actions, actor, teacher_cls):
    state = torch.as_tensor(obs, dtype=torch.float32).view(1, -1).repeat(len(actions), 1)
    if mode in ("F_H0", "L_H0"):
        return model.fqe.q_stats(state, actions)[0]
    from models.stage5.policy import imagined_value
    critic = EnsCritic(actor, model.fqe, teacher_cls)
    score, _ = imagined_value(state, actions, model.world, critic, 0.99, 2, 1.0)
    return score


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--models-dir", required=True, type=Path)
    p.add_argument("--fqe-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--protocol", choices=tuple(PROTOCOLS), default="dense1")
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--seed-base", type=int, default=84)
    p.add_argument("--half", type=int, default=6)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--policy", choices=("iql", "td3bc"), default="iql")
    p.add_argument("--modes", default="F_H2,F_H0,L_H2")
    args = p.parse_args(argv)
    setup(args.repo)
    from rats_eval import Store
    store = Store(args.repo, args.models_dir, args.fqe_dir, args.task, args.policy)
    env = gym.make(ENVS[args.task])
    stride, interventions = PROTOCOLS[args.protocol]
    assert 0 <= args.index < args.half * 4
    m = args.index // 4; shard = args.index % 4; seed = args.seed_base + (m % args.half)
    model = store.get(seed); actor = model.actor
    teacher_cls = model.TeacherAdapter
    modes = [x for x in args.modes.split(",") if x]
    resets = list(range(650000, 650064))[shard * 16: shard * 16 + 16]
    dest = args.out_dir / "raw" / f"baseline_{args.protocol}_{args.task}_s{seed}_sh{shard}.jsonl.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists(): raise FileExistsError(dest)
    with gzip.open(dest.with_suffix(".partial"), "xt", compresslevel=4) as f:
        for reset in resets:
            start = int(np.random.default_rng([114, reset]).integers(5, 25))
            for mode in ["B"] + modes:
                obs, _ = env.reset(seed=reset)
                noise = np.random.default_rng([seed, reset]).integers(0, np.iinfo(np.int64).max, 1000)
                rewards = []; term = trunc = False; calls = 0
                for t in range(1000):
                    anchor = np.asarray(actor.act(obs), dtype=np.float32)
                    action = anchor
                    rel = t - start
                    if mode != "B" and 0 <= rel and rel % stride == 0 and rel // stride < interventions:
                        torch.manual_seed(int(noise[t]))
                        with torch.no_grad():
                            pool = model.proposal.sample_many(torch.as_tensor(obs, dtype=torch.float32).view(1, -1),
                                                              num_samples=32)[0]
                        if mode in ("L_H2", "L_H0"):
                            d = (pool - torch.as_tensor(anchor, dtype=torch.float32)).square().sum(1)
                            pool = pool[torch.argsort(d, stable=True)[:4]]
                        scores = score_actions(mode, model, obs, pool, actor, teacher_cls)
                        action = pool[int(scores.argmax())].numpy()
                        calls += 1
                    obs, rew, term, trunc, _ = env.step(action)
                    rewards.append(float(rew))
                    if term or trunc: break
                f.write(json.dumps({"task": args.task, "seed": seed, "reset": reset, "start": start,
                                    "protocol": args.protocol, "variant": mode, "beta": None,
                                    "return": float(sum(rewards)), "length": len(rewards),
                                    "terminated": bool(term), "truncated": bool(trunc), "calls": calls,
                                    "overrides": calls, "override_rate": 1.0 if calls else 0.0,
                                    "ddpm_overrides": 0, "cooldown_skipped": 0,
                                    "z_vals": None}, allow_nan=False, separators=(",", ":")) + "\n")
    env.close(); dest.with_suffix(".partial").replace(dest)
    print(json.dumps({"task": args.task, "seed": seed, "shard": shard, "protocol": args.protocol}))


if __name__ == "__main__":
    main()
