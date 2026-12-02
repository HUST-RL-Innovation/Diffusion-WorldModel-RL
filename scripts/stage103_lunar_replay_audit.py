"""Corrected Lunar counterfactual audit via reset-seed action-prefix replay.

The previous Stage8.4 script wrote normalized observations into a non-existent
``state`` attribute.  Here every branch starts from a fresh reset(seed) and
replays the exact action prefix recorded when the state was visited.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5 import ResidualWorldModelEnsemble, WorldModelPlanner
from models.stage5.policy import imagined_value


def load_diff(path, device):
    c = torch.load(path, map_location=device, weights_only=False); cfg = c["config"]
    d = ConditionalMLPDenoiser(action_dim=int(c["action_dim"]), condition_dim=int(c["obs_dim"]),
                               time_dim=int(cfg["denoiser"]["time_dim"]),
                               hidden_dim=int(cfg["denoiser"]["hidden_dim"])).to(device)
    p = GaussianDiffusionPolicy(denoiser=d, action_dim=int(c["action_dim"]),
                                num_steps=int(cfg["policy"]["num_diffusion_steps"]),
                                action_low=c["action_low"], action_high=c["action_high"]).to(device)
    p.load_state_dict(c["policy_state_dict"]); p.eval(); return p


def teacher_action(teacher, obs):
    a, _ = teacher.actor.sample(torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1),
                                deterministic=True, with_logprob=False)
    return a[0].detach().numpy()


def replay(env, seed, prefix):
    obs, _ = env.reset(seed=seed)
    for a in prefix:
        obs, _, term, trunc, _ = env.step(np.asarray(a, dtype=np.float32))
        if term or trunc:
            break
    return obs


def branch_return(env, teacher, seed, prefix, first_action, gamma=0.99, horizon=80):
    obs = replay(env, seed, prefix)
    obs, r0, term, trunc, _ = env.step(np.asarray(first_action, dtype=np.float32))
    ret = r0
    done = bool(term or trunc)
    obs2 = obs
    for t in range(1, horizon):
        if done:
            break
        a = teacher_action(teacher, obs2)
        obs2, r, term2, trunc2, _ = env.step(a)
        ret += (gamma ** t) * r
        done = bool(term2 or trunc2)
    return ret


def true2_q(env, teacher, seed, prefix, first_action, gamma=0.99):
    obs = replay(env, seed, prefix)
    obs1, r0, term, trunc, _ = env.step(np.asarray(first_action, dtype=np.float32))
    if term or trunc:
        return r0
    a1 = teacher_action(teacher, obs1)
    obs2, r1, term, trunc, _ = env.step(a1)
    if term or trunc:
        return r0 + gamma * r1
    a2 = teacher_action(teacher, obs2)
    o = torch.as_tensor(obs2, dtype=torch.float32).reshape(1, -1)
    a = torch.as_tensor(a2, dtype=torch.float32).reshape(1, -1)
    with torch.no_grad():
        q = torch.minimum(teacher.q1(o, a), teacher.q2(o, a)).item()
    return r0 + gamma * r1 + gamma ** 2 * q


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--states", type=int, default=36)
    p.add_argument("--candidates", type=int, default=32)
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--select", default="diffusion", choices=["diffusion", "sac"])
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed); torch.set_num_threads(1)
    device = "cpu"
    teacher = build_sac_agent_from_checkpoint(ROOT / "checkpoints/stage74/sac_lunar_s43.pt", device=device)[0]
    world = ResidualWorldModelEnsemble.from_checkpoint(str(ROOT / f"checkpoints/stage75/lunar_world_s{args.seed}.pt"), device=device)
    diff = load_diff(ROOT / f"checkpoints/stage74/diffusion_lunar_s{args.seed}.pt", device)
    planner = WorldModelPlanner(world, teacher, diff, candidates=4, horizon=4, source="diffusion",
                                sampler="ddpm", trust_radius=None)
    env = gym.make("LunarLanderContinuous-v3")
    # collect (seed, prefix, obs) states from SAC and planner trajectories
    groups = {}
    for group, actor in (("sac_visited", teacher), ("planner_visited", planner)):
        states = []
        for ep in range(args.episodes):
            reset_seed = 180000 + args.seed * 1000 + ep
            obs, _ = env.reset(seed=reset_seed)
            prefix = []
            for t in range(80):
                if t in (0, 5, 15, 30, 60):
                    states.append((reset_seed, list(prefix), np.asarray(obs, dtype=np.float32).copy()))
                if group == "sac_visited":
                    a = teacher_action(teacher, obs)
                else:
                    a = planner.act(obs, device=device)
                obs, _, term, trunc, _ = env.step(np.asarray(a, dtype=np.float32))
                prefix.append(np.asarray(a, dtype=np.float32))
                if term or trunc:
                    break
        groups[group] = states[:args.states]
    rows = []
    max_verify = 0.0
    for group, items in groups.items():
        for sidx, (reset_seed, prefix, obs0) in enumerate(items):
            replay_obs = replay(env, reset_seed, prefix)
            max_verify = max(max_verify, float(np.max(np.abs(replay_obs - obs0))))
            obs_t = torch.as_tensor(obs0, dtype=torch.float32).reshape(1, -1)
            with torch.no_grad():
                if args.select == "diffusion":
                    cand = diff.sample_many(obs_t, num_samples=args.candidates)[0].numpy()
                else:
                    base = torch.as_tensor(teacher_action(teacher, obs0), dtype=torch.float32).reshape(1, -1)
                    noise = torch.randn(args.candidates, base.shape[1]) * 0.25 * 2.0
                    cand = torch.clamp(base + noise, -1.0, 1.0).numpy()
                rep = obs_t.repeat(args.candidates, 1)
                pred, _ = imagined_value(rep, torch.as_tensor(cand, dtype=torch.float32), world, teacher,
                                         0.99, 2, 1.0)
                pred = pred.detach().numpy()
            long_ret = np.asarray([branch_return(env, teacher, reset_seed, prefix, a) for a in cand])
            short2q = np.asarray([true2_q(env, teacher, reset_seed, prefix, a) for a in cand])
            pidx, qidx, lidx = int(pred.argmax()), int(short2q.argmax()), int(long_ret.argmax())
            ref = long_ret[0]
            rows.append({"seed": args.seed, "group": group, "state": sidx,
                         "pred_long_gain": float(long_ret[pidx] - ref),
                         "trueq_long_gain": float(long_ret[qidx] - ref),
                         "oracle_long_gain": float(long_ret[lidx] - ref),
                         "pred_oracle_agree": int(pidx == lidx),
                         "pred_trueq_agree": int(pidx == qidx),
                         "verify_obs_error": float(np.max(np.abs(replay_obs - obs0)))})
    env.close()
    path = Path(args.out); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[stage103] seed={args.seed} max_verify={max_verify:.3e} rows={len(rows)} -> {path}")


if __name__ == "__main__":
    main()
