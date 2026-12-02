"""Walker2d counterfactual audit with a TD3BC teacher and diffusion proposals."""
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
from models.stage5 import ResidualWorldModelEnsemble, WorldModelPlanner
from models.stage5.policy import imagined_value
from models.stage73 import TD3BCAgent
from models.stage76 import IQLAgent


class TeacherAdapter:
    def __init__(self, agent):
        self.agent = agent
        self.obs_dim = agent.obs_dim
        self.action_dim = agent.action_dim
        self.actor = self

    def sample(self, obs, deterministic=True, with_logprob=False):
        a = self.agent._scale(self.agent.actor(obs))
        return a, None

    def q1(self, obs, act):
        return self.agent.q1(torch.cat([obs, act], dim=-1)).squeeze(-1)

    def q2(self, obs, act):
        return self.agent.q2(torch.cat([obs, act], dim=-1)).squeeze(-1)


def load_teacher(path):
    c = torch.load(path, map_location="cpu", weights_only=False)
    agent = TD3BCAgent(int(c["obs_dim"]), int(c["action_dim"]), c["action_low"], c["action_high"],
                       hidden=int(c["hidden"]), device="cpu")
    agent.actor.load_state_dict(c["actor"]); agent.q1.load_state_dict(c["q1"]); agent.q2.load_state_dict(c["q2"])
    agent.eval()
    return TeacherAdapter(agent)


def load_diff(path):
    c = torch.load(path, map_location="cpu", weights_only=False); cfg = c["config"]
    d = ConditionalMLPDenoiser(action_dim=int(c["action_dim"]), condition_dim=int(c["condition_dim"]),
                               time_dim=int(cfg["denoiser"]["time_dim"]),
                               hidden_dim=int(cfg["denoiser"]["hidden_dim"]))
    p = GaussianDiffusionPolicy(d, action_dim=int(c["action_dim"]), num_steps=int(cfg["policy"]["num_diffusion_steps"]),
                                action_low=c["action_low"], action_high=c["action_high"])
    p.load_state_dict(c["policy_state_dict"]); p.eval(); return p


def load_iql(path):
    c = torch.load(path, map_location="cpu", weights_only=False)
    a = IQLAgent(int(c["obs_dim"]), int(c["action_dim"]), c["action_low"], c["action_high"],
                 hidden=int(c["hidden"]), device="cpu")
    a.actor.load_state_dict(c["actor"]); a.eval(); return a


def teacher_action(teacher, obs):
    a, _ = teacher.actor.sample(torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1),
                                deterministic=True, with_logprob=False)
    return a[0].detach().numpy()


def replay(env, seed, prefix):
    obs, _ = env.reset(seed=seed)
    for a in prefix:
        obs, _, term, trunc, _ = env.step(np.asarray(a, dtype=np.float32))
        if term or trunc: break
    return obs


def branch_long(env, teacher, seed, prefix, first, gamma=0.99, horizon=80):
    obs = replay(env, seed, prefix)
    obs, r0, term, trunc, _ = env.step(np.asarray(first, dtype=np.float32))
    ret = r0; done = bool(term or trunc)
    for t in range(1, horizon):
        if done: break
        obs, r, term, trunc, _ = env.step(teacher_action(teacher, obs))
        ret += gamma ** t * r; done = bool(term or trunc)
    return ret


def policy_long(env, policy, seed, prefix, gamma=0.99, horizon=80):
    obs = replay(env, seed, prefix)
    ret = 0.0
    for t in range(horizon):
        obs, r, term, trunc, _ = env.step(np.asarray(policy.act(obs), dtype=np.float32))
        ret += gamma ** t * r
        if term or trunc:
            break
    return ret


def two_step_q(env, teacher, seed, prefix, first, gamma=0.99):
    obs = replay(env, seed, prefix)
    obs, r0, term, trunc, _ = env.step(np.asarray(first, dtype=np.float32))
    if term or trunc: return r0
    a1 = teacher_action(teacher, obs)
    obs, r1, term, trunc, _ = env.step(a1)
    if term or trunc: return r0 + gamma * r1
    a2 = teacher_action(teacher, obs)
    o = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
    a = torch.as_tensor(a2, dtype=torch.float32).reshape(1, -1)
    with torch.no_grad():
        q = torch.minimum(teacher.q1(o, a), teacher.q2(o, a)).item()
    return r0 + gamma * r1 + gamma ** 2 * q


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--states", type=int, default=18)
    p.add_argument("--candidates", type=int, default=16)
    p.add_argument("--episodes", type=int, default=6)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed); torch.set_num_threads(1)
    teacher = load_teacher(ROOT / f"checkpoints/stage104/td3bc_walker_s{args.seed}.pt")
    world = ResidualWorldModelEnsemble.from_checkpoint(str(ROOT / f"checkpoints/stage104/world_walker_s{args.seed}.pt"), device="cpu")
    diff = load_diff(ROOT / f"checkpoints/stage104/diffusion_bc_walker_s{args.seed}.pt")
    iql = load_iql(ROOT / f"checkpoints/stage107/iql_walker_s{args.seed}.pt")
    planner = WorldModelPlanner(world, teacher, diff, candidates=4, horizon=2, source="diffusion",
                                sampler="ddpm", trust_radius=None)
    env = gym.make("Walker2d-v4")
    groups = {}
    for group in ("td3bc_visited", "planner_visited"):
        states = []
        for ep in range(args.episodes):
            reset_seed = 200000 + ep
            obs, _ = env.reset(seed=reset_seed); prefix = []
            for t in range(100):
                if t in (0, 5, 15, 30):
                    states.append((reset_seed, list(prefix), np.asarray(obs, dtype=np.float32).copy()))
                if group == "td3bc_visited":
                    a = teacher_action(teacher, obs)
                else:
                    a = planner.act(obs, device="cpu")
                obs, _, term, trunc, _ = env.step(np.asarray(a, dtype=np.float32))
                prefix.append(np.asarray(a, dtype=np.float32))
                if term or trunc: break
        groups[group] = states[:args.states]
    rows = []
    max_verify = 0.0
    for group, items in groups.items():
        for sidx, (reset_seed, prefix, obs0) in enumerate(items):
            ro = replay(env, reset_seed, prefix)
            max_verify = max(max_verify, float(np.max(np.abs(ro - obs0))))
            obs_t = torch.as_tensor(obs0, dtype=torch.float32).reshape(1, -1)
            with torch.no_grad():
                cand = diff.sample_many(obs_t, num_samples=args.candidates)[0].numpy()
                rep = obs_t.repeat(args.candidates, 1)
                pred_t, unc_t = imagined_value(rep, torch.as_tensor(cand, dtype=torch.float32),
                                               world, teacher, 0.99, 2, 1.0)
                pred = pred_t.detach().numpy()
                unc_mean = float(unc_t.mean())
                a0 = torch.as_tensor(teacher_action(teacher, obs0), dtype=torch.float32).reshape(1, -1)
                qgap = float((teacher.q1(obs_t, a0) - teacher.q2(obs_t, a0)).abs().mean())
            longs = np.asarray([branch_long(env, teacher, reset_seed, prefix, a) for a in cand])
            twoq = np.asarray([two_step_q(env, teacher, reset_seed, prefix, a) for a in cand])
            p4, p32, qi, li = (int(pred[:4].argmax()), int(pred.argmax()),
                               int(twoq.argmax()), int(longs.argmax()))
            ref = longs[0]
            baseline = branch_long(env, teacher, reset_seed, prefix, teacher_action(teacher, obs0))
            baseline_iql = policy_long(env, iql, reset_seed, prefix)
            rows.append({"group": group, "state": sidx,
                         "pred4_long_gain": float(longs[p4] - ref),
                         "pred32_long_gain": float(longs[p32] - ref),
                         "trueq_long_gain": float(longs[qi] - ref),
                         "oracle_long_gain": float(longs[li] - ref),
                         "baseline_long": float(baseline),
                         "pred4_vs_baseline": float(longs[p4] - baseline),
                         "pred32_vs_baseline": float(longs[p32] - baseline),
                         "trueq_vs_baseline": float(longs[qi] - baseline),
                         "oracle_vs_baseline": float(longs[li] - baseline),
                         "iql_long": float(baseline_iql),
                         "pred4_vs_iql": float(longs[p4] - baseline_iql),
                         "pred32_vs_iql": float(longs[p32] - baseline_iql),
                         "trueq_vs_iql": float(longs[qi] - baseline_iql),
                         "oracle_vs_iql": float(longs[li] - baseline_iql),
                         "pred32_oracle_agree": int(p32 == li),
                         "pred4_oracle_agree": int(p4 == li),
                         "pred_trueq_agree": int(p32 == qi),
                         "score_std": float(np.std(pred)),
                         "score_margin": float(np.sort(pred)[-1] - np.sort(pred)[-2]),
                         "score_unc": unc_mean,
                         "qgap": qgap,
                         "action_std": float(np.std(cand, axis=0).mean()),
                         "verify_obs_error": float(np.max(np.abs(ro - obs0)))})
    env.close()
    path = Path(args.out); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[stage105] max_verify={max_verify:.3e} rows={len(rows)} -> {path}")


if __name__ == "__main__":
    main()



