"""LunarLander candidate audit: learned/truesim 2-step + Q vs 80-step return."""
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


def make_env(seed=0):
    env = gym.make("LunarLanderContinuous-v3")
    env.reset(seed=seed)
    return env


def set_state(env, obs):
    env.unwrapped.state = np.asarray(obs, dtype=np.float64).copy()


def step_state(env, obs, action):
    set_state(env, obs)
    nobs, reward, terminated, truncated, _ = env.step(np.asarray(action, dtype=np.float32))
    return nobs, float(reward), bool(terminated or truncated), env.unwrapped.state.copy()


def teacher_action(teacher, obs):
    a, _ = teacher.actor.sample(torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1),
                                deterministic=True, with_logprob=False)
    return a[0].detach().numpy()


def short_and_long(teacher, env, obs, actions, horizon=80):
    """True 2-step + terminal Q and 80-step return for each candidate."""
    actions = np.asarray(actions, dtype=np.float32)
    short = np.zeros(len(actions), dtype=np.float64)
    long = np.zeros(len(actions), dtype=np.float64)
    obs_t = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
    for j, a0 in enumerate(actions):
        s = np.asarray(obs, dtype=np.float64).copy(); r2 = 0.0; r80 = 0.0; done = False; s2 = s
        for t in range(horizon):
            a = a0 if t == 0 else teacher_action(teacher, s if t == 1 else s)
            s, r, done, _ = step_state(env, s, a)
            r80 += (0.99 ** t) * r
            if t < 2:
                r2 += (0.99 ** t) * r
            if t == 1:
                a_next = teacher_action(teacher, s)
                q = torch.minimum(teacher.q1(torch.as_tensor(s, dtype=torch.float32).reshape(1, -1),
                                             torch.as_tensor(a_next, dtype=torch.float32).reshape(1, -1)),
                                  teacher.q2(torch.as_tensor(s, dtype=torch.float32).reshape(1, -1),
                                             torch.as_tensor(a_next, dtype=torch.float32).reshape(1, -1)))
                short[j] = r2 + 0.99**2 * float(q)
            if done:
                break
        long[j] = r80
    return short, long


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--states", type=int, default=36)
    p.add_argument("--candidates", type=int, default=32)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    torch.set_num_threads(1); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cpu"
    teacher = build_sac_agent_from_checkpoint(ROOT / "checkpoints/stage74/sac_lunar_s43.pt", device=device)[0]
    world = ResidualWorldModelEnsemble.from_checkpoint(str(ROOT / f"checkpoints/stage75/lunar_world_s{args.seed}.pt"), device=device)
    diff = load_diff(ROOT / f"checkpoints/stage74/diffusion_lunar_s{args.seed}.pt", device)
    val = np.load(ROOT / "data/stage74/lunarlander/sac_s43/val.npz")["obs"]
    rng = np.random.default_rng(args.seed)
    val_states = val[rng.choice(len(val), size=args.states, replace=False)]
    env = make_env(args.seed)
    # SAC-visited states
    sac_states = []
    for ep in range(8):
        obs, _ = env.reset(seed=170000 + ep)
        for t in range(80):
            if t in (0, 5, 15, 30, 60):
                sac_states.append(np.asarray(obs, dtype=np.float64).copy())
            obs, _, term, trunc, _ = env.step(teacher_action(teacher, obs))
            if term or trunc:
                break
    # planner-visited states (diffusion, K=4)
    planner = WorldModelPlanner(world, teacher, diff, candidates=4, horizon=2, source="diffusion",
                                sampler="ddpm", trust_radius=None)
    visit_states = []
    for ep in range(8):
        obs, _ = env.reset(seed=171000 + ep)
        for t in range(80):
            if t in (0, 5, 15, 30, 60):
                visit_states.append(np.asarray(obs, dtype=np.float64).copy())
            obs, _, term, trunc, _ = env.step(planner.act(obs, device=device))
            if term or trunc:
                break
    groups = {"validation": val_states[:args.states], "sac_visited": np.asarray(sac_states[:args.states]),
              "planner_visited": np.asarray(visit_states[:args.states])}
    rows = []
    for group, states in groups.items():
        for sidx, obs in enumerate(states):
            cond = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
            with torch.no_grad():
                cand = diff.sample_many(cond, num_samples=args.candidates)[0].numpy()
            obs_rep = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1).repeat(args.candidates, 1)
            pred, _ = imagined_value(obs_rep,
                                     torch.as_tensor(cand, dtype=torch.float32),
                                     world, teacher, 0.99, 2, 1.0)
            pred = pred.detach().numpy()
            true2, long = short_and_long(teacher, env, obs, cand)
            pidx = int(pred.argmax()); qidx = int(true2.argmax()); lidx = int(long.argmax())
            ridx = int(rng.integers(0, len(cand)))
            ref = long[0]
            rows.append({"seed": args.seed, "group": group, "state": sidx,
                         "pred_long_gain": float(long[pidx] - ref), "trueq_long_gain": float(long[qidx] - ref),
                         "oracle_long_gain": float(long[lidx] - ref), "random_long_gain": float(long[ridx] - ref),
                         "pred_trueq_agree": int(pidx == qidx), "pred_oracle_agree": int(pidx == lidx),
                         "pred_short": float(pred[pidx]), "trueq_short": float(true2[qidx]),
                         "oracle_long": float(long[lidx]), "ref_long": float(ref)})
        env.close()
    out = Path(args.out) if args.out else ROOT / f"runs/stage84/lunar_audit_s{args.seed}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[stage84] wrote {out.relative_to(ROOT)} rows={len(rows)}")


if __name__ == "__main__":
    main()

