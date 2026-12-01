"""Candidate-pool audit: learned 2-step + Q vs true 2-step + Q vs 80-step return.

Adapted from the 2026-11-27 audit to the hep0 checkpoint layout.  The same
diffusion candidate pool is used for all scores; random-subset and random-choice
controls are included.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5.ensemble import ResidualWorldModelEnsemble
from models.stage5.policy import imagined_value
from scripts.stage5_train_diffusion import load_trained_policy


def observe(state):
    angle, speed = state.T
    return np.column_stack((np.cos(angle), np.sin(angle), speed)).astype(np.float32)


def physics(state, actions, gravity):
    angle, speed = state.T
    torque = np.clip(actions, -2.0, 2.0)
    normalized = (angle + np.pi) % (2.0 * np.pi) - np.pi
    reward = -(normalized**2 + 0.1 * speed**2 + 0.001 * torque**2)
    speed = np.clip(speed + (1.5 * gravity * np.sin(angle) + 3.0 * torque) * 0.05, -8.0, 8.0)
    return np.column_stack((angle + speed * 0.05, speed)), reward


def validate_physics():
    rng = np.random.default_rng(1)
    for gravity in (10.0, 12.0):
        env = gym.make("Pendulum-v1", g=gravity)
        max_state_error = max_reward_error = 0.0
        for i in range(12):
            env.reset(seed=i)
            state = env.unwrapped.state.reshape(1, 2)
            for _ in range(80):
                action = rng.uniform(-2.0, 2.0, size=1).astype(np.float32)
                state, reward = physics(state, action, gravity)
                _, reference_reward, _, _, _ = env.step(action)
                max_state_error = max(max_state_error, float(np.max(np.abs(state[0] - env.unwrapped.state))))
                max_reward_error = max(max_reward_error, abs(reward[0] - reference_reward))
        print("physics check", gravity, max_state_error, max_reward_error, flush=True)
        assert max_state_error < 1e-9 and max_reward_error < 1e-6
        env.close()


def score(world, teacher, state, actions):
    n, k = actions.shape
    obs = np.repeat(observe(state), k, axis=0)
    scores, _ = imagined_value(torch.from_numpy(obs), torch.from_numpy(actions.reshape(-1, 1)),
                               world, teacher, 0.99, 2, 1.0)
    return scores.numpy().reshape(n, k)


def proposal(diffusion, state, k):
    return diffusion.sample_many(torch.from_numpy(observe(state)), num_samples=k)[..., 0].numpy()


def sac_action(teacher, state):
    action, _ = teacher.actor.sample(torch.from_numpy(observe(state)), deterministic=True, with_logprob=False)
    return action


def closed_states(world, teacher, diffusion, gravity, seed):
    env = gym.make("Pendulum-v1", g=gravity)
    snapshots = (0, 5, 15, 30, 60, 100)
    starting_states = []
    for i in range(18):
        env.reset(seed=130000 + (seed - 43) * 100 + i)
        starting_states.append(env.unwrapped.state.copy())
    env.close()
    states = np.stack(starting_states)
    sampled = []
    for step in range(snapshots[-1] + 1):
        if step in snapshots:
            sampled.append(states.copy())
        if step == snapshots[-1]:
            break
        actions = proposal(diffusion, states, 4)
        selected = np.take_along_axis(actions, score(world, teacher, states, actions).argmax(axis=1)[:, None], axis=1)
        states, _ = physics(states, selected[:, 0], gravity)
    return np.concatenate(sampled)


def simulator_return(teacher, states, actions, gravity):
    shape = actions.shape
    state = np.repeat(states, shape[1], axis=0)
    first_action = actions.flatten()
    reward2 = np.zeros(first_action.shape, dtype=np.float64)
    reward80 = np.zeros_like(reward2)
    bootstrapped = None
    for i in range(80):
        action = first_action if i == 0 else sac_action(teacher, state).numpy()[:, 0]
        state, step_reward = physics(state, action, gravity)
        if i < 2:
            reward2 += 0.99**i * step_reward
        reward80 += 0.99**i * step_reward
        if i == 1:
            obs = torch.from_numpy(observe(state))
            action = sac_action(teacher, state)
            q = torch.minimum(teacher.q1(obs, action), teacher.q2(obs, action)).numpy().reshape(-1)
            bootstrapped = reward2 + 0.99**2 * q
    return bootstrapped.reshape(shape), reward80.reshape(shape), reward2.reshape(shape)


def summarize(world, teacher, diffusion, states, gravity, seed, group, rng):
    candidates = proposal(diffusion, states, 32)
    actions = np.column_stack((candidates, sac_action(teacher, states).numpy()))
    predicted = score(world, teacher, states, actions)
    short_q, long, short_no_q = simulator_return(teacher, states, actions, gravity)
    out = []
    for k in (4, 8, 16, 32):
        for radius in (None, 1.0):
            eligible = (np.ones((len(states), k), dtype=bool) if radius is None
                        else np.abs(candidates[:, :k] - candidates[:, :1]) <= radius + 1e-7)
            def pick(values, mask=eligible):
                return np.where(mask, values[:, :k], -np.inf).argmax(axis=1)
            pred_choice = pick(predicted)
            q_choice = pick(short_q)
            noq_choice = pick(short_no_q)
            long_choice = pick(long)
            ref = long[:, 0]
            # random choice among eligible candidates, averaged over 20 draws
            random_gain = []
            for _ in range(20):
                r = rng.random(eligible.shape) * eligible
                idx = r.argmax(axis=1)
                random_gain.append(long[np.arange(len(states)), idx] - ref)
            # random K-subset of the same 32 pool, then pick predicted max
            subset_gain = []
            for _ in range(20):
                perm = np.argsort(rng.random((len(states), 32)), axis=1)[:, :k]
                vals = predicted[np.arange(len(states))[:, None], perm]
                sel = perm[np.arange(len(states)), vals.argmax(axis=1)]
                subset_gain.append(long[np.arange(len(states)), sel] - ref)
            out.append({
                "seed": seed, "group": group, "k": k, "radius": radius or "none", "n": len(states),
                "eligible": float(eligible.sum(axis=1).mean()),
                "pred_gain": float((predicted[np.arange(len(states)), pred_choice] - predicted[:, 0]).mean()),
                "shortq_gain": float((short_q[np.arange(len(states)), q_choice] - short_q[:, 0]).mean()),
                "shortnoq_gain": float((short_no_q[np.arange(len(states)), noq_choice] - short_no_q[:, 0]).mean()),
                "long_gain": float((long[np.arange(len(states)), pred_choice] - ref).mean()),
                "long_oracle_gain": float((long[np.arange(len(states)), long_choice] - ref).mean()),
                "shortq_long_gain": float((long[np.arange(len(states)), q_choice] - ref).mean()),
                "shortnoq_long_gain": float((long[np.arange(len(states)), noq_choice] - ref).mean()),
                "random_long_gain": float(np.mean(random_gain)),
                "subset_pred_long_gain": float(np.mean(subset_gain)),
                "pred_q_agree": float((pred_choice == q_choice).mean()),
                "pred_long_agree": float((pred_choice == long_choice).mean()),
                "harm_rate": float(((long[np.arange(len(states)), pred_choice] - ref) < -0.1).mean()),
            })
    return out


@torch.no_grad()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val", default="data/stage64/pendulum/quality_100/val.npz")
    p.add_argument("--out", default="runs/stage82/candidate_audit_hep0.csv")
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    validate_physics()
    teacher, _ = build_sac_agent_from_checkpoint(ROOT / "checkpoints/hybrid/offline_stable_offline.pt", device=args.device)
    teacher.eval()
    val = np.load(ROOT / args.val)["obs"]
    results = []
    for seed in (43, 44, 45):
        torch.manual_seed(seed + 15000)
        rng = np.random.default_rng(seed + 15000)
        models = ROOT / f"checkpoints/stage5/replicas/{seed}"
        world = ResidualWorldModelEnsemble.from_checkpoint(models / "world_ensemble.pt", device=args.device)
        world.eval()
        diffusion = load_trained_policy(models / "diffusion_rl.pt", {}, teacher, torch.device(args.device))
        diffusion.eval()
        val_obs = val[rng.choice(len(val), size=108, replace=False)]
        states = np.column_stack((np.arctan2(val_obs[:, 1], val_obs[:, 0]), val_obs[:, 2]))
        for group, gravity in (("validation", 10.0), ("visited_nominal", 10.0), ("visited_gravity", 12.0)):
            if group != "validation":
                states = closed_states(world, teacher, diffusion, gravity, seed)
            results.extend(summarize(world, teacher, diffusion, states, gravity, seed, group, rng))
            print("done", seed, group, flush=True)
    out = ROOT / args.out; out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    print("wrote", out.relative_to(ROOT), len(results))


if __name__ == "__main__":
    main()
