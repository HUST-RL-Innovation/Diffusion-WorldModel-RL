"""Matched Pendulum follow-up to Stage 10.9, with reachability-aligned labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

GOAL = np.array([1.0, 0.0, 0.0], dtype=np.float32)
HORIZONS = (10, 32, 64)
SELECTION_K = (4, 32)
POOL = 32
VARIANTS = ("existing", "state_diff", "hindsight_diff", "aligned_diff", "aligned_mlp")
GAMMA = 0.99


def goal_hit(obs):
    return (np.abs(np.arctan2(obs[..., 1], obs[..., 0])) <= 0.15) & (np.abs(obs[..., 2]) <= 0.20)


def load_windows(path):
    features, actions, goal_hits, windows = [], [], [], []
    with np.load(path) as data:
        obs = np.asarray(data["obs"], dtype=np.float32)
        act = np.asarray(data["actions"], dtype=np.float32).reshape(-1, 1)
        episodes = data["episode_ids"].reshape(-1)
        dones = np.asarray(data["dones"]).reshape(-1).astype(bool)
    boundaries = np.r_[0, np.flatnonzero((episodes[:-1] != episodes[1:]) | dones[:-1]) + 1, len(obs)]
    suffix = {}
    for horizon in HORIZONS:
        starts = np.concatenate([np.arange(a, b - horizon) for a, b in zip(boundaries[:-1], boundaries[1:])])
        if len(starts) == 0:
            raise ValueError(f"No valid {horizon}-step windows in {path}")
        future_goals = obs[starts + horizon]
        hits = goal_hit(future_goals)
        remaining = np.full((len(starts), 1), horizon / max(HORIZONS), dtype=np.float32)
        features.append(np.column_stack((obs[starts], future_goals, remaining)))
        actions.append(act[starts])
        goal_hits.append(hits)
        windows.append(np.full(len(starts), horizon))
        hard = (obs[starts, 0] < 0) & (np.abs(obs[starts, 2]) < 1)
        suffix[str(horizon)] = {
            "examples": len(starts), "goal_hits": int(hits.sum()),
            "hard_starts": int(hard.sum()), "hard_goal_hits": int((hits & hard).sum()),
        }
    return (np.concatenate(features), np.concatenate(actions), np.concatenate(goal_hits),
            np.concatenate(windows), suffix)


def normalized_conditions(features, hit, variant):
    result = features.copy()
    if variant.startswith("aligned"):
        result[hit, 3:6] = GOAL
    if variant == "state_diff":
        result[:, 3:] = 0
    result[:, (2, 5)] /= 8.0
    return result


def fit(args, train, build_policy, out):
    features, raw_actions, hits, _, _ = train
    device = torch.device("cpu")
    actions = torch.from_numpy(raw_actions)
    fitted = {}
    train_rows = []
    for variant in VARIANTS[1:]:
        torch.manual_seed(args.seed)
        conditions = torch.from_numpy(normalized_conditions(features, hits, variant))
        if variant == "aligned_mlp":
            model = torch.nn.Sequential(
                torch.nn.Linear(7, 128), torch.nn.ReLU(), torch.nn.Linear(128, 128), torch.nn.ReLU(),
                torch.nn.Linear(128, 1), torch.nn.Tanh(),
            )
        else:
            model = build_policy({"diffusion": {"hidden_dim": 128, "time_dim": 64, "steps": 16}},
                                 (7, 1, (-2.0,), (2.0,)), device)
        optim = torch.optim.Adam(model.parameters(), lr=3e-4)
        rng = np.random.default_rng(args.seed + 100)
        for step in range(1, args.steps + 1):
            ix = rng.integers(len(conditions), size=args.batch)
            if variant == "aligned_mlp":
                loss = torch.nn.functional.mse_loss(model(conditions[ix]) * 2.0, actions[ix])
            else:
                loss = model.training_loss(conditions[ix], actions[ix])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            if step == args.steps or step % 500 == 0:
                train_rows.append({"variant": variant, "step": step, "loss": loss.item()})
        print(f"{variant}: {args.steps} training steps, last loss {loss.item():.5f}", flush=True)
        fitted[variant] = model.eval()
    write_rows(out / "training.csv", train_rows)
    return fitted


def propose(models, variant, obs, lookahead, seed):
    torch.manual_seed(seed)
    inputs = torch.from_numpy(obs)
    if variant == "existing":
        return models[variant].sample_many(inputs, num_samples=POOL).numpy()[..., 0]
    goals = np.broadcast_to(GOAL, obs.shape)
    rem = np.full((len(obs), 1), lookahead / max(HORIZONS), dtype=np.float32)
    cond = np.column_stack((obs, goals, rem))
    cond = torch.from_numpy(normalized_conditions(cond, np.zeros(len(obs), dtype=bool), variant))
    if variant == "aligned_mlp":
        mean = models[variant](cond) * 2.0
        return (mean + 0.25 * torch.randn(len(obs), POOL)).clamp(-2.0, 2.0).numpy()
    return models[variant].sample_many(cond, num_samples=POOL).numpy()[..., 0]


def score(world, teacher, obs, actions, goal_weight):
    batch, count = actions.shape
    states = torch.from_numpy(np.repeat(obs, count, axis=0))
    act = torch.from_numpy(np.ascontiguousarray(actions).reshape(-1, 1))
    states, reward, penalty = world.predict(states, act)
    next_act, _ = teacher.actor.sample(states, deterministic=True, with_logprob=False)
    states, next_reward, next_penalty = world.predict(states, next_act)
    end_act, _ = teacher.actor.sample(states, deterministic=True, with_logprob=False)
    q = torch.minimum(teacher.q1(states, end_act), teacher.q2(states, end_act)).reshape(-1)
    goal_error = (states - torch.from_numpy(GOAL)).square().sum(dim=1)
    return (reward - penalty + GAMMA * (next_reward - next_penalty) +
            GAMMA**2 * (q - goal_weight * goal_error)).numpy().reshape(batch, count)


def rollout(args, initial, models, variant, k, world, teacher, sim):
    states = initial.copy()
    returns = np.zeros(len(states))
    first_hit = np.full(len(states), -1)
    observations = []
    audit_steps = (0, 12, 40, 80)
    for step in range(args.length):
        if step in audit_steps:
            observations.append((step, states.copy()))
        if variant == "teacher":
            choice = sim.sac_action(teacher, states).numpy()[:, 0]
        else:
            obs = sim.observe(states)
            pool = propose(models, variant, obs, args.lookahead, step + 111000)[:, :k]
            index = score(world, teacher, obs, pool, args.goal_weight).argmax(axis=1)
            choice = pool[np.arange(len(states)), index]
        states, reward = sim.physics(states, choice, 10.0)
        returns += reward
        hit = goal_hit(sim.observe(states))
        first_hit[(first_hit == -1) & hit] = step + 1
    end_hit = goal_hit(sim.observe(states))
    rows = [
        dict(variant=variant, k=k, model_seed=args.seed, reset_seed=args.eval_start + ep,
             episode_return=float(value), goal_ever=int(first_hit[ep] != -1),
             goal_final=int(end_hit[ep]), first_goal_step=int(first_hit[ep]))
        for ep, value in enumerate(returns)
    ]
    return rows, observations


def audit(args, groups, models, world, teacher, sim):
    rows = []
    for group, observations in groups.items():
        states = np.concatenate([x for _, x in observations])
        obs = sim.observe(states)
        reset = np.tile(np.arange(len(observations[0][1])) + args.eval_start, len(observations))
        steps = np.repeat([step for step, _ in observations], len(observations[0][1]))
        teacher_actions = sim.sac_action(teacher, states).numpy()
        for variant in VARIANTS:
            pool = propose(models, variant, obs, args.lookahead, 151102)
            scores = score(world, teacher, obs, pool, args.goal_weight)
            for start in range(0, len(states), 24):
                block = slice(start, start + 24)
                values = sim.simulator_return(
                    teacher, states[block], np.column_stack((pool[block], teacher_actions[block])), 10.0
                )[1]
                base = values[:, -1]
                for k in SELECTION_K:
                    retained = values[:, :k]
                    selected = scores[block, :k].argmax(axis=1)
                    for i, j in enumerate(selected):
                        best = float(retained[i].max())
                        picked = float(retained[i, j])
                        rows.append(dict(
                            group=group, model_seed=args.seed, reset_seed=int(reset[start + i]),
                            step=int(steps[start + i]), variant=variant, k=k, teacher_return=float(base[i]),
                            oracle_gain=best - base[i], selected_gain=picked - base[i], regret=best - picked,
                            angle=float(states[start + i, 0]), velocity=float(states[start + i, 1]),
                        ))
    return rows


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, fields, metrics):
    grouped = {}
    for row in rows:
        grouped.setdefault(tuple(row[f] for f in fields), []).append(row)
    return [
        {**dict(zip(fields, key)), "n": len(samples),
         **{m: float(np.mean([s[m] for s in samples])) for m in metrics}}
        for key, samples in grouped.items()
    ]


def sha256(path):
    with path.open("rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data", default="data/stage64/pendulum/quality_100")
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--eval-start", type=int, default=342000)
    p.add_argument("--lookahead", type=int, choices=HORIZONS, default=64)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--audit-episodes", type=int, default=10)
    p.add_argument("--length", type=int, default=200)
    p.add_argument("--goal-weight", type=float, default=1.0)
    args = p.parse_args()
    if min(args.steps, args.batch, args.episodes, args.audit_episodes, args.length) < 1:
        p.error("training and evaluation sizes must be positive")
    if args.audit_episodes > args.episodes or args.length > 200:
        p.error("audit episodes must fit the evaluation batch and episode length must be <= 200")
    start = time.monotonic()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))
    from scripts import stage82_candidate_audit as sim
    from scripts.stage5_train_diffusion import build_policy, load_trained_policy
    from models.sac.checkpoint import build_sac_agent_from_checkpoint
    from models.stage5.ensemble import ResidualWorldModelEnsemble

    torch.set_num_threads(1)
    sim.validate_physics()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    train_path, val_path = (repo / args.data / name for name in ("train.npz", "val.npz"))
    sac_path = repo / "checkpoints/hybrid/offline_stable_offline.pt"
    model_dir = repo / f"checkpoints/stage5/replicas/{args.seed}"
    world_path, diffusion_path = (model_dir / n for n in ("world_ensemble.pt", "diffusion_rl.pt"))
    train = load_windows(train_path)
    val = load_windows(val_path)
    meta = {**vars(args), "repo": str(repo), "output": str(out), "train_support": train[-1],
            "val_support": val[-1], "torch": torch.__version__, "gymnasium": gym.__version__,
            "numpy": np.__version__, "sha256": {str(path.relative_to(repo)): sha256(path)
                                              for path in (train_path, val_path, sac_path, world_path, diffusion_path)},
            "runner_sha256": sha256(Path(__file__)), "generated_candidates": POOL,
            "scorer": "learned 2-step + frozen SAC terminal Q - final-state goal penalty"}
    (out / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("goal support", json.dumps({"train": train[-1], "val": val[-1]}), flush=True)
    models = fit(args, train, build_policy, out)
    device = torch.device("cpu")
    teacher, _ = build_sac_agent_from_checkpoint(sac_path, device=device)
    teacher.eval()
    world = ResidualWorldModelEnsemble.from_checkpoint(str(world_path), device=device).eval()
    models["existing"] = load_trained_policy(diffusion_path, {}, teacher, device)
    env = gym.make("Pendulum-v1")
    initial = []
    for ep in range(args.episodes):
        env.reset(seed=args.eval_start + ep)
        initial.append(env.unwrapped.state.copy())
    env.close()
    initial = np.stack(initial)
    scores, groups = [], {}
    evaluations = [("teacher", 1), *((name, k) for name in VARIANTS for k in SELECTION_K)]
    with torch.inference_mode():
        for variant, k in evaluations:
            rows, visited = rollout(args, initial, models, variant, k, world, teacher, sim)
            scores.extend(rows)
            if variant == "teacher" or (variant == "existing" and k == 4):
                groups["teacher_visited" if variant == "teacher" else "planner_visited"] = [
                    (step, state[:args.audit_episodes]) for step, state in visited
                ]
            print(f"{variant} K={k}: return {np.mean([r['episode_return'] for r in rows]):.2f}, "
                  f"final goal {np.mean([r['goal_final'] for r in rows]):.1%}", flush=True)
        branches = audit(args, groups, models, world, teacher, sim)
    write_rows(out / "episodes.csv", scores)
    write_rows(out / "branches.csv", branches)
    write_rows(out / "closed_loop.csv", summarize(scores, ("variant", "k"),
               ("episode_return", "goal_ever", "goal_final")))
    write_rows(out / "candidate_audit.csv", summarize(branches, ("group", "variant", "k"),
               ("oracle_gain", "selected_gain", "regret")))
    (out / "complete.json").write_text(json.dumps({"seconds": time.monotonic() - start,
                                                  "episodes": len(scores), "branches": len(branches)}),
                                       encoding="utf-8")
    print(f"Completed in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
