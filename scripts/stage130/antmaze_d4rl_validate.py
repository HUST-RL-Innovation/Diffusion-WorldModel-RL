"""Validate the D4RL-v2-compatible AntMaze adapter against the D4RL HDF5 data."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from antmaze_d4rl_env import D4RLAntMazeEnv, MAPS, MAX_EPISODE_STEPS, GOAL_NOISE_MAX


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-resets", type=int, default=64)
    a = p.parse_args()
    report = {}
    for task in ("umaze", "medium_diverse"):
        env = D4RLAntMazeEnv(task)
        # 1) map + fixed-cell checks
        r_center = env._to_d4rl_xy(env._reset_center)
        g_center = env._to_d4rl_xy(env._goal_center)
        assert len(env.maze.unique_reset_locations) == 1
        assert len(env.maze.unique_goal_locations) == 1
        wall = sum(int(x == 1) for row in MAPS[task] for x in row)
        free = sum(int(x != 1) for row in MAPS[task] for x in row)
        # 2) reset / goal protocol checks
        resets, goals, obs_list = [], [], []
        for i in range(a.n_resets):
            o, info = env.reset(seed=1000 + i)
            obs = env.policy_obs(o)
            assert obs.shape == (29,)
            xy = env.d4rl_reset_xy()
            g = env.d4rl_goal()
            assert not info["success"]
            assert np.all(np.abs(xy - r_center) <= 0.1 + 1e-9), (task, xy, r_center)
            assert np.all(g - g_center >= 0.0) and np.all(g - g_center <= GOAL_NOISE_MAX + 1e-9), (task, g, g_center)
            resets.append(xy); goals.append(g); obs_list.append(obs)
        resets = np.array(resets); goals = np.array(goals); obs_arr = np.array(obs_list)
        # 3) raw HDF5 trajectory statistics.  In D4RL v2 AntMaze the
        # `terminals` flag marks goal-success events (trajectories may continue
        # afterwards); true trajectory boundaries are `timeouts`.
        raw_name = task.replace("_", "-")
        raw_path = a.root / "data/d4rl_raw" / f"antmaze-{raw_name}-v2.hdf5"
        with h5py.File(raw_path, "r") as h:
            dobs_all = h["observations"][:]
            term_all = h["terminals"][:]
            tout_all = h["timeouts"][:]
            goal_all = h["infos/goal"][:]
        ends = np.flatnonzero(tout_all > 0.5) + 1
        starts = np.r_[0, ends]
        dobs = dobs_all[starts]
        traj_success = 0
        for k, s in enumerate(starts):
            e = ends[k] if k < len(ends) else len(term_all)
            if term_all[s:e].sum() > 0:
                traj_success += 1
        term_xy = dobs_all[term_all > 0.5][:, :2]
        # 4) step / termination checks with a weak deterministic policy
        rng = np.random.default_rng(0)
        steps_seen, success_step, term_at = 0, None, None
        o, info = env.reset(seed=7)
        for t in range(MAX_EPISODE_STEPS[task]):
            obs = env.policy_obs(o)
            act = np.clip(0.3 * np.sin(np.arange(8) + 0.1 * t), -1.0, 1.0).astype(np.float32)
            o, rew, terminated, truncated, info = env.step(act)
            steps_seen += 1
            if info["success"]:
                success_step = t + 1
            if terminated:
                term_at = t + 1
                break
            if truncated:
                break
        env.close()
        report[task] = {
            "obs_dim": int(obs_arr.shape[1]),
            "map_shape": [len(MAPS[task]), len(MAPS[task][0])],
            "walls": wall, "free_cells": free,
            "reset_center_d4rl": r_center.tolist(),
            "goal_center_d4rl": g_center.tolist(),
            "obs_shift": env.obs_shift.tolist(),
            "reset_xy_mean": resets.mean(0).tolist(),
            "reset_xy_min": resets.min(0).tolist(),
            "reset_xy_max": resets.max(0).tolist(),
            "goal_d4rl_mean": goals.mean(0).tolist(),
            "goal_d4rl_min": goals.min(0).tolist(),
            "goal_d4rl_max": goals.max(0).tolist(),
            "env_reset_obs_xy_mean": obs_arr[:, :2].mean(0).tolist(),
            "env_reset_obs_xy_std": obs_arr[:, :2].std(0).tolist(),
            "env_reset_obs_xy_min": obs_arr[:, :2].min(0).tolist(),
            "env_reset_obs_xy_max": obs_arr[:, :2].max(0).tolist(),
            "dataset_start_xy_mean": dobs[:, :2].mean(0).tolist(),
            "dataset_start_xy_std": dobs[:, :2].std(0).tolist(),
            "dataset_trajectories": int(len(starts)),
            "dataset_success_trajectories": int(traj_success),
            "dataset_success_events": int(term_all.sum()),
            "dataset_terminal_xy_mean": term_xy.mean(0).tolist(),
            "dataset_start_x_minmax": [float(dobs[:, 0].min()), float(dobs[:, 0].max())],
            "dataset_start_y_minmax": [float(dobs[:, 1].min()), float(dobs[:, 1].max())],
            "dataset_state_mean": dobs.mean(0).tolist(),
            "env_reset_state_mean": obs_arr.mean(0).tolist(),
            "env_reset_z_mean": float(obs_arr[:, 2].mean()),
            "dataset_start_z_mean": float(dobs[:, 2].mean()),
            "weak_step_steps": steps_seen,
            "weak_step_success_step": success_step,
            "weak_step_terminated_at": term_at,
            "max_steps": MAX_EPISODE_STEPS[task],
        }
        report[task]["dataset_goal_min"] = goal_all.min(0).tolist()
        report[task]["dataset_goal_max"] = goal_all.max(0).tolist()
        report[task]["dataset_goal_mean"] = goal_all.mean(0).tolist()
        print(task, json.dumps(report[task], indent=2))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
