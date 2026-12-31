"""Flat 29-D Gymnasium-like wrapper for the validated D4RL-v2 AntMaze env.

The project's diffusion trainer consumes a flat observation and a bounded
action space.  `D4RLAntMazeEnv` exposes a Dict observation; this wrapper keeps
the exact D4RL 29-D policy observation (qpos + qvel) and the 8-D [-1,1] action
space, so `train_policy.py` can train AntMaze DDPM proposals without changing
the dataset protocol.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from gymnasium import spaces


class AntMazeFlatEnv:
    def __init__(self, task: str = "umaze") -> None:
        if task not in ("umaze", "medium_diverse"):
            raise ValueError(f"unknown AntMaze task {task!r}")
        repo_root = Path(__file__).resolve().parents[1]
        stage130 = str(repo_root / "scripts/stage130")
        if stage130 not in sys.path:
            sys.path.insert(0, stage130)
        from antmaze_d4rl_env import D4RLAntMazeEnv, MAX_EPISODE_STEPS

        self.task = task
        self.env = D4RLAntMazeEnv(task)
        self.obs_dim = 29
        self.action_dim = 8
        self.max_episode_steps = int(MAX_EPISODE_STEPS[task])
        self.action_space = self.env.action_space
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(self.obs_dim,), dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self.env.policy_obs(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self.env.policy_obs(obs), float(reward), bool(terminated), bool(truncated), info

    def close(self):
        return self.env.close()

    def __getattr__(self, name):
        # Delegate diagnostics such as d4rl_goal() / policy_obs() to the adapter.
        return getattr(self.env, name)
