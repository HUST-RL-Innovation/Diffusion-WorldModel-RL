from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class TransitionBatch:
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_obs: np.ndarray
    dones: np.ndarray

    def __len__(self) -> int:
        return int(self.obs.shape[0])


def reset_env(env, seed: int | None = None) -> np.ndarray:
    result = env.reset(seed=seed)
    if isinstance(result, tuple):
        return np.asarray(result[0], dtype=np.float32)
    return np.asarray(result, dtype=np.float32)


def step_env(env, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
    result = env.step(action)
    if len(result) == 5:
        next_obs, reward, terminated, truncated, info = result
        done = bool(terminated or truncated)
    else:  # Older Gym API.
        next_obs, reward, done, info = result
    return np.asarray(next_obs, dtype=np.float32), float(reward), bool(done), info


def heuristic_policy(
    obs: np.ndarray,
    action_limit: float = 1.0,
    noise_scale: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """A simple controller that creates useful offline data for the toy env."""

    rng = rng or np.random.default_rng()
    position, velocity, target = np.asarray(obs, dtype=np.float32)
    action = 2.2 * (target - position) - 0.7 * velocity
    action += float(rng.normal(0.0, noise_scale))
    action = np.clip(action, -action_limit, action_limit)
    return np.asarray([action], dtype=np.float32)


def random_policy(
    action_dim: int,
    action_limit: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    return rng.uniform(-action_limit, action_limit, size=(action_dim,)).astype(np.float32)


def infer_action_dim(env) -> int:
    if hasattr(env, "action_dim"):
        return int(env.action_dim)
    return int(np.prod(env.action_space.shape))


def infer_obs_dim(env) -> int:
    if hasattr(env, "obs_dim"):
        return int(env.obs_dim)
    return int(np.prod(env.observation_space.shape))


def collect_transitions(
    env,
    num_episodes: int,
    policy: str | Callable[[np.ndarray], np.ndarray] = "heuristic",
    noise_scale: float = 0.2,
    seed: int = 0,
) -> TransitionBatch:
    """Collect an offline dataset from an environment."""

    rng = np.random.default_rng(seed)
    action_dim = infer_action_dim(env)
    action_limit = float(getattr(env, "action_limit", 1.0))

    obs_list: list[np.ndarray] = []
    action_list: list[np.ndarray] = []
    reward_list: list[float] = []
    next_obs_list: list[np.ndarray] = []
    done_list: list[float] = []

    for episode in range(num_episodes):
        obs = reset_env(env, seed=seed + episode)
        done = False
        while not done:
            if callable(policy):
                action = policy(obs)
            elif policy == "heuristic":
                action = heuristic_policy(obs, action_limit, noise_scale, rng)
            elif policy == "random":
                action = random_policy(action_dim, action_limit, rng)
            else:
                raise ValueError(f"Unknown data policy: {policy}")

            next_obs, reward, done, _ = step_env(env, action)
            obs_list.append(obs)
            action_list.append(np.asarray(action, dtype=np.float32).reshape(action_dim))
            reward_list.append(reward)
            next_obs_list.append(next_obs)
            done_list.append(float(done))
            obs = next_obs

    return TransitionBatch(
        obs=np.asarray(obs_list, dtype=np.float32),
        actions=np.asarray(action_list, dtype=np.float32),
        rewards=np.asarray(reward_list, dtype=np.float32),
        next_obs=np.asarray(next_obs_list, dtype=np.float32),
        dones=np.asarray(done_list, dtype=np.float32),
    )
