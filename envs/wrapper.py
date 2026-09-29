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
    episode_ids: np.ndarray | None = None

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
    """Simple controller used only for the built-in toy environment."""

    rng = rng or np.random.default_rng()
    position, velocity, target = np.asarray(obs, dtype=np.float32)
    action = 2.2 * (target - position) - 0.7 * velocity
    action += float(rng.normal(0.0, noise_scale))
    action = np.clip(action, -action_limit, action_limit)
    return np.asarray([action], dtype=np.float32)


def infer_action_bounds(env) -> tuple[np.ndarray, np.ndarray]:
    """Return flattened continuous-action lower/upper bounds."""

    if hasattr(env, "action_space") and hasattr(env.action_space, "low"):
        low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
        high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
        return low, high

    if hasattr(env, "action_limit"):
        action_dim = infer_action_dim(env)
        limit = float(env.action_limit)
        return (
            np.full(action_dim, -limit, dtype=np.float32),
            np.full(action_dim, limit, dtype=np.float32),
        )

    raise ValueError("Cannot infer continuous action bounds from this environment.")


def random_policy(
    action_low: np.ndarray,
    action_high: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    return rng.uniform(action_low, action_high).astype(np.float32)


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
    """Collect an offline transition dataset.

    `episode_ids` is stored explicitly so train/validation/test can later be
    split by complete trajectories instead of randomly splitting transitions.
    """

    rng = np.random.default_rng(seed)
    action_dim = infer_action_dim(env)
    action_low, action_high = infer_action_bounds(env)

    obs_list: list[np.ndarray] = []
    action_list: list[np.ndarray] = []
    reward_list: list[float] = []
    next_obs_list: list[np.ndarray] = []
    done_list: list[float] = []
    episode_id_list: list[int] = []

    for episode in range(num_episodes):
        obs = reset_env(env, seed=seed + episode)
        done = False
        while not done:
            if callable(policy):
                action = policy(obs)
            elif policy == "heuristic":
                # The hand-written controller is specific to ToyContinuousEnv.
                if not hasattr(env, "action_limit"):
                    raise ValueError(
                        "policy='heuristic' is only defined for the built-in toy env. "
                        "For Gymnasium environments provide a callable policy or use policy='random'."
                    )
                action = heuristic_policy(
                    obs,
                    action_limit=float(env.action_limit),
                    noise_scale=noise_scale,
                    rng=rng,
                )
            elif policy == "random":
                action = random_policy(action_low, action_high, rng)
            else:
                raise ValueError(f"Unknown data policy: {policy}")

            action = np.asarray(action, dtype=np.float32).reshape(action_dim)
            action = np.clip(action, action_low, action_high)
            next_obs, reward, done, _ = step_env(env, action)

            obs_list.append(obs)
            action_list.append(action)
            reward_list.append(reward)
            next_obs_list.append(next_obs)
            done_list.append(float(done))
            episode_id_list.append(episode)
            obs = next_obs

    return TransitionBatch(
        obs=np.asarray(obs_list, dtype=np.float32),
        actions=np.asarray(action_list, dtype=np.float32),
        rewards=np.asarray(reward_list, dtype=np.float32),
        next_obs=np.asarray(next_obs_list, dtype=np.float32),
        dones=np.asarray(done_list, dtype=np.float32),
        episode_ids=np.asarray(episode_id_list, dtype=np.int64),
    )
