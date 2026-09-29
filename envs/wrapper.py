from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .policies import named_heuristic_policy, toy_heuristic_policy
from .specs import infer_env_spec


@dataclass
class TransitionBatch:
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_obs: np.ndarray
    dones: np.ndarray
    episode_ids: np.ndarray | None = None
    terminals: np.ndarray | None = None
    timeouts: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.obs.shape[0])


def reset_env(env, seed: int | None = None) -> np.ndarray:
    result = env.reset(seed=seed)
    if isinstance(result, tuple):
        result = result[0]
    return np.asarray(result, dtype=np.float32).reshape(-1)


def step_env_full(
    env, action: np.ndarray
) -> tuple[np.ndarray, float, bool, bool, dict]:
    """Return Gymnasium-style terminated/truncated flags for correct RL bootstrapping."""

    result = env.step(action)
    if len(result) == 5:
        next_obs, reward, terminated, truncated, info = result
    else:  # Older Gym API: no reliable distinction is available.
        next_obs, reward, done, info = result
        terminated = bool(done)
        truncated = False
    return (
        np.asarray(next_obs, dtype=np.float32).reshape(-1),
        float(reward),
        bool(terminated),
        bool(truncated),
        info,
    )


def step_env(env, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
    next_obs, reward, terminated, truncated, info = step_env_full(env, action)
    return next_obs, reward, bool(terminated or truncated), info


def heuristic_policy(
    obs: np.ndarray,
    action_limit: float = 1.0,
    noise_scale: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Backward-compatible alias for the toy controller used in Stage 1/2."""

    low = np.asarray([-float(action_limit)], dtype=np.float32)
    high = np.asarray([float(action_limit)], dtype=np.float32)
    return toy_heuristic_policy(obs, low, high, noise_scale=noise_scale, rng=rng)


def infer_action_bounds(env) -> tuple[np.ndarray, np.ndarray]:
    spec = infer_env_spec(env)
    return spec.action_low.copy(), spec.action_high.copy()


def infer_action_dim(env) -> int:
    return infer_env_spec(env).action_dim


def infer_obs_dim(env) -> int:
    return infer_env_spec(env).obs_dim


def random_policy(
    action_low: np.ndarray,
    action_high: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    return rng.uniform(action_low, action_high).astype(np.float32)


def collect_transitions(
    env,
    num_episodes: int,
    policy: str | Callable[[np.ndarray], np.ndarray] = "heuristic",
    noise_scale: float = 0.2,
    seed: int = 0,
    env_id: str | None = None,
) -> TransitionBatch:
    """Collect an offline transition dataset by complete episodes.

    `dones` marks episode boundaries for backward compatibility. `terminals`
    stores true MDP terminations, while `timeouts` stores time-limit truncations.
    Offline RL should normally bootstrap through `timeouts` but not `terminals`.
    """

    rng = np.random.default_rng(seed)
    spec = infer_env_spec(env)
    inferred_env_id = env_id or getattr(getattr(env, "spec", None), "id", None) or "toy"

    obs_list: list[np.ndarray] = []
    action_list: list[np.ndarray] = []
    reward_list: list[float] = []
    next_obs_list: list[np.ndarray] = []
    done_list: list[float] = []
    terminal_list: list[float] = []
    timeout_list: list[float] = []
    episode_id_list: list[int] = []

    for episode in range(num_episodes):
        obs = reset_env(env, seed=seed + episode)
        episode_done = False
        while not episode_done:
            if callable(policy):
                action = policy(obs)
            elif policy in {"heuristic", "toy_heuristic", "pendulum_pd"}:
                dispatch_id = inferred_env_id
                if policy == "toy_heuristic":
                    dispatch_id = "toy"
                elif policy == "pendulum_pd":
                    dispatch_id = "Pendulum-v1"
                action = named_heuristic_policy(
                    dispatch_id,
                    obs,
                    action_low=spec.action_low,
                    action_high=spec.action_high,
                    noise_scale=noise_scale,
                    rng=rng,
                )
            elif policy == "random":
                action = random_policy(spec.action_low, spec.action_high, rng)
            else:
                raise ValueError(f"Unknown data policy: {policy}")

            action = np.asarray(action, dtype=np.float32).reshape(spec.action_dim)
            action = np.clip(action, spec.action_low, spec.action_high)
            next_obs, reward, terminated, truncated, _ = step_env_full(env, action)
            episode_done = bool(terminated or truncated)

            obs_list.append(obs)
            action_list.append(action)
            reward_list.append(reward)
            next_obs_list.append(next_obs)
            done_list.append(float(episode_done))
            terminal_list.append(float(terminated))
            timeout_list.append(float(truncated))
            episode_id_list.append(episode)
            obs = next_obs

    return TransitionBatch(
        obs=np.asarray(obs_list, dtype=np.float32),
        actions=np.asarray(action_list, dtype=np.float32),
        rewards=np.asarray(reward_list, dtype=np.float32),
        next_obs=np.asarray(next_obs_list, dtype=np.float32),
        dones=np.asarray(done_list, dtype=np.float32),
        episode_ids=np.asarray(episode_id_list, dtype=np.int64),
        terminals=np.asarray(terminal_list, dtype=np.float32),
        timeouts=np.asarray(timeout_list, dtype=np.float32),
    )
