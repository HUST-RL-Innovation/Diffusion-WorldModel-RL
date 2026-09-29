from __future__ import annotations

from typing import Callable

import numpy as np


PolicyFn = Callable[[np.ndarray], np.ndarray]


def toy_heuristic_policy(
    obs: np.ndarray,
    action_low: np.ndarray,
    action_high: np.ndarray,
    noise_scale: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Hand-written controller for the built-in ToyContinuousEnv only."""

    rng = rng or np.random.default_rng()
    position, velocity, target = np.asarray(obs, dtype=np.float32).reshape(-1)
    action = 2.2 * (target - position) - 0.7 * velocity
    action += float(rng.normal(0.0, noise_scale))
    result = np.asarray([action], dtype=np.float32)
    return np.clip(result, action_low, action_high).astype(np.float32)


def pendulum_pd_policy(
    obs: np.ndarray,
    action_low: np.ndarray,
    action_high: np.ndarray,
    noise_scale: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Simple PD-style Pendulum-v1 baseline.

    Gymnasium Pendulum-v1 observation is [cos(theta), sin(theta), theta_dot]
    with theta=0 corresponding to the upright target. This controller is only a
    lightweight baseline/data source; trained SAC is the stronger Stage 3 policy.
    """

    rng = rng or np.random.default_rng()
    values = np.asarray(obs, dtype=np.float32).reshape(-1)
    if values.size != 3:
        raise ValueError("Pendulum heuristic expects observation shape (3,).")

    cos_theta, sin_theta, theta_dot = (float(x) for x in values)
    theta = float(np.arctan2(sin_theta, cos_theta))
    torque = -2.0 * theta - 0.6 * theta_dot
    torque += float(rng.normal(0.0, noise_scale))
    result = np.asarray([torque], dtype=np.float32)
    return np.clip(result, action_low, action_high).astype(np.float32)


def named_heuristic_policy(
    env_id: str,
    obs: np.ndarray,
    action_low: np.ndarray,
    action_high: np.ndarray,
    noise_scale: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Dispatch an environment-specific heuristic without guessing semantics."""

    normalized = env_id.lower()
    if normalized in {"toy", "toycontinuous-v0"}:
        return toy_heuristic_policy(
            obs,
            action_low=action_low,
            action_high=action_high,
            noise_scale=noise_scale,
            rng=rng,
        )
    if normalized in {"pendulum-v1", "pendulum-v0"}:
        return pendulum_pd_policy(
            obs,
            action_low=action_low,
            action_high=action_high,
            noise_scale=noise_scale,
            rng=rng,
        )
    raise ValueError(
        f"No hand-written heuristic is registered for env_id={env_id!r}. "
        "Use policy='random', a callable policy, or collect data from a trained SAC policy."
    )
