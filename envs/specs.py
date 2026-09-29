from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EnvSpec:
    """Small description of a flat continuous-control environment."""

    obs_dim: int
    action_dim: int
    action_low: np.ndarray
    action_high: np.ndarray

    @property
    def action_scale(self) -> np.ndarray:
        return (self.action_high - self.action_low) / 2.0

    @property
    def action_bias(self) -> np.ndarray:
        return (self.action_high + self.action_low) / 2.0


def infer_env_spec(env) -> EnvSpec:
    if hasattr(env, "obs_dim"):
        obs_dim = int(env.obs_dim)
    elif hasattr(env, "observation_space") and hasattr(env.observation_space, "shape"):
        obs_dim = int(np.prod(env.observation_space.shape))
    else:
        raise ValueError("Cannot infer observation dimension from environment.")

    if hasattr(env, "action_dim"):
        action_dim = int(env.action_dim)
    elif hasattr(env, "action_space") and hasattr(env.action_space, "shape"):
        action_dim = int(np.prod(env.action_space.shape))
    else:
        raise ValueError("Cannot infer action dimension from environment.")

    if hasattr(env, "action_space") and hasattr(env.action_space, "low"):
        action_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
        action_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
    elif hasattr(env, "action_limit"):
        limit = float(env.action_limit)
        action_low = np.full(action_dim, -limit, dtype=np.float32)
        action_high = np.full(action_dim, limit, dtype=np.float32)
    else:
        raise ValueError("Cannot infer continuous action bounds from environment.")

    if action_low.shape != (action_dim,) or action_high.shape != (action_dim,):
        raise ValueError("Action bounds do not match inferred action dimension.")
    if not np.all(np.isfinite(action_low)) or not np.all(np.isfinite(action_high)):
        raise ValueError("Stage 3 expects finite continuous action bounds.")
    if not np.all(action_high > action_low):
        raise ValueError("Every action upper bound must be greater than its lower bound.")

    return EnvSpec(
        obs_dim=obs_dim,
        action_dim=action_dim,
        action_low=action_low,
        action_high=action_high,
    )
