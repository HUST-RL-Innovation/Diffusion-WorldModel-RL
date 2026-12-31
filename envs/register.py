from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


@dataclass
class ToyEnvConfig:
    """Config for a tiny continuous-control task.

    State: [position, velocity, target]
    Action: one force value in [-action_limit, action_limit]
    Goal: move position close to target with small velocity.
    """

    target: float = 1.0
    horizon: int = 80
    dt: float = 0.05
    action_limit: float = 1.0
    process_noise: float = 0.005
    seed: int = 0


class ToyContinuousEnv:
    """A minimal Gymnasium-like environment for learning the project pipeline."""

    obs_dim = 3
    action_dim = 1

    def __init__(self, config: ToyEnvConfig | None = None) -> None:
        self.config = config or ToyEnvConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self.position = 0.0
        self.velocity = 0.0
        self.step_count = 0

    @property
    def action_limit(self) -> float:
        return self.config.action_limit

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.position = float(self.rng.uniform(-1.0, 1.0))
        self.velocity = 0.0
        self.step_count = 0
        return self._obs(), {"target": self.config.target}

    def step(
        self, action: np.ndarray | list[float] | float
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action_value = float(np.asarray(action, dtype=np.float32).reshape(-1)[0])
        action_value = float(
            np.clip(action_value, -self.config.action_limit, self.config.action_limit)
        )

        noise = float(self.rng.normal(0.0, self.config.process_noise))
        self.velocity = 0.92 * self.velocity + action_value * self.config.dt + noise
        self.position = self.position + self.velocity * self.config.dt
        self.step_count += 1

        distance = self.config.target - self.position
        reward = -(distance**2) - 0.05 * (self.velocity**2) - 0.01 * (action_value**2)
        terminated = abs(distance) < 0.03 and abs(self.velocity) < 0.05
        if terminated:
            reward += 1.0
        truncated = self.step_count >= self.config.horizon

        info = {
            "distance": float(distance),
            "position": float(self.position),
            "velocity": float(self.velocity),
            "action": float(action_value),
        }
        return self._obs(), float(reward), bool(terminated), bool(truncated), info

    def close(self) -> None:
        return None

    def _obs(self) -> np.ndarray:
        return np.asarray(
            [self.position, self.velocity, self.config.target], dtype=np.float32
        )


def make_env(env_id: str = "toy", **kwargs: Any) -> Any:
    """Create either the built-in toy task or a Gymnasium environment.

    `horizon` is mapped to Gymnasium's `max_episode_steps`; toy-only arguments are
    never forwarded to Gymnasium. This prevents silent semantic mix-ups such as
    treating Pendulum observations as [position, velocity, target].
    """

    normalized = env_id.lower()
    if normalized in {"toy", "toycontinuous-v0"}:
        allowed = {"target", "horizon", "dt", "action_limit", "process_noise", "seed"}
        toy_kwargs = {k: v for k, v in kwargs.items() if k in allowed and v is not None}
        return ToyContinuousEnv(ToyEnvConfig(**toy_kwargs))
    if normalized in {"antmaze_umaze", "antmaze_medium_diverse"}:
        from .antmaze import AntMazeFlatEnv

        return AntMazeFlatEnv(task=normalized.removeprefix("antmaze_"))

    try:
        import gymnasium as gym
    except ImportError as exc:  # pragma: no cover - depends on local setup
        raise RuntimeError(
            "Gymnasium is required for non-toy environments. "
            "Run: pip install 'gymnasium[classic-control]>=0.29,<2.0'"
        ) from exc

    horizon = kwargs.pop("horizon", None)
    seed = kwargs.pop("seed", None)
    toy_only = {"target", "dt", "action_limit", "process_noise"}
    gym_kwargs = {
        key: value
        for key, value in kwargs.items()
        if key not in toy_only and value is not None
    }
    if horizon is not None:
        gym_kwargs["max_episode_steps"] = int(horizon)

    env = gym.make(env_id, **gym_kwargs)
    if seed is not None:
        env.reset(seed=int(seed))
        if hasattr(env.action_space, "seed"):
            env.action_space.seed(int(seed))
    return env


def make_env_from_config(config: Mapping[str, Any], seed: int | None = None) -> Any:
    """Create an environment from an `env:` YAML mapping."""

    env_cfg = dict(config)
    env_id = str(env_cfg.pop("id", "toy"))
    if seed is not None:
        env_cfg["seed"] = int(seed)
    return make_env(env_id, **env_cfg)
