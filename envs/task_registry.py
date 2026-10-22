"""Stage6.4 task registry and controlled Pendulum perturbations.

Module 1 of the project proposal is the task/data/evaluation layer.  This file
keeps task definitions in one place so the same reset seeds and the same
budget can be used by every algorithm.

The registry deliberately separates:
  * the *environment* (Gymnasium id + horizon),
  * the *evaluation distribution* (nominal vs. OOD dynamics/observation/action
    delay),
  * the *metric* (return and an optional success threshold).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

try:
    import gymnasium as gym
except ImportError as exc:  # pragma: no cover - depends on the runtime
    raise RuntimeError("gymnasium is required for Stage6.4 tasks") from exc


@dataclass(frozen=True)
class TaskSpec:
    name: str
    env_id: str
    horizon: int
    eval_seed_start: int
    description: str = ""
    dynamics: Mapping[str, float] = field(default_factory=dict)
    obs_noise: float = 0.0
    action_delay: int = 0
    success_threshold: float | None = None

    @property
    def is_pendulum(self) -> bool:
        return self.env_id.startswith("Pendulum")


TASKS: dict[str, TaskSpec] = {
    "pendulum": TaskSpec(
        name="pendulum",
        env_id="Pendulum-v1",
        horizon=200,
        eval_seed_start=120000,
        description="Nominal Pendulum-v1; dense reward, 1-D torque.",
    ),
    "pendulum_mass15": TaskSpec(
        name="pendulum_mass15",
        env_id="Pendulum-v1",
        horizon=200,
        eval_seed_start=120000,
        dynamics={"m": 1.5},
        description="OOD dynamics: 1.5x mass.",
    ),
    "pendulum_length08": TaskSpec(
        name="pendulum_length08",
        env_id="Pendulum-v1",
        horizon=200,
        eval_seed_start=120000,
        dynamics={"l": 0.8},
        description="OOD dynamics: 0.8x length.",
    ),
    "pendulum_gravity12": TaskSpec(
        name="pendulum_gravity12",
        env_id="Pendulum-v1",
        horizon=200,
        eval_seed_start=120000,
        dynamics={"g": 12.0},
        description="OOD dynamics: 1.2x gravity.",
    ),
    "pendulum_noise005": TaskSpec(
        name="pendulum_noise005",
        env_id="Pendulum-v1",
        horizon=200,
        eval_seed_start=120000,
        obs_noise=0.05,
        description="OOD observation: Gaussian noise sigma=0.05 (cos/sin re-projected).",
    ),
    "pendulum_delay1": TaskSpec(
        name="pendulum_delay1",
        env_id="Pendulum-v1",
        horizon=200,
        eval_seed_start=120000,
        action_delay=1,
        description="OOD action: one-step actuation delay.",
    ),
    "mountaincar": TaskSpec(
        name="mountaincar",
        env_id="MountainCarContinuous-v0",
        horizon=999,
        eval_seed_start=130000,
        description="Second continuous-control task; sparse goal reward.",
        success_threshold=90.0,
    ),
}

PENDULUM_OOD_TASKS = (
    "pendulum_mass15",
    "pendulum_length08",
    "pendulum_gravity12",
    "pendulum_noise005",
    "pendulum_delay1",
)


class PerturbedEnv(gym.Wrapper):
    """Apply controlled dynamics/observation/action perturbations.

    Dynamics attributes are changed on the unwrapped Gymnasium env before the
    first reset.  Observation noise is applied after the environment step, and
    cos/sin are re-projected to the unit circle so the policy still receives a
    physically valid Pendulum observation.
    """

    def __init__(
        self,
        env: gym.Env,
        *,
        dynamics: Mapping[str, float] | None = None,
        obs_noise: float = 0.0,
        action_delay: int = 0,
    ) -> None:
        super().__init__(env)
        self.obs_noise = float(obs_noise)
        self.action_delay = int(action_delay)
        if self.obs_noise < 0:
            raise ValueError("obs_noise must be non-negative")
        if self.action_delay < 0:
            raise ValueError("action_delay must be non-negative")
        self._rng = np.random.default_rng(0)
        unwrapped = env.unwrapped
        for key, value in (dynamics or {}).items():
            if not hasattr(unwrapped, key):
                raise ValueError(f"{type(unwrapped).__name__} has no dynamics attribute {key!r}")
            setattr(unwrapped, key, float(value))
        self._queue: deque[np.ndarray] | None = None
        if self.action_delay:
            zeros = np.zeros(self.action_space.shape, dtype=np.float32)
            self._queue = deque([zeros.copy() for _ in range(self.action_delay)], maxlen=self.action_delay)

    def _perturb(self, obs: np.ndarray) -> np.ndarray:
        value = np.asarray(obs, dtype=np.float32).copy()
        if self.obs_noise > 0:
            value = value + self._rng.normal(0.0, self.obs_noise, size=value.shape).astype(np.float32)
            if value.size == 3:
                xy = value[:2].astype(np.float64)
                norm = float(np.linalg.norm(xy))
                if norm > 1e-6:
                    value[:2] = (xy / norm).astype(np.float32)
        return value

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(int(seed) + 987_654)
        obs, info = self.env.reset(seed=seed, options=options)
        if self._queue is not None:
            zeros = np.zeros(self.action_space.shape, dtype=np.float32)
            self._queue = deque([zeros.copy() for _ in range(self.action_delay)], maxlen=self.action_delay)
        return self._perturb(obs), info

    def step(self, action):
        current = np.asarray(action, dtype=np.float32).reshape(self.action_space.shape)
        if self._queue is not None:
            applied = self._queue.popleft()
            self._queue.append(current.copy())
        else:
            applied = current
        obs, reward, terminated, truncated, info = self.env.step(applied)
        return self._perturb(obs), reward, terminated, truncated, info


def make_task_env(name: str, seed: int | None = None) -> gym.Env:
    if name not in TASKS:
        raise KeyError(f"Unknown task {name!r}; available: {sorted(TASKS)}")
    spec = TASKS[name]
    env = gym.make(spec.env_id, max_episode_steps=spec.horizon)
    if spec.dynamics or spec.obs_noise or spec.action_delay:
        env = PerturbedEnv(
            env,
            dynamics=spec.dynamics,
            obs_noise=spec.obs_noise,
            action_delay=spec.action_delay,
        )
    if seed is not None:
        env.reset(seed=int(seed))
    return env


def is_success(task: str, episode_return: float) -> bool | None:
    threshold = TASKS[task].success_threshold
    if threshold is None:
        return None
    return bool(episode_return >= threshold)
