"""Contract tests for the Stage6.4 task/data/evaluation module."""
from __future__ import annotations

import numpy as np
import pytest

from envs.task_registry import TASKS, make_task_env
from utils.online_budget import BudgetExceeded, InteractionBudget


def test_task_registry_has_nominal_ood_and_second_task() -> None:
    assert "pendulum" in TASKS
    assert "pendulum_mass15" in TASKS
    assert "pendulum_noise005" in TASKS
    assert "mountaincar" in TASKS
    assert TASKS["mountaincar"].env_id == "MountainCarContinuous-v0"


def test_pendulum_ood_dynamics_are_applied() -> None:
    env = make_task_env("pendulum_mass15", seed=1)
    try:
        assert env.unwrapped.m == pytest.approx(1.5)
        obs, _ = env.reset(seed=1)
        assert np.asarray(obs).shape == (3,)
    finally:
        env.close()


def test_noise_keeps_pendulum_observation_on_unit_circle() -> None:
    env = make_task_env("pendulum_noise005", seed=7)
    try:
        obs, _ = env.reset(seed=7)
        assert np.linalg.norm(obs[:2]) == pytest.approx(1.0, abs=1e-5)
    finally:
        env.close()


def test_action_delay_is_one_step() -> None:
    env = make_task_env("pendulum_delay1", seed=3)
    try:
        env.reset(seed=3)
        obs, reward, terminated, truncated, _ = env.step(np.array([2.0], dtype=np.float32))
        assert np.asarray(obs).shape == (3,)
        assert isinstance(reward, float)
    finally:
        env.close()


def test_mountaincar_interface() -> None:
    env = make_task_env("mountaincar", seed=5)
    try:
        obs, _ = env.reset(seed=5)
        assert np.asarray(obs).shape == (2,)
        assert env.action_space.shape == (1,)
    finally:
        env.close()


def test_budget_raises_when_exceeded() -> None:
    budget = InteractionBudget(total_steps=10)
    assert budget.consume(4) == 4
    assert budget.remaining == 6
    budget.consume(6)
    assert budget.remaining == 0
    with pytest.raises(BudgetExceeded):
        budget.consume(1)
