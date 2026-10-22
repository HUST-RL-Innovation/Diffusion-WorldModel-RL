"""A small, explicit interaction budget used by the Stage6.4 protocol.

Training code can consume the budget one transition at a time; any attempt to
exceed it raises instead of silently running a different experiment.
"""
from __future__ import annotations

from dataclasses import dataclass


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class InteractionBudget:
    total_steps: int
    used_steps: int = 0

    def __post_init__(self) -> None:
        if self.total_steps < 0:
            raise ValueError("total_steps must be non-negative")
        if self.used_steps < 0 or self.used_steps > self.total_steps:
            raise ValueError("used_steps must be within [0, total_steps]")

    @property
    def remaining(self) -> int:
        return self.total_steps - self.used_steps

    def consume(self, steps: int = 1) -> int:
        if steps < 0:
            raise ValueError("steps must be non-negative")
        if self.used_steps + steps > self.total_steps:
            raise BudgetExceeded(
                f"budget exhausted: used={self.used_steps}, requested={steps}, total={self.total_steps}"
            )
        self.used_steps += steps
        return self.used_steps

    def as_dict(self) -> dict[str, int]:
        return {
            "total_steps": self.total_steps,
            "used_steps": self.used_steps,
            "remaining_steps": self.remaining,
        }
