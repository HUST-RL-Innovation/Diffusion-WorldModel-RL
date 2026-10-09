"""Stage4.1 ablation controls; pure functions make schedules directly testable."""
from __future__ import annotations

import math


def coefficient(start: float, end: float, fraction: float, schedule: str) -> float:
    if not 0 <= fraction <= 1:
        raise ValueError("progress must be within [0,1]")
    if not all(math.isfinite(float(v)) and float(v) >= 0 for v in (start, end)):
        raise ValueError("scheduling coefficients must be finite and non-negative")
    if schedule == "linear":
        return float(start + (end - start) * fraction)
    if schedule == "constant":
        return float(start)
    if schedule == "off":
        return 0.0
    raise ValueError(f"Unknown schedule: {schedule!r}; expected linear/constant/off")


def online_coefficients(cfg: dict, fraction: float) -> tuple[float, float, float]:
    ratio = coefficient(cfg["offline_fraction_start"], cfg["offline_fraction_end"],
                        fraction, cfg.get("offline_fraction_schedule", "linear"))
    bc = coefficient(cfg["bc_weight_start"], cfg["bc_weight_end"],
                     fraction, cfg.get("bc_schedule", "linear"))
    cql = coefficient(cfg["conservative_weight_start"], cfg["conservative_weight_end"],
                      fraction, cfg.get("conservative_schedule", "linear"))
    if not 0 <= ratio <= 1:
        raise ValueError("offline replay fraction must be between 0 and 1")
    return ratio, bc, cql


def apply_online_lr_scale(agent, training_cfg: dict, scale: float) -> None:
    """Set LRs from the configured BASE, not from optimizer's last loaded LR.

    This prevents repeated scale application if different variants reuse a
    checkpoint with optimizer state and supports reproducible online ablations.
    """
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("lr_scale must be finite and > 0")
    for optimizer, name in ((agent.actor_optimizer, "actor_lr"),
                            (agent.q_optimizer, "critic_lr"),
                            (agent.alpha_optimizer, "alpha_lr")):
        if optimizer is None:
            continue
        lr = float(training_cfg.get(name, 3e-4)) * scale
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError(f"Invalid online learning rate: {name}={lr}")
        for group in optimizer.param_groups:
            group["lr"] = lr
