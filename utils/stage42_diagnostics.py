"""Stage4.2 observer-only diagnostics and controlled actor-anchor schedules.

No environment calls, no optimizer steps and no randomness consumed here.
The held-out validation transitions are used for DIAGNOSTICS, never gradient updates.
"""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np
import torch
from torch import nn


def frozen_actor_copy(actor: nn.Module) -> nn.Module:
    copy = deepcopy(actor).eval()
    for parameter in copy.parameters():
        parameter.requires_grad_(False)
    return copy


def anchor_coefficient(config: dict, t: int) -> float:
    """Positive anchor coefficient decays linearly to 0 over configured steps."""
    initial = float(config.get("actor_anchor_weight", 0.0))
    steps = int(config.get("actor_anchor_decay_steps", 0))
    if not math.isfinite(initial) or initial < 0 or steps < 0:
        raise ValueError("actor anchor weight and decay must be finite/nonnegative")
    if steps == 0:
        return initial
    return initial * max(0.0, 1.0 - float(t - 1) / steps)


def parse_steps(value) -> set[int]:
    if value is None:
        return set()
    if isinstance(value, str):
        result = {int(x.strip()) for x in value.split(",") if x.strip()}
    elif isinstance(value, (list, tuple, set)):
        result = {int(x) for x in value}
    else:
        raise TypeError("Stage4.2 step schedule must be a list or comma separated string")
    if any(x < 0 for x in result):
        raise ValueError("Stage4.2 steps must be >= 0")
    return result


@torch.no_grad()
def diagnostic_snapshot(agent, reference_actor, val_batch: dict,
                        max_obs: int = 512) -> dict[str, float]:
    """Measure held-out actor drift and critic Bellman statistics.

    Uses deterministic actions in both Q(s,pi) and TD targets, to avoid
    changing the RNG stream of the online-training run. Such targets are
    *diagnostic proxies* and not the stochastic SAC training targets.
    """
    if max_obs < 1:
        raise ValueError("max_obs must be positive")
    n = min(max_obs, len(val_batch["obs"]))
    if n < 1:
        raise ValueError("empty diagnostic probe")
    obs = torch.as_tensor(val_batch["obs"][:n], dtype=torch.float32, device=agent.device)
    act = torch.as_tensor(val_batch["actions"][:n], dtype=torch.float32, device=agent.device)
    nxt = torch.as_tensor(val_batch["next_obs"][:n], dtype=torch.float32, device=agent.device)
    rew = torch.as_tensor(val_batch["rewards"][:n], dtype=torch.float32, device=agent.device).view(-1)
    done = torch.as_tensor(val_batch["terminals"][:n], dtype=torch.float32, device=agent.device).view(-1)

    pi, _ = agent.actor.sample(obs, deterministic=True, with_logprob=False)
    ref, _ = reference_actor.sample(obs, deterministic=True, with_logprob=False)
    _, log_std = agent.actor(obs)
    _, original_log_std = reference_actor(obs)
    q1 = agent.q1(obs, act)
    q2 = agent.q2(obs, act)
    qpi = torch.minimum(agent.q1(obs, pi), agent.q2(obs, pi))
    next_pi, _ = agent.actor.sample(nxt, deterministic=True, with_logprob=False)
    # Deliberately without entropy logprob to preserve RNG and interpretability.
    nxt_q = torch.minimum(agent.target_q1(nxt, next_pi), agent.target_q2(nxt, next_pi))
    td_proxy = rew + agent.gamma * (1 - done) * nxt_q

    return {
        "actor_ref_mse": float(((pi - ref).square()).mean().item()),
        "actor_ref_mae": float((pi - ref).abs().mean().item()),
        "actor_ref_max_abs": float((pi - ref).abs().max().item()),
        "actor_log_std_mean": float(log_std.mean().item()),
        "anchor_log_std_mean": float(original_log_std.mean().item()),
        "q1_data_mean": float(q1.mean().item()),
        "q2_data_mean": float(q2.mean().item()),
        "q_data_disagreement": float((q1 - q2).abs().mean().item()),
        "q_policy_mean": float(qpi.mean().item()),
        "q_data_policy_gap": float((qpi - torch.minimum(q1, q2)).mean().item()),
        "td_proxy_mse_q1": float((q1 - td_proxy).square().mean().item()),
        "td_proxy_mse_q2": float((q2 - td_proxy).square().mean().item()),
        "alpha": float(agent.alpha.detach().item()),
        "actor_lr": float(agent.actor_optimizer.param_groups[0]["lr"]),
        "critic_lr": float(agent.q_optimizer.param_groups[0]["lr"]),
        "alpha_lr": float(agent.alpha_optimizer.param_groups[0]["lr"]) if agent.alpha_optimizer else 0.0,
        "probe_count": int(n),
    }
