"""Training functions for Stage6. Reuse existing Stage5 world + Stage5.1 diffusion objective.

Not an RSSM / Dreamer implementation: dynamics are still observation-space.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from models.stage5.policy import diffusion_rl_loss


def validate_stage6_config(cfg: dict) -> None:
    required = ("seed", "env", "data", "sac", "world_model", "diffusion", "stage6", "output_dir")
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(f"Missing config keys: {missing}")
    c = cfg["stage6"]
    for field in ("offline_updates", "online_steps", "batch_size", "online_buffer_capacity",
                  "min_online_before_update", "sac_updates_per_step", "diffusion_updates_per_step",
                  "world_updates_per_interval", "world_update_interval", "snapshot_every"):
        if not isinstance(c.get(field), int) or isinstance(c[field], bool) or c[field] < 0:
            raise ValueError(f"stage6.{field} must be a nonnegative integer")
    if c["online_buffer_capacity"] < 1 or c["batch_size"] < 1:
        raise ValueError("online buffer capacity and batch size must be positive")
    if c["world_updates_per_interval"] and c["world_update_interval"] < 1:
        raise ValueError("world_update_interval must be positive when world updates are enabled")
    for key in ("offline_fraction", "offline_fraction_world"):
        value = float(c[key])
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{key} must be in [0,1]")
    for key in ("policy_lr", "world_lr"):
        if not math.isfinite(float(c[key])) or float(c[key]) <= 0:
            raise ValueError(f"{key} must be positive")
    if c["collection_policy"] not in ("diffusion", "wm_diffusion", "sac"):
        raise ValueError("collection_policy must be diffusion, wm_diffusion or sac")
    if (c["online_steps"] == 0 and c["offline_updates"] == 0):
        raise ValueError("No training requested")
    if cfg["diffusion"]["checkpoint"] == cfg["diffusion"]["initial_checkpoint"]:
        raise ValueError("Stage6 must start from Stage5/5.1 RL policy, not raw BC initialization")
    for s in ("checkpoint", "online_checkpoint"):
        if not cfg["diffusion"].get(s):
            raise ValueError(f"diffusion.{s} is required")
    if cfg["diffusion"]["checkpoint"] == cfg["diffusion"]["online_checkpoint"]:
        raise ValueError("input and output diffusion checkpoints must differ")
    if cfg["world_model"]["checkpoint"] == cfg["world_model"]["online_checkpoint"]:
        raise ValueError("input and output world checkpoints must differ")
    if cfg["sac"]["checkpoint"] == cfg["sac"]["online_checkpoint"]:
        raise ValueError("input and output SAC checkpoints must differ")


def policy_update(policy, world, sac, batch: dict, optimizer, cfg: dict) -> dict:
    """Freeze critic + world weights, retain their action-gradient Jacobians."""
    t = cfg["diffusion"]["training"]
    sac_params = list(sac.parameters())
    world_params = list(world.parameters())
    sac_state = [p.requires_grad for p in sac_params]
    world_state = [p.requires_grad for p in world_params]
    for p in sac_params + world_params:
        p.requires_grad_(False)
    try:
        loss, details = diffusion_rl_loss(
            policy, batch["obs"], batch["actions"], world, sac,
            gamma=float(cfg["sac"].get("gamma", 0.99)),
            horizon=int(t["imagination_horizon"]),
            bc_weight=float(t["bc_weight"]), q_weight=float(t["q_weight"]),
            imagined_weight=float(t["imagined_weight"]),
            anchor_weight=float(t["anchor_weight"]),
            uncertainty_weight=float(t["uncertainty_weight"]),
            bootstrap_weight=float(t.get("bootstrap_weight", 1.0)),
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite diffusion loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), float(t.get("clip_grad", 5.0)))
        optimizer.step()
        details["grad_norm"] = float(grad_norm)
        return details
    finally:
        for p, old in zip(sac_params, sac_state): p.requires_grad_(old)
        for p, old in zip(world_params, world_state): p.requires_grad_(old)


def world_update(world, batch: dict, optimizer, batch_size: int) -> float:
    """One bootstrap update on real offline/online transitions; normalization remains frozen."""
    n = batch["obs"].shape[0]
    ids = torch.randint(0, n, (world.members, batch_size), device=batch["obs"].device)
    loss = world.bootstrap_loss(batch["obs"], batch["actions"],
                                batch["next_obs"], batch["rewards"], ids)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite world-model loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(world.parameters(), 10.0)
    optimizer.step()
    return float(loss.detach())


def checkpoint_payload(cfg, *, policy, sac, world, policy_optimizer, world_optimizer,
                       offline_updates_done: int, online_steps_done: int,
                       online_transitions: dict, provenance: dict) -> dict:
    """Snapshot of trained models; not an exact environment state for mid-episode resume."""
    return {
        "stage": "stage6-offline-online", "config": cfg,
        "policy_state_dict": policy.state_dict(),
        "sac_state": sac.checkpoint_state(),
        "world_state": world.payload(online_steps_done),
        "policy_optimizer": policy_optimizer.state_dict(),
        "world_optimizer": world_optimizer.state_dict(),
        "sac_actor_optimizer": sac.actor_optimizer.state_dict(),
        "sac_critic_optimizer": sac.q_optimizer.state_dict(),
        "sac_alpha_optimizer": sac.alpha_optimizer.state_dict() if sac.alpha_optimizer else None,
        "offline_updates_done": int(offline_updates_done),
        "online_steps_done": int(online_steps_done),
        "online_transitions": online_transitions,
        "provenance": provenance,
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
    }
