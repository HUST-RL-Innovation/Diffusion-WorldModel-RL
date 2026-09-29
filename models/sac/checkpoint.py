from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from utils.checkpoint import load_torch_checkpoint

from .agent import SACAgent


def build_sac_agent_from_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
    load_critics: bool = True,
) -> tuple[SACAgent, dict]:
    payload = load_torch_checkpoint(path, map_location=device)
    config = payload.get("config", {})
    training = config.get("training", {})
    model = config.get("model", {})

    agent = SACAgent(
        obs_dim=int(payload["obs_dim"]),
        action_dim=int(payload["action_dim"]),
        action_low=np.asarray(payload["action_low"], dtype=np.float32),
        action_high=np.asarray(payload["action_high"], dtype=np.float32),
        hidden_dim=int(payload.get("hidden_dim", model.get("hidden_dim", 256))),
        gamma=float(training.get("gamma", 0.99)),
        tau=float(training.get("tau", 0.005)),
        actor_lr=float(training.get("actor_lr", 3e-4)),
        critic_lr=float(training.get("critic_lr", 3e-4)),
        alpha_lr=float(training.get("alpha_lr", 3e-4)),
        init_alpha=float(training.get("init_alpha", 0.2)),
        autotune_alpha=bool(training.get("autotune_alpha", True)),
        target_entropy=training.get("target_entropy"),
        device=device,
    )
    agent.load_checkpoint_state(payload, load_critics=load_critics)
    agent.eval()
    return agent, payload
