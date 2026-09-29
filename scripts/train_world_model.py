from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import optim

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs import collect_transitions, make_env
from models.world_model import WorldModel, world_model_loss
from utils import ExperimentLogger, load_config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sample_batch(data, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
    indices = np.random.randint(0, len(data), size=batch_size)
    return {
        "obs": torch.as_tensor(data.obs[indices], device=device),
        "actions": torch.as_tensor(data.actions[indices], device=device),
        "rewards": torch.as_tensor(data.rewards[indices], device=device),
        "next_obs": torch.as_tensor(data.next_obs[indices], device=device),
        "dones": torch.as_tensor(data.dones[indices], device=device),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "world_model_config.yaml"))
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(config.get("seed", 0))
    set_seed(seed)

    env_cfg = config["env"]
    env = make_env(
        env_cfg.get("id", "toy"),
        horizon=int(env_cfg.get("horizon", 80)),
        target=float(env_cfg.get("target", 1.0)),
        action_limit=float(env_cfg.get("action_limit", 1.0)),
        seed=seed,
    )
    data_cfg = config["data"]
    data = collect_transitions(
        env,
        num_episodes=int(data_cfg.get("num_episodes", 64)),
        policy=data_cfg.get("policy", "heuristic"),
        noise_scale=float(data_cfg.get("noise_scale", 0.25)),
        seed=seed,
    )

    device = torch.device(args.device)
    obs_dim = int(data.obs.shape[-1])
    action_dim = int(data.actions.shape[-1])
    model_cfg = config["model"]
    model = WorldModel(
        obs_dim=obs_dim,
        action_dim=action_dim,
        latent_dim=int(model_cfg.get("latent_dim", 32)),
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
    ).to(device)

    train_cfg = config["training"]
    steps = int(args.steps or train_cfg.get("steps", 1000))
    optimizer = optim.Adam(model.parameters(), lr=float(train_cfg.get("learning_rate", 1e-3)))
    logger = ExperimentLogger(ROOT / "runs", "world_model")

    print(f"Collected {len(data)} transitions. obs_dim={obs_dim}, action_dim={action_dim}")
    for step in range(1, steps + 1):
        batch = sample_batch(data, int(train_cfg.get("batch_size", 128)), device)
        loss, metrics = world_model_loss(model, batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == 1 or step % int(train_cfg.get("log_every", 50)) == 0:
            logger.log(step, {k: float(v.item()) for k, v in metrics.items()})

    checkpoint_dir = ROOT / str(train_cfg.get("checkpoint_dir", "checkpoints"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / str(train_cfg.get("checkpoint_name", "world_model.pt"))
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "latent_dim": model.latent_dim,
            "hidden_dim": model.hidden_dim,
        },
        checkpoint_path,
    )
    print(f"Saved world model checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
