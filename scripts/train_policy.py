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
from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.world_model import WorldModel
from utils import ExperimentLogger, load_config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sample_indices(size: int, batch_size: int) -> np.ndarray:
    return np.random.randint(0, size, size=batch_size)


def load_world_model(path: Path, device: torch.device) -> WorldModel | None:
    if not path.exists():
        print(f"World model checkpoint not found, using raw observations: {path}")
        return None
    payload = torch.load(path, map_location=device)
    model = WorldModel(
        obs_dim=int(payload["obs_dim"]),
        action_dim=int(payload["action_dim"]),
        latent_dim=int(payload["latent_dim"]),
        hidden_dim=int(payload["hidden_dim"]),
    ).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "diffusion_config.yaml"))
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(config.get("seed", 1))
    set_seed(seed)
    device = torch.device(args.device)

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
        noise_scale=float(data_cfg.get("noise_scale", 0.2)),
        seed=seed,
    )

    condition_type = config["policy"].get("condition_type", "obs")
    world_model = None
    if condition_type == "latent":
        world_model_path = ROOT / str(config["world_model"].get("checkpoint", "checkpoints/world_model.pt"))
        world_model = load_world_model(world_model_path, device)
        if world_model is None:
            condition_type = "obs"

    obs_dim = int(data.obs.shape[-1])
    action_dim = int(data.actions.shape[-1])
    condition_dim = world_model.latent_dim if world_model is not None else obs_dim

    denoiser_cfg = config["denoiser"]
    denoiser = ConditionalMLPDenoiser(
        action_dim=action_dim,
        condition_dim=condition_dim,
        time_dim=int(denoiser_cfg.get("time_dim", 64)),
        hidden_dim=int(denoiser_cfg.get("hidden_dim", 128)),
    )
    policy = GaussianDiffusionPolicy(
        denoiser=denoiser,
        action_dim=action_dim,
        num_steps=int(config["policy"].get("num_diffusion_steps", 16)),
        action_limit=float(config["policy"].get("action_limit", 1.0)),
    ).to(device)

    train_cfg = config["training"]
    steps = int(args.steps or train_cfg.get("steps", 1000))
    optimizer = optim.Adam(policy.parameters(), lr=float(train_cfg.get("learning_rate", 1e-3)))
    logger = ExperimentLogger(ROOT / "runs", "diffusion_policy")

    obs_tensor = torch.as_tensor(data.obs, device=device)
    action_tensor = torch.as_tensor(data.actions, device=device)
    print(
        f"Collected {len(data)} transitions. condition={condition_type}, "
        f"condition_dim={condition_dim}, action_dim={action_dim}"
    )

    for step in range(1, steps + 1):
        idx = sample_indices(len(data), int(train_cfg.get("batch_size", 128)))
        obs = obs_tensor[idx]
        action = action_tensor[idx]
        if world_model is not None:
            with torch.no_grad():
                condition = world_model.encode(obs)
        else:
            condition = obs

        loss = policy.training_loss(condition, action)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == 1 or step % int(train_cfg.get("log_every", 50)) == 0:
            logger.log(step, {"diffusion_loss": float(loss.item())})

    checkpoint_dir = ROOT / str(train_cfg.get("checkpoint_dir", "checkpoints"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / str(train_cfg.get("checkpoint_name", "diffusion_policy.pt"))
    torch.save(
        {
            "policy_state_dict": policy.state_dict(),
            "config": config,
            "condition_type": condition_type,
            "obs_dim": obs_dim,
            "condition_dim": condition_dim,
            "action_dim": action_dim,
            "world_model_checkpoint": str(config["world_model"].get("checkpoint", "")),
        },
        checkpoint_path,
    )
    print(f"Saved diffusion policy checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
