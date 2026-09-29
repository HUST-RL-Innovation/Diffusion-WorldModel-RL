from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs import infer_env_spec, make_env_from_config, named_heuristic_policy, reset_env, step_env
from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.world_model import WorldModel
from utils import load_config, load_torch_checkpoint


def build_policy(payload: dict, device: torch.device) -> GaussianDiffusionPolicy:
    config = payload["config"]
    denoiser_cfg = config["denoiser"]
    denoiser = ConditionalMLPDenoiser(
        action_dim=int(payload["action_dim"]),
        condition_dim=int(payload["condition_dim"]),
        time_dim=int(denoiser_cfg.get("time_dim", 64)),
        hidden_dim=int(denoiser_cfg.get("hidden_dim", 128)),
    )
    policy = GaussianDiffusionPolicy(
        denoiser=denoiser,
        action_dim=int(payload["action_dim"]),
        num_steps=int(config["policy"].get("num_diffusion_steps", 16)),
        action_limit=float(config["policy"].get("action_limit", 1.0)),
        action_low=payload.get("action_low"),
        action_high=payload.get("action_high"),
    ).to(device)
    policy.load_state_dict(payload["policy_state_dict"])
    policy.eval()
    return policy


def load_world_model_for_policy(payload: dict, device: torch.device) -> WorldModel | None:
    if payload.get("condition_type") != "latent":
        return None
    path = ROOT / str(payload.get("world_model_checkpoint", ""))
    if not path.exists():
        raise FileNotFoundError(f"Missing world model checkpoint: {path}")
    wm_payload = load_torch_checkpoint(path, map_location=device)
    model = WorldModel(
        obs_dim=int(wm_payload["obs_dim"]),
        action_dim=int(wm_payload["action_dim"]),
        latent_dim=int(wm_payload["latent_dim"]),
        hidden_dim=int(wm_payload["hidden_dim"]),
    ).to(device)
    model.load_state_dict(wm_payload["model_state_dict"])
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "diffusion_config.yaml"))
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "diffusion_policy.pt"))
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device(args.device)
    env_cfg = config["env"]
    env_id = str(env_cfg.get("id", "toy"))
    env = make_env_from_config(env_cfg, seed=int(config.get("seed", 1)))
    spec = infer_env_spec(env)

    checkpoint_path = Path(args.checkpoint)
    policy = None
    world_model = None
    if checkpoint_path.exists():
        payload = load_torch_checkpoint(checkpoint_path, map_location=device)
        policy = build_policy(payload, device)
        world_model = load_world_model_for_policy(payload, device)
        print(f"Loaded diffusion policy: {checkpoint_path}")
    else:
        print("No trained policy checkpoint found; evaluating heuristic policy instead.")

    returns = []
    for episode in range(args.episodes):
        obs = reset_env(env, seed=int(config.get("seed", 1)) + 1000 + episode)
        done = False
        episode_return = 0.0
        steps = 0
        while not done:
            if policy is None:
                action = named_heuristic_policy(env_id, obs, spec.action_low, spec.action_high)
            else:
                obs_tensor = torch.as_tensor(obs[None], dtype=torch.float32, device=device)
                if world_model is not None:
                    with torch.no_grad():
                        condition = world_model.encode(obs_tensor)
                else:
                    condition = obs_tensor
                action = policy.sample(condition)[0].cpu().numpy()

            obs, reward, done, _ = step_env(env, np.asarray(action, dtype=np.float32))
            episode_return += reward
            steps += 1

        returns.append(episode_return)
        print(f"episode {episode + 1}: return={episode_return:.3f}, steps={steps}")

    print(f"average return: {np.mean(returns):.3f} +/- {np.std(returns):.3f}")
    if hasattr(env, "close"):
        env.close()


if __name__ == "__main__":
    main()
